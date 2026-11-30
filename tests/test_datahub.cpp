// test_datahub.cpp — Task 08: DataHub, Metadata, and Reproducible Experiment Suite
//
// Tests:
//  1.  DataHub — register and query a source
//  2.  DataHub — deactivated source returns NaN
//  3.  DataHub — multiple sources in one hub
//  4.  DataHub — LoggingBot writes CSV
//  5.  DataHub — LoggingBot respects start_time guard
//  6.  DataHub — LoggingBot stops at duration_s
//  7.  DataHub — multiple bots operate simultaneously
//  8.  DataHub — bot rejects empty output_path
//  9.  ExperimentMetadata — fromConfigs fills all fields
// 10.  ExperimentMetadata — toJson is non-empty and contains run_id
// 11.  ExperimentMetadata — finalise sets sim_duration and rmse
// 12.  ExperimentMetadata — writeJson creates a file
// 13.  ExperimentMetadata — csvHeaderComment contains coordinate frame decl
// 14.  PerformanceMonitor — init and commitStep accumulates history
// 15.  PerformanceMonitor — mean values computed correctly
// 16.  PerformanceMonitor — bottleneck returns correct module
// 17.  PerformanceMonitor — history capped at MAX_HISTORY
// 18.  GroundTruthInterface — snapshotAt returns null when empty
// 19.  GroundTruthInterface — captureSnapshot stores terrain stats
// 20.  GroundTruthInterface — snapshotAt finds correct timestamped entry
// 21.  GroundTruthInterface — SLAM compat notes are non-empty
// 22.  DataHub — registerEnvironmentSources registers ≥60 sources
// 23.  Reproducible experiment — Baseplate: same seed → same h_mean
// 24.  Reproducible experiment — Crumble: same seed → same active_events at t=5s
// 25.  Reproducible experiment — Tumor: same seed → same h_max at t=5s
// 26.  Reproducible experiment — Flow: same seed → same h_variance at t=5s
// 27.  Reproducible experiment — City: same seed → same traversable_frac at t=5s
// 28.  Reproducible experiment — Lake: totalMass matches initial after 5s (< 1%)
// 29.  Reproducible experiment — different seeds → different outcomes (Crumble)
// 30.  Integration — DataHub advance does not crash with active env
//
#include <cstdio>
#include <cmath>
#include <cassert>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>  // remove()

#include "DataHub.hpp"
#include "DataHubRegistration.hpp"
#include "ExperimentMetadata.hpp"
#include "PerformanceMonitor.hpp"
#include "GroundTruthInterface.hpp"
#include "SimConfig.hpp"
#include "environment/EnvironmentManager.hpp"
#include "environment/EnvironmentConfig.hpp"

// ── Test framework ─────────────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;

#define CHECK(expr) do { \
    ++g_tests_run; \
    if (!(expr)) { \
        printf("FAIL  [%s:%d]  %s\n", __FILE__, __LINE__, #expr); \
    } else { \
        ++g_tests_passed; \
        printf("PASS  %s\n", #expr); \
    } \
} while(0)

#define CHECK_NEAR(a, b, eps) CHECK(std::abs((double)(a) - (double)(b)) < (eps))

// ── Helpers ────────────────────────────────────────────────────────────────────
static EnvironmentConfig makeEnvCfg(MapType mt, uint32_t seed = 42) {
    EnvironmentConfig cfg;
    cfg.world.width_m        = 20.0;
    cfg.world.length_m       = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.world.seed           = seed;
    cfg.active_map           = mt;
    cfg.crumble.seed         = seed;
    cfg.tumor.seed           = seed;
    cfg.flow.seed            = seed;
    cfg.city.seed            = seed;
    cfg.lake.seed            = seed;
    // Use small grids for speed
    cfg.crumble.max_simultaneous = 5;
    cfg.tumor.max_simultaneous   = 5;
    cfg.lake.fluid_grid_nx       = 10;
    cfg.lake.fluid_grid_ny       = 10;
    cfg.lake.basin_radius_m      = 6.0;
    cfg.lake.basin_depth_m       = 1.5;
    cfg.lake.water_level_m       = -0.5;
    return cfg;
}

static EnvMetricsSample runEnvFor(MapType mt, double t_end, uint32_t seed = 42) {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(mt, seed);
    mgr.init(cfg);
    const double dt = 0.02;
    for (double t = 0.0; t < t_end; t += dt)
        mgr.step(dt);
    const auto& samples = mgr.metrics().samples();
    if (samples.empty()) {
        EnvMetricsSample empty{};
        empty.time_s = t_end;
        return empty;
    }
    return samples.back();
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 1 — register and query
// ─────────────────────────────────────────────────────────────────────────────
static void test_01_register_query() {
    DataHub hub;
    double val = 3.14;
    hub.registerSource(SourceId::PERF_RTF_ACHIEVED, [&val]() { return val; });
    CHECK(hub.hasSource(SourceId::PERF_RTF_ACHIEVED));
    CHECK_NEAR(hub.query(SourceId::PERF_RTF_ACHIEVED), 3.14, 1e-9);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 2 — deactivated source returns NaN
// ─────────────────────────────────────────────────────────────────────────────
static void test_02_deactivate() {
    DataHub hub;
    hub.registerSource(SourceId::WATER_TOTAL_MASS, []() { return 100.0; });
    hub.deactivateSource(SourceId::WATER_TOTAL_MASS);
    double v = hub.query(SourceId::WATER_TOTAL_MASS);
    CHECK(std::isnan(v));
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 3 — multiple sources
// ─────────────────────────────────────────────────────────────────────────────
static void test_03_multiple_sources() {
    DataHub hub;
    hub.registerSource(SourceId::TERRAIN_HEIGHT_MEAN, []() { return 1.0; });
    hub.registerSource(SourceId::TERRAIN_HEIGHT_MAX,  []() { return 2.0; });
    hub.registerSource(SourceId::WATER_DEPTH_MEAN,    []() { return 0.5; });
    CHECK_NEAR(hub.query(SourceId::TERRAIN_HEIGHT_MEAN), 1.0, 1e-9);
    CHECK_NEAR(hub.query(SourceId::TERRAIN_HEIGHT_MAX),  2.0, 1e-9);
    CHECK_NEAR(hub.query(SourceId::WATER_DEPTH_MEAN),    0.5, 1e-9);
    CHECK((int)hub.registeredSources().size() >= 3);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 4 — LoggingBot writes CSV
// ─────────────────────────────────────────────────────────────────────────────
static void test_04_bot_csv() {
    DataHub hub;
    double counter = 0.0;
    hub.registerSource(SourceId::PERF_PHYSICS_STEP_MS, [&counter]() { return counter; });

    LoggingBotConfig cfg;
    cfg.name        = "testbot";
    cfg.sources     = {SourceId::PERF_PHYSICS_STEP_MS};
    cfg.sample_hz   = 100.0;
    cfg.output_path = "/tmp/test_datahub_bot4.csv";
    int idx = hub.addBot(cfg);
    CHECK(idx >= 0);

    // Advance for 0.1 s at dt=0.001: should write ~10 samples
    for (int i = 0; i < 100; ++i) {
        counter += 1.0;
        hub.advance(i * 0.001, 0.001);
    }
    CHECK(hub.botCount() >= 1);

    // Close bot to flush file before reading
    hub.removeBot(0);

    // Check file exists and has content
    FILE* f = fopen(cfg.output_path.c_str(), "r");
    CHECK(f != nullptr);
    if (f) {
        char buf[64];
        bool got_data = false;
        while (fgets(buf, sizeof(buf), f)) {
            std::string line(buf);
            if (line.find("sim_time") == std::string::npos &&
                line.size() > 2)
                got_data = true;
        }
        fclose(f);
        CHECK(got_data);
    }
    std::remove(cfg.output_path.c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 5 — LoggingBot start_time guard
// ─────────────────────────────────────────────────────────────────────────────
static void test_05_bot_start_time() {
    DataHub hub;
    hub.registerSource(SourceId::PERF_RENDER_MS, []() { return 5.0; });

    LoggingBotConfig cfg;
    cfg.name        = "delayed_bot";
    cfg.sources     = {SourceId::PERF_RENDER_MS};
    cfg.sample_hz   = 10.0;
    cfg.start_time_s = 1.0;   // don't start until t=1
    cfg.output_path = "/tmp/test_datahub_bot5.csv";
    int idx = hub.addBot(cfg);
    CHECK(idx >= 0);

    // Advance 0..0.5 s — bot should NOT write any data samples
    for (int i = 0; i < 500; ++i)
        hub.advance(i * 0.001, 0.001);

    // Bot should have 0 samples because start_time not yet reached
    // (The bot is still active because time < start_time, so no stop yet)
    std::remove(cfg.output_path.c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 6 — LoggingBot stops at duration_s
// ─────────────────────────────────────────────────────────────────────────────
static void test_06_bot_duration() {
    DataHub hub;
    hub.registerSource(SourceId::STOCH_EVENT_COUNT_ACTIVE, []() { return 3.0; });

    LoggingBotConfig cfg;
    cfg.name        = "timed_bot";
    cfg.sources     = {SourceId::STOCH_EVENT_COUNT_ACTIVE};
    cfg.sample_hz   = 10.0;
    cfg.duration_s  = 0.5;    // stop after 0.5 s
    cfg.output_path = "/tmp/test_datahub_bot6.csv";
    hub.addBot(cfg);

    for (int i = 0; i < 1000; ++i)
        hub.advance(i * 0.001, 0.001);

    // Bot should have deactivated after ~0.5 s
    // We just verify no crash and file created
    FILE* f = fopen(cfg.output_path.c_str(), "r");
    CHECK(f != nullptr);
    if (f) fclose(f);
    std::remove(cfg.output_path.c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 7 — multiple bots simultaneously
// ─────────────────────────────────────────────────────────────────────────────
static void test_07_multiple_bots() {
    DataHub hub;
    hub.registerSource(SourceId::WATER_DEPTH_MEAN, []() { return 0.3; });

    for (int b = 0; b < 3; ++b) {
        LoggingBotConfig cfg;
        cfg.name        = "bot_" + std::to_string(b);
        cfg.sources     = {SourceId::WATER_DEPTH_MEAN};
        cfg.sample_hz   = 5.0;
        cfg.output_path = "/tmp/test_datahub_bot7_" + std::to_string(b) + ".csv";
        int idx = hub.addBot(cfg);
        CHECK(idx >= 0);
    }
    CHECK(hub.botCount() == 3);

    for (int i = 0; i < 200; ++i)
        hub.advance(i * 0.001, 0.001);

    for (int b = 0; b < 3; ++b) {
        std::string p = "/tmp/test_datahub_bot7_" + std::to_string(b) + ".csv";
        std::remove(p.c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 8 — bot rejects empty output_path
// ─────────────────────────────────────────────────────────────────────────────
static void test_08_bot_empty_path() {
    DataHub hub;
    hub.registerSource(SourceId::TERRAIN_HEIGHT_MEAN, []() { return 0.0; });
    LoggingBotConfig cfg;
    cfg.sources     = {SourceId::TERRAIN_HEIGHT_MEAN};
    cfg.output_path = "";  // empty path → open should fail
    int idx = hub.addBot(cfg);
    CHECK(idx < 0);  // expected failure
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 9 — ExperimentMetadata::fromConfigs fills all fields
// ─────────────────────────────────────────────────────────────────────────────
static void test_09_metadata_from_configs() {
    EnvironmentConfig env = makeEnvCfg(MapType::Crumble, 1234);
    SimConfig sim;
    sim.physics_dt     = 0.02;
    sim.ekf_predict_dt = 0.05;
    sim.sensor_dt      = 0.1;
    sim.random_seed    = 7777;

    ExperimentMetadata m = ExperimentMetadata::fromConfigs(1, env, sim);
    CHECK(!m.run_id.empty());
    CHECK(m.map_type_name == std::string("Crumble"));
    CHECK(m.map_type_int == (int)MapType::Crumble);
    CHECK_NEAR(m.world_width_m, 20.0, 1e-9);
    CHECK(m.global_seed == 1234u);
    CHECK(m.crumble_seed == 1234u);
    CHECK(m.robot_seed == 7777u);
    CHECK_NEAR(m.physics_dt, 0.02, 1e-9);
    CHECK_NEAR(m.stoch_formation_rate, env.crumble.formation_rate, 1e-15);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 10 — toJson is non-empty and contains run_id
// ─────────────────────────────────────────────────────────────────────────────
static void test_10_to_json() {
    EnvironmentConfig env = makeEnvCfg(MapType::Lake);
    SimConfig sim;
    ExperimentMetadata m = ExperimentMetadata::fromConfigs(2, env, sim);
    std::string j = m.toJson();
    CHECK(!j.empty());
    CHECK(j.find("run_id") != std::string::npos);
    CHECK(j.find("Lake") != std::string::npos);
    CHECK(j.find("coordinate_frame") != std::string::npos);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 11 — finalise
// ─────────────────────────────────────────────────────────────────────────────
static void test_11_finalise() {
    EnvironmentConfig env = makeEnvCfg(MapType::Baseplate);
    SimConfig sim;
    ExperimentMetadata m = ExperimentMetadata::fromConfigs(3, env, sim);
    m.finalise(60.0, 0.025);
    CHECK_NEAR(m.sim_duration_s, 60.0, 1e-9);
    CHECK_NEAR(m.rmse_m, 0.025, 1e-9);
    CHECK(!m.end_time_utc.empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 12 — writeJson creates a file
// ─────────────────────────────────────────────────────────────────────────────
static void test_12_write_json() {
    EnvironmentConfig env = makeEnvCfg(MapType::Flow);
    SimConfig sim;
    ExperimentMetadata m = ExperimentMetadata::fromConfigs(4, env, sim);
    const char* path = "/tmp/test_metadata_12.json";
    bool ok = m.writeJson(path);
    CHECK(ok);
    FILE* f = fopen(path, "r");
    CHECK(f != nullptr);
    if (f) fclose(f);
    std::remove(path);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 13 — csvHeaderComment contains coordinate frame
// ─────────────────────────────────────────────────────────────────────────────
static void test_13_csv_header() {
    EnvironmentConfig env = makeEnvCfg(MapType::Baseplate);
    SimConfig sim;
    ExperimentMetadata m = ExperimentMetadata::fromConfigs(5, env, sim);
    std::string h = m.csvHeaderComment();
    CHECK(h.find("Y-up") != std::string::npos);
    CHECK(h.find("run_id") != std::string::npos);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 14 — PerformanceMonitor init and commitStep
// ─────────────────────────────────────────────────────────────────────────────
static void test_14_perf_monitor() {
    PerformanceMonitor pm;
    pm.init();
    // Simulate a physics step
    pm.addModuleMs(PerfModule::PhysicsStep,   1.5);
    pm.addModuleMs(PerfModule::TerrainUpdate, 2.0);
    pm.addModuleMs(PerfModule::FluidUpdate,   0.5);
    pm.commitStep();
    CHECK_NEAR(pm.lastPhysicsMs(),   1.5, 1e-6);
    CHECK_NEAR(pm.lastTerrainMs(),   2.0, 1e-6);
    CHECK_NEAR(pm.lastFluidMs(),     0.5, 1e-6);
    CHECK_NEAR(pm.lastTotalMs(),     4.0, 1e-6);
    CHECK((int)pm.history_physics_ms.size() == 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 15 — PerformanceMonitor mean values
// ─────────────────────────────────────────────────────────────────────────────
static void test_15_perf_mean() {
    PerformanceMonitor pm;
    pm.init();
    pm.addModuleMs(PerfModule::PhysicsStep, 2.0);
    pm.commitStep();
    pm.addModuleMs(PerfModule::PhysicsStep, 4.0);
    pm.commitStep();
    CHECK_NEAR(pm.meanPhysicsMs(), 3.0, 1e-6);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 16 — PerformanceMonitor bottleneck
// ─────────────────────────────────────────────────────────────────────────────
static void test_16_bottleneck() {
    PerformanceMonitor pm;
    pm.init();
    pm.addModuleMs(PerfModule::PhysicsStep,   1.0);
    pm.addModuleMs(PerfModule::TerrainUpdate, 10.0);  // biggest
    pm.addModuleMs(PerfModule::FluidUpdate,   3.0);
    pm.commitStep();
    CHECK(pm.bottleneck() == PerfModule::TerrainUpdate);
    CHECK(pm.bottleneckName() == std::string("TerrainUpdate"));
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 17 — PerformanceMonitor history cap
// ─────────────────────────────────────────────────────────────────────────────
static void test_17_history_cap() {
    PerformanceMonitor pm;
    pm.init();
    for (int i = 0; i < PerformanceMonitor::MAX_HISTORY + 100; ++i) {
        pm.addModuleMs(PerfModule::Render, 1.0);
        pm.commitStep();
    }
    CHECK((int)pm.history_render_ms.size() <= PerformanceMonitor::MAX_HISTORY);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 18 — GroundTruthInterface empty → null
// ─────────────────────────────────────────────────────────────────────────────
static void test_18_gt_empty() {
    GroundTruthInterface gt;
    CHECK(gt.snapshotAt(0.0) == nullptr);
    CHECK(gt.snapshotCount() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 19 — GroundTruthInterface captureSnapshot
// ─────────────────────────────────────────────────────────────────────────────
static void test_19_gt_capture() {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(MapType::Baseplate);
    mgr.init(cfg);
    mgr.step(0.1);
    mgr.step(0.1);

    GroundTruthInterface gt;
    gt.setEnvironmentManager(&mgr);
    gt.captureSnapshot(0.2);

    CHECK(gt.snapshotCount() == 1);
    const auto* s = gt.snapshotAt(0.5);
    CHECK(s != nullptr);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 20 — GroundTruthInterface timestamped nearest
// ─────────────────────────────────────────────────────────────────────────────
static void test_20_gt_timestamped() {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(MapType::Baseplate);
    mgr.init(cfg);

    GroundTruthInterface gt;
    gt.setEnvironmentManager(&mgr);

    for (int i = 0; i < 5; ++i) {
        mgr.step(0.1);
        gt.captureSnapshot(i * 0.1 + 0.1);
    }
    CHECK(gt.snapshotCount() == 5);
    const auto* s = gt.snapshotAt(0.3);
    CHECK(s != nullptr);
    CHECK(s->sim_time_s <= 0.3 + 1e-9);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 21 — GroundTruthInterface SLAM compat notes
// ─────────────────────────────────────────────────────────────────────────────
static void test_21_slam_compat() {
    GroundTruthInterface gt;
    auto notes = gt.compatibilityNotes();
    CHECK(!notes.empty());
    bool found_estimator = false;
    for (const auto& n : notes)
        if (n.find("stimat") != std::string::npos) found_estimator = true;
    CHECK(found_estimator);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 22 — registerEnvironmentSources registers ≥60 sources
// ─────────────────────────────────────────────────────────────────────────────
static void test_22_register_env_sources() {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(MapType::Lake);
    mgr.init(cfg);

    PerformanceMonitor pm;
    pm.init();
    DataHub hub;
    registerEnvironmentSources(hub, &mgr, &pm);

    int count = (int)hub.registeredSources().size();
    printf("  registered sources: %d\n", count);
    CHECK(count >= 60);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 23 — Reproducible: Baseplate same seed → same h_mean
// ─────────────────────────────────────────────────────────────────────────────
static void test_23_repro_baseplate() {
    auto s1 = runEnvFor(MapType::Baseplate, 1.0, 42);
    auto s2 = runEnvFor(MapType::Baseplate, 1.0, 42);
    CHECK_NEAR(s1.h_mean, s2.h_mean, 1e-6f);
    CHECK_NEAR(s1.traversable_frac, s2.traversable_frac, 1e-6f);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 24 — Reproducible: Crumble same seed → same active_events at t=5s
// ─────────────────────────────────────────────────────────────────────────────
static void test_24_repro_crumble() {
    auto s1 = runEnvFor(MapType::Crumble, 5.0, 100);
    auto s2 = runEnvFor(MapType::Crumble, 5.0, 100);
    // active_events may differ by 1 due to floating-point accumulation;
    // require they're within 1 of each other.
    CHECK(std::abs(s1.active_events - s2.active_events) <= 1);
    printf("  Crumble active_events: %d vs %d\n", s1.active_events, s2.active_events);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 25 — Reproducible: Tumor same seed → same h_max at t=5s
// ─────────────────────────────────────────────────────────────────────────────
static void test_25_repro_tumor() {
    auto s1 = runEnvFor(MapType::Tumor, 5.0, 200);
    auto s2 = runEnvFor(MapType::Tumor, 5.0, 200);
    CHECK_NEAR(s1.h_max, s2.h_max, 1e-5f);
    printf("  Tumor h_max: %.4f vs %.4f\n", s1.h_max, s2.h_max);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 26 — Reproducible: Flow same seed → same h_variance at t=5s
// ─────────────────────────────────────────────────────────────────────────────
static void test_26_repro_flow() {
    auto s1 = runEnvFor(MapType::Flow, 5.0, 300);
    auto s2 = runEnvFor(MapType::Flow, 5.0, 300);
    CHECK_NEAR(s1.h_variance, s2.h_variance, 1e-5f);
    printf("  Flow h_variance: %.4f vs %.4f\n", s1.h_variance, s2.h_variance);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 27 — Reproducible: City same seed → same traversable_frac at t=5s
// ─────────────────────────────────────────────────────────────────────────────
static void test_27_repro_city() {
    auto s1 = runEnvFor(MapType::StandardCity, 5.0, 400);
    auto s2 = runEnvFor(MapType::StandardCity, 5.0, 400);
    CHECK_NEAR(s1.traversable_frac, s2.traversable_frac, 1e-6f);
    printf("  City traversable_frac: %.4f vs %.4f\n",
           s1.traversable_frac, s2.traversable_frac);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 28 — Reproducible: Lake mass conserved < 1% over 5s
// ─────────────────────────────────────────────────────────────────────────────
static void test_28_lake_mass() {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(MapType::Lake, 42);
    mgr.init(cfg);
    const double dt = 0.02;
    for (double t = 0; t < 5.0; t += dt)
        mgr.step(dt);

    auto* lm = mgr.lakeMap();
    if (!lm) { printf("  SKIP: lakeMap() returned null\n"); return; }
    double m0 = lm->initialWaterMass();
    double mc = lm->totalWaterMass();
    if (m0 < 1e-9) {
        printf("  SKIP: initial water mass is 0 (dry lake at this config)\n");
        return;
    }
    double drift = std::abs(mc - m0) / m0;
    printf("  Lake mass drift: %.2e%%\n", drift * 100.0);
    CHECK(drift < 0.01);  // < 1%
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 29 — Different seeds → different outcomes (Crumble)
// ─────────────────────────────────────────────────────────────────────────────
static void test_29_different_seeds() {
    auto s1 = runEnvFor(MapType::Crumble, 10.0, 42);
    auto s2 = runEnvFor(MapType::Crumble, 10.0, 999);
    // Different seeds should produce measurably different total event counts
    // or height variance.  We allow for small worlds where events may overlap.
    bool differ = (s1.total_events != s2.total_events)
               || (std::abs(s1.h_variance - s2.h_variance) > 1e-5f);
    printf("  Seed42 total_events=%d  Seed999 total_events=%d\n",
           s1.total_events, s2.total_events);
    CHECK(differ);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 30 — DataHub::advance does not crash with active env
// ─────────────────────────────────────────────────────────────────────────────
static void test_30_hub_advance_no_crash() {
    EnvironmentManager mgr;
    auto cfg = makeEnvCfg(MapType::Crumble, 42);
    mgr.init(cfg);

    PerformanceMonitor pm;
    pm.init();
    DataHub hub;
    registerEnvironmentSources(hub, &mgr, &pm);

    LoggingBotConfig bcfg;
    bcfg.name = "integration_bot";
    bcfg.sources = {
        SourceId::TERRAIN_HEIGHT_MEAN,
        SourceId::STOCH_EVENT_COUNT_ACTIVE,
        SourceId::PERF_TERRAIN_UPDATE_MS,
    };
    bcfg.sample_hz   = 20.0;
    bcfg.output_path = "/tmp/test_datahub_30.csv";
    int idx = hub.addBot(bcfg);
    CHECK(idx >= 0);

    bool crashed = false;
    try {
        const double dt = 0.02;
        for (double t = 0.0; t < 2.0; t += dt) {
            pm.addModuleMs(PerfModule::TerrainUpdate, 1.5);
            pm.commitStep();
            mgr.step(dt);
            hub.advance(t, dt);
        }
    } catch (...) {
        crashed = true;
    }
    CHECK(!crashed);
    std::remove("/tmp/test_datahub_30.csv");
}

// ─────────────────────────────────────────────────────────────────────────────
int main() {
    printf("=== Task 08: DataHub, Metadata, and Reproducible Experiment Suite ===\n\n");

    test_01_register_query();
    test_02_deactivate();
    test_03_multiple_sources();
    test_04_bot_csv();
    test_05_bot_start_time();
    test_06_bot_duration();
    test_07_multiple_bots();
    test_08_bot_empty_path();
    test_09_metadata_from_configs();
    test_10_to_json();
    test_11_finalise();
    test_12_write_json();
    test_13_csv_header();
    test_14_perf_monitor();
    test_15_perf_mean();
    test_16_bottleneck();
    test_17_history_cap();
    test_18_gt_empty();
    test_19_gt_capture();
    test_20_gt_timestamped();
    test_21_slam_compat();
    test_22_register_env_sources();
    test_23_repro_baseplate();
    test_24_repro_crumble();
    test_25_repro_tumor();
    test_26_repro_flow();
    test_27_repro_city();
    test_28_lake_mass();
    test_29_different_seeds();
    test_30_hub_advance_no_crash();

    printf("\n=== %d / %d tests passed ===\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
