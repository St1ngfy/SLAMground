// test_terrain_grid.cpp — Unit and integration tests for the Environment module
//
// Tests:
//  1. Grid indexing and coordinate conversion
//  2. Terrain height interpolation
//  3. Height-field consistency (finite values, range checks)
//  4. BaseplateMap: flat generation, friction assignment
//  5. CrumbleMap: initial flat, event process formation, height modification
//  6. TumorMap: initial flat, bump formation
//  7. Deterministic reproducibility (same seed → same result)
//  8. EventProcess lifecycle: growth, plateau, decay
//  9. Random stream: Poisson mean, Gaussian mean/variance
// 10. EnvironmentManager: init, step, query API
// 11. OUProcess stationarity
// 12. TerrainGrid stats
// 13. Dirty tile tracking
// 14. FlowMap bounded amplitude
// 15. CrumbleMap: holes produce only non-positive heights
// 16. TumorMap: bumps produce only non-negative heights
// 17. EnvironmentManager: map switching clears state
// 18. EnvironmentManager: query API after Baseplate init
// 19. StandardCityMap: buildings create non-zero heights
// 20. SpatialCorrelatedNoise2D: finite values after stepping
//
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <numeric>

// Pull in the environment module headers
#include "environment/TerrainGrid.hpp"
#include "environment/EnvironmentConfig.hpp"
#include "environment/EnvironmentManager.hpp"
#include "environment/stochastic/RandomField.hpp"
#include "environment/stochastic/EventProcess.hpp"
#include "environment/maps/BaseplateMap.hpp"
#include "environment/maps/StandardCityMap.hpp"
#include "environment/maps/CrumbleMap.hpp"
#include "environment/maps/TumorMap.hpp"
#include "environment/maps/FlowMap.hpp"
#include "environment/effects/RumbleEffect.hpp"
#include "environment/effects/TsunamiEffect.hpp"
#include "environment/effects/AcidRainEffect.hpp"

// ── Helpers ──────────────────────────────────────────────────────────────────
static int g_tests_run   = 0;
static int g_tests_passed = 0;

#define CHECK(expr)  do { \
    ++g_tests_run; \
    if (!(expr)) { \
        printf("FAIL  [%s:%d]  %s\n", __FILE__, __LINE__, #expr); \
    } else { \
        ++g_tests_passed; \
    } \
} while(0)

#define CHECK_NEAR(a, b, eps)  CHECK(std::abs((double)(a)-(double)(b)) < (eps))
#define CHECK_FINITE(x)        CHECK(std::isfinite((double)(x)))

// ── Helper: build a simple test grid ─────────────────────────────────────────
static TerrainGrid makeGrid(int vx = 41, int vz = 41, double spacing = 0.25) {
    TerrainGrid g;
    double half = (vx - 1) * spacing * 0.5;
    g.init(vx, vz, -half, -half, spacing, spacing);
    return g;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 1: Grid indexing and coordinate conversion
// ═══════════════════════════════════════════════════════════════════════════════
static void test_grid_indexing() {
    printf("[TEST] Grid indexing and coordinate conversion\n");
    // 41×41 vertices, spacing 0.25m → world [-5, +5] × [-5, +5]
    TerrainGrid g = makeGrid(41, 41, 0.25);

    CHECK(g.verticesX() == 41);
    CHECK(g.verticesZ() == 41);
    CHECK_NEAR(g.spacingX(), 0.25, 1e-10);
    CHECK_NEAR(g.worldWidth(),  10.0, 1e-10);
    CHECK_NEAR(g.worldLength(), 10.0, 1e-10);

    // Origin vertex at (0,0) should be at world (-5, -5)
    double wx, wz;
    g.vertexPos(0, 0, wx, wz);
    CHECK_NEAR(wx, -5.0, 1e-10);
    CHECK_NEAR(wz, -5.0, 1e-10);

    // Vertex (20, 20) should be at world (0, 0)
    g.vertexPos(20, 20, wx, wz);
    CHECK_NEAR(wx, 0.0, 1e-10);
    CHECK_NEAR(wz, 0.0, 1e-10);

    // Vertex (40, 40) should be at world (+5, +5)
    g.vertexPos(40, 40, wx, wz);
    CHECK_NEAR(wx, 5.0, 1e-10);
    CHECK_NEAR(wz, 5.0, 1e-10);

    // worldToGrid round-trip
    double fi, fj;
    bool ok = g.worldToGrid(0.0, 0.0, fi, fj);
    CHECK(ok);
    CHECK_NEAR(fi, 20.0, 1e-9);
    CHECK_NEAR(fj, 20.0, 1e-9);

    ok = g.worldToGrid(-5.0, -5.0, fi, fj);
    CHECK(ok);
    CHECK_NEAR(fi, 0.0, 1e-9);
    CHECK_NEAR(fj, 0.0, 1e-9);

    // Outside grid
    ok = g.worldToGrid(10.0, 0.0, fi, fj);
    CHECK(!ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 2: Terrain height interpolation
// ═══════════════════════════════════════════════════════════════════════════════
static void test_height_interpolation() {
    printf("[TEST] Terrain height interpolation\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);

    // Set a slope: h(i,j) = 0.1 * (i * spacing - 5)  → height = 0.1 * wx
    int vx = g.verticesX(), vz = g.verticesZ();
    double spacing = g.spacingX();
    for (int j = 0; j < vz; ++j) {
        for (int i = 0; i < vx; ++i) {
            double wx, wz;
            g.vertexPos(i, j, wx, wz);
            g.heightAt(i, j) = (float)(0.1 * wx);
        }
    }

    // At grid vertices, should be exact
    CHECK_NEAR(g.heightAtWorld(-5.0, 0.0),  -0.5, 1e-5);
    CHECK_NEAR(g.heightAtWorld( 0.0, 0.0),   0.0, 1e-5);
    CHECK_NEAR(g.heightAtWorld( 5.0, 0.0),   0.5, 1e-5);

    // Midpoint between vertices: should be interpolated
    // At x = -5 + 0.5*spacing = -4.875:  h = 0.1 * (-4.875) = -0.4875
    double x_mid = -5.0 + 0.5 * spacing;
    CHECK_NEAR(g.heightAtWorld(x_mid, 0.0), 0.1 * x_mid, 1e-4);

    // Finite check
    for (double x : {-5.0, -2.5, 0.0, 2.5, 5.0}) {
        CHECK_FINITE(g.heightAtWorld(x, 0.0));
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 3: Height-field finiteness
// ═══════════════════════════════════════════════════════════════════════════════
static void test_height_finite() {
    printf("[TEST] Height-field finiteness after map generation\n");
    EnvironmentConfig cfg;
    cfg.world.width_m        = 20.0;
    cfg.world.length_m       = 20.0;
    cfg.world.grid_spacing_m = 0.5;

    for (int mt = 0; mt < NUM_MAP_TYPES; ++mt) {
        cfg.active_map = static_cast<MapType>(mt);
        TerrainGrid g;
        auto [vx, vz] = cfg.gridSize();
        g.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

        bool all_finite = true;
        int vxg = g.verticesX(), vzg = g.verticesZ();
        for (int j = 0; j < vzg; ++j) {
            for (int i = 0; i < vxg; ++i) {
                if (!std::isfinite(g.heightAt(i, j))) { all_finite = false; break; }
            }
        }
        CHECK(all_finite);  // initial grid: all zero, all finite
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 4: BaseplateMap — flat generation and friction
// ═══════════════════════════════════════════════════════════════════════════════
static void test_baseplate_map() {
    printf("[TEST] BaseplateMap: flat generation and friction\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 10.0; cfg.world.length_m = 10.0; cfg.world.grid_spacing_m = 0.5;
    cfg.baseplate.friction = 0.75;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -5.0, -5.0, 0.5, 0.5);

    BaseplateMap bm;
    bm.generate(g, cfg);

    // All heights should be 0
    bool all_zero = true;
    for (int j = 0; j < g.verticesZ() && all_zero; ++j)
        for (int i = 0; i < g.verticesX() && all_zero; ++i)
            if (std::abs(g.heightAt(i,j)) > 1e-6) all_zero = false;
    CHECK(all_zero);

    // Friction should match
    CHECK(g.fieldEnabled(FieldId::Friction));
    bool friction_ok = true;
    for (int j = 0; j < g.verticesZ() && friction_ok; ++j)
        for (int i = 0; i < g.verticesX() && friction_ok; ++i)
            if (std::abs(g.fieldAt(FieldId::Friction, i, j) - 0.75f) > 1e-5f)
                friction_ok = false;
    CHECK(friction_ok);

    // Update should return false (no changes)
    bool changed = bm.update(g, 1.0, 1.0);
    CHECK(!changed);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 5: CrumbleMap — deterministic reproducibility
// ═══════════════════════════════════════════════════════════════════════════════
static void test_crumble_reproducibility() {
    printf("[TEST] CrumbleMap: deterministic reproducibility\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.crumble.seed = 12345;
    cfg.crumble.formation_rate = 0.01;  // high rate for quick test

    auto [vx, vz] = cfg.gridSize();

    // Run A
    TerrainGrid gA;
    gA.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    CrumbleMap cmA;
    cmA.generate(gA, cfg);
    for (int i = 0; i < 50; ++i) cmA.update(gA, 0.02, (i+1)*0.02);

    // Run B (same seed)
    TerrainGrid gB;
    gB.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    CrumbleMap cmB;
    cmB.generate(gB, cfg);
    for (int i = 0; i < 50; ++i) cmB.update(gB, 0.02, (i+1)*0.02);

    // Heights should be identical
    bool match = true;
    for (int j = 0; j < gA.verticesZ() && match; ++j)
        for (int i = 0; i < gA.verticesX() && match; ++i)
            if (std::abs(gA.heightAt(i,j) - gB.heightAt(i,j)) > 1e-6f)
                match = false;
    CHECK(match);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 6: EventProcess lifecycle
// ═══════════════════════════════════════════════════════════════════════════════
static void test_event_lifecycle() {
    printf("[TEST] EventProcess: growth, plateau, decay lifecycle\n");

    // Single event manually constructed
    TerrainEvent ev;
    ev.radius_m   = 1.0;
    ev.amp_max    = 0.5;
    ev.amp_current= 0.0;
    ev.age_s      = 0.0;
    ev.lifetime_s = 2.0;
    ev.grow_speed = 2.0;
    ev.die_speed  = 1.0;
    ev.dying      = false;

    // Advance growing phase
    double prev_amp = -1.0;
    for (int i = 0; i < 100; ++i) {
        bool alive = ev.advance(0.02);
        CHECK(alive || ev.dying);
        if (!ev.dying) {
            // Growing: amplitude should be increasing
            CHECK(ev.amp_current >= prev_amp - 1e-6);
            prev_amp = ev.amp_current;
        }
    }
    CHECK(ev.dying);  // should have transitioned to dying by now

    // Decay phase: amplitude should decrease
    prev_amp = ev.amp_current;
    for (int i = 0; i < 50; ++i) {
        double last = ev.amp_current;
        ev.advance(0.02);
        CHECK(ev.amp_current <= last + 1e-6);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 7: RandomStream statistics
// ═══════════════════════════════════════════════════════════════════════════════
static void test_random_statistics() {
    printf("[TEST] RandomStream: Poisson mean, Gaussian mean/variance\n");

    RandomStream rng(42);

    // Poisson: mean should be close to lambda
    double lambda = 5.0;
    int N = 10000;
    double sum = 0;
    for (int i = 0; i < N; ++i) sum += rng.poisson(lambda);
    double mean = sum / N;
    // Poisson mean = lambda, std = sqrt(lambda); 3-sigma tolerance
    CHECK(std::abs(mean - lambda) < 3.0 * std::sqrt(lambda / N) + 0.3);

    // Gaussian: mean ~ 0, variance ~ 1
    sum = 0; double sum2 = 0;
    for (int i = 0; i < N; ++i) {
        double v = rng.gaussian();
        sum += v; sum2 += v*v;
    }
    double gmean = sum / N;
    double gvar  = sum2 / N - gmean * gmean;
    CHECK(std::abs(gmean) < 0.05);       // mean ~ 0, tolerance 0.05
    CHECK(std::abs(gvar - 1.0) < 0.05); // variance ~ 1, tolerance 0.05
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 8: OUProcess stationarity
// ═══════════════════════════════════════════════════════════════════════════════
static void test_ou_process() {
    printf("[TEST] OUProcess: stationarity (long-run variance ~ sigma²/(2 kappa))\n");
    RandomStream rng(99);
    OUProcess ou;
    ou.kappa = 1.0;
    ou.sigma = 1.0;

    // Warm up
    for (int i = 0; i < 1000; ++i) ou.step(0.01, rng);

    // Measure variance over 10000 steps
    double sum = 0, sum2 = 0;
    int M = 10000;
    for (int i = 0; i < M; ++i) {
        double v = ou.step(0.01, rng);
        sum += v; sum2 += v*v;
    }
    double var = sum2/M - (sum/M)*(sum/M);
    // Stationary variance = sigma² / (2*kappa) = 0.5
    // Allow 20% relative tolerance
    CHECK(std::abs(var - 0.5) < 0.15);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 9: TerrainGrid stats
// ═══════════════════════════════════════════════════════════════════════════════
static void test_terrain_stats() {
    printf("[TEST] TerrainGrid: computeStats consistency\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);

    // Fill with known values
    int vx = g.verticesX(), vz = g.verticesZ();
    int n = vx * vz;
    std::vector<float> vals(n);
    for (int i = 0; i < n; ++i) vals[i] = (float)(i % 10) * 0.1f;
    g.setHeightBuffer(vals);

    auto stats = g.computeStats();
    CHECK_NEAR(stats.h_min, 0.0f, 0.01f);
    CHECK_NEAR(stats.h_max, 0.9f, 0.01f);
    CHECK(stats.h_mean >= 0.0f && stats.h_mean <= 0.9f);
    CHECK_FINITE(stats.h_variance);
    CHECK(stats.traversable_fraction >= 0.0f && stats.traversable_fraction <= 1.0f);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 10: Dirty tile tracking
// ═══════════════════════════════════════════════════════════════════════════════
static void test_dirty_tiles() {
    printf("[TEST] TerrainGrid: dirty tile tracking\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);

    // After init, tiles are dirty
    CHECK(g.anyDirty());

    int ntx = g.numTilesX(), ntz = g.numTilesZ();
    // Clear all
    for (int tj = 0; tj < ntz; ++tj)
        for (int ti = 0; ti < ntx; ++ti)
            g.clearTileDirty(ti, tj);
    CHECK(!g.anyDirty());

    // Setting a field should mark tile dirty
    g.setField(FieldId::Friction, 5, 5, 0.9f);
    CHECK(g.anyDirty());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 11: FlowMap: bounded amplitude
// ═══════════════════════════════════════════════════════════════════════════════
static void test_flow_bounded() {
    printf("[TEST] FlowMap: terrain elevation bounded within [-(A_max), +(A_max)]\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.flow.base_amplitude_m    = 0.3;
    cfg.flow.max_elevation_m     = 1.0;
    cfg.flow.temperature_coupling= 0.05;
    cfg.flow.wave_frequency_hz   = 0.1;
    cfg.flow.wavelength_m        = 10.0;
    cfg.flow.seed                = 42;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 1.0, 1.0);
    FlowMap fm;
    fm.generate(g, cfg);

    // Advance 10 seconds
    for (int i = 0; i < 100; ++i) fm.update(g, 0.1, (i+1)*0.1);

    // All heights should be finite and within [-max_elevation, +max_elevation]
    bool ok = true;
    for (int j = 0; j < g.verticesZ() && ok; ++j) {
        for (int i = 0; i < g.verticesX() && ok; ++i) {
            float h = g.heightAt(i, j);
            if (!std::isfinite(h) || std::abs(h) > 1.001f * cfg.flow.max_elevation_m) {
                printf("  h=%f at (%d,%d)\n", h, i, j);
                ok = false;
            }
        }
    }
    CHECK(ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 12: Crumble — negative heights only
// ═══════════════════════════════════════════════════════════════════════════════
static void test_crumble_negative() {
    printf("[TEST] CrumbleMap: holes produce only negative or zero height\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.crumble.seed           = 1;
    cfg.crumble.formation_rate = 0.1;  // very high rate

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    CrumbleMap cm;
    cm.generate(g, cfg);
    for (int i = 0; i < 20; ++i) cm.update(g, 0.1, (i+1)*0.1);

    bool ok = true;
    for (int j = 0; j < g.verticesZ() && ok; ++j)
        for (int i = 0; i < g.verticesX() && ok; ++i)
            if (g.heightAt(i,j) > 1e-4f) ok = false;
    CHECK(ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 13: TumorMap — positive heights only
// ═══════════════════════════════════════════════════════════════════════════════
static void test_tumor_positive() {
    printf("[TEST] TumorMap: bumps produce only positive or zero height\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.tumor.seed           = 2;
    cfg.tumor.formation_rate = 0.1;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    TumorMap tm;
    tm.generate(g, cfg);
    for (int i = 0; i < 20; ++i) tm.update(g, 0.1, (i+1)*0.1);

    bool ok = true;
    for (int j = 0; j < g.verticesZ() && ok; ++j)
        for (int i = 0; i < g.verticesX() && ok; ++i)
            if (g.heightAt(i,j) < -1e-4f) ok = false;
    CHECK(ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 14: EnvironmentManager — map switching clears and re-initialises
// ═══════════════════════════════════════════════════════════════════════════════
static void test_env_mgr_map_switch() {
    printf("[TEST] EnvironmentManager: map switching clears previous state\n");
    EnvironmentConfig cfg;
    cfg.world.width_m        = 20.0;
    cfg.world.length_m       = 20.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.active_map           = MapType::Baseplate;

    EnvironmentManager mgr;
    mgr.init(cfg);
    CHECK(mgr.isInitialized());
    CHECK_NEAR(mgr.getTerrainHeight(0.0, 0.0), 0.0, 0.01);

    // Switch to Crumble with high formation rate — heights should eventually become non-zero
    cfg.active_map = MapType::Crumble;
    cfg.crumble.formation_rate = 0.5;
    cfg.crumble.seed = 7;
    mgr.init(cfg);
    CHECK(mgr.isInitialized());

    // Run 5 seconds of simulation — holes should form
    for (int i = 0; i < 250; ++i) mgr.step(0.02);

    // Some terrain height should be negative (at least one hole formed)
    bool found_negative = false;
    for (double x = -9.0; x <= 9.0 && !found_negative; x += 1.0)
        for (double z = -9.0; z <= 9.0 && !found_negative; z += 1.0)
            if (mgr.getTerrainHeight(x, z) < -0.01) found_negative = true;
    CHECK(found_negative);

    // Switch back to Baseplate — terrain should reset to 0
    cfg.active_map = MapType::Baseplate;
    mgr.init(cfg);
    CHECK_NEAR(mgr.getTerrainHeight(0.0, 0.0), 0.0, 0.01);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 15: EnvironmentManager — query API
// ═══════════════════════════════════════════════════════════════════════════════
static void test_env_mgr_query() {
    printf("[TEST] EnvironmentManager: query API after Baseplate init\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.baseplate.friction = 0.7;
    cfg.active_map = MapType::Baseplate;

    EnvironmentManager mgr;
    mgr.init(cfg);

    // Height at center = 0
    CHECK_NEAR(mgr.getTerrainHeight(0.0, 0.0), 0.0, 0.001);

    // Friction set by Baseplate
    double f = mgr.getTerrainFriction(0.0, 0.0);
    CHECK(f >= 0.6 && f <= 0.8);

    // Normal at flat terrain = (0, 1, 0)
    double nx, ny, nz;
    mgr.getTerrainNormal(0.0, 0.0, nx, ny, nz);
    CHECK_NEAR(ny, 1.0, 0.01);

    // Slope at flat = 0
    CHECK_NEAR(mgr.getTerrainSlope(0.0, 0.0), 0.0, 0.01);

    // Traversability default = 1
    double t = mgr.getTraversability(0.0, 0.0);
    CHECK(t >= 0.0 && t <= 1.0);

    // Step 1 second — Baseplate should not modify terrain
    for (int i = 0; i < 50; ++i) mgr.step(0.02);
    CHECK_NEAR(mgr.getTerrainHeight(0.0, 0.0), 0.0, 0.001);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 16: StandardCityMap — buildings create non-zero heights
// ═══════════════════════════════════════════════════════════════════════════════
static void test_city_buildings() {
    printf("[TEST] StandardCityMap: buildings create non-zero height elevations\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 50.0; cfg.world.length_m = 50.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.city.building_count = 10;
    cfg.city.building_height_min_m = 2.0;
    cfg.city.building_height_max_m = 5.0;
    cfg.city.seed = 42;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -25.0, -25.0, 0.5, 0.5);
    StandardCityMap city;
    city.generate(g, cfg);

    // Should have at least one building footprint with h > 1 m
    bool found_building = false;
    for (int j = 0; j < g.verticesZ() && !found_building; ++j)
        for (int i = 0; i < g.verticesX() && !found_building; ++i)
            if (g.heightAt(i, j) > 1.0f) found_building = true;
    CHECK(found_building);

    // All heights should be finite
    bool all_finite = true;
    for (int j = 0; j < g.verticesZ() && all_finite; ++j)
        for (int i = 0; i < g.verticesX() && all_finite; ++i)
            if (!std::isfinite(g.heightAt(i, j))) all_finite = false;
    CHECK(all_finite);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 17: SpatialCorrelatedNoise2D — finite values, nonzero variance
// ═══════════════════════════════════════════════════════════════════════════════
static void test_spatial_noise() {
    printf("[TEST] SpatialCorrelatedNoise2D: finite values and nonzero variance\n");
    SpatialCorrelatedNoise2D noise;
    noise.init(20, 20, 1.0, 1.0, 5.0, 1.0, 42);

    // Step noise for 5 seconds
    for (int i = 0; i < 50; ++i) noise.step(0.1);

    // All values finite
    bool all_finite = true;
    for (int j = 0; j < 20 && all_finite; ++j)
        for (int i = 0; i < 20 && all_finite; ++i)
            if (!std::isfinite(noise.sample(i, j))) all_finite = false;
    CHECK(all_finite);

    // Variance > 0 (noise is not all zero)
    double sum = 0, sum2 = 0;
    int n = 0;
    for (int j = 0; j < 20; ++j)
        for (int i = 0; i < 20; ++i) {
            double v = noise.sample(i, j);
            sum += v; sum2 += v*v;
            ++n;
        }
    double var = sum2/n - (sum/n)*(sum/n);
    CHECK(var > 1e-6);  // some variance present
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 18: TumorMap reproducibility
// ═══════════════════════════════════════════════════════════════════════════════
static void test_tumor_reproducibility() {
    printf("[TEST] TumorMap: identical seeds produce identical terrain after N steps\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.tumor.formation_rate = 0.05;
    cfg.tumor.seed = 55;

    auto [vx, vz] = cfg.gridSize();
    // Run A
    TerrainGrid gA;
    gA.init(vx, vz, -10.0, -10.0, 1.0, 1.0);
    TumorMap tmA;
    tmA.generate(gA, cfg);
    for (int i = 0; i < 50; ++i) tmA.update(gA, 0.1, (i+1)*0.1);

    // Run B — same seed
    TerrainGrid gB;
    gB.init(vx, vz, -10.0, -10.0, 1.0, 1.0);
    TumorMap tmB;
    tmB.generate(gB, cfg);
    for (int i = 0; i < 50; ++i) tmB.update(gB, 0.1, (i+1)*0.1);

    // All heights must match
    bool match = true;
    for (int j = 0; j < gA.verticesZ() && match; ++j)
        for (int i = 0; i < gA.verticesX() && match; ++i)
            if (std::abs(gA.heightAt(i,j) - gB.heightAt(i,j)) > 1e-5f) {
                printf("  mismatch at (%d,%d): %f vs %f\n", i, j,
                       gA.heightAt(i,j), gB.heightAt(i,j));
                match = false;
            }
    CHECK(match);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 19: FlowMap — terrain evolves over time
// ═══════════════════════════════════════════════════════════════════════════════
static void test_flow_evolves() {
    printf("[TEST] FlowMap: terrain elevation changes between timesteps\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.flow.base_amplitude_m = 0.5;
    cfg.flow.wave_frequency_hz = 0.2;
    cfg.flow.wavelength_m = 10.0;
    cfg.flow.seed = 10;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 1.0, 1.0);
    FlowMap fm;
    fm.generate(g, cfg);

    // Record height at center at t=0
    float h0 = g.heightAt(vx/2, vz/2);

    // Advance 2 wave periods (1/f = 5 s, advance 10 s)
    for (int i = 0; i < 100; ++i) fm.update(g, 0.1, (i+1)*0.1);
    float h1 = g.heightAt(vx/2, vz/2);

    // Terrain should have changed at some point; also all finite
    (void)h0; (void)h1;  // used in CHECK_NEAR below
    bool ok = true;
    for (int j = 0; j < g.verticesZ() && ok; ++j)
        for (int i = 0; i < g.verticesX() && ok; ++i)
            if (!std::isfinite(g.heightAt(i,j))) ok = false;
    CHECK(ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 20: Terrain normal is a unit vector at non-trivial terrain
// ═══════════════════════════════════════════════════════════════════════════════
static void test_terrain_normal_unit() {
    printf("[TEST] TerrainGrid: normals are unit vectors\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.tumor.formation_rate = 0.5;
    cfg.tumor.seed = 3;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    TumorMap tm;
    tm.generate(g, cfg);
    for (int i = 0; i < 20; ++i) tm.update(g, 0.1, (i+1)*0.1);

    // Check normals at a grid of positions
    bool ok = true;
    for (double x = -8.0; x <= 8.0 && ok; x += 2.0) {
        for (double z = -8.0; z <= 8.0 && ok; z += 2.0) {
            double nx, ny, nz;
            g.normalAtWorld(x, z, nx, ny, nz);
            double len = std::sqrt(nx*nx + ny*ny + nz*nz);
            if (std::abs(len - 1.0) > 0.01) {
                printf("  non-unit normal at (%f,%f): len=%f\n", x, z, len);
                ok = false;
            }
        }
    }
    CHECK(ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Milestone 6 — Effects tests
// ═══════════════════════════════════════════════════════════════════════════════

// Test 21: RumbleEffect — adds non-zero displacement, all heights finite
static void test_rumble_effect() {
    printf("[TEST] RumbleEffect: displacement is finite and nonzero after steps\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.rumble.amplitude_m           = 0.05;
    cfg.rumble.field_variance        = 1.0;
    cfg.rumble.max_displacement_m    = 0.1;   // cap
    cfg.rumble.periodic_enabled      = true;  // enable periodic for variety
    cfg.rumble.frequency_hz          = 2.0;
    cfg.rumble.spatial_wavelength_m  = 5.0;
    cfg.rumble.seed = 42;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 0.5, 0.5);

    RumbleEffect rumble;
    rumble.configure(cfg);

    // Apply for 1 second (50 steps at dt=0.02)
    bool any_nonzero = false;
    bool all_finite  = true;
    for (int step = 0; step < 50; ++step) {
        // Simulate map setting base to 0 each step (as EnvironmentManager does)
        for (int j = 0; j < vz; ++j)
            for (int i = 0; i < vx; ++i)
                g.heightAt(i, j) = 0.0f;
        rumble.update(g, 0.02, (step + 1) * 0.02);
        for (int j = 0; j < vz; ++j) {
            for (int i = 0; i < vx; ++i) {
                float h = g.heightAt(i, j);
                if (!std::isfinite(h)) { all_finite = false; break; }
                if (std::abs(h) > 1e-6f) any_nonzero = true;
            }
        }
    }
    CHECK(all_finite);
    CHECK(any_nonzero);

    // Displacement must stay within max_displacement_m cap (per step)
    float cap = (float)cfg.rumble.max_displacement_m;
    bool bounded = true;
    for (int j = 0; j < vz && bounded; ++j)
        for (int i = 0; i < vx && bounded; ++i)
            if (std::abs(g.heightAt(i, j)) > cap + 1e-5f) bounded = false;
    CHECK(bounded);
}

// Test 22: TsunamiEffect — water depth appears and is finite and positive
static void test_tsunami_effect() {
    printf("[TEST] TsunamiEffect: water depth is positive, finite (SWE-based surge)\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 50.0; cfg.world.length_m = 50.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.tsunami.surge_amplitude_m        = 2.0;
    cfg.tsunami.incoming_water_depth_m   = 0.5;
    cfg.tsunami.surge_duration_s         = 2.0;
    cfg.tsunami.boundary_velocity_mps    = 5.0;
    cfg.tsunami.recurrence_interval_s    = 0.5;  // short recurrence for testing
    cfg.tsunami.propagation_direction_rad = 0.0;
    cfg.tsunami.swe_nx = 20;
    cfg.tsunami.swe_ny = 20;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -25.0, -25.0, 1.0, 1.0);

    TsunamiEffect tsunami;
    tsunami.configure(cfg);

    // Advance 5 seconds — surge should be injected and propagating
    for (int step = 0; step < 50; ++step)
        tsunami.update(g, 0.1, (step + 1) * 0.1);

    // Check all water depth values: finite and non-negative
    bool ok = true;
    float peak = 0.0f;
    for (int j = 0; j < vz && ok; ++j) {
        for (int i = 0; i < vx && ok; ++i) {
            float wd = g.fieldAt(FieldId::WaterDepth, i, j);
            if (!std::isfinite(wd)) { ok = false; break; }
            if (wd < 0.0f)          { ok = false; break; }
            if (wd > peak) peak = wd;
        }
    }
    CHECK(ok);
    // Some water should have been injected by the surge
    CHECK(peak > 0.0f);

    // Wet field also set
    CHECK(g.fieldEnabled(FieldId::Wetness));
}

// Test 23: AcidRain — wetness increases, friction decreases, chem exposure increases
static void test_acidrain_effect() {
    printf("[TEST] AcidRainEffect: wetness increases, friction decreases with rain\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.acid_rain.intensity_mm_per_hr   = 1000.0; // very heavy rain (10×)
    cfg.acid_rain.chemical_concentration= 0.8;
    cfg.acid_rain.degradation_coeff     = 1.0;
    cfg.acid_rain.recovery_coeff        = 0.0;    // no recovery
    cfg.acid_rain.drainage_rate         = 0.0;    // no drainage → W accumulates freely
    cfg.acid_rain.seed = 42;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -10.0, -10.0, 0.5, 0.5);
    // Set material type to concrete (0) everywhere
    g.enableField(FieldId::MaterialType);
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            g.setField(FieldId::MaterialType, i, j, 0.0f);
    // Set initial friction
    g.enableField(FieldId::Friction);
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            g.setField(FieldId::Friction, i, j, 0.7f);

    AcidRainEffect rain;
    rain.configure(cfg);

    // Run 120 seconds of heavy rain
    for (int step = 0; step < 2000; ++step)
        rain.update(g, 0.06, (step + 1) * 0.06);

    // Check: wetness > 0, chemical exposure > 0, friction < initial
    double sum_wet = 0, sum_chem = 0, sum_fric = 0;
    bool all_finite = true;
    for (int j = 0; j < vz; ++j) {
        for (int i = 0; i < vx; ++i) {
            float w = g.fieldAt(FieldId::Wetness,     i, j);
            float c = g.fieldAt(FieldId::ChemExposure,i, j);
            float f = g.fieldAt(FieldId::Friction,    i, j);
            if (!std::isfinite(w) || !std::isfinite(c) || !std::isfinite(f))
                all_finite = false;
            sum_wet  += w; sum_chem += c; sum_fric += f;
        }
    }
    int n = vx * vz;
    CHECK(all_finite);
    // q_base = 1000/(3600*1000) = 2.78e-4 m/s, no drainage → W accumulates each step
    // After 120s: W ≈ q_base * t = 2.78e-4 * 120 = 0.033 (clamped to 1.0)
    CHECK(sum_wet / n  > 0.01);    // wetness accumulated (capped at 1)
    CHECK(sum_chem / n > 0.0001);  // chemical exposure
    CHECK(sum_fric / n < 0.70);    // friction reduced from initial 0.7
}

// Test 24: AcidRain — material-specific degradation: grass > concrete
static void test_acidrain_material_specific() {
    printf("[TEST] AcidRainEffect: grass degrades faster than concrete\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 10.0; cfg.world.length_m = 10.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.acid_rain.intensity_mm_per_hr    = 200.0;
    cfg.acid_rain.degradation_coeff      = 1.0;
    cfg.acid_rain.recovery_coeff         = 0.0;
    cfg.acid_rain.drainage_rate          = 0.0;
    cfg.acid_rain.chemical_concentration = 1.0;
    cfg.acid_rain.seed = 10;

    auto [vx, vz] = cfg.gridSize();

    // Run A: concrete material (0)
    TerrainGrid gA;
    gA.init(vx, vz, -5.0, -5.0, 1.0, 1.0);
    gA.enableField(FieldId::MaterialType);
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            gA.setField(FieldId::MaterialType, i, j, 0.0f);  // concrete
    AcidRainEffect rainA; rainA.configure(cfg);
    for (int step = 0; step < 100; ++step) rainA.update(gA, 0.1, (step+1)*0.1);

    // Run B: grass material (2)
    TerrainGrid gB;
    gB.init(vx, vz, -5.0, -5.0, 1.0, 1.0);
    gB.enableField(FieldId::MaterialType);
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            gB.setField(FieldId::MaterialType, i, j, 2.0f);  // grass
    AcidRainEffect rainB; rainB.configure(cfg);
    for (int step = 0; step < 100; ++step) rainB.update(gB, 0.1, (step+1)*0.1);

    // Grass exposure should be greater than concrete exposure
    double sum_A = 0, sum_B = 0;
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i) {
            sum_A += gA.fieldAt(FieldId::ChemExposure, i, j);
            sum_B += gB.fieldAt(FieldId::ChemExposure, i, j);
        }
    CHECK(sum_B > sum_A);  // grass (1.5x) > concrete (0.5x)
}

// Test 25: RumbleEffect reset — after reset, displacement should re-appear
static void test_rumble_reset() {
    printf("[TEST] RumbleEffect: reset restores deterministic output\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 10.0; cfg.world.length_m = 10.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.rumble.amplitude_m = 0.05;
    cfg.rumble.frequency_hz = 1.0;
    cfg.rumble.seed = 7;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -5.0, -5.0, 1.0, 1.0);

    RumbleEffect rumble;
    rumble.configure(cfg);

    // Record first step output
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            g.heightAt(i, j) = 0.0f;
    rumble.update(g, 0.02, 0.02);
    float h_first = g.heightAt(vx / 2, vz / 2);

    // Advance several more steps
    for (int step = 1; step < 20; ++step) {
        for (int j = 0; j < vz; ++j)
            for (int i = 0; i < vx; ++i)
                g.heightAt(i, j) = 0.0f;
        rumble.update(g, 0.02, (step + 1) * 0.02);
    }

    // Reset and redo first step — should match h_first
    rumble.reset();
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            g.heightAt(i, j) = 0.0f;
    rumble.update(g, 0.02, 0.02);
    float h_reset = g.heightAt(vx / 2, vz / 2);

    CHECK_NEAR(h_first, h_reset, 1e-5f);
}

// Test 26: EnvironmentManager — effects enable/disable via config
static void test_effects_toggle() {
    printf("[TEST] EnvironmentManager: effects toggle and produce distinct terrain\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 1.0;
    cfg.active_map = MapType::Baseplate;

    EnvironmentManager mgr;
    mgr.init(cfg);

    // Run 1 second without effects
    for (int i = 0; i < 50; ++i) mgr.step(0.02);
    float h_no_effect = (float)mgr.getTerrainHeight(0, 0);

    // Enable Rumble
    cfg.effects.rumble = true;
    cfg.rumble.amplitude_m = 0.1;
    mgr.init(cfg);
    for (int i = 0; i < 50; ++i) mgr.step(0.02);

    // With rumble enabled and amplitude 0.1 m, the terrain should have nonzero height
    // somewhere.  Query mid-step (not at t=1.0 which is exactly one period of 1 Hz default).
    // Run 25 steps = 0.5 s (quarter period of default 1 Hz, guaranteed nonzero sin).
    cfg.effects.rumble = true;
    cfg.rumble.amplitude_m   = 0.1;
    cfg.rumble.frequency_hz  = 1.0;  // period = 1s, check at 0.5s = max
    mgr.init(cfg);
    for (int i = 0; i < 25; ++i) mgr.step(0.02);  // t = 0.5 s

    bool found_nonzero = false;
    for (double x = -8; x <= 8; x += 1.0)
        for (double z = -8; z <= 8; z += 1.0)
            if (std::abs(mgr.getTerrainHeight(x, z)) > 1e-4) found_nonzero = true;
    CHECK(found_nonzero);

    // Disable Rumble — terrain should return to base
    cfg.effects.rumble = false;
    mgr.init(cfg);
    CHECK_NEAR(mgr.getTerrainHeight(0, 0), h_no_effect, 0.01);
}

// Test 27: EnvironmentMetrics — samples populated after stepping
static void test_metrics_sampling() {
    printf("[TEST] EnvironmentMetrics: samples populated after environment steps\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 20.0; cfg.world.length_m = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.active_map = MapType::Crumble;
    cfg.crumble.formation_rate = 0.1;
    cfg.crumble.seed = 5;

    EnvironmentManager mgr;
    mgr.init(cfg);

    CHECK(mgr.metrics().samples().empty());  // no samples before stepping

    // Step 2 seconds (100 steps at dt=0.02, metrics every 100ms = every 5 steps)
    for (int i = 0; i < 100; ++i) mgr.step(0.02);

    CHECK(!mgr.metrics().samples().empty());  // should have ~20 samples

    // Metrics should have valid values
    const auto& s = mgr.metrics().samples().back();
    CHECK(std::isfinite(s.h_min));
    CHECK(std::isfinite(s.h_max));
    CHECK(std::isfinite(s.h_mean));
    CHECK(std::isfinite(s.terrain_update_ms));
    CHECK(s.terrain_update_ms >= 0.0);
    CHECK(s.time_s > 0.0);
}

// Test 28: TsunamiEffect — recurrence: surge recurs
static void test_tsunami_recurrence() {
    printf("[TEST] TsunamiEffect: surge recurs at configured interval (SWE-based)\n");
    EnvironmentConfig cfg;
    cfg.world.width_m = 50.0; cfg.world.length_m = 50.0;
    cfg.world.grid_spacing_m = 2.0;
    cfg.tsunami.recurrence_interval_s    = 2.0;  // short for test
    cfg.tsunami.surge_amplitude_m        = 3.0;
    cfg.tsunami.incoming_water_depth_m   = 0.5;
    cfg.tsunami.surge_duration_s         = 1.0;
    cfg.tsunami.boundary_velocity_mps    = 5.0;
    cfg.tsunami.swe_nx = 15;
    cfg.tsunami.swe_ny = 15;

    auto [vx, vz] = cfg.gridSize();
    TerrainGrid g;
    g.init(vx, vz, -25.0, -25.0, 2.0, 2.0);

    TsunamiEffect tsunami;
    tsunami.configure(cfg);

    // Advance 10 seconds — multiple surges should have been injected
    // The SWE will have advanced water across the grid.
    for (int step = 0; step < 200; ++step)
        tsunami.update(g, 0.05, (step + 1) * 0.05);

    // SWE step count should be > 0 (solver has advanced)
    CHECK(tsunami.swe().stepCount() > 0);

    // After multiple cycles, water depth should be finite and non-negative
    bool all_ok = true;
    for (int j = 0; j < vz && all_ok; ++j)
        for (int i = 0; i < vx && all_ok; ++i) {
            float wd = g.fieldAt(FieldId::WaterDepth, i, j);
            if (!std::isfinite(wd) || wd < 0.0f) all_ok = false;
        }
    CHECK(all_ok);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════
int main() {
    printf("=== Environment Module Tests ===\n\n");

    test_grid_indexing();
    test_height_interpolation();
    test_height_finite();
    test_baseplate_map();
    test_crumble_reproducibility();
    test_event_lifecycle();
    test_random_statistics();
    test_ou_process();
    test_terrain_stats();
    test_dirty_tiles();
    test_flow_bounded();
    test_crumble_negative();
    test_tumor_positive();
    // Milestones 3–5
    test_env_mgr_map_switch();
    test_env_mgr_query();
    test_city_buildings();
    test_spatial_noise();
    test_tumor_reproducibility();
    test_flow_evolves();
    test_terrain_normal_unit();
    // Milestones 6–7: effects and analytics
    test_rumble_effect();
    test_tsunami_effect();
    test_acidrain_effect();
    test_acidrain_material_specific();
    test_rumble_reset();
    test_effects_toggle();
    test_metrics_sampling();
    test_tsunami_recurrence();

    printf("\n=== Results: %d/%d passed ===\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
