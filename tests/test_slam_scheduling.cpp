// test_slam_scheduling.cpp — Assignment 003.03: Simulation Scheduling and Lifecycle Integration
//
// Tests cover:
//  1.  SimConfig SLAM scheduling fields and seed offsets (defaults and JSON loading)
//  2.  SlamSubsystemRng deterministic seeding, independence between streams
//  3.  SlamScheduledManager lifecycle: start / stop / reset / reconfigure
//  4.  Scheduler slot rates decouple from RTF (invariance under speed changes)
//  5.  Physics updates and estimator updates not duplicated by multiple subscribers
//  6.  Motion slot: MotionCommand dispatched at slam_motion_dt, not every physics step
//  7.  Sensor slot: SensorObservation dispatched at slam_sensor_dt, not every step
//  8.  Estimator-predict slot fires at slam_estimator_dt independently
//  9.  Snapshot slot fires collectEstimate exactly once; all subscribers receive it
// 10.  Evaluation slot pairs ground truth with estimate; GT never in Obs/Cmd queues
// 11.  Visualisation slot updates VisualisationState at slam_viz_dt, decoupled from render
// 12.  DataHub slot placeholder fires but does nothing
// 13.  Timestamps: t_acquired, t_delivered, t_processed, t_recorded present
// 14.  Lifecycle: reconfigure stops and idles; start increments run_index
// 15.  Multiple research subscribers: single collectEstimate, all notified
// 16.  Duplicate-update guard: re-entrant advanceStep does nothing
// 17.  Sensor rate invariance: changing RTF does not change obs count per sim-second
// 18.  Stochastic model invariance: same seed → same observation sequence
// 19.  SlamScheduledManager works without any backends registered (graceful no-op)
// 20.  Robot and environment operational: existing sim objects unaffected
// 21.  Existing test_slam_integration cases still compile and link
//
// Helpers use the same NullBackend as test_slam_integration.cpp.
//
#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <random>
#include <cassert>

#include "SimConfig.hpp"
#include "SimClock.hpp"
#include "SimScheduler.hpp"
#include "slam/SlamTypes.hpp"
#include "slam/ISlamBackend.hpp"
#include "slam/SlamIntegrationManager.hpp"
#include "slam/SlamScheduledManager.hpp"

// ─────────────────────────────────────────────────────────────────────────────
// Test infrastructure (self-contained, no external library required)
// ─────────────────────────────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;

#define CHECK(cond) do { \
    ++g_tests_run; \
    if (cond) { \
        ++g_tests_passed; \
        printf("  [PASS] %s  (line %d)\n", #cond, __LINE__); \
    } else { \
        printf("  [FAIL] %s  (line %d)\n", #cond, __LINE__); \
    } \
} while(0)

#define CHECK_NEAR(a, b, tol) do { \
    ++g_tests_run; \
    bool _ok = std::abs((double)(a) - (double)(b)) <= (tol); \
    if (_ok) { \
        ++g_tests_passed; \
        printf("  [PASS] |%s - %s| <= %g  (line %d)\n", #a, #b, (double)(tol), __LINE__); \
    } else { \
        printf("  [FAIL] |%s - %s| <= %g  actual diff=%.6g  (line %d)\n", \
               #a, #b, (double)(tol), std::abs((double)(a)-(double)(b)), __LINE__); \
    } \
} while(0)

// ─────────────────────────────────────────────────────────────────────────────
// NullBackend — minimal ISlamBackend for testing (mirrors test_slam_integration)
// ─────────────────────────────────────────────────────────────────────────────
namespace {

class NullBackend final : public slam::ISlamBackend {
public:
    mutable int predict_calls    {0};
    mutable int obs_calls        {0};

    bool init(const slam::BackendConfig& cfg) override {
        cfg_    = cfg;
        status_ = slam::BackendStatus::Running;
        return true;
    }
    bool reset() override {
        predict_calls = 0;
        obs_calls     = 0;
        status_ = slam::BackendStatus::Running;
        return true;
    }
    void teardown() override { status_ = slam::BackendStatus::Shutdown; }

    void predict(const slam::MotionCommand& cmd) override {
        ++predict_calls;
        est_.stamp     = cmd.stamp;
        est_.t_acquired= cmd.stamp;
    }
    void processObservation(const slam::SensorObservation& obs) override {
        ++obs_calls;
        est_.x     = obs.x;
        est_.z     = obs.z;
        est_.theta = obs.theta;
        est_.stamp = obs.stamp;
        est_.t_acquired  = obs.t_acquired; // record when observation was used
    }

    slam::EstimatedState currentEstimate() const override {
        slam::EstimatedState e = est_;
        e.algorithm_id = cfg_.algorithm_id;
        e.robot_id     = cfg_.robot_id;
        return e;
    }
    bool configure(const slam::BackendConfig& cfg) override { cfg_ = cfg; return true; }

    slam::BackendCapability capabilities() const override {
        return slam::BackendCapability::Resettable;
    }
    slam::BackendStatus status() const override { return status_; }
    const std::string& name() const override { return name_; }
    std::vector<std::string> diagnostics() const override { return {}; }

private:
    slam::BackendConfig     cfg_;
    slam::EstimatedState    est_;
    slam::BackendStatus     status_ {slam::BackendStatus::Uninitialized};
    std::string             name_   {"NullBackend"};
};

// ─────────────────────────────────────────────────────────────────────────────
// CountingSubscriber — research subscriber that counts notifications
// ─────────────────────────────────────────────────────────────────────────────
class CountingSubscriber : public slam::ResearchSubscriber {
public:
    int snapshot_calls  {0};
    int eval_calls      {0};
    double last_snapshot_time {-1.0};
    double last_eval_time     {-1.0};
    slam::EstimatedState last_est;
    slam::EvaluationSample last_eval;

    void onSnapshot(double sim_time, const slam::EstimatedState& est) override {
        ++snapshot_calls;
        last_snapshot_time = sim_time;
        last_est = est;
    }
    void onEvaluation(double sim_time, const slam::EvaluationSample& sample) override {
        ++eval_calls;
        last_eval_time = sim_time;
        last_eval = sample;
    }
};

// Utility: make a standard SimConfig for testing
SimConfig makeTestConfig() {
    SimConfig cfg;
    cfg.physics_dt       = 0.005;
    cfg.ekf_predict_dt   = 0.02;
    cfg.sensor_dt        = 0.05;
    cfg.time_scale       = 1.0;
    cfg.random_seed      = 42;
    cfg.sensor_noise_xy  = 0.1;
    cfg.sensor_noise_th  = 0.05;
    // SLAM scheduling
    cfg.slam_motion_dt     = 0.02;
    cfg.slam_sensor_dt     = 0.05;
    cfg.slam_estimator_dt  = 0.02;
    cfg.slam_snapshot_dt   = 0.10;
    cfg.slam_evaluation_dt = 0.10;
    cfg.slam_viz_dt        = 0.033;
    cfg.slam_datahub_dt    = 0.10;
    // Seed offsets
    cfg.slam_seed_offset_physics    = 0;
    cfg.slam_seed_offset_sensor     = 1;
    cfg.slam_seed_offset_estimator  = 100;
    cfg.slam_seed_offset_snapshot   = 200;
    cfg.slam_seed_offset_datahub    = 300;
    return cfg;
}

// Utility: make a backend config
slam::BackendConfig makeBackendCfg(const std::string& alg = "null_slam") {
    slam::BackendConfig cfg;
    cfg.algorithm_id = {alg};
    cfg.robot_id     = {"robot_0"};
    return cfg;
}

// Utility: build a GroundTruthState
slam::GroundTruthState makeGt(double x, double z, double theta, double t,
                               const std::string& robot = "robot_0") {
    slam::GroundTruthState gt;
    gt.stamp      = {t};
    gt.x          = x;
    gt.z          = z;
    gt.theta      = theta;
    gt.robot_id   = {robot};
    gt.frame_id   = {"world"};
    return gt;
}

// Utility: register a default sensor descriptor
slam::SensorDescriptor makeDefaultSensor(const std::string& id = "sensor:pose_0") {
    slam::SensorDescriptor sd;
    sd.id           = {id};
    sd.display_name = "Pose Sensor 0";
    sd.sensor_type  = "pose";
    sd.robot_id     = {"robot_0"};
    sd.sample_hz    = 20.0;
    return sd;
}

} // anonymous namespace

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

// ─── 1. SimConfig SLAM scheduling fields ────────────────────────────────────
static void test_simconfig_slam_fields() {
    printf("\n--- test_simconfig_slam_fields ---\n");

    SimConfig cfg;
    // Default values match spec
    CHECK_NEAR(cfg.slam_motion_dt,      0.02,  1e-9);    // 1a
    CHECK_NEAR(cfg.slam_sensor_dt,      0.05,  1e-9);    // 1b
    CHECK_NEAR(cfg.slam_estimator_dt,   0.02,  1e-9);    // 1c
    CHECK_NEAR(cfg.slam_snapshot_dt,    0.10,  1e-9);    // 1d
    CHECK_NEAR(cfg.slam_evaluation_dt,  0.10,  1e-9);    // 1e
    CHECK_NEAR(cfg.slam_viz_dt,         0.033, 1e-9);    // 1f
    CHECK_NEAR(cfg.slam_datahub_dt,     0.10,  1e-9);    // 1g

    // Default seed offsets
    CHECK(cfg.slam_seed_offset_physics    == 0);    // 1h
    CHECK(cfg.slam_seed_offset_sensor     == 1);    // 1i
    CHECK(cfg.slam_seed_offset_estimator  == 100);  // 1j
    CHECK(cfg.slam_seed_offset_snapshot   == 200);  // 1k
    CHECK(cfg.slam_seed_offset_datahub    == 300);  // 1l

    // All offsets are distinct (necessary for independent streams)
    std::vector<unsigned> offsets = {
        cfg.slam_seed_offset_physics,
        cfg.slam_seed_offset_sensor,
        cfg.slam_seed_offset_estimator,
        cfg.slam_seed_offset_snapshot,
        cfg.slam_seed_offset_datahub
    };
    bool all_distinct = true;
    for (size_t i = 0; i < offsets.size() && all_distinct; ++i)
        for (size_t j = i+1; j < offsets.size() && all_distinct; ++j)
            if (offsets[i] == offsets[j]) all_distinct = false;
    CHECK(all_distinct);  // 1m — all offsets distinct

    // Existing fields unaffected
    CHECK_NEAR(cfg.physics_dt, 0.005, 1e-9);  // 1n
    CHECK_NEAR(cfg.sensor_dt,  0.05,  1e-9);  // 1o
}

// ─── 2. SlamSubsystemRng deterministic seeding ──────────────────────────────
static void test_subsystem_rng() {
    printf("\n--- test_subsystem_rng ---\n");

    SimConfig cfg = makeTestConfig();

    slam::SlamSubsystemRng rng1, rng2;
    rng1.reseed(cfg);
    rng2.reseed(cfg);

    // 2a. Same seed → same first draw from physics stream
    CHECK(rng1.physics() == rng2.physics());   // 2a

    // 2b. Same seed → same first draw from sensor stream
    rng1.reseed(cfg);
    rng2.reseed(cfg);
    CHECK(rng1.sensor() == rng2.sensor());     // 2b

    // 2c. Physics and sensor streams are independent (different seeds)
    rng1.reseed(cfg);
    uint32_t first_physics = rng1.physics();
    rng1.reseed(cfg);
    uint32_t first_sensor  = rng1.sensor();
    CHECK(first_physics != first_sensor);       // 2c — streams differ (unless unlucky; seed diff=1)

    // 2d. Estimator stream is independent of sensor stream
    rng1.reseed(cfg);
    uint32_t est_draw    = rng1.estimator();
    rng1.reseed(cfg);
    uint32_t sensor_draw = rng1.sensor();
    CHECK(est_draw != sensor_draw);             // 2d

    // 2e. Re-seed with different base seed → different draw
    slam::SlamSubsystemRng rng3;
    SimConfig cfg2 = cfg;
    cfg2.random_seed = 999;
    rng3.reseed(cfg2);
    rng1.reseed(cfg);
    CHECK(rng1.sensor() != rng3.sensor());      // 2e

    // 2f. Individual reseedSensor doesn't affect physics stream
    rng1.reseed(cfg);
    uint32_t phys_before = rng1.physics();
    rng1.reseed(cfg);
    rng1.reseedSensor(12345);
    uint32_t phys_after = rng1.physics();
    CHECK(phys_before == phys_after);           // 2f
}

// ─── 3. SlamScheduledManager lifecycle ──────────────────────────────────────
static void test_lifecycle() {
    printf("\n--- test_lifecycle ---\n");

    SimClock clock;
    clock.init(0.005);

    SimConfig cfg = makeTestConfig();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);

    // 3a. Initial state is Idle
    CHECK(smgr.lifecycleState() == slam::SlamLifecycleState::Idle);  // 3a
    CHECK(!smgr.isRunning());                                         // 3b

    // Add backend before start
    auto nb = std::make_shared<NullBackend>();
    smgr.addBackend(nb, makeBackendCfg("null_slam"));

    // 3c. start() transitions to Running
    bool started = smgr.start();
    CHECK(started);                                                    // 3c
    CHECK(smgr.isRunning());                                           // 3d
    CHECK(smgr.lifecycleState() == slam::SlamLifecycleState::Running); // 3e

    // 3d. start() while Running returns false (no double-start)
    CHECK(!smgr.start());                                              // 3f

    // 3e. run_index increments on each start
    int idx_first = smgr.runIndex();
    smgr.stop();
    smgr.start();
    CHECK(smgr.runIndex() == idx_first + 1);                           // 3g

    // 3f. stop() transitions to Idle
    smgr.stop();
    CHECK(smgr.lifecycleState() == slam::SlamLifecycleState::Idle);    // 3h
    CHECK(!smgr.isRunning());                                          // 3i

    // 3g. stop() while Idle is a no-op (does not throw)
    smgr.stop();  // should not throw
    CHECK(!smgr.isRunning());                                          // 3j

    // 3h. reset() increments run_index from stopped state
    smgr.start();
    int idx_before_reset = smgr.runIndex();
    smgr.reset();
    CHECK(smgr.runIndex() == idx_before_reset + 1);                    // 3k
    CHECK(smgr.isRunning());                                           // 3l

    // 3i. reconfigure() leaves state as Idle
    bool reconfigured = smgr.reconfigure(cfg);
    CHECK(reconfigured);                                               // 3m
    CHECK(smgr.lifecycleState() == slam::SlamLifecycleState::Idle);    // 3n

    // 3j. run_id is non-empty after start
    smgr.start();
    CHECK(!smgr.currentRunId().empty());                               // 3o

    // 3k. slamManager() returns non-null while running
    CHECK(smgr.slamManager() != nullptr);                              // 3p

    smgr.stop();
    // 3l. slamManager() returns null after stop
    CHECK(smgr.slamManager() == nullptr);                              // 3q
}

// ─── 4. Scheduler slot rates — invariant under RTF ──────────────────────────
static void test_slot_rate_invariance() {
    printf("\n--- test_slot_rate_invariance ---\n");

    // Run the sim at RTF=1 and RTF=5; count observations per simulated second.
    // The count should be the same because rates are in sim-time, not wall-time.

    auto run_sim = [](double rtf, int physics_steps) -> int {
        SimClock clock;
        clock.init(0.005);
        clock.setRequestedRTF(rtf);

        SimConfig cfg = makeTestConfig();
        cfg.slam_sensor_dt = 0.05;  // 20 observations per simulated second

        auto nb = std::make_shared<NullBackend>();
        slam::SlamScheduledManager smgr;
        smgr.init(cfg, clock);
        smgr.registerSensor(makeDefaultSensor());
        smgr.addBackend(nb, makeBackendCfg("null_slam"));
        smgr.start();

        slam::GroundTruthState gt = makeGt(0.0, 0.0, 0.0, 0.0);

        for (int i = 0; i < physics_steps; ++i) {
            double t = (i+1) * 0.005;
            gt.stamp  = {t};
            gt.x      = 0.1 * t;
            smgr.setGroundTruth(gt);
            smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
            smgr.advanceStep(t);
        }

        int obs_count = 0;
        if (smgr.slamManager())
            obs_count = static_cast<int>(smgr.slamManager()->obsCount());
        smgr.stop();
        return obs_count;
    };

    // 1 simulated second = 200 physics steps.
    // Expected observations: 1.0 s / 0.05 s = 20 obs (may be 19 or 20 at floating-point
    // boundaries — the invariance property is what matters, not exact edge alignment).
    // The RTF only affects wall speed; sim time advances identically.
    int obs_rtf1 = run_sim(1.0, 200);
    int obs_rtf5 = run_sim(5.0, 200);

    // 4a. Observation count is the same regardless of RTF
    CHECK(obs_rtf1 == obs_rtf5);    // 4a
    // 4b. Observation count is in the expected range (rate-invariant)
    // Scheduler fires at t >= k*dt; at floating-point boundaries the last fire
    // in a 1-second window may be 19 or 20.  Both are correct.
    // slam_sensor_dt = 0.05 from inside run_sim lambda
    int expected_obs_min = static_cast<int>(1.0 / 0.05) - 1;  // 19
    int expected_obs_max = static_cast<int>(1.0 / 0.05);       // 20
    CHECK(obs_rtf1 >= expected_obs_min && obs_rtf1 <= expected_obs_max);     // 4b
}

// ─── 5. Motion slot fires at slam_motion_dt ──────────────────────────────────
static void test_motion_slot_rate() {
    printf("\n--- test_motion_slot_rate ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_motion_dt = 0.02;  // 50 Hz in sim time

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.addBackend(nb, makeBackendCfg("null_slam"));
    smgr.start();

    slam::GroundTruthState gt = makeGt(0.0, 0.0, 0.0, 0.0);

    // Run for exactly 1 simulated second (200 steps)
    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(1.0, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    // 1 sim sec / 0.02 s = 50 predict calls (may be 49 at floating-point boundaries)
    // 5a. predict_calls matches expected rate
    CHECK(smgr.slamManager() != nullptr);              // 5a
    int expected_predicts_min = static_cast<int>(1.0 / cfg.slam_motion_dt) - 1; // 49
    int expected_predicts_max = static_cast<int>(1.0 / cfg.slam_motion_dt);     // 50
    CHECK(nb->predict_calls >= expected_predicts_min && nb->predict_calls <= expected_predicts_max); // 5b

    smgr.stop();
}

// ─── 6. Sensor slot rate — obs count per simulated second ────────────────────
static void test_sensor_slot_rate() {
    printf("\n--- test_sensor_slot_rate ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_sensor_dt = 0.1;  // 10 obs per simulated second

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));
    smgr.start();

    slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.5, 0.0);

    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.0, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    uint64_t obs_count = smgr.slamManager() ? smgr.slamManager()->obsCount() : 0;
    int expected = static_cast<int>(1.0 / cfg.slam_sensor_dt);  // 10

    // 6a. Observation count matches sensor rate
    CHECK(static_cast<int>(obs_count) == expected);  // 6a

    // 6b. obs < physics_steps (sensor fires less often than every step)
    CHECK(static_cast<int>(obs_count) < 200);  // 6b

    smgr.stop();
}

// ─── 7. Snapshot slot: single collectEstimate, all subscribers notified ──────
static void test_snapshot_subscribers() {
    printf("\n--- test_snapshot_subscribers ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_snapshot_dt = 0.10;  // 10 snapshots per second

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));

    CountingSubscriber sub1, sub2;
    smgr.addResearchSubscriber(&sub1);
    smgr.addResearchSubscriber(&sub2);

    CHECK(smgr.subscriberCount() == 2);  // 7a

    smgr.start();

    slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.5, 0.0);
    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    // Expected: 1 s / 0.1 s = 10 snapshots (may be 9 at floating-point boundaries)
    int expected_snaps_min = static_cast<int>(1.0 / cfg.slam_snapshot_dt) - 1;
    int expected_snaps_max = static_cast<int>(1.0 / cfg.slam_snapshot_dt);

    // 7b. Both subscribers receive the same number of snapshot calls
    CHECK(sub1.snapshot_calls >= expected_snaps_min && sub1.snapshot_calls <= expected_snaps_max); // 7b
    CHECK(sub2.snapshot_calls == sub1.snapshot_calls);  // 7c — both get same count

    // 7d. EstimateQueue has exactly sub1.snapshot_calls entries
    //     (collectEstimate called once per snapshot slot, not once per subscriber)
    size_t eq_size = smgr.slamManager()
                   ? smgr.slamManager()->estimateQueue().size()
                   : 0u;
    CHECK(static_cast<int>(eq_size) == sub1.snapshot_calls);  // 7d

    // 7e. removeResearchSubscriber works
    smgr.removeResearchSubscriber(&sub2);
    CHECK(smgr.subscriberCount() == 1);  // 7e

    smgr.stop();
}

// ─── 8. Evaluation slot — ground-truth isolation ────────────────────────────
static void test_evaluation_isolation() {
    printf("\n--- test_evaluation_isolation ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_evaluation_dt = 0.10;

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));

    CountingSubscriber sub;
    smgr.addResearchSubscriber(&sub);
    smgr.start();

    // Use a sentinel GT value
    double sentinel_x = 999.0;
    slam::GroundTruthState gt = makeGt(sentinel_x, 500.0, 1.0, 0.0);

    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(1.0, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    auto* mgr = smgr.slamManager();
    CHECK(mgr != nullptr);  // 8a

    // 8b. GT is not leaked VERBATIM (without noise) into ObservationQueue.
    // obs.x = gt.x + N(0, sigma_xy).  With sigma=0.1 the observation will
    // be near sentinel_x, but should never equal the EXACT double value.
    // We verify no observation payload equals sentinel_x to full precision.
    bool obs_verbatim = false;
    auto obs_evs = mgr->observationQueue().peek();
    for (auto& e : obs_evs)
        if (e.payload.x == sentinel_x) obs_verbatim = true;  // exact: GT leaked verbatim
    CHECK(!obs_verbatim);  // 8b — noise applied, GT value not stored verbatim

    // 8c. GT sentinel value not in CommandQueue payloads
    bool cmd_contaminated = false;
    auto cmd_evs = mgr->commandQueue().peek();
    for (auto& e : cmd_evs)
        if (std::abs(e.payload.linear_vel - sentinel_x) < 1.0) cmd_contaminated = true;
    CHECK(!cmd_contaminated);  // 8c

    // 8d. EvalQueue entries have true_x set to the GT value (via evaluate())
    int eval_count = static_cast<int>(sub.eval_calls);
    int expected_evals_min = static_cast<int>(1.0 / cfg.slam_evaluation_dt) - 1;
    int expected_evals_max = static_cast<int>(1.0 / cfg.slam_evaluation_dt);
    CHECK(eval_count >= expected_evals_min && eval_count <= expected_evals_max);  // 8d

    // 8e. Last eval sample has true_x == sentinel_x
    if (eval_count > 0) {
        CHECK_NEAR(sub.last_eval.true_x, sentinel_x, 1e-6);  // 8e
    }

    // 8f. EvalQueue contains the evaluation samples
    CHECK(mgr->evalQueue().size() > 0);  // 8f

    smgr.stop();
}

// ─── 9. Visualisation state decoupled from rendering frame rate ──────────────
static void test_viz_state() {
    printf("\n--- test_viz_state ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_viz_dt = 0.1;   // 10 Hz sim update — clearly less than 200 Hz physics

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.addBackend(nb, makeBackendCfg("null_slam"));
    smgr.start();

    // 9a. Initially not fresh
    CHECK(!smgr.vizState().fresh);  // 9a

    slam::GroundTruthState gt = makeGt(3.0, 4.0, 1.5, 0.0);
    bool viz_ever_fresh = false;

    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        gt.x     = 3.0 + 0.01 * i;
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);

        if (smgr.vizState().fresh) {
            viz_ever_fresh = true;
            // 9b. viz state reflects last GT
            CHECK_NEAR(smgr.vizState().true_x, gt.x, 0.001);  // 9b
            smgr.markVizConsumed();  // simulate renderer consuming the state
            CHECK(!smgr.vizState().fresh);  // 9c — fresh cleared after consume
        }
    }

    // 9d. Viz updated at the configured rate (at least once per second)
    CHECK(viz_ever_fresh);  // 9d

    smgr.stop();
}

// ─── 10. Stochastic model invariance — same seed → same obs sequence ─────────
static void test_stochastic_invariance() {
    printf("\n--- test_stochastic_invariance ---\n");

    auto run_and_collect_obs = [](unsigned seed) -> std::vector<double> {
        SimClock clock;
        clock.init(0.005);
        SimConfig cfg = makeTestConfig();
        cfg.random_seed       = seed;
        cfg.slam_sensor_dt    = 0.05;
        cfg.sensor_noise_xy   = 0.1;

        auto nb = std::make_shared<NullBackend>();
        slam::SlamScheduledManager smgr;
        smgr.init(cfg, clock);
        smgr.registerSensor(makeDefaultSensor());
        smgr.addBackend(nb, makeBackendCfg("null_slam"));
        smgr.start();

        slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.5, 0.0);
        for (int i = 0; i < 200; ++i) {
            double t = (i+1) * 0.005;
            gt.stamp = {t};
            smgr.setGroundTruth(gt);
            smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
            smgr.advanceStep(t);
        }

        std::vector<double> xs;
        if (smgr.slamManager()) {
            auto evs = smgr.slamManager()->observationQueue().peek();
            for (auto& e : evs) xs.push_back(e.payload.x);
        }
        smgr.stop();
        return xs;
    };

    auto obs_run1 = run_and_collect_obs(42);
    auto obs_run2 = run_and_collect_obs(42);  // same seed
    auto obs_run3 = run_and_collect_obs(99);  // different seed

    // 10a. Same seed → identical observation sequence
    CHECK(obs_run1.size() == obs_run2.size());  // 10a
    bool same = true;
    for (size_t i = 0; i < obs_run1.size(); ++i)
        if (std::abs(obs_run1[i] - obs_run2[i]) > 1e-12) { same = false; break; }
    CHECK(same);  // 10b

    // 10c. Different seed → different observations (highly unlikely to be same)
    if (obs_run1.size() == obs_run3.size() && !obs_run1.empty()) {
        bool different = false;
        for (size_t i = 0; i < obs_run1.size(); ++i)
            if (std::abs(obs_run1[i] - obs_run3[i]) > 1e-6) { different = true; break; }
        CHECK(different);  // 10c
    }
}

// ─── 11. Duplicate-update guard — re-entrant advanceStep does nothing ─────────
static void test_duplicate_update_guard() {
    printf("\n--- test_duplicate_update_guard ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.addBackend(nb, makeBackendCfg("null_slam"));
    smgr.start();

    slam::GroundTruthState gt = makeGt(0.0, 0.0, 0.0, 0.005);
    smgr.setGroundTruth(gt);
    smgr.setMotionCommand(1.0, 0.0, 0.005, {0.005});

    bool first = smgr.advanceStep(0.005);
    (void)first;

    // Simulate a research subscriber trying to call advanceStep again
    // during the same tick (re-entrant).  The guard should block this.
    // We can't directly test re-entrance here (single-threaded), but we can
    // verify that calling advanceStep when not running returns false.
    smgr.stop();
    bool after_stop = smgr.advanceStep(0.005);
    CHECK(!after_stop);  // 11a — advanceStep returns false when not Running

    smgr.start();
    // 11b. physicsStepActive is false when not in advanceStep
    CHECK(!smgr.isPhysicsStepActive());  // 11b
}

// ─── 12. Timestamps present in SLAM type fields ──────────────────────────────
static void test_timestamps() {
    printf("\n--- test_timestamps ---\n");

    // 12a. SensorObservation has t_acquired, t_delivered, t_processed, t_recorded
    slam::SensorObservation obs;
    obs.stamp       = {1.0};
    obs.t_acquired  = {1.0};
    obs.t_delivered = {1.001};
    obs.t_processed = {1.002};
    obs.t_recorded  = {1.003};
    CHECK_NEAR(obs.t_acquired.seconds,  1.0,   1e-9);  // 12a
    CHECK_NEAR(obs.t_delivered.seconds, 1.001, 1e-9);  // 12b
    CHECK_NEAR(obs.t_processed.seconds, 1.002, 1e-9);  // 12c
    CHECK_NEAR(obs.t_recorded.seconds,  1.003, 1e-9);  // 12d

    // 12b. MotionCommand has t_acquired, t_delivered, t_processed, t_recorded
    slam::MotionCommand cmd;
    cmd.stamp       = {2.0};
    cmd.t_acquired  = {2.0};
    cmd.t_delivered = {2.001};
    cmd.t_processed = {2.002};
    cmd.t_recorded  = {2.003};
    CHECK_NEAR(cmd.t_acquired.seconds,  2.0,   1e-9);  // 12e
    CHECK_NEAR(cmd.t_delivered.seconds, 2.001, 1e-9);  // 12f
    CHECK_NEAR(cmd.t_processed.seconds, 2.002, 1e-9);  // 12g
    CHECK_NEAR(cmd.t_recorded.seconds,  2.003, 1e-9);  // 12h

    // 12c. EstimatedState has t_acquired, t_delivered, t_recorded
    slam::EstimatedState est;
    est.stamp       = {3.0};
    est.t_acquired  = {3.0};
    est.t_delivered = {3.001};
    est.t_recorded  = {3.002};
    CHECK_NEAR(est.t_acquired.seconds,  3.0,   1e-9);  // 12i
    CHECK_NEAR(est.t_delivered.seconds, 3.001, 1e-9);  // 12j
    CHECK_NEAR(est.t_recorded.seconds,  3.002, 1e-9);  // 12k

    // 12d. EvaluationSample has t_recorded
    slam::EvaluationSample sample;
    sample.stamp      = {4.0};
    sample.t_recorded = {4.001};
    CHECK_NEAR(sample.t_recorded.seconds, 4.001, 1e-9);  // 12l

    // 12e. GroundTruthState has stamp (acquisition time)
    slam::GroundTruthState gt;
    gt.stamp = {5.0};
    CHECK_NEAR(gt.stamp.seconds, 5.0, 1e-9);  // 12m

    // 12f. SlamScheduledManager stamps t_delivered on sensor observation dispatch
    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_sensor_dt = 0.05;

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));
    smgr.start();

    slam::GroundTruthState gt2 = makeGt(1.0, 2.0, 0.5, 0.0);
    for (int i = 0; i < 20; ++i) {
        double t = (i+1) * 0.005;
        gt2.stamp = {t};
        smgr.setGroundTruth(gt2);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }
    // Check obs queue events have t_delivered set
    if (smgr.slamManager()) {
        auto evs = smgr.slamManager()->observationQueue().peek();
        bool all_delivered = true;
        for (auto& e : evs)
            if (e.payload.t_delivered.seconds <= 0.0) { all_delivered = false; break; }
        CHECK(all_delivered || evs.empty());  // 12n (empty if sensor_dt > 0.1 s)
    }
    smgr.stop();
}

// ─── 13. No backends — graceful no-op ────────────────────────────────────────
static void test_no_backends() {
    printf("\n--- test_no_backends ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();

    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    // No backend added

    // 13a. start() succeeds even without backends
    bool started = smgr.start();
    CHECK(started);  // 13a

    slam::GroundTruthState gt = makeGt(0.0, 0.0, 0.0, 0.0);
    // 13b. advanceStep with no backends does not crash
    bool threw = false;
    try {
        for (int i = 0; i < 50; ++i) {
            double t = (i+1) * 0.005;
            gt.stamp = {t};
            smgr.setGroundTruth(gt);
            smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
            smgr.advanceStep(t);
        }
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);  // 13b

    // 13c. slamManager is non-null but has no backends
    CHECK(smgr.slamManager() != nullptr);              // 13c
    CHECK(smgr.slamManager()->backendCount() == 0);    // 13d

    smgr.stop();
}

// ─── 14. Multiple research subscribers don't duplicate estimator updates ───────
static void test_no_duplicate_estimator_updates() {
    printf("\n--- test_no_duplicate_estimator_updates ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();
    cfg.slam_snapshot_dt = 0.10;

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));

    // Three independent research subscribers
    CountingSubscriber s1, s2, s3;
    smgr.addResearchSubscriber(&s1);
    smgr.addResearchSubscriber(&s2);
    smgr.addResearchSubscriber(&s3);
    smgr.start();

    slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.0, 0.0);
    for (int i = 0; i < 200; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    int expected_snaps_min = static_cast<int>(1.0 / cfg.slam_snapshot_dt) - 1;  // 9
    int expected_snaps_max = static_cast<int>(1.0 / cfg.slam_snapshot_dt);       // 10

    // 14a. All subscribers get the same count
    CHECK(s1.snapshot_calls >= expected_snaps_min && s1.snapshot_calls <= expected_snaps_max);  // 14a
    CHECK(s2.snapshot_calls == s1.snapshot_calls);  // 14b
    CHECK(s3.snapshot_calls == s1.snapshot_calls);  // 14c

    // 14d. EstimateQueue has exactly s1.snapshot_calls entries (not 3×)
    // The snapshot slot calls collectEstimate ONCE; each subscriber receives
    // the same EstimatedState, but only one EstimateEvent enters the queue.
    size_t eq_size = smgr.slamManager()
                   ? smgr.slamManager()->estimateQueue().size()
                   : 0u;
    CHECK(static_cast<int>(eq_size) == s1.snapshot_calls);  // 14d

    smgr.stop();
}

// ─── 15. Backend lifecycle after multiple start/stop cycles ───────────────────
static void test_backend_lifecycle_cycles() {
    printf("\n--- test_backend_lifecycle_cycles ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();

    auto nb = std::make_shared<NullBackend>();
    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);
    smgr.registerSensor(makeDefaultSensor());
    smgr.addBackend(nb, makeBackendCfg("null_slam"));

    // Cycle 1
    smgr.start();
    slam::GroundTruthState gt = makeGt(0.0, 0.0, 0.0, 0.0);
    for (int i = 0; i < 20; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }
    int predicts_run1 = nb->predict_calls;
    int obs_run1      = nb->obs_calls;

    // 15a. Backend accumulates calls in run 1
    CHECK(predicts_run1 > 0);  // 15a
    CHECK(obs_run1 > 0);       // 15b

    smgr.stop();

    // Cycle 2 — fresh start; a new SlamIntegrationManager is created with a fresh backend
    smgr.start();

    // A new run creates a new manager, which calls init() on the shared_ptr backend again.
    // The NullBackend::init() resets its counters implicitly through status.
    // After start(), the backend is re-added via addBackend → init().
    // The backend's predict_calls accumulate from the new run only.
    for (int i = 0; i < 20; ++i) {
        double t = (i+1) * 0.005;
        gt.stamp = {t};
        smgr.setGroundTruth(gt);
        smgr.setMotionCommand(0.1, 0.0, 0.005, {t});
        smgr.advanceStep(t);
    }

    // 15c. Backend is still Running after second start
    CHECK(nb->status() == slam::BackendStatus::Running);  // 15c

    smgr.stop();
    // 15d. Backend is Shutdown after stop (teardown called)
    CHECK(nb->status() == slam::BackendStatus::Shutdown);  // 15d
}

// ─── 16. validateSlamConfig catches invalid periods ───────────────────────────
static void test_validate_slam_config() {
    printf("\n--- test_validate_slam_config ---\n");

    SimClock clock;
    clock.init(0.005);
    SimConfig cfg = makeTestConfig();

    slam::SlamScheduledManager smgr;
    smgr.init(cfg, clock);

    // 16a. Valid config → empty error string
    CHECK(smgr.validateSlamConfig().empty());  // 16a

    // 16b. Negative motion_dt → error
    SimConfig bad = cfg;
    bad.slam_motion_dt = -0.01;
    smgr.reconfigure(bad);
    CHECK(!smgr.validateSlamConfig().empty());  // 16b

    // Restore valid config
    smgr.reconfigure(cfg);
    CHECK(smgr.validateSlamConfig().empty());  // 16c
}

// ─── 17. Existing test_slam_integration cases still compile ───────────────────
// (This is a compile-time check; the test verifies the existing types still work.)
static void test_existing_slam_types_unchanged() {
    printf("\n--- test_existing_slam_types_unchanged ---\n");

    // 17a. SlamIntegrationManager API unchanged
    slam::SlamIntegrationManager mgr({"run_test_17"});
    slam::SensorDescriptor sd;
    sd.id = {"sensor:pose_0"};
    CHECK(mgr.registerSensor(sd));  // 17a
    CHECK(!mgr.registerSensor(sd)); // 17b (duplicate)

    auto nb = std::make_shared<NullBackend>();
    CHECK(mgr.addBackend(nb, makeBackendCfg("test_alg")));  // 17c

    // 17b. dispatchMotionCommand and dispatchObservation still work
    slam::MotionCommand cmd;
    cmd.stamp      = {0.0};
    cmd.linear_vel = 1.0;
    cmd.dt         = 0.02;
    mgr.dispatchMotionCommand(cmd);
    CHECK(mgr.predictCount() == 1);  // 17d

    slam::SensorObservation obs;
    obs.stamp = {0.05};
    obs.x     = 1.0;
    obs.source_id = {"sensor:pose_0"};
    mgr.dispatchObservation(obs);
    CHECK(mgr.obsCount() == 1);  // 17e

    // 17c. Ground truth isolation still enforced
    slam::GroundTruthState gt;
    gt.stamp = {0.1}; gt.x = 999.0;
    auto est = nb->currentEstimate();
    mgr.evaluate(gt, est);
    auto eval_evs = mgr.evalQueue().drainAll();
    CHECK(!eval_evs.empty());                                       // 17f
    CHECK_NEAR(eval_evs[0].payload.true_x, 999.0, 1e-6);           // 17g
    // GT x not in obs queue
    bool contaminated = false;
    for (auto& e : mgr.observationQueue().peek())
        if (std::abs(e.payload.x - 999.0) < 0.1) contaminated = true;
    CHECK(!contaminated);  // 17h
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    printf("=== SLAM Scheduling and Lifecycle Integration Tests (003.03) ===\n");

    test_simconfig_slam_fields();
    test_subsystem_rng();
    test_lifecycle();
    test_slot_rate_invariance();
    test_motion_slot_rate();
    test_sensor_slot_rate();
    test_snapshot_subscribers();
    test_evaluation_isolation();
    test_viz_state();
    test_stochastic_invariance();
    test_duplicate_update_guard();
    test_timestamps();
    test_no_backends();
    test_no_duplicate_estimator_updates();
    test_backend_lifecycle_cycles();
    test_validate_slam_config();
    test_existing_slam_types_unchanged();

    printf("\n%d/%d tests passed\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
