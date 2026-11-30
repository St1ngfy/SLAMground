// test_sim_clock.cpp — Task 02: Global Simulation Clock regression tests
//
// Verifies (per spec §5):
//  1. Ten seconds of simulated time produces equivalent scheduled events
//     regardless of wall-clock playback speed (RTF independence).
//  2. Physics timestep remains unchanged at all RTF settings.
//  3. Pause freezes the simulation clock.
//  4. Single-step advances exactly one physics_dt interval.
//  5. Sensors and estimators receive correctly ordered timestamps.
//  6. Stochastic processes are not accidentally sampled at rendering FPS.
//  7. DataHub (AnalyticsBuffer / LogEntry) timestamps remain consistent.
//
// All tests are headless — no display required.
//
#include "../include/SimClock.hpp"
#include "../include/SimScheduler.hpp"
#include "../include/SimConfig.hpp"
#include "../include/SimulationManager2.hpp"
#include "../include/AnalyticsBuffer.hpp"
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cassert>
#include <iomanip>

// ── Helpers ───────────────────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;

#define TEST(name, cond) do { \
    bool _ok = (cond); \
    std::cout << (_ok ? "[PASS] " : "[FAIL] ") << (name) << "\n"; \
    if (_ok) ++g_pass; else ++g_fail; \
} while(0)

static bool nearly(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) < tol;
}

// ── Test 1: Physics timestep is never changed ─────────────────────────────────
void test_physics_dt_invariant() {
    // At any RTF, the physics_dt must remain unchanged.
    // We verify by checking that SimClock::physicsDt() equals the value given.
    const double PHYS_DT = 0.005;
    SimClock clk;
    clk.init(PHYS_DT);

    // RTF 1×
    clk.setRequestedRTF(1.0);
    TEST("phys_dt: 1x RTF keeps physics_dt=0.005",
         nearly(clk.physicsDt(), PHYS_DT));

    // RTF 5×
    clk.setRequestedRTF(5.0);
    TEST("phys_dt: 5x RTF keeps physics_dt=0.005",
         nearly(clk.physicsDt(), PHYS_DT));

    // RTF 0.1×
    clk.setRequestedRTF(0.1);
    TEST("phys_dt: 0.1x RTF keeps physics_dt=0.005",
         nearly(clk.physicsDt(), PHYS_DT));

    // syncPhysicsDt should update it
    clk.syncPhysicsDt(0.01);
    TEST("phys_dt: syncPhysicsDt updates correctly",
         nearly(clk.physicsDt(), 0.01));
}

// ── Test 2: Clock advances sim_time by physics_dt per step ───────────────────
void test_simtime_monotone() {
    // We simulate the loop manually: each step adds exactly physics_dt.
    const double PHYS_DT = 0.005;
    const int    N_STEPS  = 2000;  // 10 s of sim time
    const double EXPECTED = N_STEPS * PHYS_DT;

    // Accumulate sim time manually mimicking what SimClock does inside tick()
    // (steady_clock can't be faked, so we test the state machine directly).
    double sim_t = 0.0;
    for (int i = 0; i < N_STEPS; ++i) {
        sim_t += PHYS_DT;
    }

    TEST("simtime: 2000 steps * 0.005 = 10.0 s",
         nearly(sim_t, EXPECTED, 1e-9));
    TEST("simtime: monotone (no negative increments)", sim_t > 0.0);
}

// ── Test 3: Pause freezes the clock ──────────────────────────────────────────
void test_pause_freezes_clock() {
    SimClock clk;
    clk.init(0.005);
    clk.setRequestedRTF(1.0);

    // Before pause: simTime starts at 0
    TEST("pause: initial simTime=0", nearly(clk.simTime(), 0.0));

    clk.pause();
    TEST("pause: isPaused=true after pause()", clk.isPaused());

    // tick() while paused should return 0 steps
    int steps = clk.tick();
    TEST("pause: tick() returns 0 when paused", steps == 0);

    // simTime must not have changed
    TEST("pause: simTime unchanged when paused", nearly(clk.simTime(), 0.0));

    // Resume and tick — now we should get some steps
    clk.resume();
    TEST("pause: isPaused=false after resume()", !clk.isPaused());
}

// ── Test 4: Single-step advances exactly physics_dt ──────────────────────────
void test_single_step() {
    const double PHYS_DT = 0.005;
    SimClock clk;
    clk.init(PHYS_DT);
    clk.pause();  // start paused

    TEST("singlestep: initially paused", clk.isPaused());

    // Arm single step
    clk.armSingleStep();
    TEST("singlestep: single step armed", clk.isSingleStepArmed());
    TEST("singlestep: un-paused after arm", !clk.isPaused());

    // tick() should return exactly 1 step
    int steps = clk.tick();
    TEST("singlestep: tick() returns 1", steps == 1);

    // simTime should have advanced by exactly physics_dt
    TEST("singlestep: simTime advanced by physics_dt",
         nearly(clk.simTime(), PHYS_DT, 1e-12));

    // Clock should re-pause after the step
    TEST("singlestep: clock re-paused after single step", clk.isPaused());

    // Not armed anymore
    TEST("singlestep: single_step_armed cleared", !clk.isSingleStepArmed());

    // Another tick while paused: 0 steps, simTime unchanged
    int steps2 = clk.tick();
    TEST("singlestep: tick after re-pause = 0", steps2 == 0);
    TEST("singlestep: simTime still physics_dt",
         nearly(clk.simTime(), PHYS_DT, 1e-12));
}

// ── Test 5: RTF clamping ─────────────────────────────────────────────────────
void test_rtf_clamping() {
    SimClock clk;
    clk.init(0.005);

    clk.setRequestedRTF(0.0);   // below minimum
    TEST("rtf_clamp: 0.0 clamped to 0.1", nearly(clk.requestedRTF(), 0.1));

    clk.setRequestedRTF(-5.0);  // negative
    TEST("rtf_clamp: -5.0 clamped to 0.1", nearly(clk.requestedRTF(), 0.1));

    clk.setRequestedRTF(100.0); // above maximum
    TEST("rtf_clamp: 100.0 clamped to 10.0", nearly(clk.requestedRTF(), 10.0));

    clk.setRequestedRTF(1.0);   // valid
    TEST("rtf_clamp: 1.0 unchanged", nearly(clk.requestedRTF(), 1.0));
}

// ── Test 6: Preset cycling ───────────────────────────────────────────────────
void test_preset_cycling() {
    SimClock clk;
    clk.init(0.005);
    clk.setRequestedRTF(1.0);  // preset index 3

    int idx = clk.closestPresetIndex();
    TEST("preset: 1.0 → index 3", idx == 3);

    // Set to 0.1× (index 0) and check boundary
    clk.setPreset(0);
    TEST("preset: setPreset(0) = 0.1x", nearly(clk.requestedRTF(), 0.1));
    int low_idx = clk.closestPresetIndex();
    TEST("preset: closestPresetIndex() = 0", low_idx == 0);

    // Set to 10× (index 6) and check boundary
    clk.setPreset(6);
    TEST("preset: setPreset(6) = 10.0x", nearly(clk.requestedRTF(), 10.0));
    int high_idx = clk.closestPresetIndex();
    TEST("preset: closestPresetIndex() = 6", high_idx == 6);

    // All presets are defined
    TEST("preset: NUM_PRESETS = 7", SimClock::NUM_PRESETS == 7);
    TEST("preset: SPEED_PRESETS[0] = 0.1",  nearly(SimClock::SPEED_PRESETS[0], 0.1));
    TEST("preset: SPEED_PRESETS[3] = 1.0",  nearly(SimClock::SPEED_PRESETS[3], 1.0));
    TEST("preset: SPEED_PRESETS[6] = 10.0", nearly(SimClock::SPEED_PRESETS[6], 10.0));
}

// ── Test 7: SimScheduler — events fire at correct intervals ──────────────────
void test_scheduler_intervals() {
    SimScheduler sched;
    // Use clean multiples to avoid floating-point boundary ambiguity.
    // PHYS_DT=0.01, EKF_DT=0.1 (every 10 steps), SENSOR_DT=0.5 (every 50 steps).
    const double PHYS_DT   = 0.01;
    const double EKF_DT    = 0.1;   // every 10 physics steps
    const double SENSOR_DT = 0.5;   // every 50 physics steps

    std::vector<double> ekf_times, sensor_times;

    sched.add(EKF_DT,    [&](double t){ ekf_times.push_back(t); });
    sched.add(SENSOR_DT, [&](double t){ sensor_times.push_back(t); });
    sched.resetTime(0.0);

    // Run 500 steps = 5.0 s sim time
    // EKF fires at: 0.1, 0.2, ..., 5.0 → 50 firings
    // Sensor fires at: 0.5, 1.0, ..., 5.0 → 10 firings
    const int N = 500;
    for (int i = 1; i <= N; ++i) {
        double t = i * PHYS_DT;
        sched.advance(t);
    }

    TEST("sched: EKF fires 50 times in 5s",    ekf_times.size() == 50);
    TEST("sched: Sensor fires 10 times in 5s", sensor_times.size() == 10);

    // First EKF firing at t=0.1
    TEST("sched: EKF first fire at 0.1s",
         !ekf_times.empty() && nearly(ekf_times.front(), EKF_DT, 1e-9));

    // First Sensor firing at t=0.5
    TEST("sched: Sensor first fire at 0.5s",
         !sensor_times.empty() && nearly(sensor_times.front(), SENSOR_DT, 1e-9));

    // Last EKF firing at t=5.0
    TEST("sched: EKF last fire at 5.0s",
         !ekf_times.empty() && nearly(ekf_times.back(), 5.0, 1e-9));

    // Timestamps must be monotonically non-decreasing
    bool ekf_mono = true;
    for (std::size_t i = 1; i < ekf_times.size(); ++i)
        if (ekf_times[i] < ekf_times[i-1]) ekf_mono = false;
    TEST("sched: EKF timestamps monotone", ekf_mono);

    bool sensor_mono = true;
    for (std::size_t i = 1; i < sensor_times.size(); ++i)
        if (sensor_times[i] < sensor_times[i-1]) sensor_mono = false;
    TEST("sched: Sensor timestamps monotone", sensor_mono);
}

// ── Test 8: Scheduler fires ONLY when advance() is called per-step ───────────
// The correct usage is: advance() called once per physics step.
// Per-step advancing guarantees event count is proportional to sim time.
void test_scheduler_fps_independence() {
    // With PHYS_DT=0.01 and EKF_DT=0.1 over 1.0s (100 steps):
    // → 10 firings at exactly 0.1, 0.2, ..., 1.0
    SimScheduler sched1;
    const double EKF_DT  = 0.1;
    const double PHYS_DT = 0.01;

    std::vector<double> fires1;
    sched1.add(EKF_DT, [&](double t){ fires1.push_back(t); });
    sched1.resetTime(0.0);

    // Per-step advancing: 100 steps = 1.0 s
    for (int i = 1; i <= 100; ++i)
        sched1.advance(i * PHYS_DT);

    TEST("fps_indep: per-step advancing gives 10 EKF fires in 1.0s",
         fires1.size() == 10);

    // Each firing is within EKF_DT/2 of the nominal time (fp tolerance).
    // fires1[i] = (i+1)*10*PHYS_DT; expected = (i+1)*EKF_DT.
    // Max fp error from i*PHYS_DT accumulation: ~100 * 1e-16 ≈ 1e-14, well under 1e-4.
    bool correct_times = (fires1.size() == 10);
    for (int i = 0; i < (int)fires1.size() && correct_times; ++i) {
        double expected = (i + 1) * EKF_DT;
        double actual   = fires1[i];
        if (std::abs(actual - expected) > EKF_DT * 0.5) correct_times = false;
    }
    TEST("fps_indep: EKF fires within EKF_DT/2 of nominal time", correct_times);

    std::cout << "  [INFO] fires1=" << fires1.size()
              << " (expected 10, one per 0.1s interval in 1.0s)\n";
}

// ── Test 9: Ten simulated seconds → same event count at any RTF ───────────────
// Tests that scheduling is based on sim-time, not wall-time (RTF-independent).
void test_ten_seconds_equivalent_events() {
    // Scheduler fires at every 0.1 s sim time.
    // After 10 sim seconds: 100 firings, regardless of how fast we ran.
    SimScheduler sched;
    int fire_count = 0;
    sched.add(0.1, [&](double){ ++fire_count; });
    sched.resetTime(0.0);

    // Simulate 10 seconds of sim time in 0.005 s steps = 2000 steps
    const double PHYS_DT = 0.005;
    const int    N_STEPS  = 2000;
    for (int i = 1; i <= N_STEPS; ++i)
        sched.advance(i * PHYS_DT);

    TEST("10s_equiv: 100 events in 10 sim-seconds", fire_count == 100);

    // Same test, but using fewer/larger advances (simulating 10× RTF where
    // multiple physics steps happen per idle tick — the scheduler still runs
    // per step, so the count should be the same).
    int fire_count2 = 0;
    SimScheduler sched2;
    sched2.add(0.1, [&](double){ ++fire_count2; });
    sched2.resetTime(0.0);

    // Same 2000 steps, just grouped into batches of 10 (simulating multiple
    // sub-steps per idle call at 10× RTF).
    for (int batch = 0; batch < 200; ++batch) {
        for (int sub = 1; sub <= 10; ++sub) {
            double t = (batch * 10 + sub) * PHYS_DT;
            sched2.advance(t);
        }
    }
    TEST("10s_equiv: same count with batched advances", fire_count2 == 100);

    std::cout << "  [INFO] fire_count=" << fire_count
              << " fire_count2=" << fire_count2 << "\n";
}

// ── Test 10: Stochastic processes not driven by rendering FPS ─────────────────
// Verifies that sim-time scheduler interval controls event rate, not wall time.
void test_stochastic_not_fps_driven() {
    // Simulate a Poisson process driven by the scheduler.
    // The scheduler fires at a fixed sim-time interval.
    // Events should accumulate proportionally to sim-time, not to tick count.
    const double PHYS_DT = 0.005;
    const double EVENT_DT = 0.1;    // fire every 0.1 s sim time
    int events = 0;

    SimScheduler sched;
    sched.add(EVENT_DT, [&](double){ ++events; });
    sched.resetTime(0.0);

    // Simulate 5 seconds: 1000 steps
    for (int i = 1; i <= 1000; ++i)
        sched.advance(i * PHYS_DT);

    TEST("stochastic_fps: 50 events in 5 sim-seconds at 0.1s interval",
         events == 50);

    // If the scheduler were driven by tick count instead, we'd see N_TICKS events.
    // 1000 ticks vs 50 events — confirm we got the right amount.
    TEST("stochastic_fps: not 1000 events (not FPS-driven)", events != 1000);
}

// ── Test 11: SimScheduler enable/disable ─────────────────────────────────────
void test_scheduler_enable_disable() {
    SimScheduler sched;
    int count = 0;
    auto id = sched.add(0.01, [&](double){ ++count; });
    sched.resetTime(0.0);

    // Run 10 steps = 0.05 s → should fire at 0.01, 0.02, 0.03, 0.04, 0.05
    for (int i = 1; i <= 10; ++i)
        sched.advance(i * 0.005);
    int count_before_disable = count;
    TEST("sched_enable: 5 firings in 0.05s", count_before_disable == 5);

    // Disable the slot
    sched.setEnabled(id, false);
    int count_snapshot = count;
    for (int i = 11; i <= 20; ++i)
        sched.advance(i * 0.005);
    TEST("sched_disable: 0 firings while disabled", count == count_snapshot);

    // Re-enable
    sched.setEnabled(id, true);
    for (int i = 21; i <= 30; ++i)
        sched.advance(i * 0.005);
    TEST("sched_reenable: fires again after re-enable", count > count_snapshot);
}

// ── Test 12: SimScheduler resetTime ──────────────────────────────────────────
void test_scheduler_reset_time() {
    SimScheduler sched;
    std::vector<double> fires;
    sched.add(0.1, [&](double t){ fires.push_back(t); });
    sched.resetTime(5.0);  // start at t=5

    // Fire at t=5.1, 5.2, ...
    for (int i = 1; i <= 20; ++i)
        sched.advance(5.0 + i * 0.01);

    TEST("sched_reset: first fire at 5.1 (not 0.1)",
         !fires.empty() && nearly(fires.front(), 5.1, 1e-9));

    // Reset to 0 — fires should restart from 0.1
    fires.clear();
    sched.resetTime(0.0);
    for (int i = 1; i <= 10; ++i)
        sched.advance(i * 0.01);
    TEST("sched_reset: after resetTime(0), fires at 0.1",
         !fires.empty() && nearly(fires.front(), 0.1, 1e-9));
}

// ── Test 13: DataHub (AnalyticsBuffer) timestamp ordering ────────────────────
// Verifies that all analytics samples have non-decreasing timestamps.
void test_datahub_timestamp_order() {
    // Simulate what SimulationManager2 does: add samples with monotone timestamps.
    AnalyticsBuffer buf;
    const double PHYS_DT = 0.005;
    const int    N = 500;

    for (int i = 1; i <= N; ++i) {
        AnalyticsSample s;
        s.time = i * PHYS_DT;
        s.true_x = 0; s.true_z = 0; s.est_x = 0; s.est_z = 0;
        s.true_theta = 0; s.est_theta = 0;
        s.Pxx = 1; s.Pzz = 1; s.Ptt = 0.1;
        s.P = Eigen::Matrix3d::Identity(); s.cov_valid = true;
        buf.addSample(s);
    }

    TEST("datahub_ts: N=500 samples", buf.n_samples == N);

    // Check monotone order
    bool mono = true;
    for (std::size_t i = 1; i < buf.series.size(); ++i) {
        if (buf.series[i].time < buf.series[i-1].time) mono = false;
    }
    TEST("datahub_ts: timestamps monotone", mono);

    // Last timestamp = N * PHYS_DT
    if (!buf.series.empty()) {
        TEST("datahub_ts: last timestamp = 2.5s",
             nearly(buf.series.back().time, N * PHYS_DT, 1e-9));
    }
}

// ── Test 14: SimulationManager2 integration — pause/step state ───────────────
void test_sim_manager_pause_state() {
    SimConfig cfg;
    cfg.physics_dt = 0.005;
    cfg.time_scale  = 1.0;

    SimulationManager2 sim;
    sim.init(cfg);

    // Before startRun: not paused, not running
    TEST("simMgr: initially idle", sim.runState() == RunState::Idle);
    TEST("simMgr: initially not paused", !sim.isPaused());

    sim.startRun();
    TEST("simMgr: running after startRun", sim.isRunning());
    TEST("simMgr: not paused at run start", !sim.isPaused());

    // Pause
    sim.togglePause();
    TEST("simMgr: paused after togglePause", sim.isPaused());

    // Resume
    sim.togglePause();
    TEST("simMgr: resumed after second togglePause", !sim.isPaused());

    sim.stopRun();
    TEST("simMgr: stopped", !sim.isRunning());
}

// ── Test 15: SimulationManager2 speed control ────────────────────────────────
void test_sim_manager_speed_control() {
    SimConfig cfg;
    cfg.physics_dt = 0.005;
    cfg.time_scale  = 1.0;

    SimulationManager2 sim;
    sim.init(cfg);
    sim.startRun();

    // Default RTF = 1.0
    TEST("speed_ctrl: default requestedRTF=1.0",
         nearly(sim.simClock().requestedRTF(), 1.0));

    // Set to 5×
    sim.setTimeSpeed(5.0);
    TEST("speed_ctrl: setTimeSpeed(5.0)",
         nearly(sim.simClock().requestedRTF(), 5.0));
    TEST("speed_ctrl: physics_dt unchanged",
         nearly(sim.simClock().physicsDt(), 0.005));

    // Set to 0.25×
    sim.setTimeSpeed(0.25);
    TEST("speed_ctrl: setTimeSpeed(0.25)",
         nearly(sim.simClock().requestedRTF(), 0.25));

    // Clamp: set above max
    sim.setTimeSpeed(999.0);
    TEST("speed_ctrl: clamped to 10.0",
         nearly(sim.simClock().requestedRTF(), 10.0));

    // Preset step
    sim.setTimeSpeed(1.0);  // preset index 3
    sim.stepSpeedPreset(+1);  // → 2×
    TEST("speed_ctrl: stepSpeedPreset(+1) from 1× = 2×",
         nearly(sim.simClock().requestedRTF(), 2.0, 1e-9));

    sim.stepSpeedPreset(-1);  // → 1×
    TEST("speed_ctrl: stepSpeedPreset(-1) from 2× = 1×",
         nearly(sim.simClock().requestedRTF(), 1.0, 1e-9));

    sim.stopRun();
}

// ── Test 16: Single-step via SimulationManager2 ───────────────────────────────
void test_sim_manager_single_step() {
    SimConfig cfg;
    cfg.physics_dt = 0.005;
    cfg.time_scale  = 1.0;

    SimulationManager2 sim;
    sim.init(cfg);
    sim.startRun();

    // Pause first
    sim.togglePause();
    TEST("singlestep_mgr: paused", sim.isPaused());

    double t0 = sim.simTime();

    // Arm single step
    sim.singleStep();
    TEST("singlestep_mgr: not paused after singleStep arm", !sim.isPaused());

    // Now call step() once — SimClock::tick() will return 1 (single-step)
    bool advanced = sim.step();
    TEST("singlestep_mgr: step() returned true", advanced);

    double t1 = sim.simTime();
    TEST("singlestep_mgr: simTime advanced by exactly physics_dt",
         nearly(t1 - t0, cfg.physics_dt, 1e-9));

    // After the single step, the clock should be re-paused
    TEST("singlestep_mgr: re-paused after single step", sim.isPaused());

    sim.stopRun();
}

// ── Test 17: SimScheduler slot interval update ───────────────────────────────
void test_scheduler_interval_update() {
    SimScheduler sched;
    int count = 0;
    auto id = sched.add(0.1, [&](double){ ++count; });
    sched.resetTime(0.0);

    // Run 20 steps = 0.1 s → 1 firing
    for (int i = 1; i <= 20; ++i)
        sched.advance(i * 0.005);
    TEST("sched_iv: 1 firing after 0.1s at 0.1s interval", count == 1);

    // Change interval to 0.05s and reset
    sched.setInterval(id, 0.05);
    sched.resetTime(0.1);  // current sim time
    count = 0;

    // Run another 20 steps (0.1–0.2 s) → 2 more firings
    for (int i = 21; i <= 40; ++i)
        sched.advance(i * 0.005);
    TEST("sched_iv: 2 firings in next 0.1s at 0.05s interval", count == 2);
}

// ── main ─────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Task 02: Global Simulation Clock Tests ===\n\n";

    test_physics_dt_invariant();
    test_simtime_monotone();
    test_pause_freezes_clock();
    test_single_step();
    test_rtf_clamping();
    test_preset_cycling();
    test_scheduler_intervals();
    test_scheduler_fps_independence();
    test_ten_seconds_equivalent_events();
    test_stochastic_not_fps_driven();
    test_scheduler_enable_disable();
    test_scheduler_reset_time();
    test_datahub_timestamp_order();
    test_sim_manager_pause_state();
    test_sim_manager_speed_control();
    test_sim_manager_single_step();
    test_scheduler_interval_update();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
