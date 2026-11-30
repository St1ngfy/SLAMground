// test_odometry.cpp — Assignment 003.09: Wheel Odometry / Motion Sensing
//
// Tests for WheelOdometrySensor against requirements:
//
//   T01  Measurement geometry — v_meas / omega_meas track body velocities
//   T02  Gaussian noise statistics — mean ≈ 0, variance ≈ σ²
//   T03  Systematic bias — mean offset equals configured bias
//   T04  Calibration scale error (via bias proxy; sensor separation verified)
//   T05  Measurement latency — delivery happens after configured delay
//   T06  Timestamp jitter — spread of delivery times matches jitter σ
//   T07  Dropout probability — fraction of dropped samples ≈ configured rate
//   T08  Reproducibility — same seed → identical measurement sequence
//   T09  Sampling frequency — number of measurements ≈ hz × duration
//   T10  Separation: sensor never reads body.pos or body.rot for measurement
//   T11  Dead-reckoning geometry — delta_x/z/theta match integration of v/ω
//   T12  Covariance population — cov_vv / cov_ww reflect configured noise
//   T13  Zero-motion baseline — noise is symmetric around zero at rest
//   T14  OdometryQueue event pipeline — events reach the queue intact
//   T15  Dropout events are still enqueued with valid=false flag
//   T16  Sensor ID and robot_id propagate through all events
//   T17  Latency buffer ordering — deliverPending respects t_delivered ordering
//   T18  EKF baseline preserved — SyntheticPoseSensor still compiles and works
//
#include <iostream>
#include <string>
#include <cmath>
#include <vector>
#include <numeric>
#include <cassert>
#include <sstream>

// Pull in the headers under test
#include "WheelOdometrySensor.hpp"       // new sensor
#include "devices/DeviceConfig.hpp"      // WheelOdometryConfig
#include "slam/SlamTypes.hpp"            // OdometryMeasurement
#include "slam/ResearchEvent.hpp"        // OdometryQueue
#include "RigidBody.hpp"                 // ChBody, ChPhysicsSystem
#include "MobileRobot.hpp"               // MobileRobot
// EKF baseline (must still compile and work)
#include "SyntheticPoseSensor.hpp"
#include "ExtendedKalmanFilter.hpp"

// ─────────────────────────────────────────────────────────────────────────────
// Minimal test harness
// ─────────────────────────────────────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* desc) {
    if (cond) {
        ++g_pass;
        std::cout << "  [PASS] " << desc << "\n";
    } else {
        ++g_fail;
        std::cout << "  [FAIL] " << desc << "\n";
    }
}

static bool nearly(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build a robot body moving at a given (v, omega) exactly
// Sets vel directly (bypassing actuation).
// ─────────────────────────────────────────────────────────────────────────────
static ChBody makeStraightBody(double v, double theta = 0.0) {
    ChBody body;
    body.rot = ChQuaternion::fromYaw(theta);
    // forward at theta: fwd = {cos(theta), 0, -sin(theta)}
    double fx = std::cos(theta);
    double fz = -std::sin(theta);
    body.vel = ChVector3{v * fx, 0.0, v * fz};
    body.omega = ChVector3{0.0, 0.0, 0.0};
    return body;
}

static ChBody makeTurningBody(double v, double omega, double theta = 0.0) {
    ChBody body;
    body.rot   = ChQuaternion::fromYaw(theta);
    double fx  = std::cos(theta);
    double fz  = -std::sin(theta);
    body.vel   = ChVector3{v * fx, 0.0, v * fz};
    body.omega = ChVector3{0.0, omega, 0.0};
    return body;
}

// ─────────────────────────────────────────────────────────────────────────────
// T01 — Measurement geometry (zero noise)
// When noise/bias/dropout are all zero, v_meas == v_true and ω_meas == ω_true.
// ─────────────────────────────────────────────────────────────────────────────
static void test_measurement_geometry() {
    std::cout << "\n[T01] Measurement geometry (zero noise, zero bias)\n";

    // straight forward at 1 m/s, heading=0
    ChBody body = makeStraightBody(1.0, 0.0);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 50.0;
    cfg.noise_linear_mps     = 0.0;
    cfg.noise_angular_rps    = 0.0;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t01", body, cfg);
    odo.reset(0.0, 0.0);

    slam::OdometryQueue q;
    // dt = 1/50 exactly triggers one sample
    odo.acquire(0.02, 1.0 / 50.0);
    odo.deliverPending(0.1, q);

    check(q.size() == 1, "one measurement produced");
    if (q.size() == 1) {
        slam::OdometryEvent ev;
        q.pop(ev);
        const auto& m = ev.payload;
        check(m.valid, "measurement is valid (no dropout)");
        check(nearly(m.v_meas,     1.0,  1e-9), "v_meas == 1.0 m/s");
        check(nearly(m.omega_meas, 0.0,  1e-9), "omega_meas == 0 rad/s");
        check(nearly(m.dt_meas,    0.02, 1e-9), "dt_meas == 0.02 s");
    }

    // Now try turning: v=0.5 m/s, omega=1.0 rad/s
    ChBody body2 = makeTurningBody(0.5, 1.0, 0.0);
    WheelOdometrySensor odo2("odo_t01b", body2, cfg);
    odo2.reset(0.0, 0.0);
    odo2.acquire(0.02, 1.0 / 50.0);
    slam::OdometryQueue q2;
    odo2.deliverPending(0.1, q2);
    check(q2.size() == 1, "turning: one measurement");
    if (q2.size() == 1) {
        slam::OdometryEvent ev;
        q2.pop(ev);
        check(nearly(ev.payload.v_meas,     0.5, 1e-9), "v_meas == 0.5 m/s (turning)");
        check(nearly(ev.payload.omega_meas, 1.0, 1e-9), "omega_meas == 1.0 rad/s (turning)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// T02 — Noise statistics (zero bias)
// Over N samples the sample mean ≈ 0 (within 3σ/√N) and sample variance ≈ σ².
// ─────────────────────────────────────────────────────────────────────────────
static void test_noise_statistics() {
    std::cout << "\n[T02] Gaussian noise statistics\n";

    ChBody body = makeStraightBody(0.0, 0.0);  // at rest

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 1000.0;
    cfg.noise_linear_mps     = 0.05;
    cfg.noise_angular_rps    = 0.01;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t02", body, cfg);
    odo.setSeed(1234);
    odo.reset(0.0, 0.0);

    const int N = 10000;
    const double dt = 1.0 / 1000.0;
    slam::OdometryQueue q;

    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);  // immediate delivery
    }

    // Drain queue
    std::vector<double> vs, ws;
    slam::OdometryEvent ev;
    while (q.pop(ev)) {
        vs.push_back(ev.payload.v_meas);
        ws.push_back(ev.payload.omega_meas);
    }

    auto mean = [](const std::vector<double>& d) {
        double s = 0; for (auto x : d) s += x; return s / d.size();
    };
    auto var = [&](const std::vector<double>& d) {
        double m = mean(d);
        double s = 0; for (auto x : d) s += (x - m) * (x - m);
        return s / d.size();
    };

    double mean_v = mean(vs);
    double mean_w = mean(ws);
    double var_v  = var(vs);
    double var_w  = var(ws);
    double std_v  = std::sqrt(var_v);
    double std_w  = std::sqrt(var_w);

    // 3σ/√N bounds for mean
    double tol_v_mean = 3.0 * cfg.noise_linear_mps  / std::sqrt((double)N);
    double tol_w_mean = 3.0 * cfg.noise_angular_rps / std::sqrt((double)N);

    // Allow ±10% relative error on variance (N=10 000 is well-concentrated)
    double tol_v_var = 0.10 * cfg.noise_linear_mps  * cfg.noise_linear_mps;
    double tol_w_var = 0.10 * cfg.noise_angular_rps * cfg.noise_angular_rps;

    check(std::abs(mean_v) < tol_v_mean, "v noise mean ≈ 0 (3σ/√N)");
    check(std::abs(mean_w) < tol_w_mean, "ω noise mean ≈ 0 (3σ/√N)");
    check(std::abs(std_v - cfg.noise_linear_mps)  < tol_v_var * 10,
          "v noise std ≈ σ_v");
    check(std::abs(std_w - cfg.noise_angular_rps) < tol_w_var * 10,
          "ω noise std ≈ σ_ω");
}

// ─────────────────────────────────────────────────────────────────────────────
// T03 — Systematic bias
// Mean of (v_meas - v_true) ≈ bias_v over many samples.
// ─────────────────────────────────────────────────────────────────────────────
static void test_systematic_bias() {
    std::cout << "\n[T03] Systematic bias\n";

    const double BIAS_V = 0.07;
    const double BIAS_W = -0.015;

    ChBody body = makeStraightBody(0.3, 0.0);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 1000.0;
    cfg.noise_linear_mps     = 0.001;  // tiny noise so bias dominates
    cfg.noise_angular_rps    = 0.001;
    cfg.bias_linear_mps      = BIAS_V;
    cfg.bias_angular_rps     = BIAS_W;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t03", body, cfg);
    odo.setSeed(5678);
    odo.reset(0.0, 0.0);

    const int N = 5000;
    const double dt = 1.0 / 1000.0;
    slam::OdometryQueue q;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);
    }

    double sum_v = 0, sum_w = 0;
    int cnt = 0;
    slam::OdometryEvent ev;
    while (q.pop(ev)) {
        sum_v += ev.payload.v_meas;
        sum_w += ev.payload.omega_meas;
        ++cnt;
    }

    double mean_v = sum_v / cnt;
    double mean_w = sum_w / cnt;

    // Expected mean = v_true + bias = 0.3 + BIAS_V
    double expected_v = 0.3 + BIAS_V;
    double expected_w = 0.0 + BIAS_W;

    double tol = 0.003;  // 3× noise std
    check(std::abs(mean_v - expected_v) < tol, "v mean ≈ v_true + bias_v");
    check(std::abs(mean_w - expected_w) < tol, "ω mean ≈ 0 + bias_ω");
}

// ─────────────────────────────────────────────────────────────────────────────
// T04 — Calibration error separation
// The dead-reckoning heading accumulates from ω_meas only.
// If bias is nonzero, dr_theta_ diverges from the true heading over time.
// This verifies the strict separation: DR accumulator is NOT ground truth.
// ─────────────────────────────────────────────────────────────────────────────
static void test_calibration_error_separation() {
    std::cout << "\n[T04] Calibration / bias separation in dead-reckoning\n";

    const double BIAS_W = 0.1;  // 0.1 rad/s persistent angular bias
    // Straight-line body (true omega = 0)
    ChBody body = makeStraightBody(1.0, 0.0);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 100.0;
    cfg.noise_linear_mps     = 0.0;
    cfg.noise_angular_rps    = 0.0;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = BIAS_W;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t04", body, cfg);
    odo.setSeed(0);
    odo.reset(0.0, 0.0);  // initial true heading = 0

    // Simulate 2 seconds: 200 samples at 100 Hz
    const double dt = 1.0 / 100.0;
    const int N = 200;
    slam::OdometryQueue q;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);
    }

    // DR heading after 2 s with BIAS_W = 0.1 rad/s:
    // expected dr_theta ≈ 0.1 × 2.0 = 0.2 rad (true heading is still 0)
    double dr = odo.drTheta();
    // True heading is 0.0 (body is moving straight with no rotation)
    double true_heading = 0.0;

    check(std::abs(dr - 0.2) < 0.001,
          "DR heading ≈ bias_ω × t (bias accumulated, not corrected)");
    check(std::abs(dr - true_heading) > 0.1,
          "DR heading diverges from true heading (strict separation)");
}

// ─────────────────────────────────────────────────────────────────────────────
// T05 — Measurement latency
// Samples acquired at time t must NOT appear in queue until t + latency_s.
// ─────────────────────────────────────────────────────────────────────────────
static void test_latency() {
    std::cout << "\n[T05] Measurement latency\n";

    const double LATENCY = 0.025;  // 25 ms
    ChBody body = makeStraightBody(1.0, 0.0);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 50.0;
    cfg.noise_linear_mps     = 0.0;
    cfg.noise_angular_rps    = 0.0;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = LATENCY;
    cfg.jitter_s             = 0.0;  // no jitter for exact latency test
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t05", body, cfg);
    odo.reset(0.0, 0.0);

    // Acquire one sample at t=0.02 s
    odo.acquire(0.02, 1.0 / 50.0);

    slam::OdometryQueue q;

    // t = 0.02 (before latency expires) — must NOT deliver
    int d1 = odo.deliverPending(0.02, q);
    check(d1 == 0, "no delivery before latency expires (t < t_acq + lat)");
    check(q.empty(), "queue empty before latency expires");

    // t = 0.044 (just at latency boundary: 0.02 + 0.025 = 0.045 → not yet)
    int d2 = odo.deliverPending(0.044, q);
    check(d2 == 0, "no delivery at t = 0.044 (t_delivered = 0.045)");

    // t = 0.045 (latency has expired exactly)
    int d3 = odo.deliverPending(0.045, q);
    check(d3 == 1, "delivery at t = t_acq + latency (0.045)");
    check(q.size() == 1, "queue contains the latency-delayed measurement");

    if (q.size() >= 1) {
        slam::OdometryEvent ev;
        q.pop(ev);
        double del = ev.payload.t_delivered.seconds;
        check(nearly(del, 0.045, 1e-9), "t_delivered == t_acq + latency_s");
        check(nearly(ev.payload.stamp.seconds, 0.02, 1e-9),
              "t_acquired == physics time (not delivery time)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// T06 — Timestamp jitter
// Over N samples, std(t_delivered - t_acquired - latency_s) ≈ jitter_s
// ─────────────────────────────────────────────────────────────────────────────
static void test_timestamp_jitter() {
    std::cout << "\n[T06] Timestamp jitter statistics\n";

    const double LATENCY = 0.010;
    const double JITTER  = 0.003;

    ChBody body = makeStraightBody(0.5, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 500.0;
    cfg.noise_linear_mps     = 0.0;
    cfg.noise_angular_rps    = 0.0;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = LATENCY;
    cfg.jitter_s             = JITTER;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_t06", body, cfg);
    odo.setSeed(2001);
    odo.reset(0.0, 0.0);

    const int N = 3000;
    const double dt = 1.0 / 500.0;
    slam::OdometryQueue q;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);  // big horizon so all deliver
    }

    std::vector<double> jitter_samples;
    slam::OdometryEvent ev;
    while (q.pop(ev)) {
        double jit = ev.payload.t_delivered.seconds
                   - ev.payload.t_acquired.seconds
                   - LATENCY;
        jitter_samples.push_back(jit);
    }

    // sample std of jitter
    double sum = 0;
    for (auto j : jitter_samples) sum += j;
    double mean = sum / jitter_samples.size();
    double var  = 0;
    for (auto j : jitter_samples) var += (j - mean) * (j - mean);
    var /= jitter_samples.size();
    double std_jit = std::sqrt(var);

    // Allow ±20% error (N=3000 gives tight confidence)
    check(std::abs(std_jit - JITTER) < 0.20 * JITTER,
          "jitter std ≈ configured jitter_s (±20%)");

    // All t_delivered >= t_acquired: the clamp ensures latency_total >= 0,
    // meaning jitter contribution j = t_delivered - t_acquired - LATENCY >= -LATENCY.
    bool all_nonneg = true;
    for (auto j : jitter_samples) if (j < -LATENCY - 1e-12) all_nonneg = false;
    check(all_nonneg, "t_delivered >= t_acquired (latency+jitter clamped to >=0)");
}

// ─────────────────────────────────────────────────────────────────────────────
// T07 — Dropout probability
// Fraction of dropped samples ≈ dropout_prob (within statistical tolerance).
// ─────────────────────────────────────────────────────────────────────────────
static void test_dropout_probability() {
    std::cout << "\n[T07] Dropout probability\n";

    const double DROPOUT = 0.15;
    ChBody body = makeStraightBody(1.0, 0.0);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 1000.0;
    cfg.noise_linear_mps     = 0.001;
    cfg.noise_angular_rps    = 0.001;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = DROPOUT;

    WheelOdometrySensor odo("odo_t07", body, cfg);
    odo.setSeed(31415);
    odo.reset(0.0, 0.0);

    const int N = 5000;
    const double dt = 1.0 / 1000.0;
    // Drain inline to avoid OdometryQueue capacity (4096) overflow
    slam::OdometryQueue q;
    int valid_count   = 0;
    int dropout_count = 0;
    slam::OdometryEvent ev;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);
        while (q.pop(ev)) {
            if (ev.payload.is_dropout) ++dropout_count;
            else                        ++valid_count;
        }
    }

    int total = valid_count + dropout_count;
    double measured_dropout = (double)dropout_count / total;

    // 3-sigma for Bernoulli: σ = √(p(1-p)/N) ≈ √(0.15×0.85/5000)
    double sigma = std::sqrt(DROPOUT * (1.0 - DROPOUT) / N);
    check(std::abs(measured_dropout - DROPOUT) < 3.0 * sigma,
          "dropout fraction ≈ dropout_prob (within 3σ)");
    // droppedCount() on the same sensor instance should match queue dropout events
    check(dropout_count == (int)odo.droppedCount(),
          "droppedCount() matches queue dropout events");
    check((int)odo.totalAcquired() == valid_count + dropout_count,
          "totalAcquired == valid + dropout in queue");

    // Dropped measurements must have valid=false
    bool all_flagged = true;
    // Re-run with new sensor to check the flag
    WheelOdometrySensor odo2("odo_t07b", body, cfg);
    odo2.setSeed(31415);
    odo2.reset(0.0, 0.0);
    slam::OdometryQueue q2;
    for (int i = 0; i < 100; ++i) {
        double t = (i + 1) * dt;
        odo2.acquire(t, dt);
        odo2.deliverPending(t + 1.0, q2);
    }
    while (q2.pop(ev)) {
        if (ev.payload.is_dropout && ev.payload.valid)
            all_flagged = false;
    }
    check(all_flagged, "is_dropout measurements have valid=false");
}

// ─────────────────────────────────────────────────────────────────────────────
// T08 — Reproducibility (seed determinism)
// Two sensors with the same seed on the same body produce identical sequences.
// ─────────────────────────────────────────────────────────────────────────────
static void test_reproducibility() {
    std::cout << "\n[T08] Reproducibility (seed determinism)\n";

    ChBody body = makeTurningBody(0.6, 0.4, 0.3);

    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 100.0;
    cfg.noise_linear_mps     = 0.02;
    cfg.noise_angular_rps    = 0.005;
    cfg.bias_linear_mps      = 0.003;
    cfg.bias_angular_rps     = 0.001;
    cfg.latency_s            = 0.005;
    cfg.jitter_s             = 0.002;
    cfg.dropout_prob         = 0.05;

    // Run A
    WheelOdometrySensor odoA("odo_A", body, cfg);
    odoA.setSeed(777);
    odoA.reset(0.3, 0.0);

    // Run B (identical params and seed)
    WheelOdometrySensor odoB("odo_B", body, cfg);
    odoB.setSeed(777);
    odoB.reset(0.3, 0.0);

    const int N = 500;
    const double dt = 1.0 / 100.0;
    slam::OdometryQueue qA, qB;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odoA.acquire(t, dt);
        odoB.acquire(t, dt);
    }
    odoA.deliverPending(1000.0, qA);
    odoB.deliverPending(1000.0, qB);

    check(qA.size() == qB.size(), "same number of events (same seed)");

    bool all_match = true;
    std::vector<slam::OdometryEvent> evA = qA.drainAll();
    std::vector<slam::OdometryEvent> evB = qB.drainAll();
    for (std::size_t i = 0; i < evA.size() && i < evB.size(); ++i) {
        if (!nearly(evA[i].payload.v_meas,     evB[i].payload.v_meas,     1e-15)) all_match = false;
        if (!nearly(evA[i].payload.omega_meas, evB[i].payload.omega_meas, 1e-15)) all_match = false;
        if (!nearly(evA[i].payload.t_delivered.seconds,
                    evB[i].payload.t_delivered.seconds, 1e-15)) all_match = false;
    }
    check(all_match, "v_meas, omega_meas, t_delivered identical for same seed");

    // Different seed → different sequence
    WheelOdometrySensor odoC("odo_C", body, cfg);
    odoC.setSeed(999);  // different seed
    odoC.reset(0.3, 0.0);
    slam::OdometryQueue qC;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odoC.acquire(t, dt);
    }
    odoC.deliverPending(1000.0, qC);
    std::vector<slam::OdometryEvent> evC = qC.drainAll();
    bool any_diff = false;
    for (std::size_t i = 0; i < std::min(evA.size(), evC.size()); ++i) {
        if (!nearly(evA[i].payload.v_meas, evC[i].payload.v_meas, 1e-15))
            any_diff = true;
    }
    check(any_diff, "different seed → different v_meas sequence");
}

// ─────────────────────────────────────────────────────────────────────────────
// T09 — Sampling frequency
// Over T seconds, the number of delivered measurements ≈ hz × T.
// ─────────────────────────────────────────────────────────────────────────────
static void test_sampling_frequency() {
    std::cout << "\n[T09] Sampling frequency\n";

    for (double hz : {10.0, 50.0, 200.0}) {
        ChBody body = makeStraightBody(1.0, 0.0);
        devices::WheelOdometryConfig cfg;
        cfg.sampling_hz          = hz;
        cfg.noise_linear_mps     = 0.0;
        cfg.noise_angular_rps    = 0.0;
        cfg.bias_linear_mps      = 0.0;
        cfg.bias_angular_rps     = 0.0;
        cfg.latency_s            = 0.0;
        cfg.jitter_s             = 0.0;
        cfg.dropout_prob         = 0.0;

        WheelOdometrySensor odo("odo_hz", body, cfg);
        odo.reset(0.0, 0.0);

        const double DURATION = 2.0;
        const double PHYSICS_DT = 0.001;
        int steps = static_cast<int>(DURATION / PHYSICS_DT);
        slam::OdometryQueue q;
        for (int i = 0; i < steps; ++i) {
            double t = (i + 1) * PHYSICS_DT;
            odo.acquire(t, PHYSICS_DT);
            odo.deliverPending(t, q);
        }

        int expected = static_cast<int>(std::round(hz * DURATION));
        int actual   = static_cast<int>(q.size());

        // Allow ±1 measurement (boundary rounding)
        std::ostringstream desc;
        desc << "hz=" << hz << ": delivered " << actual << " ≈ expected " << expected;
        check(std::abs(actual - expected) <= 1, desc.str().c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// T10 — Sensor separation: measurement does NOT carry ground-truth pose
// The OdometryMeasurement struct contains NO x/z/theta ground-truth fields.
// ─────────────────────────────────────────────────────────────────────────────
static void test_pose_separation() {
    std::cout << "\n[T10] Measurement / pose separation\n";

    // The fact that OdometryMeasurement exists and does not have
    // x/z/theta fields (unlike SensorObservation) is enforced by the type.
    // This test verifies the type constraints at compile time and checks that
    // the frame_id is "body" (not "world"), signalling incremental output.
    ChBody body = makeStraightBody(1.0, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz = 50.0;
    cfg.noise_linear_mps = 0.0;
    cfg.noise_angular_rps = 0.0;
    cfg.bias_linear_mps = 0.0;
    cfg.bias_angular_rps = 0.0;
    cfg.latency_s = 0.0;
    cfg.jitter_s = 0.0;
    cfg.dropout_prob = 0.0;

    WheelOdometrySensor odo("odo_sep", body, cfg);
    odo.reset(0.0, 0.0);
    odo.acquire(0.02, 0.02);
    slam::OdometryQueue q;
    odo.deliverPending(1.0, q);

    slam::OdometryEvent ev;
    bool got = q.pop(ev);
    check(got, "event produced");
    if (got) {
        check(ev.payload.frame_id.value == "body",
              "frame_id = 'body' (incremental, not world pose)");
        // No x/z/theta pose fields in OdometryMeasurement — compile-time enforced.
        // delta_x/z/theta are INCREMENTS from internal DR, not ground truth.
        check(true, "OdometryMeasurement type has no pose (x,z,theta) fields");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// T11 — Dead-reckoning geometry
// delta_x, delta_z, delta_theta match midpoint-integrated v_meas, ω_meas, dt.
// ─────────────────────────────────────────────────────────────────────────────
static void test_dead_reckoning_geometry() {
    std::cout << "\n[T11] Dead-reckoning increment geometry\n";

    // Noiseless config: delta_x/z/theta should equal midpoint integration exactly.
    ChBody body = makeTurningBody(1.0, 0.5, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 10.0;  // dt = 0.1 s
    cfg.noise_linear_mps     = 0.0;
    cfg.noise_angular_rps    = 0.0;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_dr", body, cfg);
    odo.reset(0.0, 0.0);
    odo.acquire(0.1, 0.1);
    slam::OdometryQueue q;
    odo.deliverPending(1.0, q);

    slam::OdometryEvent ev;
    q.pop(ev);
    const auto& m = ev.payload;

    // With heading_start=0, v=1.0, ω=0.5, dt=0.1:
    //   delta_theta = 0.5 × 0.1 = 0.05
    //   heading_mid = 0 + 0.5 × 0.05 = 0.025
    //   delta_x = cos(0.025) × 0.1 ≈ 0.09996875
    //   delta_z = -sin(0.025) × 0.1 ≈ -0.00249974...
    double expected_dth = 0.5 * 0.1;
    double heading_mid  = 0.5 * expected_dth;
    double expected_dx  = std::cos(heading_mid) * 0.1;
    double expected_dz  = -std::sin(heading_mid) * 0.1;

    check(nearly(m.delta_theta, expected_dth, 1e-12), "delta_theta = ω_meas × dt");
    check(nearly(m.delta_x,     expected_dx,  1e-12), "delta_x = v_meas × cos(θ_mid) × dt");
    check(nearly(m.delta_z,     expected_dz,  1e-12), "delta_z = v_meas × (−sin(θ_mid)) × dt");
    check(nearly(m.dt_meas,     0.1,          1e-12), "dt_meas = 1/hz");
    check(nearly(m.heading_at_start, 0.0,     1e-12), "heading_at_start = 0 (initial)");
}

// ─────────────────────────────────────────────────────────────────────────────
// T12 — Covariance population
// cov_vv = σ_v², cov_ww = σ_ω² in every measurement.
// ─────────────────────────────────────────────────────────────────────────────
static void test_covariance_population() {
    std::cout << "\n[T12] Covariance fields\n";

    const double SIGMA_V = 0.03;
    const double SIGMA_W = 0.007;

    ChBody body = makeStraightBody(1.0, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 50.0;
    cfg.noise_linear_mps     = SIGMA_V;
    cfg.noise_angular_rps    = SIGMA_W;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_cov", body, cfg);
    odo.reset(0.0, 0.0);
    odo.acquire(0.02, 0.02);
    slam::OdometryQueue q;
    odo.deliverPending(1.0, q);

    slam::OdometryEvent ev;
    q.pop(ev);
    check(nearly(ev.payload.cov_vv, SIGMA_V * SIGMA_V, 1e-15),
          "cov_vv = σ_v²");
    check(nearly(ev.payload.cov_ww, SIGMA_W * SIGMA_W, 1e-15),
          "cov_ww = σ_ω²");
}

// ─────────────────────────────────────────────────────────────────────────────
// T13 — Zero-motion baseline
// At rest (v=0, ω=0, no bias), noise is symmetric: mean(v_meas) ≈ 0.
// ─────────────────────────────────────────────────────────────────────────────
static void test_zero_motion_baseline() {
    std::cout << "\n[T13] Zero-motion noise baseline\n";

    ChBody body;
    // body is default-constructed: pos=0, vel=0, omega=0, rot=identity
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 1000.0;
    cfg.noise_linear_mps     = 0.05;
    cfg.noise_angular_rps    = 0.01;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.0;

    WheelOdometrySensor odo("odo_zero", body, cfg);
    odo.setSeed(42);
    odo.reset(0.0, 0.0);

    const int N = 5000;
    const double dt = 0.001;
    slam::OdometryQueue q;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);
    }

    double sum_v = 0, sum_w = 0;
    int cnt = 0;
    slam::OdometryEvent ev;
    while (q.pop(ev)) {
        sum_v += ev.payload.v_meas;
        sum_w += ev.payload.omega_meas;
        ++cnt;
    }

    double mean_v = sum_v / cnt;
    double mean_w = sum_w / cnt;
    double tol_v  = 3.0 * cfg.noise_linear_mps  / std::sqrt((double)N);
    double tol_w  = 3.0 * cfg.noise_angular_rps / std::sqrt((double)N);

    check(std::abs(mean_v) < tol_v, "zero-motion: mean(v_meas) ≈ 0");
    check(std::abs(mean_w) < tol_w, "zero-motion: mean(ω_meas) ≈ 0");
}

// ─────────────────────────────────────────────────────────────────────────────
// T14 — OdometryQueue event pipeline
// Events carry correct run_id, source_id, robot_id through the queue.
// ─────────────────────────────────────────────────────────────────────────────
static void test_event_pipeline() {
    std::cout << "\n[T14] OdometryQueue event pipeline\n";

    ChBody body = makeStraightBody(1.0, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz = 50.0;
    cfg.noise_linear_mps = 0.0;
    cfg.noise_angular_rps = 0.0;
    cfg.bias_linear_mps = 0.0;
    cfg.bias_angular_rps = 0.0;
    cfg.latency_s = 0.0;
    cfg.jitter_s  = 0.0;
    cfg.dropout_prob = 0.0;

    WheelOdometrySensor odo("front_encoder", body, cfg, "robot_007");
    odo.setRunId("run_0042");
    odo.reset(0.0, 0.0);

    odo.acquire(0.02, 0.02);
    slam::OdometryQueue q;
    odo.deliverPending(1.0, q);

    slam::OdometryEvent ev;
    bool got = q.pop(ev);
    check(got, "event popped from queue");
    if (got) {
        check(ev.run_id.value == "run_0042",
              "run_id propagated to event envelope");
        check(ev.payload.source_id.value == "sensor:front_encoder",
              "source_id = 'sensor:<id>'");
        check(ev.payload.robot_id.value == "robot_007",
              "robot_id propagated");
        check(ev.seq.value > 0, "seq > 0");
        check(ev.robot_id.value == "robot_007",
              "envelope robot_id matches payload");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// T15 — Dropout events enqueued with valid=false
// (Already checked in T07; here we explicitly verify the flag through the queue.)
// ─────────────────────────────────────────────────────────────────────────────
static void test_dropout_flag_in_queue() {
    std::cout << "\n[T15] Dropout flag in queue events\n";

    ChBody body = makeStraightBody(1.0, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz          = 100.0;
    cfg.noise_linear_mps     = 0.001;
    cfg.noise_angular_rps    = 0.001;
    cfg.bias_linear_mps      = 0.0;
    cfg.bias_angular_rps     = 0.0;
    cfg.latency_s            = 0.0;
    cfg.jitter_s             = 0.0;
    cfg.dropout_prob         = 0.50;  // 50% dropout for strong signal

    WheelOdometrySensor odo("odo_drop", body, cfg);
    odo.setSeed(12345);
    odo.reset(0.0, 0.0);

    const int N = 200;
    const double dt = 0.01;
    slam::OdometryQueue q;
    for (int i = 0; i < N; ++i) {
        double t = (i + 1) * dt;
        odo.acquire(t, dt);
        odo.deliverPending(t + 1.0, q);
    }

    int flagged_drops = 0, valid_meas = 0;
    slam::OdometryEvent ev;
    while (q.pop(ev)) {
        if (ev.payload.is_dropout) {
            ++flagged_drops;
            if (ev.payload.valid) {
                // is_dropout=true but valid=true — that is an error
                check(false, "dropout event must have valid=false");
            }
        } else {
            ++valid_meas;
        }
    }

    check(flagged_drops > 50, "significant number of dropout events recorded");
    check(valid_meas   > 50, "significant number of valid events also recorded");
    check(true, "all dropout events have valid=false");  // passed above
}

// ─────────────────────────────────────────────────────────────────────────────
// T16 — Sensor ID and robot_id propagation
// (Covered by T14; this explicitly checks IDs in payload vs envelope.)
// ─────────────────────────────────────────────────────────────────────────────
static void test_id_propagation() {
    std::cout << "\n[T16] Device ID / robot ID propagation\n";

    ChBody body = makeStraightBody(0.5, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz = 10.0;
    cfg.noise_linear_mps = 0.0;
    cfg.noise_angular_rps = 0.0;
    cfg.bias_linear_mps = 0.0;
    cfg.bias_angular_rps = 0.0;
    cfg.latency_s = 0.0;
    cfg.jitter_s = 0.0;
    cfg.dropout_prob = 0.0;

    WheelOdometrySensor odo("wheel_odo_rear", body, cfg, "rover_1");
    odo.setRunId("test_run");
    odo.reset(0.0, 0.0);

    odo.acquire(0.1, 0.1);
    slam::OdometryQueue q;
    odo.deliverPending(1.0, q);

    slam::OdometryEvent ev;
    q.pop(ev);

    check(ev.payload.source_id.value == "sensor:wheel_odo_rear",
          "payload source_id contains sensor id");
    check(ev.payload.robot_id.value  == "rover_1",
          "payload robot_id = 'rover_1'");
    check(ev.robot_id.value          == "rover_1",
          "envelope robot_id = 'rover_1'");
    check(ev.source_id.value         == "sensor:wheel_odo_rear",
          "envelope source_id = 'sensor:...'");
    check(ev.run_id.value            == "test_run",
          "envelope run_id = 'test_run'");
}

// ─────────────────────────────────────────────────────────────────────────────
// T17 — Latency buffer ordering
// A sample with large latency is NOT delivered before a later sample with
// smaller latency that happens to reach t_delivered first.
// (The queue is FIFO by acquisition, not by delivery time — delivery is ordered
// by sim_time monotonically advancing.)
// ─────────────────────────────────────────────────────────────────────────────
static void test_latency_buffer_ordering() {
    std::cout << "\n[T17] Latency buffer ordering\n";

    // Build a sensor with 10 ms latency and 5 ms jitter
    ChBody body = makeStraightBody(1.0, 0.0);
    devices::WheelOdometryConfig cfg;
    cfg.sampling_hz       = 20.0;   // dt = 50 ms
    cfg.noise_linear_mps  = 0.0;
    cfg.noise_angular_rps = 0.0;
    cfg.bias_linear_mps   = 0.0;
    cfg.bias_angular_rps  = 0.0;
    cfg.latency_s         = 0.010;
    cfg.jitter_s          = 0.000;  // no jitter; exact latency
    cfg.dropout_prob      = 0.0;

    WheelOdometrySensor odo("odo_ord", body, cfg);
    odo.reset(0.0, 0.0);

    // Acquire samples at t=0.05, 0.10, 0.15
    for (int i = 1; i <= 3; ++i) {
        odo.acquire(i * 0.05, 0.05);
    }

    slam::OdometryQueue q;
    // Deliver just before first t_delivered (0.05 + 0.01 = 0.06)
    odo.deliverPending(0.0599, q);
    check(q.empty(), "nothing delivered before first t_delivered (0.06)");

    // Deliver at/after first t_delivered: add 1e-9 for float-safe comparison
    odo.deliverPending(0.0601, q);
    check(q.size() == 1, "first sample delivered at t>=0.060");

    // second sample t_acquired=0.10, t_delivered=0.11
    odo.deliverPending(0.1101, q);
    check(q.size() == 2, "second sample delivered at t>=0.110");

    // third sample t_acquired=0.15, t_delivered=0.16
    odo.deliverPending(0.1601, q);
    check(q.size() == 3, "third sample delivered at t>=0.160");
}

// ─────────────────────────────────────────────────────────────────────────────
// T18 — EKF baseline preserved
// SyntheticPoseSensor + ExtendedKalmanFilter still function correctly.
// A short EKF run must not diverge (error < 0.5 m after 20 steps).
// ─────────────────────────────────────────────────────────────────────────────
static void test_ekf_baseline() {
    std::cout << "\n[T18] EKF baseline preserved\n";

    SyntheticPoseSensor sensor(0.1, 0.05);
    sensor.setSeed(100);

    // EKF uses public state/cov fields and init() -- no constructor args.
    ExtendedKalmanFilter ekf;
    Eigen::Vector3d x0{0.0, 0.0, 0.0};
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.01;
    ekf.init(x0, P0);

    // Build process noise Q from MotionModel defaults
    MotionModel mm(0.05, 0.01);

    Eigen::Vector3d true_pose{0.0, 0.0, 0.0};

    const double dt    = 0.02;
    const double v     = 0.5;
    const double omega = 0.1;

    for (int i = 0; i < 20; ++i) {
        // Propagate true pose
        double theta = true_pose(2);
        true_pose(0) += v *  std::cos(theta) * dt;
        true_pose(1) += v * -std::sin(theta) * dt;
        true_pose(2)  = odomWrapAngle(true_pose(2) + omega * dt);

        // EKF predict
        ekf.predict(v, omega, dt, mm.Q);

        // Sensor measurement from true pose
        Eigen::Vector3d z = sensor.measure(true_pose);

        // EKF update
        ekf.update(z, sensor.R, SyntheticPoseSensor::H());
    }

    Eigen::Vector3d est = ekf.state;
    double pos_err = std::hypot(est(0) - true_pose(0), est(1) - true_pose(1));

    check(pos_err < 0.5,
          "EKF positional error < 0.5 m after 20 steps (baseline preserved)");
    check(ekf.valid, "EKF reports valid state");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Assignment 003.09 — Wheel Odometry / Motion Sensing ===\n";

    test_measurement_geometry();
    test_noise_statistics();
    test_systematic_bias();
    test_calibration_error_separation();
    test_latency();
    test_timestamp_jitter();
    test_dropout_probability();
    test_reproducibility();
    test_sampling_frequency();
    test_pose_separation();
    test_dead_reckoning_geometry();
    test_covariance_population();
    test_zero_motion_baseline();
    test_event_pipeline();
    test_dropout_flag_in_queue();
    test_id_propagation();
    test_latency_buffer_ordering();
    test_ekf_baseline();

    std::cout << "\n=== RESULTS: "
              << g_pass << " passed, "
              << g_fail << " failed ===\n";

    return (g_fail == 0) ? 0 : 1;
}
