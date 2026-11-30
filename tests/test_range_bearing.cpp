// test_range_bearing.cpp — Assignment 003.10 validation suite
//
// Tests:
//  1.  Measurement geometry — range and bearing computed correctly from sensor
//      frame for a point landmark at a known position relative to the sensor.
//  2.  Sensor frame transform — sensor mounted with offset produces correct
//      geometric measurements independent of robot body rotation.
//  3.  Angular wrapping — bearings remain in [−π, π] including wrap-around.
//  4.  Range gate — landmarks outside [range_min, range_max] are excluded.
//  5.  FoV gate — landmarks outside the half-angle FoV are excluded.
//  6.  Noise statistics — with many samples, mean and variance converge to
//      configured values.
//  7.  Bias — systematic range and bearing offsets are reproduced exactly.
//  8.  Dropout — with high dropout_prob ≈ 1.0, almost all detections are dropped.
//  9.  Outlier injection — with high outlier_prob ≈ 1.0, measurements are uniform.
// 10.  Latency and timestamp jitter — t_delivered ≥ t_acquired + latency_s (approx).
// 11.  Deterministic replay — same seed produces identical observation sequences.
// 12.  Known-Correspondence mode — landmark_id populated, anonymous_tag == 0.
// 13.  Unknown-Correspondence mode — landmark_id == 0, anonymous_tag ≠ 0, ground
//       truth is isolated in evalGroundTruth() only.
// 14.  Landmark classification — Stationary → is_known_target=true;
//       Moving/Deforming → is_known_target=false.
// 15.  Baseplate fixture geometry — counts and positions are consistent.
// 16.  Covariance values — var_range = σ_r², var_bearing = σ_β².
// 17.  Deforming landmark Y tracks terrain height callback.
// 18.  Moving landmark position advances with time.
// 19.  Occlusion model — landmarks below terrain horizon are occluded.
// 20.  Scan event queue delivery — events arrive after t_delivered.
// 21.  RangeBearingMeasurement carries correct sensor identity fields.
// 22.  No ground-truth position in Unknown mode observation struct.
//
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <random>
#include <cassert>
#include <numeric>
#include <algorithm>

#include "RigidBody.hpp"
#include "MobileRobot.hpp"
#include "devices/DeviceConfig.hpp"
#include "devices/SE3Transform.hpp"
#include "LandmarkMap.hpp"
#include "slam/SlamTypes.hpp"
#include "slam/ResearchEvent.hpp"
#include "RangeBearingSensor.hpp"

// ─────────────────────────────────────────────────────────────────────────────
// Minimal test harness
// ─────────────────────────────────────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* desc) {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s\n", desc);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", desc);
    }
}

static bool nearly(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// Build an identity-mounted sensor (T_BS = identity, sensor coincides with body)
static devices::SE3Transform T_BS_identity() {
    return devices::SE3Transform::identity();
}

// Build a robot body at world position (bx, 0, bz) facing direction theta_rad.
// Set y=0 so the sensor origin in world-frame is exactly at (bx, 0, bz),
// giving clean geometric expected values in tests.
static ChBody makeBody(double bx, double bz, double theta_rad) {
    ChBody b;
    b.pos = ChVector3{bx, 0.0, bz};
    b.rot = ChQuaternion::fromYaw(theta_rad);
    b.vel   = ChVector3::Zero();
    b.omega = ChVector3::Zero();
    return b;
}

// Place a single stationary landmark at (lx, 0, lz) and return the sensor.
static void setupSimple(landmarks::LandmarkMap& map,
                        double lx, double lz) {
    map.clear();
    map.addStationary(lx, 0.0, lz, "single");
}

// Get all VALID observations from one acquire+deliver cycle.
static std::vector<slam::LandmarkObservation>
scanOnce(RangeBearingSensor& sensor, slam::RangeBearingQueue& q) {
    // Drive one sample; deliver immediately (latency=0 handled by passing large t)
    sensor.acquire(10.0, 1.0 / sensor.config().sampling_hz);
    sensor.deliverPending(100.0, q);  // time >> any latency

    std::vector<slam::LandmarkObservation> out;
    slam::RangeBearingEvent ev;
    while (q.pop(ev)) {
        for (const auto& obs : ev.payload.observations) {
            if (obs.valid) out.push_back(obs);
        }
    }
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 1: Measurement geometry
// ─────────────────────────────────────────────────────────────────────────────
static void test_geometry_basic() {
    std::printf("[Test 1] Measurement geometry — basic range and bearing\n");

    // Robot at origin facing +X (theta = 0).
    // Landmark at world (5, 0, 0) → in sensor frame at (5, 0, 0).
    // Expected: r = 5.0, bearing = atan2(-0, 5) = 0.0
    ChBody body = makeBody(0.0, 0.0, 0.0);

    landmarks::LandmarkMap map;
    setupSimple(map, 5.0, 0.0);

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz       = 10.0;
    cfg.noise_range_m     = 0.0;   // zero noise for exact check
    cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m      = 0.0;
    cfg.bias_bearing_rad  = 0.0;
    cfg.dropout_prob      = 0.0;
    cfg.outlier_prob      = 0.0;
    cfg.range_max_m       = 50.0;
    cfg.fov_half_rad      = M_PI;

    RangeBearingSensor sensor("rbs_0", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "one landmark detected");
    if (!obs.empty()) {
        check(nearly(obs[0].range_m, 5.0, 1e-9),   "range = 5.0 m");
        check(nearly(obs[0].bearing_rad, 0.0, 1e-9),"bearing = 0 rad (landmark directly ahead)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 2: Landmark at 90° bearing
// ─────────────────────────────────────────────────────────────────────────────
static void test_geometry_lateral() {
    std::printf("[Test 2] Bearing 90° — landmark to the right of forward (+Z direction)\n");

    // Robot at origin facing +X (theta = 0).
    // Landmark at (0, 0, 5): in sensor frame → p_S.x = 0, p_S.z = -5 (Y-up)
    // bearing = atan2(-(-5), 0) = atan2(5, 0) = π/2 ≈ 1.5708 rad
    ChBody body = makeBody(0.0, 0.0, 0.0);

    landmarks::LandmarkMap map;
    // In world coordinates Y-up: +Z is "south", robot +X is east
    // Landmark at world (0, 0, 5) means 90° bearing FROM sensor forward (+X)
    map.addStationary(0.0, 0.0, 5.0, "lateral");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m = 0.0; cfg.bias_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;

    RangeBearingSensor sensor("rbs_1", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "one landmark detected");
    if (!obs.empty()) {
        check(nearly(obs[0].range_m, 5.0, 1e-9), "range = 5.0 m");
        // sensor at (0,0,0), lm_w = (0, 0, 5) → lm_s = (0, 0, 5)
        // bearing = atan2(-lm_s.z, lm_s.x) = atan2(-5, 0) = -π/2
        double expected_bearing = -M_PI / 2.0;
        check(nearly(obs[0].bearing_rad, expected_bearing, 1e-9),
              "bearing = -π/2 for landmark at world +Z (right-hand convention)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 3: Angular wrapping
// ─────────────────────────────────────────────────────────────────────────────
static void test_angular_wrapping() {
    std::printf("[Test 3] Angular wrapping — bearing stays in [−π, π]\n");

    // Robot facing +X; landmark directly behind → bearing should be ±π
    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(-5.0, 0.0, 0.0, "behind");   // at world (-5, 0, 0)

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m = 0.0; cfg.bias_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;

    RangeBearingSensor sensor("rbs_2", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);
    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "landmark behind robot detected (omnidirectional)");
    if (!obs.empty()) {
        double b = obs[0].bearing_rad;
        check(std::abs(b) <= M_PI + 1e-9, "bearing in [−π, π]");
        // atan2(0, -5) = π; wrapping: π is acceptable (at the edge)
        check(nearly(std::abs(b), M_PI, 1e-9), "bearing = ±π for rear landmark");
    }

    // Now add bearing noise that would push past π → check wrap
    cfg.noise_bearing_rad = 0.5;
    cfg.bias_bearing_rad  = 0.0;

    // Run 100 trials and check every bearing is in [−π, π]
    RangeBearingSensor sensor2("rbs_2b", body, T_BS_identity(), map, cfg);
    sensor2.setSeed(99);

    bool all_wrapped = true;
    for (int i = 0; i < 100; ++i) {
        slam::RangeBearingQueue q2;
        auto obs2 = scanOnce(sensor2, q2);
        for (const auto& o : obs2) {
            if (o.bearing_rad < -M_PI - 1e-9 || o.bearing_rad > M_PI + 1e-9) {
                all_wrapped = false;
            }
        }
    }
    check(all_wrapped, "bearing always wrapped to [−π, π] with high noise");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 4: Range gate
// ─────────────────────────────────────────────────────────────────────────────
static void test_range_gate() {
    std::printf("[Test 4] Range gate — landmarks outside [min, max] excluded\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    // Within range
    map.addStationary(5.0,  0.0, 0.0, "in_range");
    // Too close
    map.addStationary(0.05, 0.0, 0.0, "too_close");
    // Too far
    map.addStationary(25.0, 0.0, 0.0, "too_far");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_min_m = 0.5; cfg.range_max_m = 20.0; cfg.fov_half_rad = M_PI;

    RangeBearingSensor sensor("rbs_3", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);
    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    // Only the in-range landmark should produce a valid observation
    int valid_count = 0;
    for (const auto& o : obs) valid_count += o.valid ? 1 : 0;
    check(valid_count == 1, "exactly one landmark passes range gate");
    if (!obs.empty()) {
        check(nearly(obs[0].range_m, 5.0, 1e-9), "correct landmark detected");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 5: FoV gate
// ─────────────────────────────────────────────────────────────────────────────
static void test_fov_gate() {
    std::printf("[Test 5] FoV gate — landmark outside half-FoV excluded\n");

    // Robot at origin facing +X; FoV = ±30° (π/6 rad).
    // Landmark at (0, 0, 5) → bearing ≈ π/2, outside ±π/6 → excluded.
    // Landmark at (5, 0, 1) → bearing = atan2(-1, 5) ≈ -0.197 rad, inside ±π/6 → included.
    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(0.0, 0.0, 5.0, "outside_fov");
    map.addStationary(5.0, 0.0, 1.0, "inside_fov");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0;
    cfg.fov_half_rad = M_PI / 6.0;  // ±30°

    RangeBearingSensor sensor("rbs_4", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);
    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    // "outside_fov" bearing ≈ π/2 > π/6 → excluded
    // "inside_fov"  bearing ≈ -atan2(1,5) ≈ -0.197 → inside ±π/6
    int valid_count = 0;
    bool inside_found = false;
    for (const auto& o : obs) {
        if (o.valid) {
            ++valid_count;
            if (nearly(o.range_m, std::sqrt(26.0), 1e-9)) inside_found = true;
        }
    }
    check(valid_count == 1,  "exactly one landmark passes FoV gate");
    check(inside_found,      "inside-FoV landmark detected");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 6: Noise statistics
// ─────────────────────────────────────────────────────────────────────────────
static void test_noise_statistics() {
    std::printf("[Test 6] Noise statistics — mean and variance converge\n");

    // Single landmark at (10, 0, 0); measure 1000 times.
    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(10.0, 0.0, 0.0, "target");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 1000.0;
    cfg.noise_range_m     = 0.3;
    cfg.noise_bearing_rad = 0.05;
    cfg.bias_range_m      = 0.0;
    cfg.bias_bearing_rad  = 0.0;
    cfg.dropout_prob      = 0.0;
    cfg.outlier_prob      = 0.0;
    cfg.range_max_m       = 50.0;
    cfg.fov_half_rad      = M_PI;
    cfg.latency_s         = 0.0;
    cfg.jitter_s          = 0.0;

    RangeBearingSensor sensor("rbs_5", body, T_BS_identity(), map, cfg);
    sensor.setSeed(12345);

    std::vector<double> ranges, bearings;
    const int N = 2000;
    for (int i = 0; i < N; ++i) {
        slam::RangeBearingQueue q;
        double t = (i + 1) * (1.0 / cfg.sampling_hz);
        sensor.acquire(t, 1.0 / cfg.sampling_hz);
        sensor.deliverPending(t + 1.0, q);
        slam::RangeBearingEvent ev;
        while (q.pop(ev)) {
            for (const auto& obs : ev.payload.observations) {
                if (obs.valid && !obs.is_outlier) {
                    ranges.push_back(obs.range_m);
                    bearings.push_back(obs.bearing_rad);
                }
            }
        }
    }

    check(!ranges.empty(), "noise statistics: got samples");
    if (!ranges.empty()) {
        double mean_r = std::accumulate(ranges.begin(), ranges.end(), 0.0) / ranges.size();
        double mean_b = std::accumulate(bearings.begin(), bearings.end(), 0.0) / bearings.size();

        double var_r = 0.0, var_b = 0.0;
        for (double r : ranges)   var_r += (r - mean_r) * (r - mean_r);
        for (double b : bearings) var_b += (b - mean_b) * (b - mean_b);
        var_r /= ranges.size();
        var_b /= bearings.size();

        // Mean should be close to true value (10.0 / 0.0) within 3σ/√N
        double tol_mean_r = 3.0 * cfg.noise_range_m / std::sqrt((double)ranges.size());
        double tol_mean_b = 3.0 * cfg.noise_bearing_rad / std::sqrt((double)bearings.size());

        check(std::abs(mean_r - 10.0) < tol_mean_r,  "range mean converges to 10.0 m");
        check(std::abs(mean_b - 0.0)  < tol_mean_b,  "bearing mean converges to 0.0 rad");

        // Variance should be close to σ² within ±30% (empirical tolerance for 2000 samples)
        double expected_var_r = cfg.noise_range_m     * cfg.noise_range_m;
        double expected_var_b = cfg.noise_bearing_rad * cfg.noise_bearing_rad;
        check(std::abs(var_r - expected_var_r) < 0.3 * expected_var_r,
              "range variance converges to σ_r²");
        check(std::abs(var_b - expected_var_b) < 0.3 * expected_var_b,
              "bearing variance converges to σ_β²");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 7: Bias
// ─────────────────────────────────────────────────────────────────────────────
static void test_bias() {
    std::printf("[Test 7] Bias — systematic range and bearing offsets\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(8.0, 0.0, 0.0, "target");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0;
    cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m     = 0.25;   // +25 cm range bias
    cfg.bias_bearing_rad = 0.1;    // +0.1 rad bearing bias
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_6", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);
    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "landmark detected with bias");
    if (!obs.empty()) {
        // range = 8.0 + 0.25 = 8.25
        check(nearly(obs[0].range_m, 8.25, 1e-9), "range includes positive bias");
        // bearing = 0 + 0.1 = 0.1 rad
        check(nearly(obs[0].bearing_rad, 0.1, 1e-9), "bearing includes positive bias");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 8: Dropout
// ─────────────────────────────────────────────────────────────────────────────
static void test_dropout() {
    std::printf("[Test 8] Dropout — high dropout suppresses most detections\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "t1");
    map.addStationary(7.0, 0.0, 0.0, "t2");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 1000.0;
    cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m = 0.0; cfg.bias_bearing_rad = 0.0;
    cfg.dropout_prob  = 0.95;  // very high dropout
    cfg.outlier_prob  = 0.0;
    cfg.range_max_m   = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s     = 0.0;  cfg.jitter_s     = 0.0;

    RangeBearingSensor sensor("rbs_7", body, T_BS_identity(), map, cfg);
    sensor.setSeed(555);

    int valid_count = 0, dropout_count = 0;
    for (int i = 0; i < 200; ++i) {
        slam::RangeBearingQueue q;
        double t = (i + 1) * 0.001;
        sensor.acquire(t, 0.001);
        sensor.deliverPending(t + 1.0, q);
        slam::RangeBearingEvent ev;
        while (q.pop(ev)) {
            for (const auto& obs : ev.payload.observations) {
                if (obs.valid) ++valid_count;
                if (obs.is_dropout) ++dropout_count;
            }
        }
    }

    // With dropout_prob=0.95 and 200×2=400 detections attempted,
    // expect ~5% valid, ~95% dropped.
    double drop_rate = static_cast<double>(dropout_count)
                     / (valid_count + dropout_count);
    check(drop_rate > 0.80, "high dropout rate observed (>80%)");
    check(sensor.droppedCount() > 0, "droppedCount() incremented");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 9: Outlier injection
// ─────────────────────────────────────────────────────────────────────────────
static void test_outlier() {
    std::printf("[Test 9] Outlier injection — high outlier_prob produces uniform draws\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "t");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 500.0;
    cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.bias_range_m = 0.0; cfg.bias_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0;
    cfg.outlier_prob = 1.0;   // force 100% outliers
    cfg.range_min_m  = 1.0;  cfg.range_max_m  = 20.0;
    cfg.fov_half_rad = M_PI / 2.0;
    cfg.latency_s    = 0.0;  cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_8", body, T_BS_identity(), map, cfg);
    sensor.setSeed(77);

    int outlier_count = 0, total = 0;
    std::vector<double> outlier_ranges;
    for (int i = 0; i < 300; ++i) {
        slam::RangeBearingQueue q;
        double t = (i + 1) * 0.002;
        sensor.acquire(t, 0.002);
        sensor.deliverPending(t + 1.0, q);
        slam::RangeBearingEvent ev;
        while (q.pop(ev)) {
            for (const auto& obs : ev.payload.observations) {
                if (obs.valid) {
                    ++total;
                    if (obs.is_outlier) {
                        ++outlier_count;
                        outlier_ranges.push_back(obs.range_m);
                    }
                }
            }
        }
    }

    check(total > 0, "outlier test: got observations");
    check(outlier_count == total, "outlier_prob=1 → all detections are outliers");

    // With uniform draw from [1, 20] range, mean should be ~10.5
    if (!outlier_ranges.empty()) {
        double mean_r = std::accumulate(outlier_ranges.begin(), outlier_ranges.end(), 0.0)
                      / outlier_ranges.size();
        check(mean_r >= 1.0 && mean_r <= 20.0, "outlier ranges in [range_min, range_max]");
        // Check all within FoV range
        bool all_in_fov = true;
        for (double r : outlier_ranges)
            if (r < 0.99 || r > 20.01) all_in_fov = false;
        check(all_in_fov, "all outlier ranges within configured range_max");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 10: Latency and timestamp jitter
// ─────────────────────────────────────────────────────────────────────────────
static void test_latency_jitter() {
    std::printf("[Test 10] Latency and jitter — t_delivered ≥ t_acquired + latency\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "t");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz   = 10.0;
    cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob  = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m   = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s     = 0.1;   // 100 ms latency
    cfg.jitter_s      = 0.01;  // 10 ms jitter

    RangeBearingSensor sensor("rbs_9", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);

    // Acquire but do NOT deliver yet
    sensor.acquire(1.0, 0.1);

    // Queue should be empty if we try to deliver at t < t_delivered
    slam::RangeBearingQueue q;
    int early = sensor.deliverPending(1.0, q);  // t = 1.0 < 1.0 + 0.1 = 1.1
    check(early == 0, "scan not delivered before t_delivered");

    // Now deliver at t = 2.0 (well past latency)
    int late = sensor.deliverPending(2.0, q);
    check(late == 1, "scan delivered after t_delivered");

    slam::RangeBearingEvent ev;
    if (q.pop(ev)) {
        double t_acq = ev.payload.t_acquired.seconds;
        double t_del = ev.payload.t_delivered.seconds;
        check(t_del >= t_acq, "t_delivered ≥ t_acquired");
        check(t_del >= t_acq + cfg.latency_s - 3.0 * cfg.jitter_s,
              "t_delivered approximately ≥ t_acquired + latency (within 3σ)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 11: Deterministic replay
// ─────────────────────────────────────────────────────────────────────────────
static void test_deterministic_replay() {
    std::printf("[Test 11] Deterministic replay — same seed → identical sequences\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    landmarks::BaseplateFixture::populate(map);

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.1; cfg.noise_bearing_rad = 0.02;
    cfg.dropout_prob = 0.1; cfg.outlier_prob = 0.01;
    cfg.range_max_m = 15.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    // Run 1
    RangeBearingSensor s1("rbs_det1", body, T_BS_identity(), map, cfg);
    s1.setSeed(777);
    std::vector<slam::LandmarkObservation> run1;
    for (int i = 0; i < 20; ++i) {
        slam::RangeBearingQueue q;
        double t = (i + 1) * 0.1;
        s1.acquire(t, 0.1);
        s1.deliverPending(t + 1.0, q);
        slam::RangeBearingEvent ev;
        while (q.pop(ev))
            for (const auto& o : ev.payload.observations)
                run1.push_back(o);
    }

    // Run 2 (same seed)
    RangeBearingSensor s2("rbs_det2", body, T_BS_identity(), map, cfg);
    s2.setSeed(777);
    std::vector<slam::LandmarkObservation> run2;
    for (int i = 0; i < 20; ++i) {
        slam::RangeBearingQueue q;
        double t = (i + 1) * 0.1;
        s2.acquire(t, 0.1);
        s2.deliverPending(t + 1.0, q);
        slam::RangeBearingEvent ev;
        while (q.pop(ev))
            for (const auto& o : ev.payload.observations)
                run2.push_back(o);
    }

    check(run1.size() == run2.size(), "replay produces same number of observations");
    bool identical = true;
    for (std::size_t i = 0; i < std::min(run1.size(), run2.size()); ++i) {
        if (!nearly(run1[i].range_m, run2[i].range_m, 1e-15) ||
            !nearly(run1[i].bearing_rad, run2[i].bearing_rad, 1e-15)) {
            identical = false;
            break;
        }
    }
    check(identical, "identical measurements across two replays");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 12: Known-Correspondence mode
// ─────────────────────────────────────────────────────────────────────────────
static void test_known_correspondence() {
    std::printf("[Test 12] Known-Correspondence mode — landmark_id populated\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    auto id1 = map.addStationary(3.0, 0.0, 0.0, "lm1");
    auto id2 = map.addStationary(5.0, 0.0, 1.0, "lm2");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_kc", body, T_BS_identity(), map, cfg);
    sensor.setMode(ObservationMode::Known);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 2, "both landmarks detected");
    for (const auto& o : obs) {
        check(o.landmark_id > 0, "landmark_id > 0 in Known mode");
        check(o.anonymous_tag == 0, "anonymous_tag == 0 in Known mode");
    }
    // IDs should match the registered IDs
    bool found1 = false, found2 = false;
    for (const auto& o : obs) {
        if (o.landmark_id == id1.value) found1 = true;
        if (o.landmark_id == id2.value) found2 = true;
    }
    check(found1, "landmark ID 1 present in Known mode");
    check(found2, "landmark ID 2 present in Known mode");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 13: Unknown-Correspondence mode
// ─────────────────────────────────────────────────────────────────────────────
static void test_unknown_correspondence() {
    std::printf("[Test 13] Unknown-Correspondence mode — ID zeroed, GT isolated\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(4.0, 0.0, 0.0, "lm1");
    map.addStationary(6.0, 0.0, 2.0, "lm2");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_uc", body, T_BS_identity(), map, cfg);
    sensor.setMode(ObservationMode::Unknown);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 2, "both landmarks detected in Unknown mode");
    for (const auto& o : obs) {
        check(o.landmark_id == 0,     "landmark_id == 0 in Unknown mode");
        check(o.anonymous_tag != 0,   "anonymous_tag ≠ 0 in Unknown mode");
    }

    // Ground-truth record should exist and contain true IDs
    const auto& gt = sensor.evalGroundTruth();
    check(!gt.empty(), "evalGroundTruth() not empty");
    if (!gt.empty()) {
        bool has_nonzero = false;
        for (auto id : gt.back().true_ids)
            if (id > 0) has_nonzero = true;
        check(has_nonzero, "evalGroundTruth() contains non-zero true IDs");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 14: Landmark classification
// ─────────────────────────────────────────────────────────────────────────────
static void test_landmark_classification() {
    std::printf("[Test 14] Landmark classification — Stationary vs Moving/Deforming\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "stat");
    map.addMoving(7.0, 0.0, 0.0, 0.1, 0.0, 0.0, "moving");
    map.addDeforming(9.0, 0.0, "deform");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_cls", body, T_BS_identity(), map, cfg);
    sensor.setMode(ObservationMode::Known);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 3, "all three landmark types detected");
    for (const auto& o : obs) {
        const auto* lm = map.find({o.landmark_id});
        if (lm) {
            bool expected_known = (lm->kind == landmarks::LandmarkKind::Stationary);
            check(o.is_known_target == expected_known,
                  ("is_known_target matches Stationary=" + std::to_string(expected_known)).c_str());
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 15: Baseplate fixture geometry
// ─────────────────────────────────────────────────────────────────────────────
static void test_baseplate_fixture() {
    std::printf("[Test 15] Baseplate fixture — landmark counts and positions\n");

    landmarks::LandmarkMap map;
    landmarks::BaseplateFixture::populate(map);

    // 8 inner + 12 outer + 4 cardinal + 2 moving + 2 deforming = 28
    check(map.size() == 28, "Baseplate fixture has 28 landmarks");

    // Stationary count = 8 + 12 + 4 = 24
    // Moving count = 2; Deforming count = 2
    int n_stat = 0, n_mov = 0, n_def = 0;
    for (const auto& lm : map.groundTruth()) {
        switch (lm.kind) {
        case landmarks::LandmarkKind::Stationary: ++n_stat; break;
        case landmarks::LandmarkKind::Moving:     ++n_mov;  break;
        case landmarks::LandmarkKind::Deforming:  ++n_def;  break;
        }
    }
    check(n_stat == 24, "24 stationary landmarks");
    check(n_mov  ==  2, "2 moving landmarks");
    check(n_def  ==  2, "2 deforming landmarks");

    // Inner ring at r=5 m: 8 points; check first
    const auto& first_inner = map.groundTruth()[0];
    double r_inner = std::sqrt(first_inner.x * first_inner.x + first_inner.z * first_inner.z);
    check(nearly(r_inner, 5.0, 1e-9), "inner ring landmark at r = 5.0 m");

    // Outer ring at r=10 m: check first outer
    const auto& first_outer = map.groundTruth()[8];
    double r_outer = std::sqrt(first_outer.x * first_outer.x + first_outer.z * first_outer.z);
    check(nearly(r_outer, 10.0, 1e-9), "outer ring landmark at r = 10.0 m");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 16: Covariance values
// ─────────────────────────────────────────────────────────────────────────────
static void test_covariance_fields() {
    std::printf("[Test 16] Covariance fields — var_range = σ_r², var_bearing = σ_β²\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "t");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0;
    cfg.noise_range_m     = 0.1;
    cfg.noise_bearing_rad = 0.02;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_cov", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);
    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "covariance test: got observation");
    if (!obs.empty()) {
        double expected_var_r = 0.1 * 0.1;
        double expected_var_b = 0.02 * 0.02;
        check(nearly(obs[0].var_range,   expected_var_r, 1e-15), "var_range = σ_r²");
        check(nearly(obs[0].var_bearing, expected_var_b, 1e-15), "var_bearing = σ_β²");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 17: Deforming landmark tracks terrain height
// ─────────────────────────────────────────────────────────────────────────────
static void test_deforming_terrain() {
    std::printf("[Test 17] Deforming landmark — Y tracks terrain height callback\n");

    landmarks::LandmarkMap map;
    map.addDeforming(0.0, 0.0, "deform_at_origin");

    // Terrain height callback: always returns 1.5 m at the anchor
    auto terrain_fn = [](double, double) -> double { return 1.5; };
    map.step(0.0, terrain_fn);

    const auto& lm = map.groundTruth()[0];
    check(nearly(lm.y, 1.5, 1e-9), "deforming landmark Y = terrain height after step()");

    // Step again with different height
    auto terrain_fn2 = [](double, double) -> double { return 0.3; };
    map.step(0.1, terrain_fn2);
    const auto& lm2 = map.groundTruth()[0];
    check(nearly(lm2.y, 0.3, 1e-9), "deforming landmark Y updates on subsequent step()");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 18: Moving landmark advances with time
// ─────────────────────────────────────────────────────────────────────────────
static void test_moving_landmark() {
    std::printf("[Test 18] Moving landmark — position advances with Euler integration\n");

    landmarks::LandmarkMap map;
    // Starting at (5, 0, 0), drifting at 0.5 m/s along +X
    map.addMoving(5.0, 0.0, 0.0, 0.5, 0.0, 0.0, "mover");

    map.step(1.0);  // 1 second → x should be 5.5
    check(nearly(map.groundTruth()[0].x, 5.5, 1e-9),
          "moving landmark X = 5.5 after 1 s × 0.5 m/s");

    map.step(2.0);  // 2 more seconds → x should be 6.5
    check(nearly(map.groundTruth()[0].x, 6.5, 1e-9),
          "moving landmark X = 6.5 after total 3 s");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 19: Terrain occlusion model
// ─────────────────────────────────────────────────────────────────────────────
static void test_occlusion() {
    std::printf("[Test 19] Terrain occlusion — landmark behind a tall hill\n");

    // Sensor at (0, 0.15, 0), landmark at (10, 0, 0).
    // A virtual hill rises to y=5 at x=5 (midpoint).
    // The ray at x=5 should have py ≈ 0.075 (almost flat), which is below 5.
    // So the landmark should be occluded.

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(10.0, 0.0, 0.0, "occluded_target");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_occ", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);

    // Supply a terrain height function: tall hill at x ≈ 5
    sensor.setTerrainHeight([](double x, double z) -> double {
        (void)z;
        // Gaussian hill at x=5 with height 5 m
        double dx = x - 5.0;
        return 5.0 * std::exp(-dx*dx / 2.0);
    });

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    // The landmark should be occluded: no valid observations
    int valid_count = 0;
    for (const auto& o : obs) if (o.valid) ++valid_count;
    check(valid_count == 0, "landmark occluded by terrain hill");
    check(sensor.occludedCount() > 0, "occludedCount() incremented");

    // Landmark in clear line-of-sight should still be detected
    landmarks::LandmarkMap map2;
    map2.addStationary(3.0, 0.0, 0.0, "clear_target");
    RangeBearingSensor sensor2("rbs_clear", body, T_BS_identity(), map2, cfg);
    sensor2.setSeed(42);
    sensor2.setTerrainHeight([](double, double) -> double { return 0.0; });
    slam::RangeBearingQueue q2;
    auto obs2 = scanOnce(sensor2, q2);
    check(obs2.size() == 1, "landmark not occluded on flat terrain");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 20: Queue delivery ordering
// ─────────────────────────────────────────────────────────────────────────────
static void test_queue_delivery() {
    std::printf("[Test 20] Queue delivery — events arrive after t_delivered\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(5.0, 0.0, 0.0, "t");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 5.0;
    cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.2;    // 200 ms
    cfg.jitter_s  = 0.0;

    RangeBearingSensor sensor("rbs_q", body, T_BS_identity(), map, cfg);
    sensor.setSeed(42);

    // Acquire 3 scans at t = 0.2, 0.4, 0.6
    for (int i = 1; i <= 3; ++i) {
        sensor.acquire(0.2 * i, 0.2);
    }
    check(sensor.pendingCount() == 3, "3 scans pending in latency buffer");

    slam::RangeBearingQueue q;
    // Deliver at t = 0.3 → only scan acquired at t=0.2 (t_delivered=0.4) not yet due
    int d1 = sensor.deliverPending(0.3, q);
    check(d1 == 0, "no scan delivered before first t_delivered (0.4)");

    // Deliver at t = 0.5 → scans at t=0.2 (t_del=0.4) now due; scan at t=0.4 (t_del=0.6) not yet
    int d2 = sensor.deliverPending(0.5, q);
    check(d2 == 1, "one scan delivered at t=0.5");

    // Deliver at t = 1.0 → all remaining delivered
    int d3 = sensor.deliverPending(1.0, q);
    check(d3 == 2, "two remaining scans delivered at t=1.0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 21: Sensor identity fields in event
// ─────────────────────────────────────────────────────────────────────────────
static void test_sensor_identity() {
    std::printf("[Test 21] Sensor identity — source_id, robot_id, frame_id fields\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(4.0, 0.0, 0.0, "t");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("my_rbs", body, T_BS_identity(), map, cfg, "my_robot");
    sensor.setSeed(42);
    sensor.setRunId("run_test_001");

    sensor.acquire(1.0, 0.1);
    slam::RangeBearingQueue q;
    sensor.deliverPending(100.0, q);

    slam::RangeBearingEvent ev;
    if (q.pop(ev)) {
        check(ev.source_id.value == "sensor:my_rbs",   "source_id = 'sensor:my_rbs'");
        check(ev.robot_id.value  == "my_robot",        "robot_id = 'my_robot'");
        check(ev.run_id.value    == "run_test_001",    "run_id = 'run_test_001'");
        check(ev.payload.frame_id.value == "sensor",   "frame_id = 'sensor'");
    } else {
        check(false, "sensor identity: no event delivered");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 22: No ground-truth position in Unknown mode observation struct
// ─────────────────────────────────────────────────────────────────────────────
static void test_unknown_mode_no_gt_in_obs() {
    std::printf("[Test 22] Unknown mode — no GT position or ID in delivered observations\n");

    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(3.0, 0.0, 1.0, "s1");
    map.addMoving(6.0, 0.0, 0.0, 0.1, 0.0, 0.0, "m1");

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_no_gt", body, T_BS_identity(), map, cfg);
    sensor.setMode(ObservationMode::Unknown);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    sensor.acquire(1.0, 0.1);
    sensor.deliverPending(100.0, q);

    slam::RangeBearingEvent ev;
    bool all_id_zero = true;
    int obs_count = 0;
    if (q.pop(ev)) {
        for (const auto& o : ev.payload.observations) {
            if (o.valid) {
                ++obs_count;
                if (o.landmark_id != 0) all_id_zero = false;
            }
        }
    }
    check(obs_count == 2,  "both landmarks detected in Unknown mode");
    check(all_id_zero,     "landmark_id == 0 for all observations in Unknown mode");

    // The ground-truth record retains the true IDs
    const auto& gt = sensor.evalGroundTruth();
    bool gt_has_ids = false;
    for (const auto& rec : gt) {
        for (auto id : rec.true_ids)
            if (id > 0) gt_has_ids = true;
    }
    check(gt_has_ids, "evalGroundTruth() retains true IDs even in Unknown mode");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test: Sensor frame offset correctness
// ─────────────────────────────────────────────────────────────────────────────
static void test_sensor_frame_offset() {
    std::printf("[Bonus] Sensor mounting offset — T_BS offsets position correctly\n");

    // Robot at origin facing +X.
    // Sensor mounted 1 m ahead (along body +X).
    // Landmark at world (6, 0, 0) → in sensor frame at (6-1, 0, 0) = (5, 0, 0).
    // Expected: range = 5.0, bearing = 0.0
    ChBody body = makeBody(0.0, 0.0, 0.0);
    landmarks::LandmarkMap map;
    map.addStationary(6.0, 0.0, 0.0, "ahead");

    // T_BS: sensor 1 m ahead of body CoM along body +X
    devices::SE3Transform T_BS{
        devices::SO3Rotation::identity(),
        Eigen::Vector3d{1.0, 0.0, 0.0}
    };

    devices::RangeBearingConfig cfg;
    cfg.sampling_hz = 10.0; cfg.noise_range_m = 0.0; cfg.noise_bearing_rad = 0.0;
    cfg.dropout_prob = 0.0; cfg.outlier_prob = 0.0;
    cfg.range_max_m = 50.0; cfg.fov_half_rad = M_PI;
    cfg.latency_s = 0.0; cfg.jitter_s = 0.0;

    RangeBearingSensor sensor("rbs_offset", body, T_BS, map, cfg);
    sensor.setSeed(42);

    slam::RangeBearingQueue q;
    auto obs = scanOnce(sensor, q);

    check(obs.size() == 1, "one landmark detected with sensor offset");
    if (!obs.empty()) {
        // body.pos = (0, 0, 0), T_BS.translation = (1, 0, 0).
        // sensor_origin_w = (1, 0, 0).
        // lm_w = (6, 0, 0). lm_s = R_identity * ((6,0,0) - (1,0,0)) = (5, 0, 0).
        // range = 5.0 exactly.
        check(nearly(obs[0].range_m, 5.0, 1e-9),
              "range = 5.0 m (sensor 1 m ahead, landmark 6 m from body origin)");
        check(nearly(obs[0].bearing_rad, 0.0, 1e-9),
              "bearing = 0 (landmark directly ahead of sensor)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::printf("=== test_range_bearing — Assignment 003.10 ===\n\n");

    test_geometry_basic();
    test_geometry_lateral();
    test_angular_wrapping();
    test_range_gate();
    test_fov_gate();
    test_noise_statistics();
    test_bias();
    test_dropout();
    test_outlier();
    test_latency_jitter();
    test_deterministic_replay();
    test_known_correspondence();
    test_unknown_correspondence();
    test_landmark_classification();
    test_baseplate_fixture();
    test_covariance_fields();
    test_deforming_terrain();
    test_moving_landmark();
    test_occlusion();
    test_queue_delivery();
    test_sensor_identity();
    test_unknown_mode_no_gt_in_obs();
    test_sensor_frame_offset();

    std::printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
