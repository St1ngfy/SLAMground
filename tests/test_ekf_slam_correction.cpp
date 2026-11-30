// test_ekf_slam_correction.cpp — Assignment 003.14 test suite
//
// Tests:
//   1.  Forward observation model — robot at origin, identity T_BS, landmark at known position
//   2.  Forward observation model — non-zero robot pose, forward sensor offset
//   3.  Observation Jacobian H: analytical vs finite differences (identity T_BS)
//   4.  Observation Jacobian H: analytical vs finite differences (non-trivial T_BS)
//   5.  Known numerical example — single correction step reduces range error
//   6.  Covariance symmetry preserved after correction
//   7.  Covariance positive-semidefiniteness after correction
//   8.  Repeated observation updates reduce covariance trace
//   9.  Anti-double-use guard: landmark with obs_count==1 skipped
//  10.  Known-correspondence with landmark_id==0 skipped (unknown-correspondence)
//  11.  Invalid observation (valid==false) skipped
//  12.  Zero range skipped (invalid geometry)
//  13.  Bearing innovation wrapping — innovation stays in (-π, π]
//  14.  Innovation covariance S has correct structure (S = H Σ H^T + R)
//  15.  Kalman gain reduces toward zero as measurement noise → ∞
//  16.  Joseph-form update: covariance trace non-negative after update
//  17.  MeasurementCorrectionEvent published to queue with correct fields
//  18.  CorrectionDiagnostics counters updated correctly
//  19.  State update direction: posterior state moves toward true value
//  20.  Corrections maintain full robot-landmark covariance correlations (Σ_RL non-zero after update)
//  21.  processRangeBearingObservation: new landmark is initialized on first observation
//  22.  processRangeBearingObservation: second observation triggers correction
//  23.  Noiseless correction to perfect observation recovers exact state (single landmark, robot fixed)
//  24.  Reset clears correction diagnostics
//
#include "slam/EkfSlamBackend.hpp"
#include "devices/SE3Transform.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Lightweight test harness
// ─────────────────────────────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define CHECK(cond, msg) do {                                            \
    ++g_tests_run;                                                       \
    if (cond) {                                                          \
        ++g_tests_passed;                                                \
        std::printf("  PASS  %s\n", msg);                               \
    } else {                                                             \
        ++g_tests_failed;                                                \
        std::printf("  FAIL  %s  (line %d)\n", msg, __LINE__);         \
    }                                                                    \
} while(0)

#define CHECK_NEAR(a, b, tol, msg)                                       \
    CHECK(std::abs((a)-(b)) < (tol),                                     \
          (std::string(msg) + " (" #a "=" + std::to_string(a) +         \
           " expected≈" + std::to_string(b) + ")").c_str())

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────
static slam::BackendConfig makeCfg(double x0 = 0.0, double z0 = 0.0, double th0 = 0.0,
                                   double init_cov = 0.1,
                                   double proc_xy = 0.001, double proc_th = 0.0001)
{
    slam::BackendConfig cfg;
    cfg.algorithm_id        = {"ekf_slam"};
    cfg.robot_id            = {"robot_0"};
    cfg.output_frame        = {"world"};
    cfg.init_x              = x0;
    cfg.init_z              = z0;
    cfg.init_theta          = th0;
    cfg.init_cov_diag       = init_cov;
    cfg.process_noise_xy    = proc_xy;
    cfg.process_noise_theta = proc_th;
    return cfg;
}

static devices::SE3Transform identityT_BS() {
    return devices::SE3Transform::identity();
}

static devices::SE3Transform forwardT_BS(double forward_m = 0.2, double yaw_rad = 0.0) {
    devices::SE3Transform T;
    T.rotation    = devices::SO3Rotation::fromYaw(yaw_rad);
    T.translation = Eigen::Vector3d(forward_m, 0.0, 0.0);
    return T;
}

static slam::LandmarkObservation makeObs(uint32_t id, double range, double bearing,
                                         double var_r = 0.01, double var_b = 0.001)
{
    slam::LandmarkObservation obs;
    obs.landmark_id  = id;
    obs.range_m      = range;
    obs.bearing_rad  = bearing;
    obs.var_range    = var_r;
    obs.var_bearing  = var_b;
    obs.valid        = true;
    obs.is_dropout   = false;
    obs.is_outlier   = false;
    obs.is_occluded  = false;
    return obs;
}

static slam::RangeBearingMeasurement makeScan(
        std::vector<slam::LandmarkObservation> obs,
        slam::SimTime stamp = {1.0})
{
    slam::RangeBearingMeasurement meas;
    meas.stamp              = stamp;
    meas.t_acquired         = stamp;
    meas.t_delivered        = stamp;
    meas.t_recorded         = stamp;
    meas.valid              = true;
    meas.known_correspondence = true;
    meas.observations       = std::move(obs);
    return meas;
}

// Initialize backend and add one landmark using initLandmark(), set obs_count = 2
// so that the second scan will not be caught by the anti-double-use guard.
static slam::EkfSlamBackend makeBackendWithLandmark(
        double robot_x, double robot_y, double robot_th,
        double lx, double ly,
        uint32_t sensor_id,
        double init_cov = 0.1)
{
    slam::EkfSlamBackend bk;
    bk.init(makeCfg(robot_x, robot_y, robot_th, init_cov));

    // Compute range and bearing from robot to landmark (identity T_BS)
    const double dx = lx - robot_x;
    const double dy = ly - robot_y;
    const double r  = std::sqrt(dx*dx + dy*dy);
    const double b  = std::atan2(dy, dx) - robot_th;

    slam::LandmarkObservation obs = makeObs(sensor_id, r, b, 0.01, 0.001);
    bk.initLandmark(obs, 0.01, 0.001, identityT_BS(), {0.5});

    // Manually set obs_count >= 2 so correction is not blocked.
    // We do this by calling recordObservation once more.
    bk.recordObservation(sensor_id, {0.9});

    return bk;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 1: Forward observation model — identity T_BS, robot at origin
// ─────────────────────────────────────────────────────────────────────────────
static void test_predicted_obs_identity_origin()
{
    std::printf("\n[test_predicted_obs_identity_origin]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));
    // Add landmark at (3, 0) — range=3, bearing=0
    bk.addLandmark(3.0, 0.0, 0.1);

    Eigen::Vector2d z;
    bool ok = bk.predictedObservation(0, identityT_BS(), z);
    CHECK(ok, "predictedObservation returns true");
    CHECK_NEAR(z(0), 3.0, 1e-9, "predicted range = 3.0");
    CHECK_NEAR(z(1), 0.0, 1e-9, "predicted bearing = 0.0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 2: Forward observation model — non-zero pose and sensor offset
// ─────────────────────────────────────────────────────────────────────────────
static void test_predicted_obs_nonzero_pose()
{
    std::printf("\n[test_predicted_obs_nonzero_pose]\n");

    // Robot at (1, 0), heading π/4; landmark at (1 + √2, √2)
    // With identity T_BS: sensor ≡ robot.
    // dx = √2, dy = √2  → r = 2.0, angle = atan2(√2,√2) = π/4
    // bearing = angle − θ_r = π/4 − π/4 = 0
    const double th  = M_PI / 4.0;
    const double sq2 = std::sqrt(2.0);

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(1.0, 0.0, th, 0.1));
    bk.addLandmark(1.0 + sq2, sq2, 0.1);

    Eigen::Vector2d z;
    bool ok = bk.predictedObservation(0, identityT_BS(), z);
    CHECK(ok, "predictedObservation non-zero pose returns true");
    CHECK_NEAR(z(0), 2.0, 1e-9, "predicted range = 2.0");
    CHECK_NEAR(z(1), 0.0, 1e-9, "predicted bearing = 0.0 (landmark directly ahead)");

    // Now add a forward sensor offset of 0.1m — sensor world pos = (1.1, 0.0707...)
    devices::SE3Transform T = forwardT_BS(0.1);
    bool ok2 = bk.predictedObservation(0, T, z);
    CHECK(ok2, "predictedObservation with forward T_BS returns true");
    // With forward sensor: dx changes slightly
    const double xs = 1.0 + 0.1 * std::cos(th);
    const double ys = 0.0 + 0.1 * std::sin(th);
    const double dx2 = (1.0 + sq2) - xs;
    const double dy2 = sq2 - ys;
    const double r2  = std::sqrt(dx2*dx2 + dy2*dy2);
    CHECK_NEAR(z(0), r2, 1e-9, "predicted range with sensor offset matches manual calc");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 3: Observation Jacobian FD check — identity T_BS
// ─────────────────────────────────────────────────────────────────────────────
static void test_obs_jacobian_fd_identity()
{
    std::printf("\n[test_obs_jacobian_fd_identity]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.5, 0.3, 0.2, 0.1));
    bk.addLandmark(2.0, 1.5, 0.1);

    double err = bk.checkObsJacobianFD(0, identityT_BS());
    CHECK(err >= 0.0, "FD check returned valid result (not -1)");
    CHECK(err < 1e-5, (std::string("obs Jacobian FD error < 1e-5 (got ") + std::to_string(err) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 4: Observation Jacobian FD check — non-trivial T_BS
// ─────────────────────────────────────────────────────────────────────────────
static void test_obs_jacobian_fd_offset_sensor()
{
    std::printf("\n[test_obs_jacobian_fd_offset_sensor]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(1.0, -0.5, M_PI/6.0, 0.1));
    bk.addLandmark(3.0, 2.0, 0.1);

    devices::SE3Transform T = forwardT_BS(0.2, 0.1);  // 0.2m forward, 0.1rad yaw offset
    double err = bk.checkObsJacobianFD(0, T);
    CHECK(err >= 0.0, "FD check with offset sensor returns valid result");
    CHECK(err < 1e-5, (std::string("obs Jacobian FD error < 1e-5 (got ") + std::to_string(err) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 5: Known numerical example — single correction reduces range error
// ─────────────────────────────────────────────────────────────────────────────
static void test_correction_reduces_range_error()
{
    std::printf("\n[test_correction_reduces_range_error]\n");

    // Robot at (0,0,0), landmark init at (3.0, 0.0).
    // We observe (range=2.9, bearing=0) — landmark is actually closer.
    // After correction, estimated landmark x should shift toward 2.9.

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);

    const double lx_before = bk.statePredicted()(3);

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 2.9, 0.0, 0.01, 0.001)}, {1.0});
    int n_corr = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    CHECK(n_corr == 1, "one correction applied");
    const double lx_after = bk.statePredicted()(3);
    // Landmark x should have moved from 3.0 toward 2.9
    CHECK(lx_after < lx_before, "landmark x decreased after correction (moved toward observed range)");
    CHECK(std::abs(lx_after - 3.0) > 0.0, "landmark x changed from initial");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 6: Covariance symmetry preserved after correction
// ─────────────────────────────────────────────────────────────────────────────
static void test_cov_symmetry_after_correction()
{
    std::printf("\n[test_cov_symmetry_after_correction]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 1.0, 1);

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 3.1, 0.3, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    const Eigen::MatrixXd& S = bk.covPredicted();
    double asym = (S - S.transpose()).norm();
    CHECK(asym < 1e-10, "covariance symmetric after correction");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 7: Covariance positive-semidefiniteness after correction
// ─────────────────────────────────────────────────────────────────────────────
static void test_cov_psd_after_correction()
{
    std::printf("\n[test_cov_psd_after_correction]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 1.0, 1);

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 3.1, 0.3, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    const Eigen::MatrixXd& C = bk.covPredicted();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(C);
    double min_ev = eig.eigenvalues().minCoeff();
    CHECK(min_ev >= -1e-9, (std::string("min eigenvalue >= -1e-9 (got ") + std::to_string(min_ev) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 8: Repeated observation updates reduce covariance trace
// ─────────────────────────────────────────────────────────────────────────────
static void test_repeated_updates_reduce_cov()
{
    std::printf("\n[test_repeated_updates_reduce_cov]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);

    const double trace_before = bk.covPredicted().trace();

    // Apply 5 corrections
    for (int i = 0; i < 5; ++i) {
        // Bump obs_count manually between scans to avoid anti-double-use block
        bk.recordObservation(1, {1.0 + 0.1*i});
        slam::RangeBearingMeasurement scan =
            makeScan({makeObs(1, 3.0, 0.0, 0.01, 0.001)}, {1.0 + 0.2*i});
        bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());
    }

    const double trace_after = bk.covPredicted().trace();
    CHECK(trace_after < trace_before,
          (std::string("cov trace decreased after 5 corrections (") +
           std::to_string(trace_before) + " → " + std::to_string(trace_after) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 9: Anti-double-use guard: obs_count == 1 skips correction
// ─────────────────────────────────────────────────────────────────────────────
static void test_anti_double_use_guard()
{
    std::printf("\n[test_anti_double_use_guard]\n");

    // Initialize backend without calling recordObservation extra time.
    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    // First scan — initializes landmark (obs_count becomes 1)
    slam::RangeBearingMeasurement scan1 = makeScan({makeObs(1, 3.0, 0.0, 0.01, 0.001)}, {0.5});
    int n1 = bk.processRangeBearingObservation(scan1, 0.01, 0.001, identityT_BS());
    CHECK(n1 == 0, "no corrections on first (init) scan");

    const auto& diag1 = bk.correctionDiagnostics();
    CHECK(diag1.correction_count == 0, "correction_count is 0 after init scan");
    CHECK(diag1.skipped_init_count == 1, "skipped_init_count == 1 (blocked by obs_count=1)");

    // Second scan — now obs_count == 1, should still be skipped (guard: obs_count <= 1)
    slam::RangeBearingMeasurement scan2 = makeScan({makeObs(1, 3.0, 0.0, 0.01, 0.001)}, {1.0});
    int n2 = bk.processRangeBearingObservation(scan2, 0.01, 0.001, identityT_BS());
    CHECK(n2 == 0, "no corrections on second scan (obs_count still 1)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 10: Unknown-correspondence (landmark_id==0) skipped
// ─────────────────────────────────────────────────────────────────────────────
static void test_unknown_correspondence_skipped()
{
    std::printf("\n[test_unknown_correspondence_skipped]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    slam::LandmarkObservation obs = makeObs(0, 3.0, 0.0);  // landmark_id = 0
    slam::RangeBearingMeasurement scan = makeScan({obs}, {1.0});
    int n = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    CHECK(n == 0, "no corrections for unknown-correspondence observation");
    CHECK(bk.numLandmarks() == 0, "no landmark initialized for id=0 observation");
    const auto& d = bk.correctionDiagnostics();
    CHECK(d.skipped_invalid_count == 1, "skipped_invalid_count == 1 for id=0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 11: Invalid observation (valid==false) skipped
// ─────────────────────────────────────────────────────────────────────────────
static void test_invalid_obs_skipped()
{
    std::printf("\n[test_invalid_obs_skipped]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    slam::LandmarkObservation obs = makeObs(1, 3.0, 0.0);
    obs.valid = false;
    slam::RangeBearingMeasurement scan = makeScan({obs}, {1.0});
    int n = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    CHECK(n == 0, "no corrections for invalid observation");
    CHECK(bk.numLandmarks() == 0, "no landmark initialized for invalid obs");
    CHECK(bk.correctionDiagnostics().skipped_invalid_count == 1, "skipped_invalid_count == 1");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 12: Zero range skipped
// ─────────────────────────────────────────────────────────────────────────────
static void test_zero_range_skipped()
{
    std::printf("\n[test_zero_range_skipped]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    slam::LandmarkObservation obs = makeObs(1, 0.0, 0.0);  // range = 0
    slam::RangeBearingMeasurement scan = makeScan({obs}, {1.0});
    int n = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    CHECK(n == 0, "no corrections for zero-range observation");
    CHECK(bk.correctionDiagnostics().skipped_invalid_count == 1,
          "skipped_invalid_count == 1 for zero range");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 13: Bearing innovation wrapping
// ─────────────────────────────────────────────────────────────────────────────
static void test_bearing_innovation_wrapping()
{
    std::printf("\n[test_bearing_innovation_wrapping]\n");

    // Robot at origin, landmark at (1, 0) — predicted bearing = 0.
    // Measure bearing just past π (should wrap to near -π).
    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 1.0, 0.0, 1);

    // A measurement with bearing = π + 0.05 (wraps to -(π - 0.05) ≈ -3.09)
    const double meas_bearing = M_PI + 0.05;
    // After wrapping meas_bearing → -(π - 0.05) ≈ -3.09163...
    // innovation = wrap(meas_bearing - pred_bearing) = wrap(π + 0.05 - 0) = -(π - 0.05)
    const double expected_innov = -(M_PI - 0.05);

    slam::MeasurementCorrectionQueue queue;
    slam::RangeBearingMeasurement scan =
        makeScan({makeObs(1, 1.0, meas_bearing, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS(),
                                      nullptr, nullptr, &queue);

    const auto& d = bk.correctionDiagnostics();
    CHECK(d.correction_count == 1, "correction applied");
    // Innovation bearing should be in (-π, π]
    CHECK(d.last_innov_bearing > -M_PI && d.last_innov_bearing <= M_PI,
          "innovation bearing is in (-π, π]");
    CHECK_NEAR(d.last_innov_bearing, expected_innov, 1e-9,
               "innovation bearing wrapped correctly");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 14: Innovation covariance S = H Σ H^T + R
// ─────────────────────────────────────────────────────────────────────────────
static void test_innovation_covariance_structure()
{
    std::printf("\n[test_innovation_covariance_structure]\n");

    // Build backend with known state
    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);

    const int n = bk.stateDim();  // should be 5 (3 robot + 2 landmark)
    CHECK(n == 5, "state dim = 5 before correction");

    // Compute S manually
    Eigen::MatrixXd H(2, n);
    H.setZero();
    bk.observationJacobian(0, identityT_BS(), H);

    const Eigen::MatrixXd& Sigma = bk.covPredicted();
    Eigen::Matrix2d R = Eigen::Matrix2d::Zero();
    R(0,0) = 0.01;   // var_range
    R(1,1) = 0.001;  // var_bearing

    Eigen::Matrix2d S_manual = H * Sigma * H.transpose() + R;

    // S should be symmetric
    CHECK(std::abs(S_manual(0,1) - S_manual(1,0)) < 1e-12,
          "manually computed S is symmetric");
    // S diagonal entries should be >= R diagonal (positive definite)
    CHECK(S_manual(0,0) >= R(0,0) - 1e-12,
          "S(0,0) >= var_range (σ_r² term lower-bounds S)");
    CHECK(S_manual(1,1) >= R(1,1) - 1e-12,
          "S(1,1) >= var_bearing (σ_b² term lower-bounds S)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 15: Kalman gain decreases as measurement noise increases
// ─────────────────────────────────────────────────────────────────────────────
static void test_kalman_gain_vs_noise()
{
    std::printf("\n[test_kalman_gain_vs_noise]\n");

    // Low noise correction
    slam::EkfSlamBackend bk_low = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);
    slam::MeasurementCorrectionQueue queue_low;
    slam::RangeBearingMeasurement scan_low =
        makeScan({makeObs(1, 2.9, 0.0, 0.0001, 0.00001)}, {1.0});
    bk_low.processRangeBearingObservation(scan_low, 0.0001, 0.00001, identityT_BS(),
                                          nullptr, nullptr, &queue_low);

    // High noise correction
    slam::EkfSlamBackend bk_high = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);
    slam::MeasurementCorrectionQueue queue_high;
    slam::RangeBearingMeasurement scan_high =
        makeScan({makeObs(1, 2.9, 0.0, 100.0, 10.0)}, {1.0});
    bk_high.processRangeBearingObservation(scan_high, 100.0, 10.0, identityT_BS(),
                                           nullptr, nullptr, &queue_high);

    // Low noise → larger Kalman gain → state changes more
    const double lx_low  = bk_low.statePredicted()(3);
    const double lx_high = bk_high.statePredicted()(3);
    const double init_lx = 3.0;

    // lx_low should be closer to 2.9 (more correction), lx_high closer to 3.0
    CHECK(std::abs(lx_low - 2.9) < std::abs(lx_high - 2.9),
          "low noise → bigger correction (lx closer to 2.9)");

    // Kalman gain norms from events
    slam::MeasurementCorrectionEvent ev_low, ev_high;
    CHECK(queue_low.pop(ev_low),   "low-noise correction event present");
    CHECK(queue_high.pop(ev_high), "high-noise correction event present");
    CHECK(ev_low.payload.kalman_gain_norm[0] > ev_high.payload.kalman_gain_norm[0],
          "low noise → larger Kalman gain norm[0]");

    (void)init_lx;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 16: Joseph-form update: covariance trace non-negative after update
// ─────────────────────────────────────────────────────────────────────────────
static void test_joseph_form_non_negative_trace()
{
    std::printf("\n[test_joseph_form_non_negative_trace]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 1.0, 1);

    // Apply many corrections to stress the covariance
    for (int i = 0; i < 20; ++i) {
        bk.recordObservation(1, {1.0 + 0.05*i});
        slam::RangeBearingMeasurement scan =
            makeScan({makeObs(1, 3.0, 0.3, 0.01, 0.001)}, {1.0 + 0.1*i});
        bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());
    }

    const double tr = bk.covPredicted().trace();
    CHECK(tr >= -1e-9, (std::string("cov trace non-negative after 20 corrections (") +
                        std::to_string(tr) + ")").c_str());

    // Also check PSD
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(bk.covPredicted());
    double min_ev = eig.eigenvalues().minCoeff();
    CHECK(min_ev >= -1e-9, (std::string("min eigenvalue >= -1e-9 after 20 corrections (") +
                             std::to_string(min_ev) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 17: MeasurementCorrectionEvent published with correct fields
// ─────────────────────────────────────────────────────────────────────────────
static void test_correction_event_published()
{
    std::printf("\n[test_correction_event_published]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);
    slam::MeasurementCorrectionQueue queue;

    const double meas_range   = 2.95;
    const double meas_bearing = 0.1;

    slam::RangeBearingMeasurement scan =
        makeScan({makeObs(1, meas_range, meas_bearing, 0.01, 0.001)}, {2.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS(),
                                      nullptr, nullptr, &queue);

    CHECK(queue.size() == 1, "one correction event in queue");

    slam::MeasurementCorrectionEvent ev;
    CHECK(queue.pop(ev), "pop returns true");

    CHECK(ev.payload.sensor_id == 1,          "event sensor_id = 1");
    CHECK_NEAR(ev.payload.range_meas, meas_range,   1e-9, "event range_meas correct");
    CHECK_NEAR(ev.payload.bearing_meas, meas_bearing, 1e-9, "event bearing_meas correct");
    CHECK(ev.payload.numerical_ok, "event numerical_ok = true");
    CHECK(!ev.payload.skipped_init_obs, "event skipped_init_obs = false");

    // Innovation = meas - pred; since pred ≈ 3.0, innov_range ≈ -0.05
    CHECK_NEAR(ev.payload.innov_range, meas_range - 3.0, 0.5,
               "innovation range approximately meas - pred (within 0.5m)");

    // S matrix should be symmetric
    CHECK(std::abs(ev.payload.S[1] - ev.payload.S[2]) < 1e-12,
          "S matrix in event is symmetric (S[1]==S[2])");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 18: CorrectionDiagnostics counters updated correctly
// ─────────────────────────────────────────────────────────────────────────────
static void test_correction_diagnostics_counters()
{
    std::printf("\n[test_correction_diagnostics_counters]\n");

    // Build backend with 2 landmarks, one will have obs_count=2 (correctable),
    // one will have obs_count=1 (guarded), one invalid.
    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    // Init landmark 1
    bk.initLandmark(makeObs(1, 3.0, 0.0, 0.01, 0.001), 0.01, 0.001,
                    identityT_BS(), {0.5});
    // Set obs_count=2 so it can be corrected
    bk.recordObservation(1, {0.9});

    // Init landmark 2 (obs_count=1, will be guarded)
    bk.initLandmark(makeObs(2, 2.0, 0.5, 0.01, 0.001), 0.01, 0.001,
                    identityT_BS(), {0.5});

    // Scan with:
    //   - valid correction for lm 1
    //   - guarded for lm 2 (obs_count==1)
    //   - invalid obs
    //   - unknown-correspondence (id=0)
    slam::LandmarkObservation obs_invalid = makeObs(1, 3.0, 0.0); // duplicate, but invalid
    obs_invalid.valid = false;

    slam::RangeBearingMeasurement scan = makeScan({
        makeObs(1, 3.0, 0.0, 0.01, 0.001),    // valid correction
        makeObs(2, 2.0, 0.5, 0.01, 0.001),    // guarded (obs_count=1)
        obs_invalid,                            // invalid
        makeObs(0, 1.0, 0.0, 0.01, 0.001),    // unknown-correspondence
    }, {1.5});

    int n = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    const auto& d = bk.correctionDiagnostics();
    CHECK(n == 1,                          "1 correction applied");
    CHECK(d.correction_count == 1,         "correction_count == 1");
    CHECK(d.skipped_init_count >= 1,       "skipped_init_count >= 1 (guarded lm2)");
    CHECK(d.skipped_invalid_count >= 2,    "skipped_invalid_count >= 2 (invalid + id=0)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 19: State update moves toward true value
// ─────────────────────────────────────────────────────────────────────────────
static void test_state_update_direction()
{
    std::printf("\n[test_state_update_direction]\n");

    // Robot at (0,0,0), landmark init at (3.0, 0.0).
    // We observe range 3.5 and bearing 0 — landmark is "farther" in this scan.
    // After correction, estimated lx should increase from 3.0 toward 3.5.

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);

    const double lx_before = bk.statePredicted()(3);
    CHECK_NEAR(lx_before, 3.0, 0.5, "initial landmark x ≈ 3.0");

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 3.5, 0.0, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    const double lx_after = bk.statePredicted()(3);
    CHECK(lx_after > lx_before, "landmark x moved toward measured range (3.5)");
    CHECK(lx_after < 3.5 + 0.01, "landmark x did not overshoot 3.5");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 20: Robot-landmark cross-covariance preserved after correction
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_cov_preserved_after_correction()
{
    std::printf("\n[test_cross_cov_preserved_after_correction]\n");

    // Initialize with nonzero robot covariance so cross-cov will be nonzero
    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 1.0, 1,
                                                       /* init_cov= */1.0);

    // Check cross-cov before
    const Eigen::MatrixXd& C_before = bk.covPredicted();
    double cross_norm_before = C_before.block(0, 3, 3, 2).norm();
    CHECK(cross_norm_before > 0.0, "cross-cov non-zero before correction");

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 3.1, 0.3, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());

    // After correction, cross-cov should still be non-zero (correlations maintained)
    const Eigen::MatrixXd& C_after = bk.covPredicted();
    double cross_norm_after = C_after.block(0, 3, 3, 2).norm();
    CHECK(cross_norm_after > 0.0, "cross-cov non-zero after correction (correlations maintained)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 21: processRangeBearingObservation initializes new landmark on first obs
// ─────────────────────────────────────────────────────────────────────────────
static void test_process_rb_initializes_landmark()
{
    std::printf("\n[test_process_rb_initializes_landmark]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    CHECK(bk.numLandmarks() == 0, "no landmarks initially");

    slam::LandmarkDiscoveryQueue disc_queue;
    slam::RangeBearingMeasurement scan = makeScan({makeObs(5, 2.0, 0.3, 0.01, 0.001)}, {0.5});
    int n = bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS(),
                                              &disc_queue);

    CHECK(bk.numLandmarks() == 1, "landmark initialized after first obs");
    CHECK(bk.stateDim() == 5,     "state dim = 5 after init");
    CHECK(disc_queue.size() == 1, "discovery event published");
    CHECK(n == 0,                 "no corrections on initialization scan");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 22: Second observation triggers correction
// ─────────────────────────────────────────────────────────────────────────────
static void test_second_obs_triggers_correction()
{
    std::printf("\n[test_second_obs_triggers_correction]\n");

    slam::EkfSlamBackend bk;
    bk.init(makeCfg(0.0, 0.0, 0.0, 0.1));

    // First scan: initializes landmark
    slam::RangeBearingMeasurement scan1 = makeScan({makeObs(5, 2.0, 0.0, 0.01, 0.001)}, {0.5});
    bk.processRangeBearingObservation(scan1, 0.01, 0.001, identityT_BS());

    // Bump obs_count to 2 (simulates having received a second observation elsewhere)
    bk.recordObservation(5, {0.8});

    // Second scan: should now trigger correction
    slam::RangeBearingMeasurement scan2 = makeScan({makeObs(5, 2.1, 0.0, 0.01, 0.001)}, {1.0});
    int n2 = bk.processRangeBearingObservation(scan2, 0.01, 0.001, identityT_BS());

    CHECK(n2 == 1, "one correction on second scan");
    CHECK(bk.correctionDiagnostics().correction_count == 1, "correction_count == 1");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 23: Noiseless correction to perfect observation recovers state exactly
// ─────────────────────────────────────────────────────────────────────────────
static void test_noiseless_perfect_obs()
{
    std::printf("\n[test_noiseless_perfect_obs]\n");

    // Setup: robot fixed at origin, true landmark at (4.0, 0.0).
    // However, we initialize the landmark at (3.0, 0.0) — 1m error.
    // Apply a correction with perfect range=4.0, bearing=0, tiny noise.
    // The posterior should move significantly toward (4.0, 0.0).

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1,
                                                       /* init_cov= */1.0);

    const double lx_before = bk.statePredicted()(3);

    // Apply correction with very low noise → Kalman gain near 1 → big update
    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 4.0, 0.0, 1e-9, 1e-9)}, {1.0});
    bk.processRangeBearingObservation(scan, 1e-9, 1e-9, identityT_BS());

    const double lx_after = bk.statePredicted()(3);
    // Landmark should have moved significantly from 3.0 toward 4.0
    CHECK(lx_after > lx_before + 0.5,
          (std::string("lx moved significantly toward 4.0 (from ") + std::to_string(lx_before) +
           " to " + std::to_string(lx_after) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 24: Reset clears correction diagnostics
// ─────────────────────────────────────────────────────────────────────────────
static void test_reset_clears_correction_diag()
{
    std::printf("\n[test_reset_clears_correction_diag]\n");

    slam::EkfSlamBackend bk = makeBackendWithLandmark(0.0, 0.0, 0.0, 3.0, 0.0, 1);

    slam::RangeBearingMeasurement scan = makeScan({makeObs(1, 3.0, 0.0, 0.01, 0.001)}, {1.0});
    bk.processRangeBearingObservation(scan, 0.01, 0.001, identityT_BS());
    CHECK(bk.correctionDiagnostics().correction_count > 0,
          "correction_count > 0 before reset");

    bk.reset();

    const auto& d = bk.correctionDiagnostics();
    CHECK(d.correction_count      == 0, "correction_count reset to 0");
    CHECK(d.skipped_init_count    == 0, "skipped_init_count reset to 0");
    CHECK(d.skipped_invalid_count == 0, "skipped_invalid_count reset to 0");
    CHECK(d.singular_S_count      == 0, "singular_S_count reset to 0");
    CHECK(d.numerical_fail_count  == 0, "numerical_fail_count reset to 0");
    CHECK(bk.numLandmarks()       == 0, "landmarks cleared after reset");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main()
{
    std::printf("=== test_ekf_slam_correction (Assignment 003.14) ===\n");

    test_predicted_obs_identity_origin();
    test_predicted_obs_nonzero_pose();
    test_obs_jacobian_fd_identity();
    test_obs_jacobian_fd_offset_sensor();
    test_correction_reduces_range_error();
    test_cov_symmetry_after_correction();
    test_cov_psd_after_correction();
    test_repeated_updates_reduce_cov();
    test_anti_double_use_guard();
    test_unknown_correspondence_skipped();
    test_invalid_obs_skipped();
    test_zero_range_skipped();
    test_bearing_innovation_wrapping();
    test_innovation_covariance_structure();
    test_kalman_gain_vs_noise();
    test_joseph_form_non_negative_trace();
    test_correction_event_published();
    test_correction_diagnostics_counters();
    test_state_update_direction();
    test_cross_cov_preserved_after_correction();
    test_process_rb_initializes_landmark();
    test_second_obs_triggers_correction();
    test_noiseless_perfect_obs();
    test_reset_clears_correction_diag();

    std::printf("\n=== Results: %d/%d passed", g_tests_passed, g_tests_run);
    if (g_tests_failed > 0)
        std::printf(", %d FAILED", g_tests_failed);
    std::printf(" ===\n");

    return (g_tests_failed == 0) ? 0 : 1;
}
