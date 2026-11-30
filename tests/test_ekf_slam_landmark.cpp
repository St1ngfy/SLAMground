// test_ekf_slam_landmark.cpp — Assignment 003.13 test suite
//
// Tests:
//   1.  Inverse observation geometry — identity sensor transform, robot at origin
//   2.  Inverse observation geometry — non-zero robot pose and sensor offset
//   3.  Inverse observation Jacobian w.r.t. state via finite differences
//   4.  Inverse observation Jacobian w.r.t. measurement via finite differences
//   5.  State augmentation dimensions — state vector and covariance grow correctly
//   6.  Cross-covariance is non-zero after augmentation from non-zero robot cov
//   7.  New landmark covariance is NOT an independent diagonal block
//   8.  Covariance symmetry preserved after augmentation
//   9.  Covariance positive-semidefiniteness after multiple augmentations
//  10.  Duplicate landmark ID rejected (known-correspondence guard)
//  11.  Cross-covariance correct value vs manual computation (1 landmark)
//  12.  Cross-covariance preserved through subsequent prediction steps
//  13.  LandmarkMeta lifecycle — map_id, obs_count, init_stamp assigned
//  14.  recordObservation updates metadata correctly
//  15.  findMetaBySensorId returns correct pointer
//  16.  LandmarkDiscoveryEvent published to queue
//  17.  StateExpansionEvent published to queue with correct dimensions
//  18.  StateExpansionEvent cross_cov_norm non-zero (correlations propagated)
//  19.  reset() clears all landmarks and metadata
//  20.  Legacy addLandmark() still works (backward-compat test for 003.12)
//  21.  Invalid observation rejected (obs.valid == false, landmark_id == 0)
//  22.  Capacity limit enforced
//  23.  Augmentation from non-trivial state (prior prediction) produces correct cross-cov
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

#define CHECK(cond, msg) do {                                        \
    ++g_tests_run;                                                   \
    if (cond) {                                                      \
        ++g_tests_passed;                                            \
        std::printf("  PASS  %s\n", msg);                           \
    } else {                                                         \
        ++g_tests_failed;                                            \
        std::printf("  FAIL  %s  (line %d)\n", msg, __LINE__);     \
    }                                                                \
} while(0)

#define CHECK_NEAR(a, b, tol, msg)                                   \
    CHECK(std::abs((a)-(b)) < (tol),                                 \
          (std::string(msg) + " (" #a "=" + std::to_string(a) +     \
           " expected≈" + std::to_string(b) + ")").c_str())

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────
static slam::BackendConfig makeCfg(double x0 = 0.0, double z0 = 0.0, double th0 = 0.0,
                                   double init_cov = 1.0,
                                   double proc_xy = 0.01, double proc_th = 0.001)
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

// Identity sensor transform (sensor coincides with body frame)
static devices::SE3Transform identityT_BS() {
    return devices::SE3Transform::identity();
}

// Sensor mounted 0.2 m forward of body, with no yaw offset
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
    obs.is_known_target = true;
    return obs;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 1 — Inverse observation geometry: identity sensor, robot at origin
// ─────────────────────────────────────────────────────────────────────────────
static void test_inverse_obs_identity_at_origin() {
    std::printf("\n[Test 1] Inverse obs geometry: identity sensor, robot at origin\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0));
    devices::SE3Transform T_BS = identityT_BS();

    // Robot at origin, sensor identical to body, bearing 0 → landmark directly ahead
    {
        const double r = 5.0, b = 0.0;
        Eigen::Vector2d lm = ekf.inverseObservation(r, b, T_BS);
        CHECK_NEAR(lm(0), 5.0, 1e-10, "Landmark x=5 at bearing=0, range=5");
        CHECK_NEAR(lm(1), 0.0, 1e-10, "Landmark y=0 at bearing=0, range=5");
    }

    // Bearing = π/2 → landmark at y+
    {
        const double r = 3.0, b = M_PI / 2.0;
        Eigen::Vector2d lm = ekf.inverseObservation(r, b, T_BS);
        CHECK_NEAR(lm(0), 0.0, 1e-10, "Landmark x=0 at bearing=pi/2, range=3");
        CHECK_NEAR(lm(1), 3.0, 1e-10, "Landmark y=3 at bearing=pi/2, range=3");
    }

    // Bearing = -π/4, range = sqrt(2) → landmark at (1, -1)
    {
        const double r = std::sqrt(2.0), b = -M_PI / 4.0;
        Eigen::Vector2d lm = ekf.inverseObservation(r, b, T_BS);
        CHECK_NEAR(lm(0),  1.0, 1e-9, "Landmark x=1 at bearing=-pi/4");
        CHECK_NEAR(lm(1), -1.0, 1e-9, "Landmark y=-1 at bearing=-pi/4");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 2 — Inverse observation geometry: non-zero robot pose and sensor offset
// ─────────────────────────────────────────────────────────────────────────────
static void test_inverse_obs_nonzero_pose() {
    std::printf("\n[Test 2] Inverse obs geometry: non-zero robot pose + sensor offset\n");

    // Robot at (3, 2) heading π/4; sensor 0.2 m forward, no yaw offset
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(3.0, 2.0, M_PI / 4.0));
    devices::SE3Transform T_BS = forwardT_BS(0.2, 0.0);

    // Compute expected sensor world pose manually
    const double th_r = M_PI / 4.0;
    const double t_x  = 0.2;
    const double t_z  = 0.0;
    const double xs   = 3.0 + t_x * std::cos(th_r) - t_z * std::sin(th_r);
    const double ys   = 2.0 + t_x * std::sin(th_r) + t_z * std::cos(th_r);
    const double th_s = th_r;   // no sensor yaw offset

    // Range 4, bearing 0 → landmark at xs + 4*cos(th_s), ys + 4*sin(th_s)
    const double r = 4.0, b = 0.0;
    const double expected_lx = xs + r * std::cos(th_s + b);
    const double expected_ly = ys + r * std::sin(th_s + b);

    Eigen::Vector2d lm = ekf.inverseObservation(r, b, T_BS);
    CHECK_NEAR(lm(0), expected_lx, 1e-9, "Landmark x matches manual computation");
    CHECK_NEAR(lm(1), expected_ly, 1e-9, "Landmark y matches manual computation");

    // With sensor yaw offset π/6
    devices::SE3Transform T_BS2 = forwardT_BS(0.0, M_PI / 6.0);
    const double th_bs2 = M_PI / 6.0;
    const double th_s2  = th_r + th_bs2;
    const double expected_lx2 = 3.0 + r * std::cos(th_s2 + b);
    const double expected_ly2 = 2.0 + r * std::sin(th_s2 + b);

    Eigen::Vector2d lm2 = ekf.inverseObservation(r, b, T_BS2);
    CHECK_NEAR(lm2(0), expected_lx2, 1e-9, "Landmark x with sensor yaw offset");
    CHECK_NEAR(lm2(1), expected_ly2, 1e-9, "Landmark y with sensor yaw offset");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 3 — Inverse obs Jacobian w.r.t. state via finite differences
// ─────────────────────────────────────────────────────────────────────────────
static void test_inv_obs_jacobian_state_fd() {
    std::printf("\n[Test 3] Inverse obs Jacobian (state) vs finite differences\n");

    struct Case { double x, y, th, r, b, tx, tz, thbs; };
    Case cases[] = {
        {0.0, 0.0,  0.0,       5.0,  0.0,       0.0,  0.0,  0.0},
        {1.0, 2.0,  M_PI/4.0,  3.0,  M_PI/6.0,  0.2,  0.0,  0.0},
        {-1., 3.0, -M_PI/3.0,  7.0, -M_PI/4.0,  0.1, -0.05, M_PI/8.0},
        {0.5, 0.5,  M_PI,      2.0,  0.3,        0.0,  0.1, -M_PI/6.0},
    };

    for (auto& c : cases) {
        slam::EkfSlamBackend ekf;
        ekf.init(makeCfg(c.x, c.y, c.th));
        devices::SE3Transform T_BS;
        T_BS.rotation    = devices::SO3Rotation::fromYaw(c.thbs);
        T_BS.translation = Eigen::Vector3d(c.tx, 0.0, c.tz);

        double err = ekf.checkInvObsJacobianStateFD(c.r, c.b, T_BS);
        CHECK(err < 1e-5,
              ("G_x FD error < 1e-5 for case x=" + std::to_string(c.x) +
               " err=" + std::to_string(err)).c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 4 — Inverse obs Jacobian w.r.t. measurement via finite differences
// ─────────────────────────────────────────────────────────────────────────────
static void test_inv_obs_jacobian_meas_fd() {
    std::printf("\n[Test 4] Inverse obs Jacobian (measurement) vs finite differences\n");

    struct Case { double x, y, th, r, b, tx, tz, thbs; };
    Case cases[] = {
        {0.0, 0.0, 0.0,      5.0,  0.0,  0.0, 0.0, 0.0},
        {2.0, 1.0, M_PI/3.0, 4.0,  0.5,  0.1, 0.0, M_PI/4.0},
        {-1., 0.5,-M_PI/4.0, 2.0, -0.3,  0.0,-0.1, M_PI/6.0},
    };

    for (auto& c : cases) {
        slam::EkfSlamBackend ekf;
        ekf.init(makeCfg(c.x, c.y, c.th));
        devices::SE3Transform T_BS;
        T_BS.rotation    = devices::SO3Rotation::fromYaw(c.thbs);
        T_BS.translation = Eigen::Vector3d(c.tx, 0.0, c.tz);

        double err = ekf.checkInvObsJacobianMeasFD(c.r, c.b, T_BS);
        CHECK(err < 1e-5,
              ("G_z FD error < 1e-5 for case r=" + std::to_string(c.r) +
               " err=" + std::to_string(err)).c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 5 — State augmentation dimensions
// ─────────────────────────────────────────────────────────────────────────────
static void test_state_augmentation_dimensions() {
    std::printf("\n[Test 5] State augmentation dimensions\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());

    CHECK(ekf.stateDim() == 3,       "0 landmarks → dim=3");
    CHECK(ekf.numLandmarks() == 0,   "numLandmarks=0 initially");

    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    int idx0 = ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.01, 0.001, T_BS, t0);
    CHECK(idx0 == 0,                 "First landmark: index 0");
    CHECK(ekf.stateDim() == 5,       "1 landmark → dim=5");
    CHECK(ekf.numLandmarks() == 1,   "numLandmarks=1");
    CHECK(ekf.covPredicted().rows() == 5 && ekf.covPredicted().cols() == 5,
          "Cov is 5x5 after first landmark");
    CHECK(ekf.statePredicted().size() == 5,  "State vector size = 5");

    int idx1 = ekf.initLandmark(makeObs(2, 3.0, M_PI/4.0), 0.01, 0.001, T_BS, t0);
    CHECK(idx1 == 1,                 "Second landmark: index 1");
    CHECK(ekf.stateDim() == 7,       "2 landmarks → dim=7");
    CHECK(ekf.covPredicted().rows() == 7 && ekf.covPredicted().cols() == 7,
          "Cov is 7x7 after second landmark");

    int idx2 = ekf.initLandmark(makeObs(3, 2.0, -M_PI/3.0), 0.01, 0.001, T_BS, t0);
    CHECK(idx2 == 2,                 "Third landmark: index 2");
    CHECK(ekf.stateDim() == 9,       "3 landmarks → dim=9");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 6 — Cross-covariance is non-zero after augmentation from non-zero robot cov
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_covariance_nonzero() {
    std::printf("\n[Test 6] Cross-covariance non-zero after augmentation (non-zero robot cov)\n");

    // Large initial robot covariance so cross-cov will be large
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, /*init_cov=*/4.0));

    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.01, 0.001, T_BS, t0);

    const Eigen::MatrixXd& cov = ekf.covPredicted();
    // Top-right 3×2 block is the cross-covariance Σ_RL
    Eigen::MatrixXd Srl = cov.topRightCorner(3, 2);
    double cross_norm = Srl.norm();
    CHECK(cross_norm > 1e-3,
          ("Cross-cov ‖Σ_RL‖ > 0 (non-zero robot cov drives nonzero cross; got "
           + std::to_string(cross_norm) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 7 — New landmark covariance is NOT an independent diagonal block
// ─────────────────────────────────────────────────────────────────────────────
static void test_landmark_cov_not_independent_diagonal() {
    std::printf("\n[Test 7] New landmark cov is not an independent diagonal block\n");

    // If cross-cov is zero, Σ_ll = G_x · Σ_RR · G_x^T + G_z · R_z · G_z^T.
    // For a non-trivial bearing, this is NOT diagonal in general (G_z is dense).
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, /*init_cov=*/1.0));
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    // Bearing at 45° makes G_z off-diagonal
    ekf.initLandmark(makeObs(1, 3.0, M_PI/4.0), 0.1, 0.1, T_BS, t0);

    const Eigen::MatrixXd& cov = ekf.covPredicted();
    // 2×2 landmark-landmark block
    Eigen::Matrix2d Sll = cov.block(3, 3, 2, 2);

    // The off-diagonal should be non-trivially non-zero because G_z is dense
    // at bearing = π/4.  G_z(0,1) = -r·sin(φ), G_z(1,1) = r·cos(φ); for φ=π/4
    // both are non-zero, making G_z·R_z·G_z^T have non-zero off-diagonals.
    bool is_diagonal_only = (std::abs(Sll(0,1)) < 1e-14 && std::abs(Sll(1,0)) < 1e-14);
    CHECK(!is_diagonal_only,
          ("Σ_ll off-diagonal non-zero at bearing=pi/4 (Sll(0,1)="
           + std::to_string(Sll(0,1)) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 8 — Covariance symmetry preserved after augmentation
// ─────────────────────────────────────────────────────────────────────────────
static void test_symmetry_after_augmentation() {
    std::printf("\n[Test 8] Covariance symmetry preserved after augmentation\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(1.0, 2.0, 0.5, 0.5));
    devices::SE3Transform T_BS = forwardT_BS(0.2, M_PI/8.0);
    slam::SimTime t0{0.5};

    // Add three landmarks
    ekf.initLandmark(makeObs(1, 4.0,  0.3), 0.05, 0.005, T_BS, t0);
    ekf.initLandmark(makeObs(2, 2.5, -0.5), 0.05, 0.005, T_BS, {t0.seconds+0.1});
    ekf.initLandmark(makeObs(3, 6.0,  1.2), 0.05, 0.005, T_BS, {t0.seconds+0.2});

    const Eigen::MatrixXd& cov = ekf.covPredicted();
    double sym_err = (cov - cov.transpose()).cwiseAbs().maxCoeff();
    CHECK(sym_err < 1e-12,
          ("Max |cov - cov^T| < 1e-12 (got " + std::to_string(sym_err) + ")").c_str());

    // Also check prior
    const Eigen::MatrixXd& cov_p = ekf.covPrior();
    double sym_err_p = (cov_p - cov_p.transpose()).cwiseAbs().maxCoeff();
    CHECK(sym_err_p < 1e-12,
          ("Prior: max |cov - cov^T| < 1e-12 (got " + std::to_string(sym_err_p) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 9 — Covariance PSD after multiple augmentations
// ─────────────────────────────────────────────────────────────────────────────
static void test_cov_psd_after_augmentations() {
    std::printf("\n[Test 9] Covariance PSD after multiple augmentations + predictions\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, 1.0, 0.01, 0.001));
    devices::SE3Transform T_BS = forwardT_BS(0.1, 0.0);

    slam::MotionCommand cmd;
    cmd.dt = 0.1; cmd.linear_vel = 1.0; cmd.angular_vel = 0.1;

    // Interleave predictions and landmark inits
    ekf.predict(cmd); cmd.stamp.seconds += 0.1;
    ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.05, 0.005, T_BS, cmd.stamp);
    ekf.predict(cmd); cmd.stamp.seconds += 0.1;
    ekf.initLandmark(makeObs(2, 3.0, M_PI/4.0), 0.05, 0.005, T_BS, cmd.stamp);
    ekf.predict(cmd); cmd.stamp.seconds += 0.1;
    ekf.initLandmark(makeObs(3, 4.0, -M_PI/6.0), 0.05, 0.005, T_BS, cmd.stamp);
    for (int i = 0; i < 20; ++i) {
        ekf.predict(cmd); cmd.stamp.seconds += 0.1;
    }

    const Eigen::MatrixXd& cov = ekf.covPredicted();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(cov);
    double min_eig = solver.eigenvalues().minCoeff();
    CHECK(min_eig >= -1e-9,
          ("Cov PSD: min_eig=" + std::to_string(min_eig)).c_str());
    CHECK(cov.allFinite(), "Cov is finite after augmentations and predictions");

    double trace = cov.trace();
    CHECK(trace > 0.0 && std::isfinite(trace),
          ("Cov trace finite and positive: " + std::to_string(trace)).c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 10 — Duplicate landmark ID rejected
// ─────────────────────────────────────────────────────────────────────────────
static void test_duplicate_id_rejected() {
    std::printf("\n[Test 10] Duplicate landmark ID rejected (known-correspondence guard)\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    int idx0 = ekf.initLandmark(makeObs(42, 3.0, 0.0), 0.01, 0.001, T_BS, t0);
    CHECK(idx0 == 0, "First init with ID=42 succeeds");
    CHECK(ekf.numLandmarks() == 1, "1 landmark after first init");

    // Try to init again with same sensor ID
    int idx1 = ekf.initLandmark(makeObs(42, 3.5, 0.1), 0.01, 0.001, T_BS, t0);
    CHECK(idx1 == -1, "Duplicate ID=42 rejected: returns -1");
    CHECK(ekf.numLandmarks() == 1, "Still 1 landmark after duplicate rejection");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 11 — Cross-covariance correct value vs manual computation (1 landmark)
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_cov_correct_value() {
    std::printf("\n[Test 11] Cross-covariance correct value vs manual computation\n");

    // Robot at origin, identity sensor, diagonal cov = 1.0, range=5, bearing=0
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, /*init_cov=*/1.0));
    const Eigen::MatrixXd Sigma0 = ekf.covPredicted();  // 3×3 diagonal = I

    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};
    const double r = 5.0, b = 0.0;
    const double var_r = 0.04, var_b = 0.01;  // σ² values

    ekf.initLandmark(makeObs(1, r, b), var_r, var_b, T_BS, t0);

    // Manual computation:
    // G_x for identity T_BS, robot at origin, bearing=0, range=5:
    //   phi = 0 + 0 + 0 = 0
    //   G_x = [1  0  -t_x*sin(0)-t_z*cos(0) - 5*sin(0)]   = [1  0  0]
    //         [0  1   t_x*cos(0)-t_z*sin(0) + 5*cos(0)]     = [0  1  5]
    //   (t_x=0, t_z=0 for identity sensor)
    Eigen::Matrix<double,2,3> G_x_manual;
    G_x_manual << 1, 0, 0,
                  0, 1, 5;

    // G_z for phi=0, range=5:
    //   G_z = [cos(0)   -5*sin(0)] = [1  0]
    //         [sin(0)    5*cos(0)] = [0  5]
    Eigen::Matrix2d G_z_manual;
    G_z_manual << 1, 0,
                  0, 5;

    // R_z = diag(var_r, var_b)
    Eigen::Matrix2d R_z;
    R_z << var_r,    0,
              0, var_b;

    // Sigma_cross = Sigma0.leftCols(3) * G_x_manual^T  (Sigma0 is 3×3 here)
    Eigen::MatrixXd Sigma_cross_manual = Sigma0.leftCols(3) * G_x_manual.transpose();

    // Sigma_ll = G_x_manual * Sigma0 * G_x_manual^T + G_z_manual * R_z * G_z_manual^T
    Eigen::Matrix2d Sigma_ll_manual =
        G_x_manual * Sigma0 * G_x_manual.transpose()
        + G_z_manual * R_z * G_z_manual.transpose();

    const Eigen::MatrixXd& cov5 = ekf.covPredicted();

    // Check top-right 3×2 block = Sigma_cross
    Eigen::MatrixXd Srl_actual = cov5.topRightCorner(3, 2);
    double cross_err = (Srl_actual - Sigma_cross_manual).cwiseAbs().maxCoeff();
    CHECK(cross_err < 1e-10,
          ("Σ_RL matches manual computation (err=" + std::to_string(cross_err) + ")").c_str());

    // Check bottom-right 2×2 block = Sigma_ll
    Eigen::Matrix2d Sll_actual = cov5.block(3, 3, 2, 2);
    double ll_err = (Sll_actual - Sigma_ll_manual).cwiseAbs().maxCoeff();
    CHECK(ll_err < 1e-10,
          ("Σ_ll matches manual computation (err=" + std::to_string(ll_err) + ")").c_str());

    // Check top-left 3×3 block is unchanged
    double rr_err = (cov5.topLeftCorner(3, 3) - Sigma0).cwiseAbs().maxCoeff();
    CHECK(rr_err < 1e-10,
          ("Σ_RR unchanged after augmentation (err=" + std::to_string(rr_err) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 12 — Cross-covariance preserved through subsequent prediction steps
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_cov_preserved_through_prediction() {
    std::printf("\n[Test 12] Cross-covariance preserved through subsequent prediction\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, 1.0, 0.01, 0.001));
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.01, 0.001, T_BS, t0);

    // Cross-covariance starts non-zero (robot cov is non-trivial; G_x(0,2)=0,G_x(1,2)=5
    // so Sigma_cross row2 col1 = Sigma0(2,2)*G_x(1,2) = 1.0 * 5 = 5)
    Eigen::MatrixXd cross_before = ekf.covPredicted().topRightCorner(3, 2);
    double cross_norm_before = cross_before.norm();
    CHECK(cross_norm_before > 1e-6, "Cross-cov norm > 0 after init (non-trivial)");

    // Predict step — cross-cov should remain nonzero (F_RR * Srl ≠ 0)
    slam::MotionCommand cmd;
    cmd.linear_vel  = 1.0;
    cmd.angular_vel = 0.2;
    cmd.dt          = 0.1;
    cmd.stamp       = {1.1};
    ekf.predict(cmd);

    Eigen::MatrixXd cross_after = ekf.covPredicted().topRightCorner(3, 2);
    double cross_norm_after = cross_after.norm();
    CHECK(cross_norm_after > 1e-6, "Cross-cov norm > 0 after prediction");

    // Cross-cov changes under F_RR (unless F_RR=I which requires v=0)
    double delta_cross = (cross_after - cross_before).norm();
    CHECK(delta_cross > 1e-10,
          ("Cross-cov changes under non-trivial F_RR (delta=" +
           std::to_string(delta_cross) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 13 — LandmarkMeta lifecycle metadata correctly assigned
// ─────────────────────────────────────────────────────────────────────────────
static void test_landmark_meta_lifecycle() {
    std::printf("\n[Test 13] LandmarkMeta lifecycle metadata\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t1{1.5};
    slam::SimTime t2{2.5};

    ekf.initLandmark(makeObs(10, 3.0, 0.0), 0.01, 0.001, T_BS, t1);
    ekf.initLandmark(makeObs(20, 5.0, M_PI/4.0), 0.01, 0.001, T_BS, t2);

    const auto& meta = ekf.landmarkMeta();
    CHECK(meta.size() == 2, "2 landmarks in meta list");

    CHECK(meta[0].map_id > 0,                "First lm: map_id > 0 (assigned)");
    CHECK(meta[0].state_index == 0,           "First lm: state_index = 0");
    CHECK(meta[0].obs_count == 1,             "First lm: obs_count = 1 at init");
    CHECK(meta[0].sensor_landmark_id == 10,   "First lm: sensor_landmark_id = 10");
    CHECK(meta[0].init_stamp.seconds == 1.5,  "First lm: init_stamp = 1.5");
    CHECK(meta[0].last_obs_stamp.seconds == 1.5, "First lm: last_obs_stamp = 1.5");

    CHECK(meta[1].map_id > meta[0].map_id,    "Second lm: map_id > first (monotone)");
    CHECK(meta[1].state_index == 1,           "Second lm: state_index = 1");
    CHECK(meta[1].sensor_landmark_id == 20,   "Second lm: sensor_landmark_id = 20");
    CHECK(meta[1].init_stamp.seconds == 2.5,  "Second lm: init_stamp = 2.5");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 14 — recordObservation updates metadata correctly
// ─────────────────────────────────────────────────────────────────────────────
static void test_record_observation() {
    std::printf("\n[Test 14] recordObservation updates metadata\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    ekf.initLandmark(makeObs(7, 3.0, 0.0), 0.01, 0.001, T_BS, t0);

    slam::SimTime t1{2.0};
    bool ok = ekf.recordObservation(7, t1);
    CHECK(ok, "recordObservation(7) returns true for known ID");

    const auto& meta = ekf.landmarkMeta();
    CHECK(meta[0].obs_count == 2, "obs_count = 2 after one recordObservation");
    CHECK(meta[0].last_obs_stamp.seconds == 2.0, "last_obs_stamp updated to 2.0");

    // Unknown ID
    bool fail = ekf.recordObservation(999, t1);
    CHECK(!fail, "recordObservation returns false for unknown ID");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 15 — findMetaBySensorId returns correct pointer
// ─────────────────────────────────────────────────────────────────────────────
static void test_find_meta_by_sensor_id() {
    std::printf("\n[Test 15] findMetaBySensorId\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    ekf.initLandmark(makeObs(5, 3.0, 0.0), 0.01, 0.001, T_BS, t0);
    ekf.initLandmark(makeObs(9, 5.0, 1.0), 0.01, 0.001, T_BS, t0);

    const slam::LandmarkMeta* m5 = ekf.findMetaBySensorId(5);
    CHECK(m5 != nullptr,              "findMetaBySensorId(5) != null");
    CHECK(m5->sensor_landmark_id == 5, "Meta has sensor_id=5");
    CHECK(m5->state_index == 0,        "Meta for sensor_id=5 has index 0");

    const slam::LandmarkMeta* m9 = ekf.findMetaBySensorId(9);
    CHECK(m9 != nullptr,              "findMetaBySensorId(9) != null");
    CHECK(m9->sensor_landmark_id == 9, "Meta has sensor_id=9");
    CHECK(m9->state_index == 1,        "Meta for sensor_id=9 has index 1");

    const slam::LandmarkMeta* m99 = ekf.findMetaBySensorId(99);
    CHECK(m99 == nullptr, "findMetaBySensorId(99) returns null for unknown ID");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 16 — LandmarkDiscoveryEvent published to queue
// ─────────────────────────────────────────────────────────────────────────────
static void test_discovery_event_published() {
    std::printf("\n[Test 16] LandmarkDiscoveryEvent published to queue\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(1.0, 2.0, 0.3));
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{3.0};

    slam::LandmarkDiscoveryQueue disc_q;
    CHECK(disc_q.empty(), "Discovery queue starts empty");

    ekf.initLandmark(makeObs(11, 4.0, M_PI/6.0), 0.01, 0.001, T_BS, t0, &disc_q, nullptr);

    CHECK(disc_q.size() == 1, "One discovery event published");

    slam::LandmarkDiscoveryEvent ev;
    bool got = disc_q.pop(ev);
    CHECK(got, "Pop returns true");
    CHECK(ev.payload.sensor_id == 11,    "Discovery payload sensor_id = 11");
    CHECK(ev.payload.map_id > 0,         "Discovery payload map_id > 0");
    CHECK(ev.payload.state_index == 0,   "Discovery payload state_index = 0");
    CHECK(ev.payload.new_state_dim == 5, "Discovery payload new_state_dim = 5");
    CHECK(std::isfinite(ev.payload.init_lx), "init_lx is finite");
    CHECK(std::isfinite(ev.payload.init_ly), "init_ly is finite");
    CHECK_NEAR(ev.payload.range_m,    4.0,      1e-10, "range_m stored correctly");
    CHECK_NEAR(ev.payload.bearing_rad, M_PI/6.0, 1e-10, "bearing_rad stored correctly");
    CHECK(ev.stamp.seconds == 3.0, "Event stamp = 3.0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 17 — StateExpansionEvent published with correct dimensions
// ─────────────────────────────────────────────────────────────────────────────
static void test_expansion_event_dimensions() {
    std::printf("\n[Test 17] StateExpansionEvent dimensions\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    slam::StateExpansionQueue exp_q;
    ekf.initLandmark(makeObs(1, 3.0, 0.0), 0.01, 0.001, T_BS, t0, nullptr, &exp_q);
    ekf.initLandmark(makeObs(2, 5.0, 1.0), 0.01, 0.001, T_BS, t0, nullptr, &exp_q);

    CHECK(exp_q.size() == 2, "Two expansion events");

    slam::StateExpansionEvent ev1, ev2;
    exp_q.pop(ev1); exp_q.pop(ev2);

    CHECK(ev1.payload.prev_dim == 3, "First expansion: prev_dim=3");
    CHECK(ev1.payload.new_dim  == 5, "First expansion: new_dim=5");
    CHECK(ev2.payload.prev_dim == 5, "Second expansion: prev_dim=5");
    CHECK(ev2.payload.new_dim  == 7, "Second expansion: new_dim=7");
    CHECK(ev1.payload.added_map_id > 0,  "First expansion: map_id > 0");
    CHECK(ev2.payload.added_map_id > ev1.payload.added_map_id, "map_ids are strictly increasing");
    CHECK(ev1.payload.new_lm_cov_trace > 0, "First expansion: cov trace > 0");
    CHECK(ev2.payload.new_lm_cov_trace > 0, "Second expansion: cov trace > 0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 18 — StateExpansionEvent cross_cov_norm non-zero
// ─────────────────────────────────────────────────────────────────────────────
static void test_expansion_event_cross_cov_nonzero() {
    std::printf("\n[Test 18] StateExpansionEvent cross_cov_norm reflects propagated correlations\n");

    // Large robot covariance → significant cross-cov
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, /*init_cov=*/4.0));
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    slam::StateExpansionQueue exp_q;
    ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.01, 0.001, T_BS, t0, nullptr, &exp_q);

    slam::StateExpansionEvent ev;
    exp_q.pop(ev);
    CHECK(ev.payload.cross_cov_norm > 1e-3,
          ("cross_cov_norm > 0 reflects propagated cross-cov (got "
           + std::to_string(ev.payload.cross_cov_norm) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 19 — reset() clears all landmarks and metadata
// ─────────────────────────────────────────────────────────────────────────────
static void test_reset_clears_landmarks() {
    std::printf("\n[Test 19] reset() clears all landmarks and metadata\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(1.0, 2.0, 0.5, 1.0));
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    ekf.initLandmark(makeObs(1, 3.0, 0.0), 0.01, 0.001, T_BS, t0);
    ekf.initLandmark(makeObs(2, 5.0, 1.0), 0.01, 0.001, T_BS, t0);
    CHECK(ekf.numLandmarks() == 2, "2 landmarks before reset");
    CHECK(ekf.stateDim() == 7,     "State dim = 7 before reset");

    bool ok = ekf.reset();
    CHECK(ok, "reset() returns true");
    CHECK(ekf.numLandmarks() == 0, "numLandmarks = 0 after reset");
    CHECK(ekf.stateDim() == 3,     "State dim = 3 after reset");
    CHECK(ekf.landmarkMeta().empty(), "Landmark meta cleared after reset");
    CHECK(ekf.findMetaBySensorId(1) == nullptr, "findMetaBySensorId(1) returns null after reset");

    // After reset the state is back to init pose
    CHECK_NEAR(ekf.statePredicted()(0), 1.0, 1e-10, "x back to 1.0 after reset");
    CHECK_NEAR(ekf.statePredicted()(1), 2.0, 1e-10, "y back to 2.0 after reset");

    // Can add landmarks again after reset
    int idx = ekf.initLandmark(makeObs(1, 3.0, 0.0), 0.01, 0.001, T_BS, t0);
    CHECK(idx == 0, "Can add landmark after reset (same sensor ID accepted)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 20 — Legacy addLandmark() backward compatibility
// ─────────────────────────────────────────────────────────────────────────────
static void test_legacy_add_landmark_compat() {
    std::printf("\n[Test 20] Legacy addLandmark() backward compatibility\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    int idx = ekf.addLandmark(5.0, 3.0);
    CHECK(idx == 0, "addLandmark returns index 0");
    CHECK(ekf.numLandmarks() == 1, "1 landmark after addLandmark");
    CHECK(ekf.statePredicted()(3) == 5.0, "State(3) = 5.0 (lx)");
    CHECK(ekf.statePredicted()(4) == 3.0, "State(4) = 3.0 (ly)");

    // Landmark-landmark cov is diagonal (legacy path)
    double cov_diag = ekf.covPredicted()(3, 3);
    double cov_off  = ekf.covPredicted()(3, 4);
    CHECK(cov_diag > 0.0, "Diagonal cov > 0 for legacy landmark");
    CHECK(std::abs(cov_off) < 1e-15, "Off-diagonal = 0 for legacy landmark (independent diagonal)");

    // Metadata is still tracked
    CHECK(ekf.landmarkMeta().size() == 1, "Meta record created for legacy landmark");
    CHECK(ekf.landmarkMeta()[0].state_index == 0, "Legacy landmark meta state_index=0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 21 — Invalid observation rejected
// ─────────────────────────────────────────────────────────────────────────────
static void test_invalid_observation_rejected() {
    std::printf("\n[Test 21] Invalid observation rejected\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    // obs.valid = false
    slam::LandmarkObservation obs_invalid = makeObs(1, 3.0, 0.0);
    obs_invalid.valid = false;
    int r1 = ekf.initLandmark(obs_invalid, 0.01, 0.001, T_BS, t0);
    CHECK(r1 == -1, "Invalid obs (valid=false) rejected");
    CHECK(ekf.numLandmarks() == 0, "No landmark added for invalid obs");

    // landmark_id = 0 (unknown correspondence)
    slam::LandmarkObservation obs_unknown = makeObs(0, 3.0, 0.0);
    int r2 = ekf.initLandmark(obs_unknown, 0.01, 0.001, T_BS, t0);
    CHECK(r2 == -1, "landmark_id=0 rejected (unknown-correspondence not supported)");
    CHECK(ekf.numLandmarks() == 0, "No landmark added for ID=0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 22 — Capacity limit enforced
// ─────────────────────────────────────────────────────────────────────────────
static void test_capacity_limit() {
    std::printf("\n[Test 22] Capacity limit enforced\n");

    slam::EkfSlamConfig cfg;
    cfg.max_landmarks = 3;
    slam::EkfSlamBackend ekf(cfg);
    ekf.init(makeCfg());
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t0{1.0};

    CHECK(ekf.initLandmark(makeObs(1, 2.0, 0.0), 0.01, 0.001, T_BS, t0) == 0, "LM 1 added");
    CHECK(ekf.initLandmark(makeObs(2, 3.0, 0.5), 0.01, 0.001, T_BS, t0) == 1, "LM 2 added");
    CHECK(ekf.initLandmark(makeObs(3, 4.0, 1.0), 0.01, 0.001, T_BS, t0) == 2, "LM 3 added");
    int overflow = ekf.initLandmark(makeObs(4, 5.0, 1.5), 0.01, 0.001, T_BS, t0);
    CHECK(overflow == -1, "4th landmark rejected: capacity exceeded");
    CHECK(ekf.numLandmarks() == 3, "Still 3 landmarks at capacity");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 23 — Cross-cov from non-trivial state (prediction → augmentation)
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_cov_after_prediction_then_augmentation() {
    std::printf("\n[Test 23] Cross-cov after prediction then augmentation\n");

    // After prediction, robot covariance grows; subsequent augmentation should
    // produce a Sigma_cross that reflects the grown covariance.
    slam::EkfSlamBackend ekf;
    ekf.init(makeCfg(0.0, 0.0, 0.0, 0.0001, 0.01, 0.001));
    // Very small init cov so prediction growth is visible

    slam::MotionCommand cmd;
    cmd.linear_vel  = 1.0;
    cmd.angular_vel = 0.0;
    cmd.dt          = 0.1;
    cmd.stamp       = {0.1};

    // 50 prediction steps — covariance accumulates
    for (int i = 0; i < 50; ++i) {
        ekf.predict(cmd);
        cmd.stamp.seconds += 0.1;
    }

    double robot_cov_trace_before = ekf.covPredicted().topLeftCorner(3,3).trace();
    CHECK(robot_cov_trace_before > 0.5, "Robot cov grew after 50 predictions");

    // Now augment — cross-cov should be large because Σ_RR is large
    devices::SE3Transform T_BS = identityT_BS();
    slam::SimTime t_now{cmd.stamp};
    slam::StateExpansionQueue exp_q;
    ekf.initLandmark(makeObs(1, 5.0, 0.0), 0.01, 0.001, T_BS, t_now, nullptr, &exp_q);

    slam::StateExpansionEvent ev;
    exp_q.pop(ev);
    CHECK(ev.payload.cross_cov_norm > 0.1,
          ("cross_cov_norm large after prediction growth (got "
           + std::to_string(ev.payload.cross_cov_norm) + ")").c_str());

    // Covariance still symmetric and PSD
    const Eigen::MatrixXd& cov = ekf.covPredicted();
    double sym_err = (cov - cov.transpose()).cwiseAbs().maxCoeff();
    CHECK(sym_err < 1e-12, "Cov symmetric after prediction+augmentation");

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(cov);
    CHECK(solver.eigenvalues().minCoeff() >= -1e-9, "Cov PSD after prediction+augmentation");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::printf("============================================================\n");
    std::printf("Assignment 003.13 — Landmark Initialization & State Augmentation\n");
    std::printf("============================================================\n");

    test_inverse_obs_identity_at_origin();
    test_inverse_obs_nonzero_pose();
    test_inv_obs_jacobian_state_fd();
    test_inv_obs_jacobian_meas_fd();
    test_state_augmentation_dimensions();
    test_cross_covariance_nonzero();
    test_landmark_cov_not_independent_diagonal();
    test_symmetry_after_augmentation();
    test_cov_psd_after_augmentations();
    test_duplicate_id_rejected();
    test_cross_cov_correct_value();
    test_cross_cov_preserved_through_prediction();
    test_landmark_meta_lifecycle();
    test_record_observation();
    test_find_meta_by_sensor_id();
    test_discovery_event_published();
    test_expansion_event_dimensions();
    test_expansion_event_cross_cov_nonzero();
    test_reset_clears_landmarks();
    test_legacy_add_landmark_compat();
    test_invalid_observation_rejected();
    test_capacity_limit();
    test_cross_cov_after_prediction_then_augmentation();

    std::printf("\n============================================================\n");
    std::printf("Results: %d/%d passed", g_tests_passed, g_tests_run);
    if (g_tests_failed > 0)
        std::printf("  (%d FAILED)", g_tests_failed);
    std::printf("\n============================================================\n");

    return g_tests_failed == 0 ? 0 : 1;
}
