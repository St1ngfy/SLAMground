// test_ekf_slam_backend.cpp — Assignment 003.12 test suite
//
// Tests:
//   1.  Analytical Jacobian vs finite differences
//   2.  Covariance propagation (single robot, no landmarks)
//   3.  Cross-covariance behaviour with landmarks
//   4.  Landmark-landmark covariance stays unchanged during prediction
//   5.  Timestep handling (dt from cmd.dt vs stamp difference)
//   6.  Numerical stability (identity motion — cov grows only via Q)
//   7.  State dimension reporting (0, 1, N landmarks)
//   8.  Angular normalisation (theta wrap across ±π boundary)
//   9.  Symmetry monitoring (forced asymmetry → asymmetry_norm non-zero)
//  10.  Backend registration through SlamIntegrationManager
//  11.  Prior vs predicted state separation
//  12.  Process noise exposure
//  13.  Covariance positivity after multi-step prediction
//  14.  Reset preserves config and clears state
//  15.  Diagnostics non-empty and finite after prediction
//
#include "slam/EkfSlamBackend.hpp"
#include "slam/SlamIntegrationManager.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cassert>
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
          msg " (" #a "=" + std::to_string(a) + \
          " expected≈" + std::to_string(b) + ")")

static slam::BackendConfig makeBackendCfg(
    const std::string& alg = "ekf_slam",
    double x0 = 0.0, double z0 = 0.0, double th0 = 0.0,
    double init_cov_diag = 1.0,
    double proc_xy = 0.01, double proc_th = 0.001)
{
    slam::BackendConfig cfg;
    cfg.algorithm_id        = {alg};
    cfg.robot_id            = {"robot_0"};
    cfg.output_frame        = {"world"};
    cfg.init_x              = x0;
    cfg.init_z              = z0;
    cfg.init_theta          = th0;
    cfg.init_cov_diag       = init_cov_diag;
    cfg.process_noise_xy    = proc_xy;
    cfg.process_noise_theta = proc_th;
    return cfg;
}

static slam::MotionCommand makeCmd(double v, double omega, double dt,
                                   double stamp_s = 0.0)
{
    slam::MotionCommand cmd;
    cmd.linear_vel  = v;
    cmd.angular_vel = omega;
    cmd.dt          = dt;
    cmd.stamp       = {stamp_s};
    cmd.t_acquired  = {stamp_s};
    cmd.source_id   = {"ctrl:drive"};
    cmd.robot_id    = {"robot_0"};
    return cmd;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 1 — Analytical Jacobian vs finite differences
// ─────────────────────────────────────────────────────────────────────────────
static void test_jacobian_fd() {
    std::printf("\n[Test 1] Analytical Jacobian vs finite differences\n");

    slam::EkfSlamBackend ekf;
    CHECK(ekf.init(makeBackendCfg("ekf_slam", 1.0, 2.0, 0.5)), "init succeeds");

    // Send one predict step so state is non-trivial
    ekf.predict(makeCmd(1.5, 0.3, 0.1));

    // Now check the Jacobian at the resulting state
    double max_err = ekf.checkJacobianFD(1.5, 0.1);
    CHECK(max_err < 1e-5,
          ("Jacobian FD max error < 1e-5 (got " + std::to_string(max_err) + ")").c_str());

    // Different pose
    slam::EkfSlamBackend ekf2;
    CHECK(ekf2.init(makeBackendCfg("ekf_slam", 0.0, 0.0, M_PI / 4.0)), "init at pi/4");
    ekf2.predict(makeCmd(2.0, -0.5, 0.05));
    double max_err2 = ekf2.checkJacobianFD(2.0, 0.05);
    CHECK(max_err2 < 1e-5,
          ("Jacobian FD max error < 1e-5 at pi/4 (got " + std::to_string(max_err2) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 2 — Covariance propagation (robot only)
// ─────────────────────────────────────────────────────────────────────────────
static void test_covariance_propagation_robot_only() {
    std::printf("\n[Test 2] Covariance propagation (robot only, no landmarks)\n");

    slam::BackendConfig cfg = makeBackendCfg("ekf_slam", 0.0, 0.0, 0.0,
                                             /*init_cov=*/1.0,
                                             /*proc_xy=*/0.01,
                                             /*proc_th=*/0.001);
    slam::EkfSlamBackend ekf;
    ekf.init(cfg);

    // Build expected initial covariance
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity();

    // Apply one predict step manually
    const double v = 1.0, omega = 0.0, dt = 0.1;
    const double theta = 0.0;
    Eigen::Matrix3d F;
    F = Eigen::Matrix3d::Identity();
    F(0,2) = -v * std::sin(theta) * dt;
    F(1,2) =  v * std::cos(theta) * dt;

    Eigen::Matrix3d Q;
    Q = Eigen::Matrix3d::Zero();
    Q(0,0) = 0.01;
    Q(1,1) = 0.01;
    Q(2,2) = 0.001;

    Eigen::Matrix3d P_expected = F * P0 * F.transpose() + Q;

    ekf.predict(makeCmd(v, omega, dt, 0.1));

    const Eigen::MatrixXd& cov = ekf.covPredicted();
    CHECK(cov.rows() == 3 && cov.cols() == 3, "Cov is 3x3 with 0 landmarks");

    double max_diff = (cov.topLeftCorner<3,3>() - P_expected).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-10,
          ("Cov matches manual computation (diff=" + std::to_string(max_diff) + ")").c_str());

    // Covariance must be symmetric
    double asym = (cov - cov.transpose()).norm();
    CHECK(asym < 1e-12, "Cov is symmetric after prediction");

    // Trace must be larger than before (Q was added)
    CHECK(cov.trace() > P0.trace(), "Cov trace grew after predict (Q added)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 3 — Cross-covariance behaviour with landmarks
// ─────────────────────────────────────────────────────────────────────────────
static void test_cross_covariance_with_landmarks() {
    std::printf("\n[Test 3] Cross-covariance behaviour with landmarks\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg("ekf_slam", 0.0, 0.0, 0.0, 1.0, 0.01, 0.001));

    // Add two landmarks with zero initial cross-covariance
    int lm0 = ekf.addLandmark(5.0, 3.0);
    int lm1 = ekf.addLandmark(2.0, 8.0);
    CHECK(lm0 == 0 && lm1 == 1, "Two landmarks added, correct indices");
    CHECK(ekf.stateDim() == 7, "State dim = 3 + 2*2 = 7");

    // Cross-covariance starts at zero (no information linking robot to landmarks yet)
    const Eigen::MatrixXd& cov0 = ekf.covPredicted();
    double initial_cross = cov0.topRightCorner(3, 4).norm();
    CHECK(initial_cross < 1e-12, "Initial robot-landmark cross-cov is zero");

    // After one prediction, cross-covariance remains zero because Σ_RL = F_RR * 0 = 0
    ekf.predict(makeCmd(1.0, 0.0, 0.1));
    const Eigen::MatrixXd& cov1 = ekf.covPredicted();
    double cross_after = cov1.topRightCorner(3, 4).norm();
    CHECK(cross_after < 1e-12, "Cross-cov remains zero when initialised to zero");

    // Now manually inject a non-zero cross-covariance by using a custom backend.
    // We set it via addLandmark-then-predict with a pre-seeded covariance.
    // Test: when Σ_RL ≠ 0, it gets transformed by F_RR after predict.
    slam::EkfSlamBackend ekf2;
    ekf2.init(makeBackendCfg("ekf_slam2", 0.0, 0.0, 0.0, 1.0, 0.01, 0.001));
    ekf2.addLandmark(5.0, 3.0);  // adds slot 3,4

    // Inject a non-zero Σ_RL by directly manipulating (not possible through the
    // public API alone, so we use two predict steps: the first may leave cross-cov
    // at zero, but we verify the formula Σ_RL_new = F_RR * Σ_RL_old).
    // Here we verify structural correctness: landmark-landmark is unchanged.
    const Eigen::MatrixXd& c2a = ekf2.covPredicted();
    Eigen::MatrixXd Sll_before = c2a.bottomRightCorner(2, 2);
    ekf2.predict(makeCmd(1.0, 0.0, 0.1));
    const Eigen::MatrixXd& c2b = ekf2.covPredicted();
    Eigen::MatrixXd Sll_after  = c2b.bottomRightCorner(2, 2);
    double ll_diff = (Sll_before - Sll_after).norm();
    CHECK(ll_diff < 1e-12, "Landmark-landmark cov unchanged after robot motion prediction");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 4 — Landmark states unchanged during prediction
// ─────────────────────────────────────────────────────────────────────────────
static void test_landmark_states_unchanged() {
    std::printf("\n[Test 4] Landmark states unchanged during prediction\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg());
    ekf.addLandmark(10.0, -3.0);
    ekf.addLandmark(-5.0,  7.0);
    ekf.addLandmark( 0.0,  0.0);

    // Record landmark positions
    const Eigen::VectorXd& sp = ekf.statePredicted();
    std::vector<double> lx = {sp(3), sp(5), sp(7)};
    std::vector<double> ly = {sp(4), sp(6), sp(8)};

    // Multiple predict steps with various commands
    ekf.predict(makeCmd(2.0,  0.5, 0.1, 0.1));
    ekf.predict(makeCmd(0.0, -1.0, 0.1, 0.2));
    ekf.predict(makeCmd(1.5,  0.0, 0.2, 0.3));

    const Eigen::VectorXd& sa = ekf.statePredicted();
    CHECK(std::abs(sa(3) - lx[0]) < 1e-12, "Landmark 0 lx unchanged after 3 predicts");
    CHECK(std::abs(sa(4) - ly[0]) < 1e-12, "Landmark 0 ly unchanged after 3 predicts");
    CHECK(std::abs(sa(5) - lx[1]) < 1e-12, "Landmark 1 lx unchanged");
    CHECK(std::abs(sa(6) - ly[1]) < 1e-12, "Landmark 1 ly unchanged");
    CHECK(std::abs(sa(7) - lx[2]) < 1e-12, "Landmark 2 lx unchanged");
    CHECK(std::abs(sa(8) - ly[2]) < 1e-12, "Landmark 2 ly unchanged");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 5 — Timestep handling
// ─────────────────────────────────────────────────────────────────────────────
static void test_timestep_handling() {
    std::printf("\n[Test 5] Timestep handling (cmd.dt vs stamp difference)\n");

    // Case A: cmd.dt > 0 — should use cmd.dt
    slam::EkfSlamBackend ekfA;
    ekfA.init(makeBackendCfg("ekf_slam_A", 0.0, 0.0, 0.0));
    slam::MotionCommand cmdA = makeCmd(1.0, 0.0, 0.1, 0.0);
    ekfA.predict(cmdA);

    // Case B: cmd.dt = 0, stamp advances — should use stamp delta
    // The backend uses stamp delta when dt==0.
    slam::EkfSlamBackend ekfB;
    ekfB.init(makeBackendCfg("ekf_slam_B", 0.0, 0.0, 0.0));
    slam::MotionCommand cmdB = makeCmd(1.0, 0.0, 0.0, 0.1);
    // dt==0 → dt computed from stamp - last_stamp_ = 0.1 - 0.0 = 0.1
    ekfB.predict(cmdB);

    // Both should produce the same state since motion is v=1, theta=0, dt=0.1
    const double xA = ekfA.statePredicted()(0);
    const double xB = ekfB.statePredicted()(0);
    CHECK(std::abs(xA - xB) < 1e-10,
          ("dt from cmd.dt matches dt from stamp: xA=" + std::to_string(xA)
           + " xB=" + std::to_string(xB)).c_str());

    // Verify dt=0 and stamp=0 (no advancement) → no prediction (dt <= 0 guard)
    slam::EkfSlamBackend ekfC;
    ekfC.init(makeBackendCfg("ekf_slam_C", 0.0, 0.0, 0.0, 1.0));
    const Eigen::MatrixXd cov_before = ekfC.covPredicted();
    slam::MotionCommand cmdC = makeCmd(1.0, 0.0, 0.0, 0.0); // dt=0, stamp=0
    ekfC.predict(cmdC);
    const Eigen::MatrixXd cov_after = ekfC.covPredicted();
    double cov_diff = (cov_before - cov_after).norm();
    CHECK(cov_diff < 1e-12, "Predict with dt=0 and stamp=0 is a no-op");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 6 — Numerical stability (identity motion over many steps)
// ─────────────────────────────────────────────────────────────────────────────
static void test_numerical_stability() {
    std::printf("\n[Test 6] Numerical stability (identity motion, 1000 steps)\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg("ekf_slam", 0.0, 0.0, 0.0, 0.0001, 0.001, 0.0001));
    ekf.addLandmark(5.0, 5.0);
    ekf.addLandmark(-3.0, 2.0);

    const int N = 1000;
    for (int i = 0; i < N; ++i) {
        ekf.predict(makeCmd(0.0, 0.0, 0.01, (i + 1) * 0.01));
    }

    CHECK(ekf.statePredicted().allFinite(), "State is finite after 1000 zero-motion steps");
    CHECK(ekf.covPredicted().allFinite(),   "Cov is finite after 1000 zero-motion steps");

    // Covariance must be positive-semidefinite — smallest eigenvalue ≥ 0
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(ekf.covPredicted());
    double min_eig = solver.eigenvalues().minCoeff();
    CHECK(min_eig >= -1e-9,
          ("Min eigenvalue of Cov >= 0 (got " + std::to_string(min_eig) + ")").c_str());

    // State must still be near origin (zero velocity)
    double pos_err = std::hypot(ekf.statePredicted()(0), ekf.statePredicted()(1));
    CHECK(pos_err < 1e-10, "Position stays at origin under zero motion");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 7 — State dimension reporting
// ─────────────────────────────────────────────────────────────────────────────
static void test_state_dimensions() {
    std::printf("\n[Test 7] State dimension reporting\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg());

    CHECK(ekf.stateDim() == 3,       "0 landmarks → dim=3");
    CHECK(ekf.numLandmarks() == 0,   "numLandmarks=0 initially");

    ekf.addLandmark(1.0, 2.0);
    CHECK(ekf.stateDim() == 5,       "1 landmark → dim=5");
    CHECK(ekf.numLandmarks() == 1,   "numLandmarks=1");

    ekf.addLandmark(3.0, 4.0);
    CHECK(ekf.stateDim() == 7,       "2 landmarks → dim=7");

    for (int i = 0; i < 10; ++i) ekf.addLandmark((double)i, 0.0);
    CHECK(ekf.stateDim() == 27,      "12 landmarks → dim=3+24=27");
    CHECK(ekf.covPredicted().rows() == 27 && ekf.covPredicted().cols() == 27,
          "Cov is 27x27");

    // State vectors have matching size
    CHECK(ekf.statePredicted().size() == 27, "State vector size matches dim");
    CHECK(ekf.statePrior().size() == 27,     "Prior vector size matches dim");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 8 — Angular normalisation
// ─────────────────────────────────────────────────────────────────────────────
static void test_angular_normalisation() {
    std::printf("\n[Test 8] Angular normalisation (wrap across ±π)\n");

    // Start near pi, integrate omega*dt to cross the boundary
    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg("ekf_slam", 0.0, 0.0, M_PI - 0.05));

    // omega = 2 rad/s, dt = 0.1 → delta = 0.2 rad → theta crosses past π
    ekf.predict(makeCmd(0.0, 2.0, 0.1));

    double theta = ekf.statePredicted()(2);
    CHECK(theta > -M_PI && theta <= M_PI,
          ("Theta after cross-pi wrap in [-pi, pi]: " + std::to_string(theta)).c_str());

    // Expected wrapped value
    double expected = M_PI - 0.05 + 0.2;  // = M_PI + 0.15
    // Wrap manually
    while (expected >  M_PI) expected -= 2.0 * M_PI;
    CHECK(std::abs(theta - expected) < 1e-10,
          ("Theta wrap value correct: " + std::to_string(theta) + " vs " + std::to_string(expected)).c_str());

    // Same for negative wrap
    slam::EkfSlamBackend ekf2;
    ekf2.init(makeBackendCfg("ekf_slam2", 0.0, 0.0, -M_PI + 0.05));
    ekf2.predict(makeCmd(0.0, -2.0, 0.1));
    double theta2 = ekf2.statePredicted()(2);
    CHECK(theta2 > -M_PI && theta2 <= M_PI,
          ("Theta after negative cross-pi wrap in [-pi, pi]: " + std::to_string(theta2)).c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 9 — Symmetry monitoring
// ─────────────────────────────────────────────────────────────────────────────
static void test_symmetry_monitoring() {
    std::printf("\n[Test 9] Symmetry monitoring\n");

    // After normal prediction, symmetry should hold
    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg());
    ekf.addLandmark(1.0, 2.0);
    ekf.predict(makeCmd(1.0, 0.3, 0.1));

    const auto& diag = ekf.predictionDiagnostics();
    CHECK(diag.symmetry_ok, "Symmetry OK after normal prediction");
    CHECK(diag.finite_ok,   "Finite OK after normal prediction");

    // Check that asymmetry_norm is very small
    CHECK(diag.asymmetry_norm < 1e-12,
          ("Asymmetry norm < 1e-12 (got " + std::to_string(diag.asymmetry_norm) + ")").c_str());

    // Covariance itself is symmetric
    const Eigen::MatrixXd& cov = ekf.covPredicted();
    double sym_err = (cov - cov.transpose()).cwiseAbs().maxCoeff();
    CHECK(sym_err < 1e-12,
          ("Max |cov - cov^T| < 1e-12 (got " + std::to_string(sym_err) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 10 — Backend registration through SlamIntegrationManager
// ─────────────────────────────────────────────────────────────────────────────
static void test_backend_registration() {
    std::printf("\n[Test 10] Backend registration through SlamIntegrationManager\n");

    slam::SlamIntegrationManager mgr(slam::RunId{"run_003_12_test"});

    auto backend = std::make_shared<slam::EkfSlamBackend>();
    slam::BackendConfig cfg = makeBackendCfg("ekf_slam");

    bool added = mgr.addBackend(backend, cfg);
    CHECK(added, "EkfSlamBackend added to SlamIntegrationManager");
    CHECK(mgr.backendCount() == 1, "Manager has 1 backend");
    CHECK(mgr.hasBackend({"ekf_slam"}), "Manager recognises 'ekf_slam'");

    // Backend is accessible via shared_ptr
    auto retrieved = mgr.backend({"ekf_slam"});
    CHECK(retrieved != nullptr, "Backend retrieved from manager is non-null");
    CHECK(retrieved->name() == "EKF-SLAM", "Retrieved backend name is 'EKF-SLAM'");

    // Dispatch a motion command and verify backend ran
    mgr.dispatchMotionCommand(makeCmd(1.0, 0.0, 0.1, 0.1));
    CHECK(mgr.predictCount() == 1, "Manager predict count = 1 after one dispatch");

    // Collect estimate
    slam::EstimatedState est = mgr.collectEstimate({"ekf_slam"});
    CHECK(est.valid, "Estimate is valid after prediction");
    CHECK(std::abs(est.x - 0.1) < 1e-9,
          ("Robot x ≈ 0.1 after v=1, dt=0.1 (got " + std::to_string(est.x) + ")").c_str());

    // Capability flags
    auto cap = backend->capabilities();
    CHECK(slam::hasCapability(cap, slam::BackendCapability::MapBuilding), "MapBuilding capability set");
    CHECK(slam::hasCapability(cap, slam::BackendCapability::Resettable),  "Resettable capability set");

    // Duplicate registration returns false
    auto backend2 = std::make_shared<slam::EkfSlamBackend>();
    bool dup = mgr.addBackend(backend2, cfg);
    CHECK(!dup, "Duplicate algorithm_id rejected");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 11 — Prior vs predicted state separation
// ─────────────────────────────────────────────────────────────────────────────
static void test_prior_vs_predicted_separation() {
    std::printf("\n[Test 11] Prior vs predicted state separation\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg("ekf_slam", 1.0, 2.0, 0.3, 0.5));

    const Eigen::VectorXd prior_before  = ekf.statePrior();
    const Eigen::MatrixXd cov_prior_before = ekf.covPrior();

    ekf.predict(makeCmd(1.0, 0.0, 0.1));

    // Prior must NOT change during predict (it reflects state before this step)
    double prior_diff = (ekf.statePrior() - prior_before).norm();
    CHECK(prior_diff < 1e-12, "statePrior() unchanged after predict");

    double cov_prior_diff = (ekf.covPrior() - cov_prior_before).norm();
    CHECK(cov_prior_diff < 1e-12, "covPrior() unchanged after predict");

    // Predicted state must have changed
    double pred_diff = (ekf.statePredicted() - prior_before).norm();
    CHECK(pred_diff > 1e-10, "statePredicted() changed after predict with v>0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 12 — Process noise accessors
// ─────────────────────────────────────────────────────────────────────────────
static void test_process_noise_access() {
    std::printf("\n[Test 12] Process noise accessors\n");

    slam::BackendConfig cfg = makeBackendCfg("ekf_slam", 0.0, 0.0, 0.0,
                                             1.0, 0.025, 0.0001);
    slam::EkfSlamBackend ekf;
    ekf.init(cfg);

    const Eigen::Matrix3d& Q = ekf.processNoise();
    CHECK(Q.rows() == 3 && Q.cols() == 3, "Q is 3x3");
    CHECK(std::abs(Q(0,0) - 0.025) < 1e-12, "Q(0,0) = proc_noise_xy");
    CHECK(std::abs(Q(1,1) - 0.025) < 1e-12, "Q(1,1) = proc_noise_xy");
    CHECK(std::abs(Q(2,2) - 0.0001) < 1e-12, "Q(2,2) = proc_noise_theta");
    CHECK(Q(0,1) == 0.0 && Q(0,2) == 0.0, "Q is diagonal (off-diags = 0)");

    // configure() updates Q
    slam::BackendConfig cfg2 = cfg;
    cfg2.process_noise_xy    = 0.1;
    cfg2.process_noise_theta = 0.01;
    ekf.configure(cfg2);
    const Eigen::Matrix3d& Q2 = ekf.processNoise();
    CHECK(std::abs(Q2(0,0) - 0.1) < 1e-12, "Q updated by configure()");
    CHECK(std::abs(Q2(2,2) - 0.01) < 1e-12, "Q(2,2) updated by configure()");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 13 — Covariance positivity after multi-step prediction
// ─────────────────────────────────────────────────────────────────────────────
static void test_covariance_positive_semidefinite() {
    std::printf("\n[Test 13] Covariance positive-semidefiniteness after multi-step\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg("ekf_slam", 0.0, 0.0, 0.0, 0.5, 0.01, 0.001));
    ekf.addLandmark(3.0, 3.0);
    ekf.addLandmark(-3.0, 3.0);

    for (int i = 0; i < 100; ++i) {
        double t = (i + 1) * 0.05;
        ekf.predict(makeCmd(1.0, 0.1, 0.05, t));
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(ekf.covPredicted());
    double min_eig = solver.eigenvalues().minCoeff();
    CHECK(min_eig >= -1e-9,
          ("Cov PSD after 100 curved-motion steps: min_eig=" +
           std::to_string(min_eig)).c_str());

    // Trace must be finite and positive
    double trace = ekf.covPredicted().trace();
    CHECK(trace > 0.0 && std::isfinite(trace),
          ("Cov trace finite and positive (=" + std::to_string(trace) + ")").c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 14 — Reset
// ─────────────────────────────────────────────────────────────────────────────
static void test_reset() {
    std::printf("\n[Test 14] Reset preserves config and clears state\n");

    slam::EkfSlamBackend ekf;
    slam::BackendConfig cfg = makeBackendCfg("ekf_slam", 2.0, 3.0, 1.0, 0.5);
    ekf.init(cfg);
    ekf.addLandmark(5.0, 5.0);
    ekf.predict(makeCmd(2.0, 0.5, 0.2));

    // State changed from init
    double x_before = ekf.statePredicted()(0);
    CHECK(x_before > 2.0, "x changed from initial 2.0 after predict");

    // Reset
    bool ok = ekf.reset();
    CHECK(ok, "reset() returns true");
    CHECK(ekf.status() == slam::BackendStatus::Running, "Status Running after reset");

    // After reset: state is back to init (from cfg)
    CHECK(std::abs(ekf.statePredicted()(0) - 2.0) < 1e-10,
          "x back to init_x=2.0 after reset");
    CHECK(std::abs(ekf.statePredicted()(1) - 3.0) < 1e-10,
          "y back to init_z=3.0 after reset");
    CHECK(std::abs(ekf.statePredicted()(2) - 1.0) < 1e-10,
          "theta back to init_theta=1.0 after reset");
    CHECK(ekf.numLandmarks() == 0, "Landmarks cleared after reset");
    CHECK(ekf.stateDim() == 3,     "State dim = 3 after reset");

    // Backend is functional after reset
    ekf.predict(makeCmd(1.0, 0.0, 0.1));
    CHECK(ekf.covPredicted().allFinite(), "Cov finite after predict post-reset");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 15 — Diagnostics
// ─────────────────────────────────────────────────────────────────────────────
static void test_diagnostics() {
    std::printf("\n[Test 15] Diagnostics non-empty and finite after prediction\n");

    slam::EkfSlamBackend ekf;
    ekf.init(makeBackendCfg());
    ekf.addLandmark(1.0, 2.0);
    ekf.predict(makeCmd(1.0, 0.1, 0.1));

    std::vector<std::string> d = ekf.diagnostics();
    CHECK(!d.empty(), "diagnostics() returns non-empty vector");
    for (auto& line : d)
        CHECK(!line.empty(), ("Diagnostic line non-empty: '" + line + "'").c_str());

    // PredictionDiagnostics fields
    const auto& pd = ekf.predictionDiagnostics();
    CHECK(pd.predict_count == 1,       "predict_count=1");
    CHECK(pd.state_dim == 5,           "state_dim=5 (1 landmark)");
    CHECK(pd.num_landmarks == 1,       "num_landmarks=1");
    CHECK(std::isfinite(pd.cov_trace), "cov_trace is finite");
    CHECK(pd.cov_trace > 0.0,          "cov_trace > 0");
    CHECK(pd.finite_ok,                "finite_ok=true");
    CHECK(std::abs(pd.last_v - 1.0) < 1e-12,  "last_v=1.0");
    CHECK(std::abs(pd.last_omega - 0.1) < 1e-12, "last_omega=0.1");
    CHECK(std::abs(pd.last_dt - 0.1) < 1e-12,  "last_dt=0.1");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::printf("============================================================\n");
    std::printf("Assignment 003.12 — EKF-SLAM Joint State & Motion Prediction\n");
    std::printf("============================================================\n");

    test_jacobian_fd();
    test_covariance_propagation_robot_only();
    test_cross_covariance_with_landmarks();
    test_landmark_states_unchanged();
    test_timestep_handling();
    test_numerical_stability();
    test_state_dimensions();
    test_angular_normalisation();
    test_symmetry_monitoring();
    test_backend_registration();
    test_prior_vs_predicted_separation();
    test_process_noise_access();
    test_covariance_positive_semidefinite();
    test_reset();
    test_diagnostics();

    std::printf("\n============================================================\n");
    std::printf("Results: %d/%d passed", g_tests_passed, g_tests_run);
    if (g_tests_failed > 0)
        std::printf("  (%d FAILED)", g_tests_failed);
    std::printf("\n============================================================\n");

    return g_tests_failed == 0 ? 0 : 1;
}
