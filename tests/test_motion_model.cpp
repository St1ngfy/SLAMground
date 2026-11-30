// test_motion_model.cpp — Unit tests for MotionModel, EKF, SyntheticPoseSensor
// Tests:
//  1. Motion-model nominal prediction
//  2. Angle wrapping at ±pi boundary
//  3. Jacobian finite-difference check
//  4. EKF prediction (covariance grows)
//  5. EKF measurement update (covariance shrinks, estimate moves toward measurement)
//  6. EKF Joseph form preserves symmetry
//  7. Finite-valued state and covariance
//  8. Deterministic sensor-noise generation from a fixed seed
//  9. Headless smoke test: run 200 steps, EKF stays valid, RMSE < threshold
#include "../include/MotionModel.hpp"
#include "../include/ExtendedKalmanFilter.hpp"
#include "../include/SyntheticPoseSensor.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <cmath>
#include <iomanip>

// ── Helpers ────────────────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;

#define TEST(name, cond) do { \
    bool _ok = (cond); \
    std::cout << (_ok ? "[PASS] " : "[FAIL] ") << (name) << "\n"; \
    if (_ok) ++g_pass; else ++g_fail; \
} while(0)

static bool nearly(double a, double b, double tol=1e-6) {
    return std::abs(a-b) < tol;
}
static bool nearlyM(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double tol=1e-6) {
    return (A-B).cwiseAbs().maxCoeff() < tol;
}
static bool isSymmetric(const Eigen::Matrix3d& M, double tol=1e-8) {
    return (M - M.transpose()).cwiseAbs().maxCoeff() < tol;
}
static bool isPosDef(const Eigen::Matrix3d& M) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(M);
    return (es.info() == Eigen::Success) && (es.eigenvalues()(0) > -1e-10);
}

// ── Test 1: Motion model nominal prediction ───────────────────────────────
void test_motion_model_nominal() {
    Eigen::Vector3d x0{0, 0, 0};  // at origin, facing +x (theta=0)
    double v = 1.0, omega = 0.0, dt = 1.0;
    Eigen::Vector3d x1 = MotionModel::f(x0, v, omega, dt);
    // With theta=0: dx=v*cos(0)*dt=1, dy=v*sin(0)*dt=0, dtheta=0
    TEST("motion_model: straight ahead x",  nearly(x1(0), 1.0));
    TEST("motion_model: straight ahead y",  nearly(x1(1), 0.0));
    TEST("motion_model: straight ahead θ",  nearly(x1(2), 0.0));

    // Turning: omega = pi/2 rad/s, dt=1 -> theta = pi/2
    Eigen::Vector3d x2 = MotionModel::f(x0, 0.0, M_PI/2.0, 1.0);
    TEST("motion_model: turn θ",  nearly(x2(2), M_PI/2.0, 1e-5));
}

// ── Test 2: Angle wrapping ─────────────────────────────────────────────────
void test_angle_wrapping() {
    TEST("wrapAngle: 0",          nearly(wrapAngle(0.0), 0.0));
    TEST("wrapAngle: pi",         nearly(wrapAngle(M_PI), M_PI, 1e-9));
    TEST("wrapAngle: -pi",        nearly(wrapAngle(-M_PI), M_PI, 1e-9) ||
                                  nearly(wrapAngle(-M_PI), -M_PI, 1e-9));  // boundary
    TEST("wrapAngle: 3pi",        nearly(wrapAngle(3*M_PI), M_PI, 1e-5));
    TEST("wrapAngle: -3pi",       nearly(wrapAngle(-3*M_PI), -M_PI, 1e-5) ||
                                  nearly(wrapAngle(-3*M_PI),  M_PI, 1e-5));
    TEST("wrapAngle: 2pi->0",     nearly(wrapAngle(2*M_PI), 0.0, 1e-5));
    TEST("wrapAngle: neg small",  nearly(wrapAngle(-0.1), -0.1));
}

// ── Test 3: Jacobian finite-difference check ──────────────────────────────
void test_jacobian_fd() {
    Eigen::Vector3d x{1.0, 2.0, 0.5};
    double v=1.2, omega=0.3, dt=0.05;
    Eigen::Matrix3d F = MotionModel::jacobian(x, v, dt);

    // Finite-difference approximation
    double eps = 1e-5;
    Eigen::Matrix3d Ffd;
    Eigen::Vector3d x_nom = MotionModel::f(x, v, omega, dt);
    for (int j=0; j<3; ++j) {
        Eigen::Vector3d xp = x; xp(j) += eps;
        Eigen::Vector3d fp = MotionModel::f(xp, v, omega, dt);
        Ffd.col(j) = (fp - x_nom) / eps;
    }
    // Allow generous tolerance (nominal vs Jacobian at x, not x_nom)
    double diff = (F - Ffd).cwiseAbs().maxCoeff();
    TEST("jacobian fd check", diff < 0.02);
}

// ── Test 4: EKF prediction — covariance grows ─────────────────────────────
void test_ekf_prediction_grows() {
    ExtendedKalmanFilter ekf;
    Eigen::Vector3d x0{0,0,0};
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.1;
    ekf.init(x0, P0);

    Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() * 0.01;
    double P0_trace = P0.trace();
    ekf.predict(1.0, 0.1, 0.05, Q);
    double P1_trace = ekf.cov.trace();
    TEST("ekf_predict: covariance grows",  P1_trace > P0_trace);
    TEST("ekf_predict: state finite",      ekf.state.allFinite());
    TEST("ekf_predict: cov finite",        ekf.cov.allFinite());
    TEST("ekf_predict: cov symmetric",     isSymmetric(ekf.cov));
    TEST("ekf_predict: cov pos-semi-def",  isPosDef(ekf.cov));
}

// ── Test 5: EKF update — covariance shrinks, estimate moves ───────────────
void test_ekf_update_shrinks() {
    ExtendedKalmanFilter ekf;
    Eigen::Vector3d x0{0,0,0};
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 1.0;
    ekf.init(x0, P0);

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
    Eigen::Vector3d z{2.0, 3.0, 0.5};  // measurement far from prior

    double P_before = ekf.cov.trace();
    ekf.update(z, R, H);
    double P_after  = ekf.cov.trace();

    TEST("ekf_update: covariance shrinks",      P_after < P_before);
    TEST("ekf_update: state moved toward z_x",  std::abs(ekf.state(0)) > 0.5);
    TEST("ekf_update: state finite",            ekf.state.allFinite());
    TEST("ekf_update: cov symmetric",           isSymmetric(ekf.cov));
    TEST("ekf_update: cov pos-semi-def",        isPosDef(ekf.cov));
}

// ── Test 6: Joseph form preserves symmetry across many cycles ─────────────
void test_covariance_symmetry_long_run() {
    ExtendedKalmanFilter ekf;
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.5;
    ekf.init({0,0,0}, P0);
    Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * 0.05;
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();

    bool all_sym = true;
    for (int i=0; i<50; ++i) {
        ekf.predict(0.5, 0.1, 0.02, Q);
        Eigen::Vector3d z{(double)i*0.01, 0, 0};
        ekf.update(z, R, H);
        if (!isSymmetric(ekf.cov, 1e-7)) all_sym = false;
    }
    TEST("cov symmetry (50 cycles)", all_sym);
    TEST("ekf valid after 50 cycles", ekf.valid);
}

// ── Test 7: Finite-valued state after update with bad measurement ──────────
void test_ekf_finite_values() {
    ExtendedKalmanFilter ekf;
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity();
    ekf.init({0,0,0}, P0);
    Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() * 0.1;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * 1.0;
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();

    for (int i=0; i<200; ++i) {
        ekf.predict(1.0, 0.2, 0.01, Q);
        Eigen::Vector3d z{std::cos(i*0.1), std::sin(i*0.1), i*0.01};
        ekf.update(z, R, H);
    }
    TEST("no NaN/Inf in state (200 cycles)", ekf.state.allFinite());
    TEST("no NaN/Inf in cov (200 cycles)",   ekf.cov.allFinite());
}

// ── Test 8: Deterministic sensor noise from fixed seed ────────────────────
void test_sensor_determinism() {
    SyntheticPoseSensor s1(0.1, 0.05);
    SyntheticPoseSensor s2(0.1, 0.05);
    s1.setSeed(1234); s2.setSeed(1234);

    Eigen::Vector3d truth{1.0, 2.0, 0.3};
    Eigen::Vector3d z1 = s1.measure(truth);
    Eigen::Vector3d z2 = s2.measure(truth);
    TEST("sensor determinism (same seed)", nearlyM(z1, z2, 1e-12));

    // Different seeds should (with overwhelming probability) differ
    SyntheticPoseSensor s3(0.1, 0.05);
    s3.setSeed(9999);
    Eigen::Vector3d z3 = s3.measure(truth);
    TEST("sensor non-determinism (diff seed)", !nearlyM(z1, z3, 1e-6));
}

// ── Test 9: Headless smoke test ───────────────────────────────────────────
void test_smoke_headless() {
    MotionModel motion(0.05, 0.01);
    SyntheticPoseSensor sensor(0.1, 0.05);
    ExtendedKalmanFilter ekf;
    motion.setSeed(42);
    sensor.setSeed(43);

    Eigen::Vector3d true_state{0, 0, 0};
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.5;
    ekf.init(true_state, P0);

    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
    double v = 0.8, omega = 0.1, dt = 0.02;
    double sum_sq = 0;
    int N = 200;

    for (int i=0; i<N; ++i) {
        true_state = motion.propagate(true_state, v, omega, dt);
        ekf.predict(v, omega, dt, motion.Q);
        if (i % 5 == 0) {
            Eigen::Vector3d z = sensor.measure(true_state);
            ekf.update(z, sensor.R, H);
        }
        double dx = true_state(0) - ekf.state(0);
        double dy = true_state(1) - ekf.state(1);
        sum_sq += dx*dx + dy*dy;
    }
    double rmse = std::sqrt(sum_sq / N);

    TEST("smoke: ekf valid",       ekf.valid);
    TEST("smoke: state finite",    ekf.state.allFinite());
    TEST("smoke: cov finite",      ekf.cov.allFinite());
    TEST("smoke: rmse < 1.0 m",    rmse < 1.0);

    std::cout << "  [INFO] Headless RMSE over " << N << " steps: "
              << std::fixed << std::setprecision(4) << rmse << " m\n";
}

// ── Test 10: Motion model Z convention (Chrono XZ ground plane) ────────────
// Chrono +Y rotation takes local +X toward -Z.
// With theta=0 and v=1 for dt=1: dx=1, dz=0  (facing +X, no rotation)
// With theta=pi/2 (facing toward -Z) and v=1 for dt=1: dx=0, dz=-1
// With theta=-pi/2 (facing toward +Z) and v=1 for dt=1: dx=0, dz=+1
void test_motion_model_xz_convention() {
    using M = MotionModel;

    // Theta=0: forward along +X
    Eigen::Vector3d x0{0,0,0};
    Eigen::Vector3d x1 = M::f(x0, 1.0, 0.0, 1.0);
    TEST("xz_convention: theta=0, dx=1",  nearly(x1(0),  1.0));
    TEST("xz_convention: theta=0, dz=0",  nearly(x1(1),  0.0));

    // Theta=pi/2: +Y rotation places forward toward -Z
    Eigen::Vector3d x2 = M::f({0,0,M_PI/2.0}, 1.0, 0.0, 1.0);
    TEST("xz_convention: theta=pi/2, dx=0", nearly(x2(0),  0.0, 1e-6));
    TEST("xz_convention: theta=pi/2, dz=-1",nearly(x2(1), -1.0, 1e-6));

    // Theta=-pi/2: forward toward +Z
    Eigen::Vector3d x3 = M::f({0,0,-M_PI/2.0}, 1.0, 0.0, 1.0);
    TEST("xz_convention: theta=-pi/2, dx=0",  nearly(x3(0), 0.0, 1e-6));
    TEST("xz_convention: theta=-pi/2, dz=+1", nearly(x3(1), 1.0, 1e-6));
}

// ── Test 11: Jacobian matches finite difference (updated convention) ────────
void test_jacobian_fd_xz() {
    // Re-run the FD check with an off-axis theta to exercise the -cos row
    Eigen::Vector3d x{0.5, -1.0, 1.2};
    double v = 0.8, omega = 0.0, dt = 0.02;
    Eigen::Matrix3d F = MotionModel::jacobian(x, v, dt);

    double eps = 1e-5;
    Eigen::Matrix3d Ffd;
    Eigen::Vector3d x_nom = MotionModel::f(x, v, omega, dt);
    for (int j = 0; j < 3; ++j) {
        Eigen::Vector3d xp = x; xp(j) += eps;
        Eigen::Vector3d fp = MotionModel::f(xp, v, omega, dt);
        Ffd.col(j) = (fp - x_nom) / eps;
    }
    double diff = (F - Ffd).cwiseAbs().maxCoeff();
    TEST("jacobian_fd_xz: F(0,2)=-v*sin(theta)*dt", nearly(F(0,2), -v*std::sin(x(2))*dt));
    TEST("jacobian_fd_xz: F(1,2)=-v*cos(theta)*dt", nearly(F(1,2), -v*std::cos(x(2))*dt));
    TEST("jacobian_fd_xz: FD agreement",             diff < 0.02);
}

// ── Test 12: Heading extraction full range (replaces Q_to_Euler123 bug) ─────
// Simulate the heading extraction without Chrono by using the math directly:
//   ChronoGetYaw(Q_from_AngY(a)) = atan2(-fwd_z, fwd_x)
//   where fwd_x = cos(a), fwd_z = -sin(a)
//   => atan2(-(-sin(a)), cos(a)) = atan2(sin(a), cos(a)) = a (wrapped to [-pi,pi])
void test_heading_extraction_full_range() {
    auto extract_heading = [](double body_yaw) -> double {
        // mirrors ChronoGetYaw: fwd = Rotate(+X) = (cos(yaw), 0, -sin(yaw))
        double fwd_x = std::cos(body_yaw);
        double fwd_z = -std::sin(body_yaw);
        return std::atan2(-fwd_z, fwd_x);  // = atan2(sin(yaw), cos(yaw)) = yaw
    };

    // Old method: -asin(2*(0 - cos(a/2)*sin(a/2))) = asin(sin(a))  ← folds past ±pi/2
    auto old_euler_y = [](double a) -> double {
        double m0 = std::cos(a/2), m2 = std::sin(a/2);
        return -std::asin(2 * (0 - m0*m2));  // = asin(sin(a))
    };

    // The new method must return the body_yaw directly for the full range
    TEST("heading: 0.0 rad",   nearly(extract_heading(0.0),    0.0,    1e-9));
    TEST("heading: 1.0 rad",   nearly(extract_heading(1.0),    1.0,    1e-9));
    TEST("heading: 2.0 rad",   nearly(extract_heading(2.0),    2.0,    1e-9));
    TEST("heading: pi rad",    nearly(extract_heading(M_PI),   M_PI,   1e-9) ||
                               nearly(extract_heading(M_PI),  -M_PI,   1e-9));
    TEST("heading: -1.0 rad",  nearly(extract_heading(-1.0),  -1.0,    1e-9));
    TEST("heading: -2.0 rad",  nearly(extract_heading(-2.0),  -2.0,    1e-9));

    // Confirm the old Euler method was broken at 2 rad
    double old_at_2 = old_euler_y(2.0);
    TEST("heading_old: 2 rad was ~1.14 (confirms bug)", std::abs(old_at_2 - 1.1416) < 0.001);

    // New method must NOT fold at ±pi/2
    bool new_full_range = nearly(extract_heading(2.0), 2.0, 1e-6) &&
                          nearly(extract_heading(-2.0), -2.0, 1e-6);
    TEST("heading_new: full range (no fold at 90 deg)", new_full_range);
}

// ── Test 13: EKF straight-line displacement in XZ convention ───────────────
// Start at origin, theta=0, drive forward. EKF should predict x increases, z unchanged.
// Then theta=pi/2, drive forward. EKF should predict x unchanged, z decreases.
void test_ekf_xz_displacement() {
    ExtendedKalmanFilter ekf;
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix3d Q  = Eigen::Matrix3d::Zero();  // deterministic

    // Facing +X (theta=0), drive forward
    ekf.init({0,0,0}, P0);
    ekf.predict(1.0, 0.0, 1.0, Q);
    TEST("ekf_xz: facing+X, x increases", ekf.state(0) > 0.5);
    TEST("ekf_xz: facing+X, z near 0",   std::abs(ekf.state(1)) < 0.01);

    // Facing -Z (theta=pi/2, Chrono forward faces -Z), drive forward
    ekf.init({0,0,M_PI/2.0}, P0);
    ekf.predict(1.0, 0.0, 1.0, Q);
    TEST("ekf_xz: theta=pi/2, x near 0",  std::abs(ekf.state(0)) < 0.01);
    TEST("ekf_xz: theta=pi/2, z < 0",     ekf.state(1) < -0.5);

    // Facing +Z (theta=-pi/2, Chrono forward faces +Z), drive forward
    ekf.init({0,0,-M_PI/2.0}, P0);
    ekf.predict(1.0, 0.0, 1.0, Q);
    TEST("ekf_xz: theta=-pi/2, x near 0", std::abs(ekf.state(0)) < 0.01);
    TEST("ekf_xz: theta=-pi/2, z > 0",    ekf.state(1) > 0.5);
}

// ── Test 14: Turning direction consistency ─────────────────────────────────
// Positive omega -> positive theta change. Negative omega -> negative theta change.
// This validates the EKF angular convention independent of Chrono.
void test_turning_direction() {
    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.01;

    ExtendedKalmanFilter ekf;
    ekf.init({0,0,0}, P0);
    ekf.predict(0.0, 0.5, 1.0, Q);  // positive omega, no translation
    TEST("turn: positive omega -> theta > 0", ekf.state(2) > 0.3);

    ekf.init({0,0,0}, P0);
    ekf.predict(0.0, -0.5, 1.0, Q);  // negative omega
    TEST("turn: negative omega -> theta < 0", ekf.state(2) < -0.3);
}

// ── main ──────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Robotics Simulator Unit Tests ===\n\n";

    test_motion_model_nominal();
    test_angle_wrapping();
    test_jacobian_fd();
    test_ekf_prediction_grows();
    test_ekf_update_shrinks();
    test_covariance_symmetry_long_run();
    test_ekf_finite_values();
    test_sensor_determinism();
    test_smoke_headless();
    // Chrono XZ convention regression tests
    test_motion_model_xz_convention();
    test_jacobian_fd_xz();
    test_heading_extraction_full_range();
    test_ekf_xz_displacement();
    test_turning_direction();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
