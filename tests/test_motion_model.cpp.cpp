// test_motion_model.cpp — Unit tests for MotionModel, EKF, SyntheticPoseSensor
// Tests:
//  1. Motion-model nominal prediction
//  2. Angle wrapping at ±pi boundary
//  3. Jacobian finite-difference check
//  4. EKF prediction (covariance grows)
//  5. EKF measurement update (covariance shrinks, estimate moves toward measurement)
//  6. EKF Joseph form preserves symmetry
//  7. Finite-valued state and covariance
//  8. Deterministic sensor noise from fixed seed
//  9. Headless smoke test: run 200 steps, EKF stays valid, RMSE < threshold
#include "../include/MotionModel.hpp"
#include "../include/ExtendedKalmanFilter.hpp"
#include "../include/SyntheticPoseSensor.hpp"
#include "../include/RigidBody.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <cmath>
#include <cassert>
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
    Eigen::Vector3d x0{0, 0, 0};  // at origin, facing +z (theta=0)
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
        // EKF should not diverge to NaN/Inf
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
        // Ground truth evolves WITH noise
        true_state = motion.propagate(true_state, v, omega, dt);

        // EKF prediction
        ekf.predict(v, omega, dt, motion.Q);

        // Sensor update every 5 steps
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

// ── Test 10: Physics engine — gravity, contact ────────────────────────────
void test_physics_gravity_contact() {
    ChPhysicsSystem world;
    ChBody body;
    body.mass = 1.0;
    body.inertia = Eigen::Matrix3d::Identity() * 0.1;
    body.half_dims = {0.25, 0.15, 0.4};
    body.pos = {0, body.half_dims.y(), 0};  // resting on ground
    world.addBody(&body);

    // Step a few times — body should stay near ground
    for (int i=0; i<100; ++i) world.DoStepDynamics(0.005);
    double height = body.pos.y() - body.half_dims.y();
    TEST("physics: body rests on ground (|height|<0.05)", std::abs(height) < 0.05);

    // Drop from height
    ChBody body2;
    body2.mass = 1.0; body2.inertia = Eigen::Matrix3d::Identity() * 0.1;
    body2.half_dims = {0.25, 0.15, 0.4};
    body2.pos = {5, 3.0, 0};
    world.addBody(&body2);
    // 2000 steps x 0.005s = 10s — enough to settle from 3m with damping
    for (int i=0; i<2000; ++i) world.DoStepDynamics(0.005);
    double h2 = body2.pos.y() - body2.half_dims.y();
    TEST("physics: dropped body lands on ground (|h|<0.15)", std::abs(h2) < 0.15);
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
    test_physics_gravity_contact();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
