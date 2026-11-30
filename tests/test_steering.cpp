// test_steering.cpp — Regression tests for standalone steering correctness
//
// Verifies that:
//  1. The true rigid body rotates in opposite directions for left vs right commands.
//  2. The curved path follows the expected sign: left turn → negative Z displacement
//     (given Y-up, forward = +X at theta=0, +Y rotation goes toward -Z).
//  3. EKF prediction and true rigid-body displacement agree in direction.
//  4. Crossing the ±π wrap boundary does not break heading tracking.
//
// All tests are headless — no display required.
#include "../include/RigidBody.hpp"
#include "../include/MobileRobot.hpp"
#include "../include/MotionModel.hpp"
#include "../include/ExtendedKalmanFilter.hpp"
#include "../include/SyntheticPoseSensor.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <iomanip>

// ── Helpers ───────────────────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;

#define TEST(name, cond) do { \
    bool _ok = (cond); \
    std::cout << (_ok ? "[PASS] " : "[FAIL] ") << (name) << "\n"; \
    if (_ok) ++g_pass; else ++g_fail; \
} while(0)

static bool nearly(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) < tol;
}

// ── Physics helpers ───────────────────────────────────────────────────────────

// Run the standalone physics for N steps with the given (v, omega) command.
// Returns final body state {pos, rot}.
struct BodyState { double x, z, theta; double omega_y; };

static BodyState runPhysics(double cmd_v, double cmd_omega,
                            int steps, double dt = 0.005) {
    ChPhysicsSystem world;
    MobileRobot robot;
    world.addBody(&robot.getBody());
    robot.setCommand(cmd_v, cmd_omega);

    for (int i = 0; i < steps; ++i) {
        robot.applyActuation();
        world.DoStepDynamics(dt);
    }
    const ChBody& b = robot.getBody();
    return { b.pos.x(), b.pos.z(), b.rot.toYaw(), b.omega.y() };
}

// ── Test 1: Left command produces positive theta, right produces negative ─────
// Convention: positive omega → positive torque around +Y → theta increases.
// At theta=0, forward = +X. Positive theta rotates toward -Z (left in world view).
void test_turn_sign() {
    int steps = 400;  // 2 s at dt=0.005
    double v = 0.5;

    BodyState left  = runPhysics(v, +1.0, steps);
    BodyState right = runPhysics(v, -1.0, steps);

    // Left command: theta should become positive
    TEST("turn_sign: left cmd  → theta > 0",   left.theta  >  0.1);
    // Right command: theta should become negative
    TEST("turn_sign: right cmd → theta < 0",   right.theta < -0.1);
    // They must be in opposite directions
    TEST("turn_sign: opposite rotation directions", left.theta * right.theta < 0);

    std::cout << "  [INFO] left  theta=" << std::fixed << std::setprecision(4) << left.theta
              << "  right theta=" << right.theta << "\n";
}

// ── Test 2: Left turn produces negative Z drift (toward -Z) ──────────────────
// At theta=0, fwd=+X. Positive Y-rotation → fwd tilts toward -Z.
// A left-turning robot moving forward should accumulate negative Z.
void test_curve_direction() {
    int steps = 400;
    double v = 0.8;

    BodyState left  = runPhysics(v, +1.0, steps);
    BodyState right = runPhysics(v, -1.0, steps);

    // Left turn: body curves toward -Z
    TEST("curve_dir: left  cmd → z < 0",  left.z  < -0.05);
    // Right turn: body curves toward +Z
    TEST("curve_dir: right cmd → z > 0",  right.z >  0.05);
    // Both should still advance in +X
    TEST("curve_dir: left  cmd → x > 0",  left.x  >  0.1);
    TEST("curve_dir: right cmd → x > 0",  right.x >  0.1);
    // Opposite Z signs
    TEST("curve_dir: z displacements have opposite signs", left.z * right.z < 0);

    std::cout << "  [INFO] left  x=" << left.x  << " z=" << left.z
              << "  right x=" << right.x << " z=" << right.z << "\n";
}

// ── Test 3: Straight drive produces near-zero Z and positive X ────────────────
void test_straight_drive() {
    BodyState s = runPhysics(1.0, 0.0, 600);  // 3 s

    TEST("straight: x > 1.0",           s.x  >  1.0);
    TEST("straight: |z| < 0.5",         std::abs(s.z) < 0.5);
    TEST("straight: |theta| < 0.3 rad", std::abs(s.theta) < 0.3);

    std::cout << "  [INFO] straight x=" << s.x << " z=" << s.z
              << " theta=" << s.theta << "\n";
}

// ── Test 4: EKF displacement direction matches true body for both turns ───────
// Run physics + EKF for left and right turns. After N steps the EKF predicted
// position should be in the same half-plane (x>0, z-sign) as the true body.
void test_ekf_matches_curve_direction() {
    auto run = [](double cmd_v, double cmd_omega, int steps, double dt)
               -> std::pair<BodyState, Eigen::Vector3d> {
        ChPhysicsSystem world;
        MobileRobot robot;
        world.addBody(&robot.getBody());
        robot.setCommand(cmd_v, cmd_omega);

        ExtendedKalmanFilter ekf;
        Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.01;
        ekf.init({0,0,0}, P0);
        Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() * 0.001;

        int ekf_every = 4;  // predict every 4 physics steps (= 0.02 s)
        for (int i = 0; i < steps; ++i) {
            robot.applyActuation();
            world.DoStepDynamics(dt);
            if (i % ekf_every == 0) {
                ekf.predict(cmd_v, cmd_omega, dt * ekf_every, Q);
            }
        }
        const ChBody& b = robot.getBody();
        BodyState bs{b.pos.x(), b.pos.z(), b.rot.toYaw(), b.omega.y()};
        return {bs, ekf.state};
    };

    double dt = 0.005;
    int steps = 400;
    double v = 0.8;

    auto [left_body, left_ekf]   = run(v, +1.0, steps, dt);
    auto [right_body, right_ekf] = run(v, -1.0, steps, dt);

    // EKF x should be positive for both turns
    TEST("ekf_match: left  ekf x > 0",  left_ekf(0)  > 0.1);
    TEST("ekf_match: right ekf x > 0",  right_ekf(0) > 0.1);

    // EKF z sign should match body z sign
    TEST("ekf_match: left  ekf z < 0 (matches body)",  left_ekf(1)  < 0);
    TEST("ekf_match: right ekf z > 0 (matches body)",  right_ekf(1) > 0);

    // EKF theta sign should match body theta sign
    TEST("ekf_match: left  ekf theta > 0", left_ekf(2)  > 0.05);
    TEST("ekf_match: right ekf theta < 0", right_ekf(2) < -0.05);

    // z displacements must be in opposite directions for both body and EKF
    TEST("ekf_match: body z opposite signs",  left_body.z  * right_body.z  < 0);
    TEST("ekf_match: ekf  z opposite signs",  left_ekf(1)  * right_ekf(1)  < 0);

    std::cout << "  [INFO] left  body=(x=" << left_body.x  << " z=" << left_body.z
              << " th=" << left_body.theta << ")  ekf=(x=" << left_ekf(0)
              << " z=" << left_ekf(1) << " th=" << left_ekf(2) << ")\n";
    std::cout << "  [INFO] right body=(x=" << right_body.x << " z=" << right_body.z
              << " th=" << right_body.theta << ")  ekf=(x=" << right_ekf(0)
              << " z=" << right_ekf(1) << " th=" << right_ekf(2) << ")\n";
}

// ── Test 5: Heading past ±90° — physics and EKF track full range ─────────────
// Apply a sharp left turn for long enough to rotate well past 90°.
// The key property is that heading extraction must stay in [-pi, pi] and must
// not fold at ±pi/2 (i.e. the old Q_to_Euler123 bug does not apply here).
// We verify:
//  - The body rotated significantly (|theta| > pi/2 in magnitude at some point
//    or the final angle is far from 0, possibly having wrapped past ±pi).
//  - The heading stays finite and within [-pi, pi] throughout.
//  - toYaw(fromYaw) round-trips correctly at values > pi/2.
void test_heading_past_90_degrees() {
    ChPhysicsSystem world;
    MobileRobot robot;
    world.addBody(&robot.getBody());
    // Turn in place with small forward speed
    robot.setCommand(0.3, 1.5);  // max omega

    int steps = 600;  // 3 s
    double dt = 0.005;
    ExtendedKalmanFilter ekf;
    Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.01;
    ekf.init({0,0,0}, P0);
    Eigen::Matrix3d Q = Eigen::Matrix3d::Identity() * 0.01;

    // Track maximum |theta| seen (to confirm we went past 90°)
    double max_abs_theta = 0.0;
    bool all_finite = true;

    for (int i = 0; i < steps; ++i) {
        robot.applyActuation();
        world.DoStepDynamics(dt);
        double th = robot.getBody().rot.toYaw();
        if (!std::isfinite(th)) { all_finite = false; break; }
        if (std::abs(th) > max_abs_theta) max_abs_theta = std::abs(th);
        if (i % 4 == 0) ekf.predict(0.3, 1.5, dt * 4, Q);
    }

    double theta = robot.getBody().rot.toYaw();

    // The robot received omega up to 1.5 rad/s for 3 s: commanded 4.5 rad total.
    // Even with angular damping slowing it down, it must have exceeded pi/2 at some point.
    TEST("heading_past_90: max |theta| > pi/2",    max_abs_theta >  M_PI / 2.0);
    TEST("heading_past_90: heading stays finite",  all_finite);
    TEST("heading_past_90: final |theta| <= pi",   std::abs(theta) <= M_PI + 1e-9);
    TEST("heading_past_90: ekf valid",             ekf.valid);
    // EKF theta wraps to [-pi,pi] so just check it's not stuck at zero
    TEST("heading_past_90: ekf theta moved",       std::abs(ekf.state(2)) > 0.3);

    std::cout << "  [INFO] after sharp left 3s: body theta=" << theta
              << "  max|theta|=" << max_abs_theta
              << "  ekf theta=" << ekf.state(2) << "\n";
}

// ── Test 6: ±π wrap boundary — heading stays finite and continuous ────────────
void test_wrap_boundary() {
    ChPhysicsSystem world;
    MobileRobot robot;
    world.addBody(&robot.getBody());
    // Start near +pi: initialise quaternion to just below +pi then keep turning
    // Use fromYaw to place body at theta = +pi - 0.1 rad
    robot.getBody().SetRot(ChQuaternion::fromYaw(M_PI - 0.1));
    robot.setCommand(0.5, 0.5);

    int steps = 200;  // 1 s of turning
    double dt = 0.005;
    bool stayed_finite = true;

    for (int i = 0; i < steps; ++i) {
        robot.applyActuation();
        world.DoStepDynamics(dt);
        double th = robot.getBody().rot.toYaw();
        if (!std::isfinite(th)) { stayed_finite = false; break; }
    }

    double final_theta = robot.getBody().rot.toYaw();
    TEST("wrap_boundary: heading stays finite",           stayed_finite);
    TEST("wrap_boundary: |theta| <= pi",                  std::abs(final_theta) <= M_PI + 1e-9);
    TEST("wrap_boundary: toYaw round-trips fromYaw at pi",
         nearly(ChQuaternion::fromYaw(M_PI).toYaw(), M_PI, 1e-9) ||
         nearly(ChQuaternion::fromYaw(M_PI).toYaw(), -M_PI, 1e-9));

    std::cout << "  [INFO] wrap boundary: final theta=" << final_theta << "\n";
}

// ── Test 7: Quaternion round-trip — fromYaw/toYaw agree over full range ───────
void test_quaternion_roundtrip() {
    double angles[] = {0.0, 0.5, 1.0, 1.5, 2.0, M_PI, -1.0, -2.0, -M_PI/2.0};
    bool all_ok = true;
    for (double a : angles) {
        double recovered = ChQuaternion::fromYaw(a).toYaw();
        // wrap expected to [-pi,pi]
        double expected = a;
        while (expected >  M_PI) expected -= 2*M_PI;
        while (expected < -M_PI) expected += 2*M_PI;
        double err = std::abs(recovered - expected);
        // Handle ±pi boundary ambiguity
        if (err > M_PI) err = 2*M_PI - err;
        if (err > 1e-9) {
            std::cout << "  [FAIL detail] fromYaw(" << a << ").toYaw()=" << recovered
                      << " expected=" << expected << " err=" << err << "\n";
            all_ok = false;
        }
    }
    TEST("quaternion_roundtrip: fromYaw->toYaw all angles", all_ok);
}

// ── Test 8: Forward vector consistency ───────────────────────────────────────
// At theta=0: fwd should be (+1,0,0).
// At theta=pi/2: fwd should be (0,0,-1).
// Verify by checking body displacement after driving with a fixed heading.
void test_forward_vector_consistency() {
    // Theta=0: after N steps of pure forward drive, should gain x, not z
    BodyState s0 = runPhysics(1.0, 0.0, 200);
    TEST("fwd_vec: theta=0 gains x",     s0.x > 0.3);
    TEST("fwd_vec: theta=0 |z| small",   std::abs(s0.z) < 0.3);

    // Start at theta=pi/2, drive forward → should gain -z, not +x
    {
        ChPhysicsSystem world;
        MobileRobot robot;
        world.addBody(&robot.getBody());
        robot.getBody().SetRot(ChQuaternion::fromYaw(M_PI / 2.0));
        robot.setCommand(1.0, 0.0);
        for (int i = 0; i < 200; ++i) {
            robot.applyActuation();
            world.DoStepDynamics(0.005);
        }
        const ChBody& b = robot.getBody();
        TEST("fwd_vec: theta=pi/2 z < -0.2", b.pos.z() < -0.2);
        TEST("fwd_vec: theta=pi/2 |x| small", std::abs(b.pos.x()) < 0.3);

        std::cout << "  [INFO] theta=pi/2 drive: x=" << b.pos.x()
                  << " z=" << b.pos.z() << "\n";
    }
}

// ── main ─────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Standalone Steering Regression Tests ===\n\n";

    test_quaternion_roundtrip();
    test_forward_vector_consistency();
    test_straight_drive();
    test_turn_sign();
    test_curve_direction();
    test_ekf_matches_curve_direction();
    test_heading_past_90_degrees();
    test_wrap_boundary();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
