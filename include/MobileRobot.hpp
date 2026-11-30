// MobileRobot.hpp — Differential-drive robot chassis
// Wraps a ChBody with a motor model that converts linear+angular velocity
// commands into applied forces and torques.
// The physics engine (ChPhysicsSystem) determines the actual trajectory.
// The commanded velocities are approximated by a PD actuator.
#pragma once
#include "RigidBody.hpp"
#include <algorithm>

class MobileRobot {
public:
    static constexpr double WHEEL_BASE   = 0.5;   // m  (axle track)
    static constexpr double DRIVE_FORCE  = 80.0;  // N  (max thrust per motor)
    static constexpr double STEER_TORQUE = 20.0;  // N·m (max yaw torque)
    static constexpr double FORCE_GAIN   = 60.0;  // PD gain: force per m/s error
    static constexpr double TORQUE_GAIN  = 15.0;  // PD gain: torque per rad/s error

    MobileRobot() {
        body_.mass = 10.0; // kg
        // Inertia tensor for a box: I = m/12 * (b²+c²)
        double m = body_.mass;
        double l = 2*body_.half_dims.z(); // length
        double w = 2*body_.half_dims.x(); // width
        double h = 2*body_.half_dims.y(); // height
        body_.inertia <<
            m/12.0*(h*h + l*l), 0, 0,
            0, m/12.0*(w*w + l*l), 0,
            0, 0, m/12.0*(w*w + h*h);
        body_.pos = ChVector3{0, body_.half_dims.y(), 0};
    }

    ChBody& getBody() { return body_; }
    const ChBody& getBody() const { return body_; }

    // Commands: v = desired linear velocity (m/s), omega = desired yaw rate (rad/s)
    void setCommand(double v, double omega_cmd) {
        cmd_v_     = std::clamp(v,         -2.0, 2.0);
        cmd_omega_ = std::clamp(omega_cmd, -1.5, 1.5);
    }

    // Called every physics step to apply actuator forces.
    // Convention: Y-up, XZ ground plane, theta = Y-axis rotation.
    //   At theta=0 the robot faces +X.  Positive theta rotates toward -Z.
    //   Forward: fwd = { cos(theta), 0, -sin(theta) }
    //   Positive cmd_omega_ → positive torque around +Y → theta increases.
    void applyActuation() {
        double theta = body_.rot.toYaw();
        // Forward direction in world space (Y-up convention)
        ChVector3 forward{std::cos(theta), 0, -std::sin(theta)};

        // PD drive: project actual velocity onto the forward direction
        double current_v     = body_.vel.dot(forward);
        double current_omega = body_.omega.y();

        double force_mag = std::clamp(FORCE_GAIN  * (cmd_v_     - current_v),
                                      -DRIVE_FORCE,  DRIVE_FORCE);
        double torque_mag = std::clamp(TORQUE_GAIN * (cmd_omega_ - current_omega),
                                       -STEER_TORQUE, STEER_TORQUE);

        body_.applyForce (forward              * force_mag);
        body_.applyTorque(ChVector3{0, torque_mag, 0});
    }

    // True commanded velocities (used by motion model)
    double getCmdV()     const { return cmd_v_; }
    double getCmdOmega() const { return cmd_omega_; }

    // Reset to origin
    void reset() {
        body_.pos   = ChVector3{0, body_.half_dims.y(), 0};
        body_.vel   = ChVector3::Zero();
        body_.omega = ChVector3::Zero();
        body_.rot   = ChQuaternion{};
        body_.clearForces();
        cmd_v_ = 0; cmd_omega_ = 0;
    }

private:
    ChBody body_;
    double cmd_v_{0.0};
    double cmd_omega_{0.0};
};
