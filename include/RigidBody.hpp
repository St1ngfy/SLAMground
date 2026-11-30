// RigidBody.hpp — Minimal 3D rigid-body physics engine
// Replaces Project Chrono's core ChBody/ChSystem API for a mobile robot prototype.
// Provides: ground plane with contact, gravity, force/torque application,
// fixed-timestep Euler integration. The API is intentionally compatible with
// what the Chrono ChBody interface exposes, so a future swap is straightforward.
//
// Modelling decisions:
//  - Robot is a box rigid body constrained to planar motion (y=ground).
//  - Ground contact is handled by a spring-damper penalty constraint.
//  - Applied forces drive the physics; position is never directly assigned.
//
#pragma once
#include <Eigen/Dense>
#include <cmath>

// ── ChVector3 / ChQuaternion shims ──────────────────────────────────────────
// These types mirror Chrono's naming so the rest of the code uses familiar names.
//
// Coordinate convention (Y-up, XZ ground plane — matches Chrono/ChronoWorld.hpp):
//   "yaw" / theta = rotation around the world +Y axis.
//   At theta=0 the body's local +X axis points along world +X.
//   Positive theta rotates local +X toward -Z  (right-hand rule around +Y).
//   Forward direction:  fwd = { cos(theta), 0, -sin(theta) }
//   dx/dt = v * cos(theta),   dz/dt = v * (-sin(theta))
//   This is the same convention used by ChronoGetYaw() and MotionModel::f().
using ChVector3 = Eigen::Vector3d;

struct ChQuaternion {
    double w, x, y, z;
    ChQuaternion(double w=1,double x=0,double y=0,double z=0):w(w),x(x),y(y),z(z){}

    // Build a pure Y-axis rotation by angle theta.
    // q = [cos(theta/2), 0, sin(theta/2), 0]  (w, x, y, z storage)
    static ChQuaternion fromYaw(double theta) {
        return {std::cos(theta*0.5), 0, std::sin(theta*0.5), 0};
    }

    // Extract the Y-axis rotation angle from the quaternion.
    // Equivalent to atan2(-fwd_z, fwd_x) where fwd = rotate(+X).
    // Returns a value in [-pi, pi].
    double toYaw() const {
        // Rotate local +X = (1,0,0) by this quaternion:
        //   fwd_x = 1 - 2*(y*y + z*z)
        //   fwd_z = 2*(x*z - w*y)
        // Then theta = atan2(-fwd_z, fwd_x)
        double fwd_x = 1.0 - 2.0*(y*y + z*z);
        double fwd_z =       2.0*(x*z - w*y);
        return std::atan2(-fwd_z, fwd_x);
    }

    Eigen::Matrix3d toRotMat() const {
        double xx=x*x, yy=y*y, zz=z*z, wx=w*x, wy=w*y, wz=w*z, xy=x*y, xz=x*z, yz=y*z;
        Eigen::Matrix3d R;
        R << 1-2*(yy+zz), 2*(xy-wz),   2*(xz+wy),
             2*(xy+wz),   1-2*(xx+zz), 2*(yz-wx),
             2*(xz-wy),   2*(yz+wx),   1-2*(xx+yy);
        return R;
    }
    // Normalise
    ChQuaternion normalised() const {
        double n = std::sqrt(w*w+x*x+y*y+z*z);
        return {w/n, x/n, y/n, z/n};
    }
    // Integrate angular velocity (body frame, dt) — small-angle first-order
    ChQuaternion integrateOmega(const Eigen::Vector3d& omega_w, double dt) const {
        // q_new = q + 0.5 * q * [0, omega] * dt
        ChQuaternion dq;
        dq.w = -0.5*(x*omega_w.x()+y*omega_w.y()+z*omega_w.z())*dt;
        dq.x =  0.5*(w*omega_w.x()+y*omega_w.z()-z*omega_w.y())*dt;
        dq.y =  0.5*(w*omega_w.y()+z*omega_w.x()-x*omega_w.z())*dt;
        dq.z =  0.5*(w*omega_w.z()+x*omega_w.y()-y*omega_w.x())*dt;
        return ChQuaternion{w+dq.w, x+dq.x, y+dq.y, z+dq.z}.normalised();
    }
};

// ── ChBody: a single rigid body ──────────────────────────────────────────────
struct ChBody {
    ChVector3 pos{0,0,0};          // world position (m)
    ChVector3 vel{0,0,0};          // world linear velocity (m/s)
    ChVector3 acc{0,0,0};          // world linear acceleration (m/s²)
    ChVector3 omega{0,0,0};        // world angular velocity (rad/s)
    ChVector3 alpha{0,0,0};        // world angular acceleration (rad/s²)
    ChQuaternion rot;              // orientation quaternion

    double mass{1.0};
    Eigen::Matrix3d inertia{Eigen::Matrix3d::Identity()};
    bool fixed{false};

    // Accumulated forces/torques for the current step
    ChVector3 accum_force{0,0,0};
    ChVector3 accum_torque{0,0,0};

    // Geometry (for rendering)
    ChVector3 half_dims{0.25, 0.15, 0.4}; // box half-extents (m)

    void applyForce(const ChVector3& f)  { accum_force  += f; }
    void applyTorque(const ChVector3& t) { accum_torque += t; }
    void clearForces() { accum_force.setZero(); accum_torque.setZero(); }

    // Accessors matching Chrono's naming
    ChVector3 GetPos()   const { return pos; }
    ChVector3 GetVel()   const { return vel; }
    ChVector3 GetOmega() const { return omega; }
    ChQuaternion GetRot() const { return rot; }
    double GetYaw() const { return rot.toYaw(); }

    void SetPos(const ChVector3& p) { pos = p; }
    void SetRot(const ChQuaternion& q) { rot = q; }
    void SetVel(const ChVector3& v) { vel = v; }
    void SetOmega(const ChVector3& o) { omega = o; }
};

// ── ChPhysicsSystem: world containing multiple bodies ───────────────────────
class ChPhysicsSystem {
public:
    static constexpr double G = 9.81;        // gravity (m/s²)
    static constexpr double GROUND_Y = 0.0;  // ground plane height

    // Ground contact parameters (spring-damper penalty)
    static constexpr double KS = 40000.0;    // stiffness (N/m)
    static constexpr double KD = 800.0;      // damping  (N·s/m)

    // Linear and angular damping (air+friction)
    static constexpr double LINEAR_DAMP  = 2.0;  // N·s/m per unit mass
    static constexpr double ANGULAR_DAMP = 3.0;

    double time{0.0};

    void addBody(ChBody* b) { bodies_.push_back(b); }

    // Advance physics by one fixed timestep dt (seconds)
    void DoStepDynamics(double dt) {
        for (auto* b : bodies_) {
            if (b->fixed) continue;
            integrate(b, dt);
        }
        time += dt;
    }

    double GetChTime() const { return time; }
    void SetChTime(double t) { time = t; }

private:
    std::vector<ChBody*> bodies_;

    void integrate(ChBody* b, double dt) {
        // --- Gravity ---
        b->accum_force += ChVector3{0, -b->mass * G, 0};

        // --- Ground contact (penalty method on bottom face) ---
        double bottom = b->pos.y() - b->half_dims.y();
        if (bottom < GROUND_Y) {
            double pen = GROUND_Y - bottom;
            double vn  = b->vel.y();
            double fn  = KS * pen - KD * vn;
            if (fn > 0) b->accum_force.y() += fn;

            // Friction force opposing lateral motion
            double mu = 0.6;
            double lateral_speed = std::sqrt(b->vel.x()*b->vel.x() + b->vel.z()*b->vel.z());
            if (lateral_speed > 1e-6) {
                double ff = std::min(mu * fn, b->mass * 20.0);  // cap friction
                b->accum_force.x() -= ff * b->vel.x() / lateral_speed;
                b->accum_force.z() -= ff * b->vel.z() / lateral_speed;
            }
        }

        // --- Linear damping (drag) ---
        b->accum_force -= LINEAR_DAMP * b->mass * b->vel;

        // --- Angular damping ---
        b->accum_torque -= ANGULAR_DAMP * b->omega;

        // --- Linear integration (semi-implicit Euler) ---
        b->acc = b->accum_force / b->mass;
        b->vel += b->acc * dt;
        b->pos += b->vel * dt;

        // --- Rotational integration ---
        Eigen::Matrix3d I = b->rot.toRotMat() * b->inertia * b->rot.toRotMat().transpose();
        Eigen::Matrix3d I_inv = I.inverse();
        b->alpha = I_inv * (b->accum_torque - b->omega.cross(I * b->omega));
        b->omega += b->alpha * dt;
        b->rot = b->rot.integrateOmega(b->omega, dt);

        // --- Constrain to planar motion (XZ ground plane, Y-up) ---
        // Only the Y-axis rotation is meaningful for a planar robot.
        // Re-snap the quaternion to a pure Y-rotation to kill any roll/pitch
        // that numerical integration may have introduced.
        double yaw = b->rot.toYaw();   // extract Y-axis angle
        b->rot = ChQuaternion::fromYaw(yaw);  // rebuild as pure Y-rotation
        // Kill roll and pitch angular rates; leave only yaw rate (omega.y).
        b->omega.x() = 0;
        b->omega.z() = 0;
        b->omega.y() *= 0.98;  // mild yaw damping
        // Prevent sinking below ground
        double bottom_after = b->pos.y() - b->half_dims.y();
        if (bottom_after < GROUND_Y) {
            b->pos.y() = GROUND_Y + b->half_dims.y();
            if (b->vel.y() < 0) b->vel.y() = 0;
        }

        b->clearForces();
    }
};
