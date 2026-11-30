// ChronoRobot.hpp — Chrono-based mobile robot (Chrono 8.0)
// Creates a ChBodyEasyBox for the robot chassis. A PD actuator converts
// velocity commands into Accumulate_force / Accumulate_torque calls each step.
// The physics engine (ChSystemNSC) determines the true trajectory.
// Position is NEVER directly assigned — only forces and torques are applied.
#pragma once

#include "ChronoWorld.hpp"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChMaterialSurface.h"
#include "chrono/physics/ChMaterialSurfaceNSC.h"
#include <algorithm>
#include <cmath>

using namespace chrono;

class ChronoRobot {
public:
    static constexpr double HALF_W = 0.25;   // X half-width  (m)
    static constexpr double HALF_H = 0.15;   // Y half-height (m)
    static constexpr double HALF_L = 0.40;   // Z half-length (m)

    static constexpr double DRIVE_FORCE  = 80.0;   // N  (max thrust)
    static constexpr double STEER_TORQUE = 20.0;   // N·m (max yaw torque)
    static constexpr double FORCE_GAIN   = 60.0;   // N per m/s error
    static constexpr double TORQUE_GAIN  = 15.0;   // N·m per rad/s error

    ChronoRobot() {
        auto nsc_mat = chrono_types::make_shared<ChMaterialSurfaceNSC>();
        nsc_mat->SetFriction(0.7f);
        nsc_mat->SetRestitution(0.05f);

        // ChBodyEasyBox(Xsize, Ysize, Zsize, density, visualize, collide, material)
        // density 416.7 kg/m³ → mass = 416.7 × (0.5×0.3×0.8) ≈ 10 kg
        body_ = chrono_types::make_shared<ChBodyEasyBox>(
            HALF_W * 2, HALF_H * 2, HALF_L * 2,
            416.7,
            true,   // visualize
            true,   // collide
            nsc_mat
        );
        body_->SetPos(ChVector<>(0, HALF_H, 0));
        body_->SetBodyFixed(false);
    }

    std::shared_ptr<ChBody> body() const { return body_; }

    void setCommand(double v, double omega) {
        cmd_v_     = std::clamp(v,     -2.0, 2.0);
        cmd_omega_ = std::clamp(omega, -1.5, 1.5);
    }

    // Apply PD actuator — call once per physics step BEFORE DoStepDynamics.
    // Chrono's Accumulate_force/Accumulate_torque ADD to existing accumulators,
    // so we must clear them first to avoid stale force build-up across steps.
    void applyActuation() {
        // Clear accumulators from previous step so only this step's force is applied.
        body_->Empty_forces_accumulators();

        // Forward direction: local +X projected onto the XZ ground plane
        ChVector<> fwd = body_->GetRot().Rotate(ChVector<>(1, 0, 0));
        fwd.y() = 0;
        double flen = fwd.Length();
        if (flen < 1e-9) fwd = {1,0,0}; else fwd /= flen;

        double current_v     = body_->GetPos_dt().Dot(fwd);
        double current_omega = body_->GetWvel_par().y();

        double f = std::clamp(FORCE_GAIN   * (cmd_v_     - current_v),
                              -DRIVE_FORCE,   DRIVE_FORCE);
        double t = std::clamp(TORQUE_GAIN  * (cmd_omega_ - current_omega),
                              -STEER_TORQUE,  STEER_TORQUE);

        // Accumulate_force(force_vec, application_point, is_local)
        body_->Accumulate_force (fwd * f,           body_->GetPos(), false);
        body_->Accumulate_torque(ChVector<>(0,t,0), false);
    }

    double getCmdV()     const { return cmd_v_; }
    double getCmdOmega() const { return cmd_omega_; }
    double getYaw()      const { return ChronoGetYaw(body_->GetRot()); }

    void reset() {
        body_->SetPos(ChVector<>(0, HALF_H, 0));
        body_->SetPos_dt(ChVector<>(0, 0, 0));
        body_->SetRot(ChQuaternion<>(1, 0, 0, 0));
        body_->SetWvel_par(ChVector<>(0, 0, 0));
        body_->Empty_forces_accumulators();
        cmd_v_ = 0; cmd_omega_ = 0;
    }

private:
    std::shared_ptr<ChBody> body_;
    double cmd_v_{0.0};
    double cmd_omega_{0.0};
};
