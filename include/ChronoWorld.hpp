// ChronoWorld.hpp — Project Chrono physics environment (Chrono 8.0)
// Wraps ChSystemNSC with a ground plane, gravity, and body management.
// Replaces RigidBody.hpp (custom physics) when compiled with USE_CHRONO=ON.
//
// Coordinate convention: Y-up, XZ = ground plane, yaw rotates around Y.
#pragma once

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChMaterialSurface.h"
#include "chrono/physics/ChMaterialSurfaceNSC.h"
#include "chrono/core/ChVector.h"
#include "chrono/core/ChQuaternion.h"

using namespace chrono;

// Extract yaw from a ChQuaternion using the body's projected forward vector.
//
// Convention used throughout this simulator:
//   theta = angle of the body's forward (+X) axis in the XZ ground plane,
//   measured so that theta > 0 matches Chrono's positive rotation around Y.
//
//   Chrono +Y rotation takes local +X toward -Z, so:
//     fwd_x = cos(theta)
//     fwd_z = -sin(theta)
//
//   Therefore:  theta = atan2(-fwd_z, fwd_x)
//
// This gives a full [-pi, pi] range, unlike Q_to_Euler123().y() which folds
// headings past 90 degrees (Q_to_Euler123 uses XYZ Euler; its .y() component
// is the "pitch" = -asin(2*(qx*qz - qw*qy)), which maps 2 rad → ~1.14 rad).
inline double ChronoGetYaw(const ChQuaternion<>& q) {
    // Rotate local +X into world frame, project to XZ plane
    ChVector<> fwd = q.Rotate(ChVector<>(1, 0, 0));
    // fwd_z = -sin(theta), fwd_x = cos(theta)  →  theta = atan2(-fwd_z, fwd_x)
    return std::atan2(-fwd.z(), fwd.x());
}

// Build a yaw-only quaternion (rotation around Y axis) for a given theta.
// theta is defined as in ChronoGetYaw above.
inline ChQuaternion<> ChronoYawQuat(double theta) {
    ChQuaternion<> q;
    q.Q_from_AngY(theta);
    return q;
}

class ChronoWorld {
public:
    ChronoWorld() {
        sys_.Set_G_acc(ChVector<>(0, -9.81, 0));

        // Ground plane: large fixed box using NSC material
        auto ground_mat = chrono_types::make_shared<ChMaterialSurfaceNSC>();
        ground_mat->SetFriction(0.8f);
        ground_mat->SetRestitution(0.01f);

        ground_ = chrono_types::make_shared<ChBodyEasyBox>(
            60, 0.2, 60,   // Xsize, Ysize, Zsize (m)
            1000,          // density (irrelevant — fixed body)
            true,          // visualize
            true,          // collide
            ground_mat
        );
        ground_->SetPos(ChVector<>(0, -0.1, 0));   // top surface at y=0
        ground_->SetBodyFixed(true);
        sys_.AddBody(ground_);
    }

    ChSystemNSC& system() { return sys_; }
    const ChSystemNSC& system() const { return sys_; }

    void DoStepDynamics(double dt) { sys_.DoStepDynamics(dt); }

    double GetChTime() const { return sys_.GetChTime(); }
    void   SetChTime(double t) { sys_.SetChTime(t); }

    void addBody(std::shared_ptr<ChBody> b) { sys_.AddBody(b); }
    void removeBody(std::shared_ptr<ChBody> b) { sys_.Remove(b); }

    std::shared_ptr<ChBody> ground() const { return ground_; }

private:
    ChSystemNSC sys_;
    std::shared_ptr<ChBody> ground_;
};
