// MotionModel.hpp — Discrete-time differential-drive stochastic kinematic model
//
// State: x = [x_world, z_world, theta]
//   x_world, z_world = Chrono world X and Z coordinates (Y-up, XZ ground plane)
//   theta            = heading angle (Chrono Y-axis rotation)
//
// Coordinate convention (must match ChronoGetYaw in ChronoWorld.hpp):
//   theta > 0  →  positive Chrono Y-axis rotation  →  forward (+X local) tilts toward -Z
//   dx/dt = v * cos(theta)
//   dz/dt = v * (-sin(theta))   ← negative sign because +Y rotation → -Z displacement
//
// Process noise: w_k ~ N(0, Q_k)
// The model predicts how the navigation state evolves given control inputs.
// This is DISTINCT from the physics simulation:
//   - Physics (ChPhysicsSystem) produces the true trajectory via force integration.
//   - MotionModel produces the predicted trajectory for the EKF.
// The gap between commanded and actual velocities is a modelling discrepancy
// absorbed into the process noise Q.
#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <random>

// Wrap angle to [-pi, pi]
inline double wrapAngle(double a) {
    while (a >  M_PI) a -= 2*M_PI;
    while (a < -M_PI) a += 2*M_PI;
    return a;
}

class MotionModel {
public:
    // Process-noise covariance (diagonal, configurable)
    Eigen::Matrix3d Q;

    // Build with diagonal process-noise stddevs: sigma_xy (m), sigma_theta (rad)
    explicit MotionModel(double sigma_xy = 0.05, double sigma_theta = 0.01)
        : rng_(42) {
        Q = Eigen::Matrix3d::Zero();
        Q(0,0) = sigma_xy * sigma_xy;
        Q(1,1) = sigma_xy * sigma_xy;
        Q(2,2) = sigma_theta * sigma_theta;
    }

    void setSeed(unsigned seed) { rng_.seed(seed); }

    // Set per-axis process-noise stddevs
    void setNoise(double sigma_xy, double sigma_theta) {
        Q(0,0) = sigma_xy * sigma_xy;
        Q(1,1) = sigma_xy * sigma_xy;
        Q(2,2) = sigma_theta * sigma_theta;
    }

    // Nominal (noise-free) state transition
    // x_new = f(x, u, dt)
    // State: [x_world, z_world, theta]
    // dx = v * cos(theta) * dt
    // dz = v * (-sin(theta)) * dt  (Chrono +Y rotation moves +X toward -Z)
    static Eigen::Vector3d f(const Eigen::Vector3d& x,
                             double v, double omega, double dt) {
        Eigen::Vector3d x_new;
        double theta = x(2);
        x_new(0) = x(0) + v *  std::cos(theta) * dt;
        x_new(1) = x(1) + v * -std::sin(theta) * dt;
        x_new(2) = wrapAngle(x(2) + omega * dt);
        return x_new;
    }

    // State-transition Jacobian F = df/dx at (x, u, dt)
    // d(dx)/d(theta) = -v * sin(theta) * dt
    // d(dz)/d(theta) = -v * cos(theta) * dt  (note: d(-sin)/dtheta = -cos)
    static Eigen::Matrix3d jacobian(const Eigen::Vector3d& x,
                                    double v, double dt) {
        Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
        double theta = x(2);
        F(0,2) = -v *  std::sin(theta) * dt;
        F(1,2) = -v *  std::cos(theta) * dt;
        return F;
    }

    // Propagate state WITH process noise injected (for testing/ground-truth noise sim)
    Eigen::Vector3d propagate(const Eigen::Vector3d& x,
                              double v, double omega, double dt) {
        // Cholesky of Q to generate correlated noise
        Eigen::LLT<Eigen::Matrix3d> llt(Q);
        Eigen::Vector3d u = llt.matrixL() * sampleStd();
        Eigen::Vector3d x_new = f(x, v, omega, dt);
        x_new += u;
        x_new(2) = wrapAngle(x_new(2));
        return x_new;
    }

private:
    std::mt19937 rng_;
    std::normal_distribution<double> norm_{0.0, 1.0};

    Eigen::Vector3d sampleStd() {
        return {norm_(rng_), norm_(rng_), norm_(rng_)};
    }
};
