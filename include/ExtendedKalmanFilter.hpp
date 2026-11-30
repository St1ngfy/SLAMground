// ExtendedKalmanFilter.hpp — 3-state planar EKF
//
// State: x = [x, y, theta]
// Prediction:  x_{k|k-1} = f(x_{k-1|k-1}, u_k)
//              P_{k|k-1} = F_k * P_{k-1|k-1} * F_k^T + Q_k
// Update:      r_k = z_k - H * x_{k|k-1}
//              S_k = H * P_{k|k-1} * H^T + R_k
//              K_k = P_{k|k-1} * H^T * S_k^{-1}
//              x_{k|k} = x_{k|k-1} + K_k * r_k
//              P_{k|k} = (I - K_k*H) * P_{k|k-1} * (I - K_k*H)^T + K_k*R_k*K_k^T
//                        (Joseph form — guaranteed symmetric positive-semi-definite)
//
// Numerical correctness:
//  - Yaw and angular innovations are wrapped to [-pi, pi].
//  - S_k is solved with Cholesky (FullPivLU fallback if not PD).
//  - Covariance symmetry is enforced after every step.
//  - Finite-value checks guard against divergence.
//  - Prediction and update frequencies are independent.
#pragma once
#include "MotionModel.hpp"
#include "SyntheticPoseSensor.hpp"
#include <Eigen/Dense>
#include <stdexcept>
#include <cmath>
#include <iostream>

class ExtendedKalmanFilter {
public:
    // Current estimate
    Eigen::Vector3d state;   // [x, y, theta]
    Eigen::Matrix3d cov;     // 3x3 covariance P

    bool valid{true};        // false if numerics diverged

    ExtendedKalmanFilter() {
        state.setZero();
        cov = Eigen::Matrix3d::Identity() * 1.0;
    }

    // Initialise from a given estimate and covariance
    void init(const Eigen::Vector3d& x0, const Eigen::Matrix3d& P0) {
        state = x0;
        cov   = P0;
        valid = true;
        checkFinite("init");
    }

    // EKF PREDICTION step
    // v = commanded linear velocity, omega = commanded angular velocity, dt = step
    void predict(double v, double omega, double dt, const Eigen::Matrix3d& Q) {
        if (!valid) return;

        // Propagate state through nominal motion model
        state = MotionModel::f(state, v, omega, dt);
        state(2) = wrapAngle(state(2));

        // Jacobian
        Eigen::Matrix3d F = MotionModel::jacobian(state, v, dt);

        // Propagate covariance
        cov = F * cov * F.transpose() + Q;
        enforceSymmetry();
        checkFinite("predict");
    }

    // EKF MEASUREMENT UPDATE step
    // z = sensor measurement (3-vector), R = measurement noise covariance
    void update(const Eigen::Vector3d& z, const Eigen::Matrix3d& R,
                const Eigen::Matrix3d& H) {
        if (!valid) return;

        // Innovation
        Eigen::Vector3d r = z - H * state;
        r(2) = wrapAngle(r(2));  // wrap angular innovation

        // Innovation covariance
        Eigen::Matrix3d S = H * cov * H.transpose() + R;
        enforceSymmetry(S);

        // Solve for Kalman gain: K = P * H^T * S^{-1}
        // Use LDLT solver (assumes S is symmetric positive-definite)
        Eigen::LDLT<Eigen::Matrix3d> solver(S);
        if (solver.info() != Eigen::Success) {
            std::cerr << "[EKF] LDLT failed, using FullPivLU\n";
            Eigen::FullPivLU<Eigen::Matrix3d> lu(S);
            if (!lu.isInvertible()) {
                std::cerr << "[EKF] S not invertible — skipping update\n";
                return;
            }
            Eigen::Matrix3d K = cov * H.transpose() * lu.inverse();
            applyUpdate(K, r, H, R);
        } else {
            // K = P * H^T * S^{-1}  ↔  K^T = S^{-T} * H * P^T  (S symm: S^{-T}=S^{-1})
            Eigen::Matrix3d Kt = solver.solve(H * cov.transpose());
            Eigen::Matrix3d K  = Kt.transpose();
            applyUpdate(K, r, H, R);
        }

        checkFinite("update");
    }

    // Extract 2×2 positional covariance block P_xy
    Eigen::Matrix2d positionCov() const { return cov.topLeftCorner<2,2>(); }

private:
    void applyUpdate(const Eigen::Matrix3d& K,
                     const Eigen::Vector3d& r,
                     const Eigen::Matrix3d& H,
                     const Eigen::Matrix3d& R) {
        // State update
        state += K * r;
        state(2) = wrapAngle(state(2));

        // Joseph covariance update (numerically stable)
        Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d IKH = I - K * H;
        cov = IKH * cov * IKH.transpose() + K * R * K.transpose();
        enforceSymmetry();
    }

    static void enforceSymmetry(Eigen::Matrix3d& M) {
        M = (M + M.transpose()) * 0.5;
    }
    void enforceSymmetry() { cov = (cov + cov.transpose()) * 0.5; }

    void checkFinite(const char* stage) {
        if (!state.allFinite() || !cov.allFinite()) {
            std::cerr << "[EKF] Non-finite values detected at " << stage << "\n";
            valid = false;
        }
    }
};
