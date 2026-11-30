// SyntheticPoseSensor.hpp — Noisy absolute-pose sensor
// Generates measurements z_k = H * x_k + v_k, v_k ~ N(0, R)
// H = I_3 (identity: direct pose observation)
// The sensor reads Chrono's ground-truth state and corrupts it with noise.
// The EKF must NOT access ground truth directly; it only sees z_k from this interface.
#pragma once
#include <Eigen/Dense>
#include <random>
#include <cmath>
#include "MotionModel.hpp"  // for wrapAngle

class SyntheticPoseSensor {
public:
    Eigen::Matrix3d R;  // Measurement noise covariance (configurable)
    static constexpr int STATE_DIM = 3;

    // sigma_xy = position noise stddev (m), sigma_theta = heading noise (rad)
    explicit SyntheticPoseSensor(double sigma_xy = 0.1, double sigma_theta = 0.05)
        : rng_(42) {
        setNoise(sigma_xy, sigma_theta);
    }

    void setSeed(unsigned seed) { rng_.seed(seed); }

    void setNoise(double sigma_xy, double sigma_theta) {
        R = Eigen::Matrix3d::Zero();
        R(0,0) = sigma_xy    * sigma_xy;
        R(1,1) = sigma_xy    * sigma_xy;
        R(2,2) = sigma_theta * sigma_theta;
    }

    // H matrix (identity for direct pose sensor)
    static Eigen::Matrix3d H() { return Eigen::Matrix3d::Identity(); }

    // Measure: corrupt ground-truth pose with additive Gaussian noise
    Eigen::Vector3d measure(const Eigen::Vector3d& true_pose) {
        Eigen::LLT<Eigen::Matrix3d> llt(R);
        Eigen::Vector3d noise = llt.matrixL() * sampleStd();
        Eigen::Vector3d z = true_pose + noise;
        z(2) = wrapAngle(z(2));
        return z;
    }

private:
    std::mt19937 rng_;
    std::normal_distribution<double> norm_{0.0, 1.0};

    Eigen::Vector3d sampleStd() {
        return {norm_(rng_), norm_(rng_), norm_(rng_)};
    }
};
