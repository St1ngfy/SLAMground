// SimulationManager.hpp — Main simulation orchestrator
// Wires together: physics world, robot, motion model, sensor, EKF, visualizer, logger.
// Runs the fixed-timestep simulation loop.
#pragma once
#include "RigidBody.hpp"
#include "MobileRobot.hpp"
#include "MotionModel.hpp"
#include "ExtendedKalmanFilter.hpp"
#include "SyntheticPoseSensor.hpp"
#include "ExperimentLogger.hpp"
#include "SimConfig.hpp"
#include "SceneVisualizer.hpp"
#include <Eigen/Dense>
#include <chrono>
#include <string>
#include <vector>
#include <cmath>
#include <iostream>

class SimulationManager {
public:
    SimulationManager() = default;

    bool init(const SimConfig& cfg) {
        cfg_ = cfg;

        // Physics world
        world_.addBody(&robot_.getBody());

        // Motion model
        motion_.setNoise(cfg_.process_noise_xy, cfg_.process_noise_th);
        motion_.setSeed(cfg_.random_seed);

        // Sensor
        sensor_.setNoise(cfg_.sensor_noise_xy, cfg_.sensor_noise_th);
        sensor_.setSeed(cfg_.random_seed + 1);

        // EKF initial state: at origin with moderate uncertainty
        Eigen::Vector3d x0{0, 0, 0};
        Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity();
        P0(0,0) = 0.25; P0(1,1) = 0.25; P0(2,2) = 0.1;
        ekf_.init(x0, P0);

        // Logger
        try {
            logger_.open(cfg_.log_file);
        } catch (std::exception& e) {
            std::cerr << "Logger: " << e.what() << "\n";
        }

        // Schedule timers
        next_ekf_time_    = cfg_.ekf_predict_dt;
        next_sensor_time_ = cfg_.sensor_dt;

        // Landmarks (fixed positions in the world)
        static const std::vector<std::pair<float,float>> LM = {
            {5.0f, 5.0f}, {-4.0f, 6.0f}, {3.0f, -5.0f},
            {-6.0f,-3.0f}, {8.0f, 1.0f}, {0.0f, 8.0f}
        };

        return true;
    }

    SceneVisualizer& visualizer() { return vis_; }
    ExperimentLogger& logger()    { return logger_; }

    // Keyboard handler — call from GLUT key callback
    void handleKey(int key) {
        switch (key) {
        case 'w': case 'W': cmd_v_     += 0.3; break;
        case 's': case 'S': cmd_v_     -= 0.3; break;
        case 'a': case 'A': cmd_omega_ += 0.2; break;
        case 'd': case 'D': cmd_omega_ -= 0.2; break;
        case 'q': case 'Q': cmd_omega_ += 0.4; break;
        case 'e': case 'E': cmd_omega_ -= 0.4; break;
        case ' ':           cmd_v_ = 0; cmd_omega_ = 0; break;  // brake
        case 'p': case 'P': vis_.paused = !vis_.paused; break;
        case 'r': case 'R': requestReset(); break;
        case 't': case 'T':
            if (!vis_.show_true_trail) vis_.show_true_trail = true;
            else if (!vis_.show_est_trail) { vis_.show_est_trail = true; vis_.show_true_trail = false; }
            else vis_.show_est_trail = false;
            break;
        case 27: // ESC
            logger_.close();
            std::cout << "\nFinal RMSE: " << logger_.rmse() << " m\n";
            glutLeaveMainLoop();
            break;
        }
        // Clamp velocities
        cmd_v_     = std::clamp(cmd_v_,     -2.0, 2.0);
        cmd_omega_ = std::clamp(cmd_omega_, -1.5, 1.5);
    }

    // Advance simulation by one physics step (called in GLUT idle)
    void step() {
        if (vis_.paused) return;

        handleReset();

        double t = world_.GetChTime();

        // Apply robot commands to actuator
        robot_.setCommand(cmd_v_, cmd_omega_);
        robot_.applyActuation();

        // Step physics
        world_.DoStepDynamics(cfg_.physics_dt);

        // Read true pose from physics engine.
        // Convention: EKF state = [x_world, z_world, theta]
        //   theta = Y-axis rotation = body.rot.toYaw()
        //   matches MotionModel::f: dx=v*cos(theta)*dt, dz=-v*sin(theta)*dt
        const ChBody& body = robot_.getBody();
        Eigen::Vector3d true_pose{body.pos.x(), body.pos.z(), body.rot.toYaw()};

        // EKF prediction (run at ekf_predict_dt rate)
        if (t >= next_ekf_time_) {
            double dt = cfg_.ekf_predict_dt;
            ekf_.predict(robot_.getCmdV(), robot_.getCmdOmega(), dt, motion_.Q);
            next_ekf_time_ += cfg_.ekf_predict_dt;
        }

        // EKF measurement update (sensor at sensor_dt rate)
        if (t >= next_sensor_time_) {
            Eigen::Vector3d z = sensor_.measure(true_pose);
            ekf_.update(z, sensor_.R, SyntheticPoseSensor::H());
            next_sensor_time_ += cfg_.sensor_dt;
        }

        // Update visuals
        vis_.sim_time = t;
        vis_.max_trail = cfg_.trajectory_max_pts;
        vis_.updateTruePose(body.pos.x(), body.pos.y(), body.pos.z(), body.rot.toYaw());
        vis_.updateEstPose(ekf_.state(0),
                           body.half_dims.y(), // Use actual robot height for visual
                           ekf_.state(1),
                           ekf_.state(2));

        // Update covariance ellipse (Pxy uses x and z dims = state dims 0 and 1)
        if (ekf_.valid) {
            Eigen::Matrix2d Pxy = ekf_.positionCov();
            vis_.updateCovEllipse(Pxy, ekf_.state(0), ekf_.state(1));
        } else {
            vis_.cov_ellipse.clear();
        }

        // Log
        LogEntry le;
        le.time        = t;
        le.true_x      = true_pose(0);
        le.true_y      = true_pose(1);
        le.true_theta  = true_pose(2);
        le.est_x       = ekf_.state(0);
        le.est_y       = ekf_.state(1);
        le.est_theta   = ekf_.state(2);
        le.cmd_v       = robot_.getCmdV();
        le.cmd_omega   = robot_.getCmdOmega();
        le.Pxx         = ekf_.cov(0,0);
        le.Pyy         = ekf_.cov(1,1);
        le.Ptt         = ekf_.cov(2,2);
        logger_.log(le);
        vis_.rmse = logger_.rmse();

        glutPostRedisplay();
    }

    void requestReset() { reset_pending_ = true; }

    static void idleCB() {
        if (instance_) instance_->step();
    }

    SimulationManager* self() { return this; }

    static SimulationManager* instance_;

private:
    SimConfig          cfg_;
    ChPhysicsSystem    world_;
    MobileRobot        robot_;
    MotionModel        motion_;
    SyntheticPoseSensor sensor_;
    ExtendedKalmanFilter ekf_;
    ExperimentLogger   logger_;
    SceneVisualizer    vis_;

    double cmd_v_{0.0}, cmd_omega_{0.0};
    double next_ekf_time_{0.0};
    double next_sensor_time_{0.0};
    bool   reset_pending_{false};

    void handleReset() {
        if (!reset_pending_) return;
        reset_pending_ = false;

        robot_.reset();
        world_.SetChTime(0.0);

        cmd_v_ = 0; cmd_omega_ = 0;
        next_ekf_time_ = cfg_.ekf_predict_dt;
        next_sensor_time_ = cfg_.sensor_dt;

        Eigen::Vector3d x0{0,0,0};
        Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.5;
        ekf_.init(x0, P0);

        vis_.true_trail.clear();
        vis_.est_trail.clear();
        vis_.cov_ellipse.clear();
        vis_.sim_time = 0;
        vis_.rmse = 0;

        std::cout << "[RESET] Simulation reset. Previous RMSE: " << logger_.rmse() << " m\n";
    }
};

inline SimulationManager* SimulationManager::instance_ = nullptr;
