// ChronoSimulationManager.hpp — Chrono-based simulation orchestrator
// Wires together: ChronoWorld (Chrono physics), ChronoRobot (Chrono body+actuator),
// MotionModel, ExtendedKalmanFilter, SyntheticPoseSensor, ChronoVisualizer, ExperimentLogger.
//
// EKF state convention: [x_world, z_world, theta]
//   x_world = Chrono body X position
//   z_world = Chrono body Z position  (Chrono is Y-up; XZ is the ground plane)
//   theta   = heading, extracted via ChronoGetYaw() = atan2(-fwd_z, fwd_x)
//             which equals the Chrono Y-axis rotation angle (full [-pi,pi] range).
//             Motion model:  dx = v*cos(theta)*dt,  dz = -v*sin(theta)*dt
//
// The Chrono physics engine determines the true trajectory.
// The EKF estimates from noisy pose measurements; it never reads body state directly.
#pragma once

#include "ChronoWorld.hpp"
#include "ChronoRobot.hpp"
#include "ChronoVisualizer.hpp"
#include "MotionModel.hpp"
#include "ExtendedKalmanFilter.hpp"
#include "SyntheticPoseSensor.hpp"
#include "ExperimentLogger.hpp"
#include "SimConfig.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <algorithm>

using namespace chrono;

class ChronoSimulationManager {
public:
    ChronoSimulationManager() = default;

    bool init(const SimConfig& cfg) {
        cfg_ = cfg;

        // Add robot body to Chrono world
        world_.addBody(robot_.body());

        // Motion model
        motion_.setNoise(cfg_.process_noise_xy, cfg_.process_noise_th);
        motion_.setSeed(cfg_.random_seed);

        // Sensor
        sensor_.setNoise(cfg_.sensor_noise_xy, cfg_.sensor_noise_th);
        sensor_.setSeed(cfg_.random_seed + 1);

        // EKF initial state
        Eigen::Vector3d x0{0, 0, 0};
        Eigen::Matrix3d P0 = Eigen::Matrix3d::Identity() * 0.5;
        P0(2,2) = 0.1;
        ekf_.init(x0, P0);

        // Logger
        try { logger_.open(cfg_.log_file); }
        catch (std::exception& e) {
            std::cerr << "Logger: " << e.what() << "\n";
        }

        // Scheduler
        next_ekf_time_    = cfg_.ekf_predict_dt;
        next_sensor_time_ = cfg_.sensor_dt;

        return true;
    }

    void initVisualizer() {
        vis_.max_trail       = cfg_.trajectory_max_pts;
        vis_.show_true_trail = true;
        vis_.show_est_trail  = true;
        vis_.init(world_.system(), "Robotics Simulator — Chrono 8.0 + EKF");

        // Wire keyboard handler
        vis_.onSimKey = [this](irr::EKEY_CODE k) { handleKey(k); };

        // Colour the robot body blue
        setRobotColor();
    }

    // Returns false when visualizer window is closed
    bool isRunning() { return vis_.Run(); }

    // One simulation step — call inside the render loop
    void step() {
        if (vis_.paused) return;
        handleReset();

        double t = world_.GetChTime();

        // Apply PD actuator forces
        robot_.applyActuation();

        // Advance Chrono physics
        world_.DoStepDynamics(cfg_.physics_dt);

        // Read true state from Chrono (not exposed to EKF directly)
        // Chrono Y-up: XZ is ground plane. EKF state = [x_world, z_world, yaw]
        const ChVector<>& pos = robot_.body()->GetPos();
        double yaw = robot_.getYaw();
        Eigen::Vector3d true_state{pos.x(), pos.z(), yaw};

        // EKF prediction (scheduled)
        if (t >= next_ekf_time_) {
            ekf_.predict(robot_.getCmdV(), robot_.getCmdOmega(),
                         cfg_.ekf_predict_dt, motion_.Q);
            next_ekf_time_ += cfg_.ekf_predict_dt;
        }

        // EKF measurement update (scheduled)
        if (t >= next_sensor_time_) {
            Eigen::Vector3d z = sensor_.measure(true_state);
            ekf_.update(z, sensor_.R, SyntheticPoseSensor::H());
            next_sensor_time_ += cfg_.sensor_dt;
        }

        // Update visualizer overlays
        vis_.sim_time = t;
        vis_.rmse     = logger_.rmse();
        vis_.updateTruePose(pos.x(), pos.y(), pos.z(), yaw);
        vis_.updateEstPose(ekf_.state(0), ekf_.state(1), ekf_.state(2),
                           ChronoRobot::HALF_H);
        if (ekf_.valid)
            vis_.updateCovEllipse(ekf_.positionCov(), ekf_.state(0), ekf_.state(1));

        // CSV log
        LogEntry le;
        le.time       = t;
        le.true_x     = true_state(0);
        le.true_y     = true_state(1);
        le.true_theta = true_state(2);
        le.est_x      = ekf_.state(0);
        le.est_y      = ekf_.state(1);
        le.est_theta  = ekf_.state(2);
        le.cmd_v      = robot_.getCmdV();
        le.cmd_omega  = robot_.getCmdOmega();
        le.Pxx        = ekf_.cov(0,0);
        le.Pyy        = ekf_.cov(1,1);
        le.Ptt        = ekf_.cov(2,2);
        logger_.log(le);
    }

    ChronoWorld&      world()      { return world_; }
    ChronoRobot&      robot()      { return robot_; }
    ChronoVisualizer& visualizer() { return vis_; }
    ExperimentLogger& logger()     { return logger_; }

private:
    SimConfig            cfg_;
    ChronoWorld          world_;
    ChronoRobot          robot_;
    MotionModel          motion_;
    SyntheticPoseSensor  sensor_;
    ExtendedKalmanFilter ekf_;
    ExperimentLogger     logger_;
    ChronoVisualizer     vis_;

    double cmd_v_{0.0}, cmd_omega_{0.0};
    double next_ekf_time_{0.0};
    double next_sensor_time_{0.0};
    bool   reset_pending_{false};

    void handleKey(irr::EKEY_CODE k) {
        using namespace irr;
        switch (k) {
            case KEY_KEY_W: cmd_v_     = std::min(cmd_v_     + 0.3,  2.0);  break;
            case KEY_KEY_S: cmd_v_     = std::max(cmd_v_     - 0.3, -2.0);  break;
            case KEY_KEY_A: cmd_omega_ = std::min(cmd_omega_ + 0.2,  1.5);  break;
            case KEY_KEY_D: cmd_omega_ = std::max(cmd_omega_ - 0.2, -1.5);  break;
            case KEY_KEY_Q: cmd_omega_ = std::min(cmd_omega_ + 0.4,  1.5);  break;
            case KEY_KEY_E: cmd_omega_ = std::max(cmd_omega_ - 0.4, -1.5);  break;
            case KEY_SPACE: cmd_v_ = 0; cmd_omega_ = 0;                     break;
            case KEY_KEY_P: vis_.paused = !vis_.paused;                      break;
            case KEY_KEY_R: reset_pending_ = true;                           break;
            case KEY_KEY_T:
                if      ( vis_.show_true_trail &&  vis_.show_est_trail)
                    vis_.show_est_trail = false;
                else if ( vis_.show_true_trail && !vis_.show_est_trail)
                    { vis_.show_true_trail = false; vis_.show_est_trail = true; }
                else
                    { vis_.show_true_trail = true; vis_.show_est_trail = true; }
                break;
            case KEY_ESCAPE:
                logger_.close();
                std::cout << "\nFinal RMSE: " << logger_.rmse() << " m\n";
                vis_.quit();
                break;
            default: break;
        }
        robot_.setCommand(cmd_v_, cmd_omega_);
    }

    void handleReset() {
        if (!reset_pending_) return;
        reset_pending_ = false;
        std::cout << "[RESET] RMSE before reset: " << logger_.rmse() << " m\n";

        robot_.reset();
        world_.SetChTime(0.0);
        cmd_v_ = 0; cmd_omega_ = 0;
        next_ekf_time_    = cfg_.ekf_predict_dt;
        next_sensor_time_ = cfg_.sensor_dt;

        ekf_.init({0,0,0}, Eigen::Matrix3d::Identity() * 0.5);
        vis_.clearTrails();
        vis_.sim_time = 0; vis_.rmse = 0;
    }

    void setRobotColor() {
        auto body = robot_.body();
        if (!body->GetVisualModel()) return;
        auto bmat = chrono_types::make_shared<ChVisualMaterial>();
        bmat->SetDiffuseColor(ChColor(0.28f, 0.52f, 0.92f));
        for (unsigned int i = 0; i < body->GetVisualModel()->GetNumShapes(); ++i) {
            auto shape = body->GetVisualShape(i);
            if (shape) shape->AddMaterial(bmat);
        }
    }
};
