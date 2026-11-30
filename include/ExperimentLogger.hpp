// ExperimentLogger.hpp — CSV metrics logger
// Logs: sim_time, true_x, true_y, true_theta, est_x, est_y, est_theta,
//       pos_error, heading_error, Pxx, Pyy, Ptt, cmd_v, cmd_omega
#pragma once
#include <fstream>
#include <string>
#include <cmath>
#include <stdexcept>
#include "MotionModel.hpp"  // wrapAngle

struct LogEntry {
    double time;
    double true_x, true_y, true_theta;
    double est_x,  est_y,  est_theta;
    double cmd_v, cmd_omega;
    double Pxx, Pyy, Ptt;

    double posError() const {
        double dx = true_x - est_x, dy = true_y - est_y;
        return std::sqrt(dx*dx + dy*dy);
    }
    double headingError() const {
        return wrapAngle(true_theta - est_theta);
    }
};

class ExperimentLogger {
public:
    bool enabled{true};

    void open(const std::string& path) {
        file_.open(path);
        if (!file_.is_open())
            throw std::runtime_error("Cannot open log file: " + path);
        file_ << "time,true_x,true_y,true_theta,est_x,est_y,est_theta,"
                 "pos_error,heading_error,Pxx,Pyy,Ptt,cmd_v,cmd_omega\n";
    }

    void log(const LogEntry& e) {
        if (!enabled || !file_.is_open()) return;
        file_ << e.time       << ","
              << e.true_x     << "," << e.true_y     << "," << e.true_theta << ","
              << e.est_x      << "," << e.est_y      << "," << e.est_theta  << ","
              << e.posError() << "," << e.headingError() << ","
              << e.Pxx << "," << e.Pyy << "," << e.Ptt << ","
              << e.cmd_v << "," << e.cmd_omega << "\n";
        ++n_;
        sum_sq_err_ += e.posError() * e.posError();
    }

    double rmse() const {
        return (n_ > 0) ? std::sqrt(sum_sq_err_ / n_) : 0.0;
    }

    void close() {
        if (file_.is_open()) file_.close();
    }

    ~ExperimentLogger() { close(); }

private:
    std::ofstream file_;
    long long n_{0};
    double sum_sq_err_{0.0};
};
