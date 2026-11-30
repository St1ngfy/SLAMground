// SimConfig.hpp — Simulation configuration (JSON-based)
// Reads a flat JSON config file. Uses a minimal hand-rolled parser — no external JSON lib.
#pragma once
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>

struct SimConfig {
    // Timesteps
    double physics_dt       {0.005};   // physics integration step (s)
    double ekf_predict_dt   {0.02};    // EKF prediction period (s)
    double sensor_dt        {0.05};    // sensor measurement period (s)

    // Noise
    double process_noise_xy {0.05};    // motion model sigma_xy (m/step)
    double process_noise_th {0.01};    // motion model sigma_theta (rad/step)
    double sensor_noise_xy  {0.10};    // sensor sigma_xy (m)
    double sensor_noise_th  {0.05};    // sensor sigma_theta (rad)

    // Simulation
    unsigned random_seed       {42};
    int  trajectory_max_pts    {500};  // max history points (only used when trail_persistent=false)
    double time_scale          {1.0};  // simulation speed multiplier (0.1 – 10.0)
    bool   trail_persistent    {true}; // true = trail never drops old points

    // Logging
    std::string log_file {"simulation.csv"};

    // ── SLAM Integration Scheduling ───────────────────────────────────────────
    // All periods are in simulated seconds.  Setting a period to 0 fires every
    // physics step (use with care — produces very high event rates).
    // These rates are independent of physics_dt and of any RTF setting;
    // the number of SLAM events per simulated second is always constant.
    double slam_motion_dt      {0.02};   // MotionCommand dispatch period (s)
    double slam_sensor_dt      {0.05};   // SensorObservation generation period (s)
    double slam_estimator_dt   {0.02};   // Estimator prediction trigger period (s)
    double slam_snapshot_dt    {0.10};   // Research snapshot / collectEstimate period (s)
    double slam_evaluation_dt  {0.10};   // Ground-truth evaluation sample period (s)
    double slam_viz_dt         {0.033};  // Visualisation update period (s, decoupled from render)
    double slam_datahub_dt     {0.10};   // DataHub SLAM channel sampling period (s) — future use

    // ── Per-subsystem random-seed offsets ─────────────────────────────────────
    // Each subsystem seeds its RNG as (random_seed + offset).
    // Offsets are distinct to give independent streams per subsystem.
    unsigned slam_seed_offset_physics    {0};      // physics / motion model (uses random_seed directly)
    unsigned slam_seed_offset_sensor     {1};      // sensor model stream
    unsigned slam_seed_offset_estimator  {100};    // estimator internal stream
    unsigned slam_seed_offset_snapshot   {200};    // snapshot / evaluation stream
    unsigned slam_seed_offset_datahub    {300};    // future DataHub sampling stream
    unsigned slam_seed_offset_odometry   {400};    // wheel odometry sensor stream

    // Load from a simple JSON file (flat key:value pairs, no nesting, no arrays).
    // If the file cannot be opened, defaults are used and a warning is printed.
    void loadFromFile(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) {
            std::cerr << "[SimConfig] Warning: cannot open '" << path
                      << "' — using built-in defaults.\n";
            return;
        }

        std::string line;
        while (std::getline(f, line)) {
            // Strip comments (# or //)
            auto ci = line.find('#');
            if (ci != std::string::npos) line = line.substr(0, ci);
            ci = line.find("//");
            if (ci != std::string::npos) line = line.substr(0, ci);

            // Find colon or ':'
            auto sep = line.find(':');
            if (sep == std::string::npos) continue;

            std::string key = trim(line.substr(0, sep));
            std::string val = trim(line.substr(sep+1));
            // Remove quotes and trailing comma/brace
            val.erase(std::remove(val.begin(), val.end(), '"'), val.end());
            val.erase(std::remove(val.begin(), val.end(), ','), val.end());
            val.erase(std::remove(val.begin(), val.end(), '}'), val.end());
            val = trim(val);
            if (val.empty()) continue;

            set(key, val);
        }
    }

private:
    static std::string trim(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n{\"");
        size_t b = s.find_last_not_of(" \t\r\n}\"");
        if (a == std::string::npos) return "";
        return s.substr(a, b-a+1);
    }

    void set(const std::string& k, const std::string& v) {
        try {
            if (k == "physics_dt")        physics_dt        = std::stod(v);
            else if (k == "ekf_predict_dt")   ekf_predict_dt   = std::stod(v);
            else if (k == "sensor_dt")        sensor_dt        = std::stod(v);
            else if (k == "process_noise_xy") process_noise_xy = std::stod(v);
            else if (k == "process_noise_th") process_noise_th = std::stod(v);
            else if (k == "sensor_noise_xy")  sensor_noise_xy  = std::stod(v);
            else if (k == "sensor_noise_th")  sensor_noise_th  = std::stod(v);
            else if (k == "random_seed")      random_seed       = std::stoul(v);
            else if (k == "trajectory_max_pts") trajectory_max_pts = std::stoi(v);
            else if (k == "time_scale")         time_scale         = std::stod(v);
            else if (k == "trail_persistent")   trail_persistent   = (v == "true" || v == "1");
            else if (k == "log_file")           log_file           = v;
            // SLAM scheduling
            else if (k == "slam_motion_dt")     slam_motion_dt     = std::stod(v);
            else if (k == "slam_sensor_dt")     slam_sensor_dt     = std::stod(v);
            else if (k == "slam_estimator_dt")  slam_estimator_dt  = std::stod(v);
            else if (k == "slam_snapshot_dt")   slam_snapshot_dt   = std::stod(v);
            else if (k == "slam_evaluation_dt") slam_evaluation_dt = std::stod(v);
            else if (k == "slam_viz_dt")        slam_viz_dt        = std::stod(v);
            else if (k == "slam_datahub_dt")    slam_datahub_dt    = std::stod(v);
            // SLAM seed offsets
            else if (k == "slam_seed_offset_physics")   slam_seed_offset_physics   = std::stoul(v);
            else if (k == "slam_seed_offset_sensor")    slam_seed_offset_sensor    = std::stoul(v);
            else if (k == "slam_seed_offset_estimator") slam_seed_offset_estimator = std::stoul(v);
            else if (k == "slam_seed_offset_snapshot")  slam_seed_offset_snapshot  = std::stoul(v);
            else if (k == "slam_seed_offset_datahub")   slam_seed_offset_datahub   = std::stoul(v);
            else if (k == "slam_seed_offset_odometry")  slam_seed_offset_odometry  = std::stoul(v);
        } catch (...) {}
    }
};
