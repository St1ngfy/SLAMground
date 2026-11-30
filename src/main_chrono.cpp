// main_chrono.cpp — Entry point for Chrono-based Robotics Simulator
// Requires compilation inside the uwsbel/projectchrono:latest container.
// Physics: Project Chrono 8.0 (ChSystemNSC + ChBodyEasyBox)
// Rendering: Chrono::Irrlicht
// Estimation: Custom EKF with Eigen (header-only)
#include "SimConfig.hpp"
#include "ChronoSimulationManager.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    // ── Configuration ────────────────────────────────────────────────────────
    std::string config_path = "config/default.json";
    if (argc > 1) config_path = argv[1];

    SimConfig cfg;
    cfg.loadFromFile(config_path);

    std::cout << "=== Robotics Simulator (Project Chrono 8.0 + EKF) ===\n";
    std::cout << "Config:       " << config_path           << "\n";
    std::cout << "Physics dt:   " << cfg.physics_dt        << " s\n";
    std::cout << "EKF dt:       " << cfg.ekf_predict_dt    << " s\n";
    std::cout << "Sensor dt:    " << cfg.sensor_dt         << " s\n";
    std::cout << "Proc noise:   σ_xy=" << cfg.process_noise_xy
              << "  σ_θ=" << cfg.process_noise_th << "\n";
    std::cout << "Sensor noise: σ_xy=" << cfg.sensor_noise_xy
              << "  σ_θ=" << cfg.sensor_noise_th << "\n";
    std::cout << "Random seed:  " << cfg.random_seed       << "\n\n";

    std::cout << "Controls:\n"
              << "  W/S   : speed +/-       A/D : turn left/right\n"
              << "  Q/E   : sharp turn      Space: brake\n"
              << "  P     : pause/resume    R   : reset\n"
              << "  T     : toggle trails   ESC : quit + save CSV\n"
              << "  Mouse drag: orbit  Scroll: zoom\n\n";

    // ── Simulation ───────────────────────────────────────────────────────────
    ChronoSimulationManager sim;
    if (!sim.init(cfg)) {
        std::cerr << "Failed to initialise simulation.\n";
        return 1;
    }
    sim.initVisualizer();

    // ── Main loop ────────────────────────────────────────────────────────────
    auto& vis = sim.visualizer();
    while (vis.Run()) {
        vis.beginScene();
        sim.step();
        vis.render();
        vis.endScene();
    }

    // ── Final reporting ──────────────────────────────────────────────────────
    std::cout << "\nSimulation finished.\n";
    std::cout << "Final position RMSE: "
              << sim.logger().rmse() << " m\n";
    std::cout << "Log written to: " << cfg.log_file << "\n";
    return 0;
}
