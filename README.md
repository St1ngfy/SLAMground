# SLAMground

**A C++17 robotics simulation playground for studying robot motion, uncertain environments, and landmark-based EKF-SLAM.**

Rsimulator brings robot dynamics, noisy sensing, state estimation, procedural terrain, and experiment analytics into one evolving research project. Its goal is to make robotics algorithms easier to inspect: compare a robot's simulated motion with its estimated trajectory, change noise and environmental conditions, and repeat experiments with controlled random seeds.

The current prototype includes a desktop robot simulation and Environment Laboratory, plus a landmark-based Extended Kalman Filter SLAM backend exercised through headless integration tests. The SLAM work estimates both robot pose and landmark positions, including their joint uncertainty.

## Current development status

This is an active development prototype. The desktop application, environment modules, and SLAM test scenario are at different stages of integration.

| Area | Present in the source today |
| --- | --- |
| Robot simulation | Force/torque-driven differential-drive robot, manual controls, seeded autonomous driving, run/pause/stop, and CSV logging |
| Localization | Separate baseline EKF using motion commands and synthetic noisy absolute-pose measurements |
| Environment Laboratory | Interactive terrain preview, six map generators, stochastic deformation, water simulation, and environmental effects |
| EKF-SLAM | Joint robot/landmark state, prediction, landmark initialization, measurement correction, and statistical data association |
| SLAM validation | Headless Baseplate scenario with simulated range-bearing observations, odometry sampling, lifecycle, and reproducibility checks |
| SLAM desktop workspace | Component browser, research tabs, and Equipped Devices interface; launching a component currently records tab state rather than starting the end-to-end SLAM scenario |
| Workspace infrastructure | Tested tab, shortcut, and split-view managers; full shortcut/split-view integration into the desktop event/render loop remains incomplete |
| Optional physics path | Separate Project Chrono/Irrlicht application and Linux container scripts |

**Build status at the November 29, 2026 review:** a fresh standalone build reaches a desktop UI compile error because `EquippedDevicesTab.hpp` depends on `Rect` and other UI declarations before they are available through `AppUI.hpp`. The desktop launch commands below describe the intended workflow once that dependency is corrected. The headless SLAM command avoids this UI dependency.

## Components

### Robot dynamics and baseline localization

- `RigidBody.hpp` provides the custom standalone rigid-body implementation. `MobileRobot.hpp` applies forces and torques to drive the robot.
- `MotionModel.hpp` implements planar differential-drive prediction and its Jacobians.
- `ExtendedKalmanFilter.hpp` implements the baseline pose estimator, including prediction and Joseph-form covariance correction.
- `SyntheticPoseSensor.hpp` generates noisy absolute-pose measurements for the localization experiment. This baseline is distinct from landmark-based SLAM.
- `AutonomousController.hpp` supplies seeded driving commands; this is a repeatable motion generator, not autonomous path planning or obstacle avoidance.
- `SimulationManager2.hpp` coordinates the desktop experiment, estimator updates, controls, analytics, and per-run logs. `SimulationManager.hpp` is an earlier orchestration implementation.

The simulator uses a Y-up world with motion on the XZ plane. Estimation is planar: robot position and yaw, with two coordinates per landmark. The code includes separate motion/frame conventions, so frame signs should be checked when connecting new sensors or backends.

### Landmark-based EKF-SLAM

`include/slam/EkfSlamBackend.hpp` maintains a joint state with **3 + 2N variables**: three robot-pose variables and two coordinates for each of N landmarks. The covariance includes robot–landmark and landmark–landmark correlations.

The backend includes:

- Motion prediction with an augmented state Jacobian.
- New-landmark initialization using inverse range-bearing observations and covariance augmentation.
- Measurement prediction, innovation computation, and Joseph-form correction.
- Known-correspondence operation using landmark identifiers.
- Unknown-correspondence processing through `DataAssociation.hpp`, using Mahalanobis distance, statistical gates, ambiguity/outlier handling, observation history, and duplicate suppression.
- Typed events for landmark discovery, state expansion, correction, and association diagnostics.

`SlamBaseplateScenario.hpp` connects the backend, a landmark fixture, sensor acquisition/delivery, and the SLAM scheduler for integration testing. **Its prediction currently uses supplied motion commands.** Wheel-odometry measurements are generated and delivered, but the scenario does not yet replace prediction commands with those noisy odometry measurements.

`ISlamBackend.hpp`, `SlamIntegrationManager.hpp`, `SlamScheduledManager.hpp`, and `SlamSourceRegistry.hpp` provide backend interfaces, lifecycle management, source registration, scheduled processing, research snapshots, and evaluation channels. Ground-truth poses and map coordinates are kept outside the EKF-SLAM estimator inputs; simulated sensors use physical scene state to construct observations. The generic scheduler also has a synthetic pose-observation path, which the EKF-SLAM backend currently ignores.

### Sensors, landmarks, and equipped devices

- `WheelOdometrySensor.hpp`: noisy linear/angular velocity and integrated relative motion, with bias/calibration settings, sampling, delivery latency, jitter, and dropout behavior.
- `RangeBearingSensor.hpp`: landmark observations with configurable range, field of view, noise, timing, dropout, and outlier settings.
- `LandmarkMap.hpp`: scene landmark registry and a Baseplate fixture with stationary, moving, and deforming landmark categories.
- `include/devices/`: device identities, lifecycle, configuration types, registry, and mounting transforms through `SE3Transform.hpp`.
- `EquippedDevices.hpp` and `EquippedDevicesTab.hpp`: device configuration, measurement statistics, configuration-change events, and capability checks.
- `DeviceMarkerRenderer.hpp`: OpenGL marker geometry for supported device categories.

Device configuration types and marker shapes exist for cameras, LiDAR, inertial, positioning, and communication equipment. These entries do **not** establish working sensor simulators or real hardware drivers. Concrete sensing implementations currently include wheel odometry, landmark range-bearing, and the baseline synthetic pose sensor. Component-browser availability labels can be ahead of actual runtime integration.

### Terrain and Environment Laboratory

`EnvironmentManager.hpp` coordinates terrain, map generation, environmental effects, rendering, terrain contact adaptation, and metrics.

| Map | Purpose |
| --- | --- |
| Baseplate | Flat reference environment |
| Standard City | Seeded procedural roads, buildings, vehicles, and obstacles |
| Crumble | Stochastic terrain depressions/collapse events |
| Tumor | Stochastic terrain growth/bump events |
| Flow | Spatially correlated evolving random-field deformation, with optional directional drift |
| Lake | Basin terrain coupled to a shallow-water simulation |

`TerrainGrid.hpp` stores height and auxiliary fields, and provides terrain queries and dirty-tile tracking. `DeformableTerrain.hpp` adds a finite-thickness terrain block, Gaussian deformation, normals, metric, and curvature calculations. `TerrainPhysicsAdapter.hpp` provides approximate spring-damper contact coupling. `TerrainRenderer.hpp` renders the height-field surface.

`environment/stochastic/` supplies random fields, spatial/temporal correlation, event processes, and heatmap support. `environment/fluid/` contains a shallow-water solver, water visualization, and body–water interaction helpers. `environment/effects/` supplies rumble, tsunami, and acid-rain effects.

These are simulation models for experimentation. Terrain contact is approximate; Flow's optional temperature coupling is phenomenological. Their presence does not imply the SLAM backend has been validated across every dynamic environment.

### Timing, analytics, and experiment data

- `SimClock.hpp` and `SimScheduler.hpp`: fixed simulation time, independently scheduled updates, pause/resume, single-step, and speed control.
- `AnalyticsBuffer.hpp`: trajectory/error histories, RMSE, covariance summaries, and normalized estimation error squared (NEES) for baseline localization.
- `ExperimentLogger.hpp`: per-run CSV output, including true/estimated pose, error, covariance diagonals, and commands.
- `DataHub.hpp` and `DataHubRegistration.hpp`: dynamic metric registration and configurable CSV logging bots for selected data sources.
- `ExperimentMetadata.hpp`: run configuration, seeds, timestamps, and coordinate-frame metadata in JSON/CSV-compatible form.
- `PerformanceMonitor.hpp`: scoped timers, bounded histories, and module bottleneck reporting.
- `GroundTruthInterface.hpp`: read-only environmental reference data for evaluation and sensor construction.

DataHub, metadata, and profiling utilities are implemented and tested as modules; not every metric is populated by the desktop loop. Aggregate water-force values are placeholders, memory usage requires caller input, and achieved real-time factor needs appropriate integration.

### Desktop interface and optional Chrono application

`AppUI.hpp`, `AppState.hpp`, and `SceneVisualizer.hpp` provide the home screen, robot workspace, Environment Laboratory, charts, camera controls, and research-component browser using FreeGLUT/OpenGL.

`SlamComponentRegistry.hpp` describes research components and their availability. `SlamTabManager.hpp`, `KeyboardShortcutManager.hpp`, and `SlamSplitView.hpp` implement workspace presentation state. A registry entry or launch button is not evidence of a complete algorithm implementation.

The optional Chrono path uses `ChronoWorld.hpp`, `ChronoRobot.hpp`, `ChronoSimulationManager.hpp`, and `ChronoVisualizer.hpp`, with `src/main_chrono.cpp` as its entry point. It is a separate physics/localization application and does not automatically include the standalone Environment Laboratory or the headless EKF-SLAM scenario.

## Run on different devices

All commands assume the repository root contains `CMakeLists.txt`, `include/`, `src/`, `tests/`, and `config/`.

| Device / OS | Current route |
| --- | --- |
| Fedora x86-64 Linux desktop | Existing development CMake layout; headless SLAM can also be compiled directly |
| Ubuntu/Debian Linux desktop | Direct C++ headless build below; desktop recipe requires the UI fix |
| Windows | Use an Ubuntu WSL2 environment; native Windows build is not configured |
| Intel or Apple Silicon Mac | Use an Ubuntu Linux VM for these commands; native macOS and ARM builds are unverified |
| Raspberry Pi / other ARM Linux | No validated device build or performance result; not currently claimed as supported |

No physical robot, camera, or LiDAR is required for the headless SLAM tests. A desktop GUI needs an OpenGL-capable X11/XWayland display. Windows and Mac routes below are proposed setup paths, not tested platform-support claims.

### 1. Headless EKF-SLAM test — Linux or Ubuntu under WSL2/VM

Install a C++17 compiler and Eigen development headers using your system package manager. On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential libeigen3-dev
```

On Fedora:

```bash
sudo dnf install gcc-c++ eigen3-devel
```

From the repository root:

```bash
mkdir -p build-headless
c++ -std=c++17 -O2 -Iinclude -I/usr/include/eigen3 \
  tests/test_ekf_slam_e2e.cpp -o build-headless/test_ekf_slam_e2e -pthread
./build-headless/test_ekf_slam_e2e
```

This executes an automated simulated SLAM scenario and prints test results; it does not open a graphical SLAM viewer. It bypasses the Fedora-specific CMake paths and the desktop UI compile dependency. Test settings and drive sequences are defined in `tests/test_ekf_slam_e2e.cpp`; scenario defaults are in `SlamBaseplateScenario.hpp`.

On Windows, start your Ubuntu WSL2 distribution and run the Ubuntu commands there. On macOS, run them inside an Ubuntu VM. Install/configure WSL2 or the VM separately before following this section.

### 2. Standalone desktop — original Fedora development layout

The current `CMakeLists.txt` expects sibling directories named `eigen_tmp`, `freeglut_tmp`, `glu_tmp`, `gcc_tmp`, and `stdcpp_tmp`. It also hard-codes `/usr/lib64` libraries and Fedora GCC 15 paths. Publishing just this project folder will not reproduce that full toolchain layout on another machine.

With the original dependencies available, the intended commands are:

```bash
cmake -S . -B build -G Ninja -DUSE_CHRONO=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/robotics_simulator config/default.json
```

**The fresh desktop build currently fails at the UI dependency described above.** Existing binaries are not a substitute for a reproducible source build. Use the headless command for the current SLAM demonstration.

### 3. Standalone desktop — standard Linux system dependencies

After correcting the UI dependency, the following direct compiler recipe avoids the current CMake toolchain paths. This desktop recipe has not been verified on Ubuntu/WSL2/VM.

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential libeigen3-dev freeglut3-dev libgl1-mesa-dev libglu1-mesa-dev
```

Fedora:

```bash
sudo dnf install gcc-c++ eigen3-devel freeglut-devel mesa-libGL-devel mesa-libGLU-devel
```

Then, from the repository root:

```bash
mkdir -p build-linux
c++ -std=c++17 -O2 -Iinclude -I/usr/include/eigen3 \
  src/main.cpp -o build-linux/robotics_simulator -lglut -lGLU -lGL -pthread
./build-linux/robotics_simulator config/default.json
```

Use the display provided by your desktop session rather than hard-coding `DISPLAY=:0`. Under WSL2 a GUI-capable environment such as WSLg is required; a Linux VM needs working display/OpenGL support. There is no mobile or browser build.

### 4. Optional Project Chrono application — x86-64 Linux container

The supplied scripts target Podman, X11, and the paths in the `uwsbel/projectchrono:latest` image. This route was not rebuilt or launched during this review. The mutable image tag is not a guarantee that future image versions retain those paths.

```bash
podman pull uwsbel/projectchrono:latest
bash build_in_container.sh
bash run_in_container.sh config/default.json
```

The build script configures `USE_CHRONO=ON`, builds the Chrono executable, and runs its configured baseline unit-test target. The run script forwards the X11 socket and, when available, Xauthority credentials. This path is specific to its Linux/x86-64 container assumptions and is not an Apple Silicon support claim.

## Desktop demo workflow and controls

After the desktop build is repaired:

1. Open the robot workspace, choose Controlled or Autonomous mode, and click **Run**.
2. Compare the simulated and estimated trajectories in Simulation and Analytics.
3. Adjust timestep/noise/seed settings and repeat the experiment.
4. Open Environment Laboratory to explore maps, deformation, and environmental effects.
5. Use the headless command above to demonstrate the current end-to-end EKF-SLAM work separately.

| Control | Action |
| --- | --- |
| W/S or Up/Down | Increase/decrease linear speed in Controlled mode |
| A/D or Left/Right | Increase/decrease turning rate |
| Q/E | Larger turning-rate adjustment |
| Space | Zero movement commands |
| P or backslash | Pause/resume |
| `[` / `]` | Change simulation speed preset |
| `.` | Single-step when paused |
| T | Cycle trajectory visibility |
| Esc | Stop/back/quit, depending on screen and run state |
| Mouse drag / wheel | Orbit/zoom in the robot scene |
| Environment scene: left/right drag | Orbit/pan |
| Ctrl + / - over environment panel | Scale the panel |

## Configuration and outputs

`config/default.json` sets physics, estimator, and sensor timesteps; localization process/measurement noise; random seed; trail length; and logging defaults. These values are not a complete EKF-SLAM scenario configuration; the headless SLAM fixture has its own `SlamBaseplateConfig`.

Desktop localization logs use per-run names such as `run_NNN_YYYYMMDD_HHMMSS.csv` in the launch working directory. Chrono uses its configured log path. DataHub logging bots and metadata writers have separate APIs and output settings. Fixed seeds support repeatable experiments within a controlled build; cross-compiler and cross-hardware bitwise reproducibility is not claimed.

## Tests and validation

The standalone CMake configuration registers 28 test executables covering motion/localization, steering, timing, terrain, stochastic maps, water/effects, experiment data, SLAM infrastructure, devices, sensors, data association, and EKF-SLAM integration.

The review reran all 28 existing test binaries successfully. Existing-binary results are reported separately from fresh-source validation because the desktop source build currently fails. The dedicated headless SLAM test was also freshly compiled from source with GCC 15.3.1 and system Eigen headers on the review host: **71/71 checks passed**. Ubuntu, WSL2, macOS VM, native macOS/Windows, and Chrono execution were not verified during this review.

To run only the SLAM end-to-end test after building its CMake target in the original Fedora layout:

```bash
cmake -S . -B build -G Ninja -DUSE_CHRONO=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_ekf_slam_e2e --parallel 2
ctest --test-dir build -R '^ekf_slam_e2e_tests$' --output-on-failure
```

Tests inspect landmark discovery/correction, covariance behavior, reset/pause/resume, deterministic seeds, state-size limits, known/unknown correspondence, and separation of estimator inputs from reference poses. Passing synthetic tests does not establish real-robot accuracy or general performance in arbitrary environments.

## Current limitations and next development steps

- Repair the desktop UI include dependency and replace machine-specific CMake paths with portable dependency discovery.
- Connect the headless EKF-SLAM scenario to desktop run controls, trajectory/map rendering, and analytics.
- Feed noisy odometry into the scenario's prediction path instead of supplied motion commands.
- Complete desktop integration of shortcut and split-view managers, and align registry labels with working implementations.
- Extend validation beyond small planar, predominantly stationary-landmark scenarios. The default EKF-SLAM landmark cap is 50; dense joint covariance becomes expensive as the map grows.
- Moving/deforming landmarks, full 6-DoF mapping, robust delayed/out-of-order fusion, and large-scale SLAM are not established capabilities.
- FastSLAM, factor-graph optimization, dedicated loop-closure detection, LiDAR/visual/RGB-D SLAM, network simulation, and real hardware integration remain future work.

## Repository layout

```text
config/                       Default simulation configuration
include/                      Physics, localization, UI, timing, analytics
include/environment/          Terrain, stochastic models, maps, water, effects
include/devices/              Device configuration, registry, mounting transforms
include/slam/                 EKF-SLAM, association, integration, workspace modules
src/main.cpp                  Standalone desktop entry point
src/main_chrono.cpp            Optional Chrono entry point
tests/                        Automated test programs
build_in_container.sh         Chrono build/test helper
run_in_container.sh           Chrono X11 launch helper
SLAM_INTEGRATION_ARCHITECTURE.md  Additional design documentation
```
