# Assignment 003.01 — Repository Inspection and Integration Audit
## Architecture and SLAM Integration Document

**Date:** 2026-11-29  
**Build baseline:** 14/14 tests PASS (standalone, no Chrono), zero failures  
**Build system:** CMake ≥ 3.16, Ninja, C++17  

---

## 1. Repository Layout

```
robotics-simulator/
├── CMakeLists.txt              # dual-mode build: USE_CHRONO=ON/OFF
├── CMakeLists_chrono.txt       # legacy (superseded by CMakeLists.txt flag)
├── config/default.json         # flat-JSON runtime config
├── include/                    # all code is header-only
│   ├── *.hpp                   # core simulation headers
│   ├── environment/            # Environment Laboratory subsystem
│   │   ├── maps/               # IMapGenerator implementations
│   │   ├── effects/            # environmental disturbance effects
│   │   ├── fluid/              # shallow-water solver
│   │   ├── stochastic/         # stochastic spatial field engine
│   │   └── analytics/          # environment metrics
│   ├── slam/                   # SLAM Integration subsystem (003.02 scaffold)
│   └── output/                 # (output stubs, unused)
├── src/main.cpp                # standalone FreeGLUT entry point
├── src/main_chrono.cpp         # Chrono/Irrlicht entry point
└── tests/                      # 16 test translation units (14 registered)
```

**All code is header-only.** No `.cpp` implementation files exist outside `src/`.  
Both executables (`robotics_simulator`, `robotics_simulator_chrono`) are thin
`main.cpp` wrappers that instantiate the manager and start the GLUT/Irrlicht loop.

---

## 2. Coordinate Frame Conventions

**Single global convention used by all subsystems:**

| Axis | Role |
|------|------|
| +X   | World East (robot forward at θ = 0) |
| +Y   | World Up (gravity = −Y) |
| +Z   | World South (into page when viewing from above) |

**Planar robot state:** `[x_world, z_world, θ]`

- θ = Y-axis rotation (yaw), right-hand rule  
- θ = 0 → robot faces +X  
- Positive θ rotates forward (+X local) toward −Z  
- Forward vector: `fwd = { cos(θ), 0, −sin(θ) }`  
- Kinematic update: `dx = v·cos(θ)·dt`,  `dz = v·(−sin(θ))·dt`

**Units:** metres (position), radians (angles), seconds (time), Newtons (force),
N·m (torque), kg (mass), m/s (velocity), rad/s (angular velocity).

**Terrain grid convention:** X-Z ground plane, vertex (i,j) at
`x = origin_x + i·dx`,  `z = origin_z + j·dz`.

---

## 3. Physical Units and Numerical Constants

| Symbol | Value | Location |
|--------|-------|----------|
| Gravity | 9.81 m/s² | `ChPhysicsSystem::G` |
| Ground plane | y = 0.0 m | `ChPhysicsSystem::GROUND_Y` |
| Ground stiffness | 40 000 N/m | `ChPhysicsSystem::KS` |
| Ground damping | 800 N·s/m | `ChPhysicsSystem::KD` |
| Friction coefficient | μ = 0.6 | `ChPhysicsSystem::integrate()` |
| Linear drag | 2.0 N·s/m per kg | `ChPhysicsSystem::LINEAR_DAMP` |
| Angular drag | 3.0 | `ChPhysicsSystem::ANGULAR_DAMP` |
| Robot mass | 10 kg | `MobileRobot` |
| Robot half-dims | 0.25 × 0.15 × 0.4 m | `ChBody::half_dims` |
| Wheel base | 0.5 m | `MobileRobot::WHEEL_BASE` |
| Max linear speed | ±2.0 m/s | `MobileRobot::setCommand()` |
| Max angular rate | ±1.5 rad/s | `MobileRobot::setCommand()` |

---

## 4. Project Chrono Initialization and Physics Execution

### 4.1 Chrono build path (`USE_CHRONO=ON`)

Requires the `uwsbel/projectchrono:latest` container. `CMakeLists_chrono.txt`
configures against:

- Chrono install: `/sbel/Desktop/chrono/install`
- Eigen 3.4.0: `/root/Packages/eigen-3.4.0`
- Irrlicht renderer: `/usr/lib/x86_64-linux-gnu/libIrrlicht.so`

The Chrono build produces only **one** executable (`robotics_simulator_chrono`)
and **one** test (`test_all` / `test_motion_model`). `ChronoRobot.hpp`,
`ChronoSimulationManager.hpp`, `ChronoVisualizer.hpp`, and `ChronoWorld.hpp`
wrap the native Chrono API; these headers are only compiled in Chrono mode.

### 4.2 Standalone physics shim (`USE_CHRONO=OFF`) — **active build path**

[`RigidBody.hpp`](include/RigidBody.hpp) provides a drop-in shim:

| Chrono type | Shim |
|-------------|------|
| `ChVector3` | `Eigen::Vector3d` alias |
| `ChQuaternion` | local struct with `fromYaw()` / `toYaw()` / `integrateOmega()` |
| `ChBody` | local struct with pos/vel/acc/omega/alpha/rot + force accumulator |
| `ChSystem::DoStepDynamics(dt)` | `ChPhysicsSystem::DoStepDynamics(dt)` |

**Integration algorithm:** semi-implicit Euler, fixed step `physics_dt` (default 5 ms).

**Physics step execution order per `DoStepDynamics(dt)` call:**
1. Apply gravity  
2. Ground contact penalty (spring-damper on bottom face)  
3. Coulomb friction  
4. Linear damping  
5. Angular damping  
6. Semi-implicit Euler: `a = F/m`, `v += a·dt`, `x += v·dt`  
7. Rotational: inertia tensor rotation → angular acceleration → `ω += α·dt` → quaternion integration  
8. **Planar constraint:** re-snap quaternion to pure Y-rotation, zero out ω.x/ω.z  
9. Ground penetration clamp  
10. `clearForces()`

---

## 5. Robot Dynamics, Movement Controls, and Authoritative State

### 5.1 MobileRobot

[`MobileRobot.hpp`](include/MobileRobot.hpp) wraps a single `ChBody` with a PD
motor model:

```
force_mag  = clamp(FORCE_GAIN  × (cmd_v     − body.vel · fwd), ±DRIVE_FORCE)
torque_mag = clamp(TORQUE_GAIN × (cmd_omega − body.omega.y),   ±STEER_TORQUE)
```

**Authoritative robot state** lives in `ChBody`:

```cpp
ChBody {
    ChVector3    pos;    // world XYZ (m)
    ChVector3    vel;    // world linear velocity (m/s)
    ChVector3    omega;  // world angular velocity (rad/s)
    ChQuaternion rot;    // orientation quaternion
}
```

**Navigation state** extracted for EKF: `[body.pos.x(), body.pos.z(), body.rot.toYaw()]`

**Command interface:** `MobileRobot::setCommand(double v, double omega)` — clamps
to `±2 m/s`, `±1.5 rad/s`. Called every physics step.

**Reset:** `MobileRobot::reset()` returns robot to `pos = {0, half_dims.y, 0}`,
zeroes vel/omega, clears commands and forces.

### 5.2 AutonomousController

[`AutonomousController.hpp`](include/AutonomousController.hpp) generates
command sequences from a seeded PRNG. Seed is `random_seed + 7777` from
`SimConfig`. Reset produces the same sequence reproducibly.

---

## 6. Stochastic Motion Model and EKF Localization

### 6.1 MotionModel

[`MotionModel.hpp`](include/MotionModel.hpp) — discrete-time differential-drive
kinematic model.

**State:** `x = [x_world, z_world, θ]`

**Nominal transition:**
```
x_new[0] = x[0] + v · cos(θ) · dt
x_new[1] = x[1] + v · (−sin(θ)) · dt
x_new[2] = wrap(θ + ω · dt)
```

**Jacobian F = df/dx** (3×3 identity + off-diagonal θ-partials):
```
F[0,2] = −v · sin(θ) · dt
F[1,2] = −v · cos(θ) · dt
```

**Process noise Q** (diagonal): `diag(σ_xy², σ_xy², σ_θ²)`, configured via
`SimConfig::process_noise_xy` and `process_noise_th`.

**Stochastic propagate()** uses Cholesky decomposition of Q to inject correlated
Gaussian noise. Seeded from `random_seed`.

### 6.2 ExtendedKalmanFilter

[`ExtendedKalmanFilter.hpp`](include/ExtendedKalmanFilter.hpp) — 3-state planar EKF.

**Predict:** `state = f(state, v, ω, dt)`;  `P = F·P·Fᵀ + Q`  
**Update:** Joseph form; `H = I₃` (direct pose observation); LDLT solver with
`FullPivLU` fallback; yaw wrapping on innovation.  
**Validity guard:** non-finite state/covariance sets `valid = false`.

**Initial covariance:** `P₀ = diag(0.25, 0.25, 0.1)` (reset per run).

**Prediction rate:** `ekf_predict_dt = 20 ms` (default).  
**Measurement rate:** `sensor_dt = 50 ms` (default).

---

## 7. Simulation Clock, Timestep, Pause, Reset, and Speed Controls

[`SimClock.hpp`](include/SimClock.hpp)

**Key design:**
- One authoritative `sim_time_` counter.
- Fixed-step accumulator: `wall_accum_ += rtf · wall_dt`; `steps = floor(accum / physics_dt)`.
- `physics_dt` is **never inflated** to achieve speed; only step count varies.
- RTF clamped to `[0.1, 10.0]`; 7 presets: `{0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0}`.
- Max steps per tick: 500 (prevents burst after pause or slow frame).
- Wall-time burst guard: wall_dt capped at 250 ms.
- Achieved RTF measured over 500 ms rolling window.

**Controls:** `pause()`, `resume()`, `togglePause()`, `armSingleStep()`, `setTime(t)`,
`setRequestedRTF(s)`, `setPreset(idx)`.

**Tick contract:** caller calls `tick()` once per GLUT idle; receives step count;
calls `physicsStep()` that many times; then redraws.

[`SimScheduler.hpp`](include/SimScheduler.hpp) fires registered callbacks at
configurable sim-time intervals. EKF predict and sensor update are registered
as slots with intervals `ekf_predict_dt` and `sensor_dt`.

---

## 8. Rendering and Graphical Interface Architecture

[`SceneVisualizer.hpp`](include/SceneVisualizer.hpp) — OpenGL (Legacy immediate mode) + FreeGLUT.

**Rendered elements:**
| Element | Description |
|---------|-------------|
| Ground plane | 60m×60m quad + 2m grid |
| Landmarks | 6 static yellow spheres `(x,z)` pairs |
| True robot | Solid blue box |
| Estimated robot | Translucent orange box (α = 0.55) |
| True trail | Red line strip (x,z deque) |
| Estimated trail | Green line strip (x,z deque) |
| Covariance ellipse | 95% confidence white outline (64 segments, χ²₂ = 5.991) |
| HUD | Sim time, RMSE, pause indicator, key hints |

**Camera:** spherical orbit; `(theta, phi, dist)` in degrees/metres; tracks true robot.

**Static instance pattern:** `SceneVisualizer::instance_` — single window only.

**Render entry point:** `SceneVisualizer::renderScene3D()` — called by AppUI
after viewport setup; does NOT `glClear` or `glutSwapBuffers`.

**AppUI** ([`AppUI.hpp`](include/AppUI.hpp)) manages a multi-screen GLUT application:
`Screen::Home`, `Screen::Workspace`, `Screen::EnvLab`. The workspace has
`WorkspaceTab::Simulation` and `WorkspaceTab::Analytics`.

---

## 9. Environment Laboratory

[`EnvironmentManager.hpp`](include/environment/EnvironmentManager.hpp) —
central orchestrator.

### 9.1 Authoritative terrain state

[`TerrainGrid.hpp`](include/environment/TerrainGrid.hpp) — structured
height field on a regular XZ grid.

**Fields (allocated on demand):**
| FieldId | Meaning | Unit |
|---------|---------|------|
| Height | elevation above datum | m |
| MaterialType | integer class | enum |
| Friction | surface friction coeff | dimensionless |
| Compliance | surface compliance | mm/kPa |
| Damage | structural damage | [0,1] |
| Temperature | local temperature | K |
| WaterDepth | free-surface water | m |
| Wetness | surface wetness | [0,1] |
| ChemExposure | chemical exposure | [0,1] |
| Traversability | traversability | [0,1] |
| DeformRate | deformation rate | m/s |

**Default grid:** 100m×100m at 0.25m spacing → 401×401 vertices.  
**Dirty tile tracking:** 16×16 vertex tiles; renderer and physics adapter consume dirty flags.

**Terrain query API** (by world XZ, Y-up):
`getHeight`, `getFriction`, `getWaterDepth`, `getWetness`, `getChemExposure`,
`getTemperature`, `getTraversability`, `getMaterialType`, `getDeformRate`,
`normalAtWorld`, `slopeAtWorld`.

### 9.2 Map types (IMapGenerator interface)

| MapType | Class | Description |
|---------|-------|-------------|
| Baseplate | `BaseplateMap` | Flat ground, no features |
| StandardCity | `StandardCityMap` | Procedural city grid (roads, buildings, vehicles) |
| Crumble | `CrumbleMap` | Stochastic terrain collapse events (Poisson process) |
| Tumor | `TumorMap` | Growth/spread formations via stochastic field |
| Flow | `FlowMap` | Fluid-like flow channels, stochastic meandering |
| Lake | `LakeMap` | Lake basin with Shallow Water Equations solver |

**Interface:** `generate(grid, cfg)`, `update(grid, dt, sim_time) → bool`,
`reset(grid, cfg)`, `name()`, `drainEvents()`, `diagnostics()`.

### 9.3 Update order per step

```
1. map_->update(terrain, dt, sim_time)        // base terrain
2. effects_[0]->update(terrain, dt, sim_time) // Rumble  (height)
3. effects_[1]->update(terrain, dt, sim_time) // Tsunami (water)
4. effects_[2]->update(terrain, dt, sim_time) // AcidRain (wetness/chem)
5. phys_adapter_.applyTerrainContact(dt)       // physics correction
6. metrics sampling (every 100 ms sim time)
```

---

## 10. Environmental Disturbances and Dynamic Terrain Updates

### 10.1 Effects

| Effect | Class | Modifies |
|--------|-------|---------|
| Rumble | `RumbleEffect` | height field (sinusoidal displacement) |
| Tsunami | `TsunamiEffect` | water depth field (surge wave) |
| AcidRain | `AcidRainEffect` | wetness + chem_exposure fields |

All effects implement `EnvironmentalEffect` interface: `update(grid, dt, t)`,
`reset()`, `configure(cfg)`, `setEnabled(bool)`, `name()`, `diagnostics()`,
`logEntries()`.

### 10.2 Deformable terrain

[`DeformableTerrain.hpp`](include/environment/DeformableTerrain.hpp) — wraps
the same `TerrainGrid`. Provides Gaussian bump application and flat reset.
Used for interactive terrain deformation in the EnvLab UI.

### 10.3 Shallow Water Equations (Lake map only)

[`ShallowWaterSolver.hpp`](include/environment/fluid/ShallowWaterSolver.hpp) —
1D/2D SWE solver integrated into `LakeMap::update()`. Exposes water depth (h),
velocity (u, v), `isWet(i,j)`, `totalMass()`, `initialMass()`.

[`WaterBodyInteraction.hpp`](include/environment/fluid/WaterBodyInteraction.hpp) —
registers a `ChBody*` with the lake for buoyancy and drag force application.

---

## 11. Numerical Libraries, Dependencies, and Configuration

### 11.1 External dependencies

| Library | Version | Use | Availability |
|---------|---------|-----|-------------|
| Eigen | 3.4.0 | Vector/matrix math throughout | extracted to `../eigen_tmp/` |
| FreeGLUT | system | OpenGL windowing | `/usr/lib64/libglut.so.3` |
| OpenGL / GLU | system | 3D rendering | `/usr/lib64/libGL.so`, `/usr/lib64/libGLU.so.1` |
| Project Chrono (opt) | container | Full physics + Irrlicht | requires `uwsbel/projectchrono:latest` |
| `<chrono>` (std) | C++17 | Wall-clock timing in SimClock | stdlib |
| `<random>` (std) | C++17 | MotionModel, AutonomousController | stdlib |
| `<mutex>` (std) | C++17 | SlamSourceRegistry thread safety | stdlib |

**No external JSON library.** SimConfig uses a hand-rolled flat-JSON parser.

### 11.2 SimConfig fields

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `physics_dt` | double | 0.005 s | Physics integration timestep |
| `ekf_predict_dt` | double | 0.02 s | EKF prediction interval |
| `sensor_dt` | double | 0.05 s | Sensor measurement interval |
| `process_noise_xy` | double | 0.05 m | σ_xy for motion model |
| `process_noise_th` | double | 0.01 rad | σ_θ for motion model |
| `sensor_noise_xy` | double | 0.10 m | σ_xy for synthetic sensor |
| `sensor_noise_th` | double | 0.05 rad | σ_θ for synthetic sensor |
| `random_seed` | uint | 42 | Seed for MotionModel and sensor |
| `trajectory_max_pts` | int | 500 | Trail ring-buffer limit |
| `time_scale` | double | 1.0 | RTF multiplier |
| `trail_persistent` | bool | true | Trail never drops old points |
| `log_file` | string | simulation.csv | Legacy CSV output name |

### 11.3 CMake targets

| Target | Sources | GL | Eigen | Registered test |
|--------|---------|-----|-------|----------------|
| `robotics_simulator` | `src/main.cpp` | ✓ | ✓ | — |
| `test_all` | `test_motion_model.cpp` | ✗ | ✓ | `unit_tests` |
| `test_terrain_grid` | `test_terrain_grid.cpp` | ✗ | ✓ | `env_tests` |
| `test_deformable_terrain` | `test_deformable_terrain.cpp` | ✗ | ✓ | `deformable_terrain_tests` |
| `test_steering` | `test_steering.cpp` | ✗ | ✓ | `steering_tests` |
| `test_prototype` | `test_prototype.cpp` | ✓ | ✓ | `prototype_tests` |
| `test_sim_clock` | `test_sim_clock.cpp` | ✓ | ✓ | `sim_clock_tests` |
| `test_stochastic_field` | `test_stochastic_field.cpp` | ✗ | ✓ | `stochastic_field_tests` |
| `test_stochastic_maps` | `test_stochastic_maps.cpp` | ✗ | ✓ | `stochastic_map_tests` |
| `test_standard_city` | `test_standard_city.cpp` | ✗ | ✓ | `standard_city_tests` |
| `test_lake` | `test_lake.cpp` | ✓ | ✓ | `lake_tests` |
| `test_effects` | `test_effects.cpp` | ✓ | ✓ | `effects_tests` |
| `test_datahub` | `test_datahub.cpp` | ✓ | ✓ | `datahub_tests` |
| `test_integration` | `test_integration.cpp` | ✓ | ✓ | `integration_tests` |
| `test_slam_integration` | `test_slam_integration.cpp` | ✗ | ✗ | `slam_integration_tests` |

**Note:** `test_slam_integration` requires no GL, no Eigen — pure C++17 std only.

---

## 12. Event Systems and Logging Systems

### 12.1 SimScheduler

[`SimScheduler.hpp`](include/SimScheduler.hpp) — fixed-rate subsystem scheduler.
Slots registered with `add(interval_s, fn)`. `advance(sim_time)` fires all due
slots in registration order. `resetTime()` re-arms all slots from run start.

**Current slots (per run):**
1. EKF predict @ `ekf_predict_dt`
2. Sensor update @ `sensor_dt`

### 12.2 ExperimentLogger

[`ExperimentLogger.hpp`](include/ExperimentLogger.hpp) — CSV per-run file.

**Columns:** `time, true_x, true_y, true_theta, est_x, est_y, est_theta,
pos_error, heading_error, Pxx, Pyy, Ptt, cmd_v, cmd_omega`

One file per run, named `run_NNN_YYYYMMDD_HHMMSS.csv`.

**Note:** `true_y` stores `z_world` (EKF z-state). The column naming is a legacy
artifact — it means world Z, not world Y.

### 12.3 AnalyticsBuffer

[`AnalyticsBuffer.hpp`](include/AnalyticsBuffer.hpp) — in-memory analytics store.

- Full-resolution RMSE accumulator (all samples)  
- Down-sampled plot series (max 1000 pts, thinned by 2×)  
- Bounded trajectory trail (2000 pts)  
- Per-sample NEES (Normalized Estimation Error Squared) via LDLT solve  

### 12.4 DataHub

[`DataHub.hpp`](include/DataHub.hpp) — dynamic source registry + logging bot hub.

**Source groups:** TERRAIN (100–112), STOCHASTIC (200–210), PROCEDURAL (300–309),
WATER (400–410), EFFECTS (500–507), PERFORMANCE (600–607).

**LoggingBot:** subscribes to source subsets; samples at configurable Hz;
writes CSV or JSON with timestamp column.

### 12.5 SLAM Event System

[`ResearchEvent.hpp`](include/slam/ResearchEvent.hpp) — `ResearchEvent<T>`
envelope with `run_id, seq, stamp, source_id, robot_id, algorithm_id, frame_id`.

**Five typed queues** (capacity 4096, oldest-evict, mutex-protected):
`ObservationQueue`, `CommandQueue`, `EstimateQueue`, `EvalQueue`, `GroundTruthQueue`.

---

## 13. Automated Tests — Baseline

**Build:** `cmake -DUSE_CHRONO=OFF`, Ninja, C++17 — **succeeds, zero errors**.

**Warnings (pre-existing, not introduced by SLAM):**
- `Eigen/src/Core/products/SelfadjointMatrixVector.h`: `'result' may be used uninitialized` — Eigen internal, suppressed by `-Wno-maybe-uninitialized` in Chrono build, not suppressed in standalone.
- `AnalyticsSample::time/Pxx/Pzz/Ptt used uninitialized` in `test_prototype.cpp:272` — pre-existing; test passes despite warning.

**Test results (ctest, 2026-11-29):**

| # | Test name | Result | Time |
|---|-----------|--------|------|
| 1 | unit_tests (motion model) | **PASS** | 0.00 s |
| 2 | env_tests (terrain grid) | **PASS** | 0.67 s |
| 3 | deformable_terrain_tests | **PASS** | 0.00 s |
| 4 | steering_tests | **PASS** | 0.00 s |
| 5 | prototype_tests | **PASS** | 0.02 s |
| 6 | sim_clock_tests | **PASS** | 0.00 s |
| 7 | stochastic_field_tests | **PASS** | 0.17 s |
| 8 | stochastic_map_tests | **PASS** | 1.54 s |
| 9 | standard_city_tests | **PASS** | 0.03 s |
| 10 | lake_tests | **PASS** | 0.02 s |
| 11 | effects_tests | **PASS** | 0.20 s |
| 12 | datahub_tests | **PASS** | 0.35 s |
| 13 | integration_tests | **PASS** | 0.15 s |
| 14 | slam_integration_tests | **PASS** | 0.00 s |

**100% pass. No pre-existing test failures.**

---

## 14. SLAM Subsystem Scaffold (Already Present)

The `include/slam/` directory contains a fully specified integration architecture
scaffolded for Assignment 003.02. It is **header-only, pure C++17 std, no Eigen,
no GL dependency**.

| File | Purpose |
|------|---------|
| [`SlamTypes.hpp`](include/slam/SlamTypes.hpp) | Five typed data boundaries: `GroundTruthState`, `SensorObservation`, `MotionCommand`, `EstimatedState`, `EvaluationSample` |
| [`ISlamBackend.hpp`](include/slam/ISlamBackend.hpp) | Pure-virtual backend interface: `init`, `predict`, `processObservation`, `currentEstimate`, `configure`, `teardown`, `reset`, `capabilities`, `status`, `diagnostics` |
| [`ResearchEvent.hpp`](include/slam/ResearchEvent.hpp) | `ResearchEvent<T>` envelope, `EventQueue<T>` bounded ring buffer, 5 concrete queue typedefs |
| [`SlamSourceRegistry.hpp`](include/slam/SlamSourceRegistry.hpp) | `SlamSourceId` enum (1000–1041), `SlamDataSource`, `CapabilityRecord`, `SlamSourceRegistry` (mutex-protected) |
| [`SlamIntegrationManager.hpp`](include/slam/SlamIntegrationManager.hpp) | Manager: sensor registration, backend management, event dispatch pipeline, evaluation isolation, registry wiring |

**`BackendCapability` flags:** `MapBuilding`, `LoopClosure`, `MultiRobot`,
`SmoothingMode`, `ControlInteg`, `OnlineIncremen`, `Resettable`.

**`BackendStatus`:** `Uninitialized → Running → Degraded / Failed → Shutdown`.

**Data boundary rules (enforced by types):**
1. `GroundTruthState` never enters any `ISlamBackend`.
2. Estimators receive only `MotionCommand` (predict) and `SensorObservation` (update).
3. `EvaluationSample` is produced at the manager level, never touches estimators.
4. `SlamIntegrationManager::evaluate()` is the only site that pairs ground truth with estimates.

---

## 15. Ownership and Object Lifecycle

| Object | Owner | Lifetime |
|--------|-------|---------|
| `ChPhysicsSystem world_` | `SimulationManager2` | lifetime of manager |
| `MobileRobot robot_` | `SimulationManager2` | lifetime of manager |
| `ChBody` (via `robot_.getBody()`) | `MobileRobot` | lifetime of robot; pointer registered once in `world_` |
| `MotionModel motion_` | `SimulationManager2` | lifetime of manager; re-seeded per run |
| `ExtendedKalmanFilter ekf_` | `SimulationManager2` | lifetime of manager; re-initialised per run |
| `SyntheticPoseSensor sensor_` | `SimulationManager2` | lifetime of manager; re-seeded per run |
| `SimClock clock_` | `SimulationManager2` | lifetime of manager; `init()` per run |
| `SimScheduler scheduler_` | `SimulationManager2` | lifetime of manager; `clear()` + rebuilt per run |
| `ExperimentLogger logger_` | `SimulationManager2` | lifetime of manager; new file per run |
| `AnalyticsBuffer analytics_` | `SimulationManager2` | lifetime of manager; `clear()` per run |
| `SceneVisualizer vis_` | `SimulationManager2` | lifetime of manager; trails cleared per run |
| `EnvironmentManager` | `main.cpp` / AppUI | application lifetime |
| `TerrainGrid terrain_` | `EnvironmentManager` | lifetime of manager; `init()` per map switch |
| `unique_ptr<IMapGenerator> map_` | `EnvironmentManager` | replaced on `selectMap()` |
| `unique_ptr<EnvironmentalEffect> effects_[3]` | `EnvironmentManager` | replaced on `init()` |
| `SlamIntegrationManager` | caller (future `main.cpp`) | constructed per run |
| `shared_ptr<ISlamBackend>` | `SlamIntegrationManager::backends_` | until `removeBackend()` or manager destruction |

---

## 16. Execution Order Summary

```
GLUT idle callback (SimulationManager2::idleCB)
│
├── SimulationManager2::step()
│     └── for each physics sub-step N = clock_.tick():
│           └── SimulationManager2::physicsStep()
│                 ├── 1. Select command (Autonomous or Controlled)
│                 ├── 2. robot_.setCommand(v, ω)
│                 ├── 3. robot_.applyActuation()   ← PD force/torque
│                 ├── 4. world_.DoStepDynamics(physics_dt)   ← semi-implicit Euler
│                 ├── 5. Extract true_pose = [body.pos.x, body.pos.z, yaw]
│                 ├── 6. scheduler_.advance(sim_time)
│                 │         ├── slot 0 (every ekf_predict_dt): ekf_.predict(v, ω, dt, Q)
│                 │         └── slot 1 (every sensor_dt): measure true_pose → z; ekf_.update(z, R, H)
│                 ├── 7. Update SceneVisualizer (true_pose, est_pose, cov_ellipse, trails)
│                 ├── 8. Build AnalyticsSample → analytics_.addSample()
│                 └── 9. Write ExperimentLogger CSV row
│
└── glutPostRedisplay() if steps > 0
      └── SceneVisualizer::displayCB()  ← renders current state
```

---

## 17. SLAM Integration Points and Reusable Components

### 17.1 Components reusable as-is for SLAM

| Component | Reuse |
|-----------|-------|
| `SimClock` | Provides `simTime()` for `slam::SimTime` stamps. No change needed. |
| `SimScheduler` | Add SLAM prediction/observation slots with configurable intervals. |
| `MotionModel::f()` and `jacobian()` | Use directly inside a SLAM EKF backend. |
| `MotionModel::Q` | Process noise covariance; maps to `BackendConfig::process_noise_*`. |
| `SyntheticPoseSensor` | Produces noisy pose observations. Wrap into `SensorObservation`. |
| `ChBody::pos`, `ChBody::rot.toYaw()` | Ground truth; use to populate `GroundTruthState`. |
| `ExperimentLogger` | Continue using for legacy CSV; add `SlamIntegrationManager` for typed logging. |
| `DataHub` | Register `SlamSourceId` channels (1000–1041) in addition to existing ones. |
| `AnalyticsBuffer` | Continue for RMSE; `EvaluationSample` queue provides structured eval. |
| `TerrainGrid::getHeight/getFriction/etc.` | Future sensor models for LiDAR, terrain-relative positioning. |
| `GroundTruthInterface` | Query terrain/water ground truth for future range/depth sensors. |

### 17.2 Smallest safe integration points for SLAM module

**Step 1 — Instantiate `SlamIntegrationManager` in `SimulationManager2`:**
Add a `slam::SlamIntegrationManager slam_mgr_` member (or construct it at run
start). Pass a `RunId` derived from `run_index_` and timestamp.

**Step 2 — Wrap ground-truth extraction into `GroundTruthState`:**
In `physicsStep()`, after extracting `true_pose`, populate:
```cpp
slam::GroundTruthState gt;
gt.stamp     = {clock_.simTime()};
gt.x         = true_pose(0);    // body.pos.x()
gt.z         = true_pose(1);    // body.pos.z()
gt.theta     = true_pose(2);    // body.rot.toYaw()
gt.robot_id  = {"robot_0"};
```
This struct is **not passed to any estimator**.

**Step 3 — Wrap sensor update into `SensorObservation` dispatch:**
In the sensor scheduler slot, replace direct `ekf_.update()` with:
```cpp
slam::SensorObservation obs;
obs.stamp    = {clock_.simTime()};
obs.x        = z(0);  obs.z = z(1);  obs.theta = z(2);
obs.var_x    = sensor_.R(0,0);
obs.var_z    = sensor_.R(1,1);
obs.var_theta= sensor_.R(2,2);
obs.source_id= {"sensor:pose_0"};
obs.robot_id = {"robot_0"};
slam_mgr_.dispatchObservation(obs);
```

**Step 4 — Wrap motion command into `MotionCommand` dispatch:**
In `physicsStep()`, after selecting v/ω:
```cpp
slam::MotionCommand cmd;
cmd.stamp        = {clock_.simTime()};
cmd.linear_vel   = v;
cmd.angular_vel  = omega;
cmd.dt           = cfg_.physics_dt;
cmd.source_id    = {"ctrl:drive"};
cmd.robot_id     = {"robot_0"};
slam_mgr_.dispatchMotionCommand(cmd);
```

**Step 5 — Register the EKF backend as an `ISlamBackend`:**
Create `EkfSlamBackend` implementing `ISlamBackend` backed by the existing
`ExtendedKalmanFilter` and `MotionModel`. Register:
```cpp
slam_mgr_.addBackend(
    std::make_shared<EkfSlamBackend>(),
    BackendConfig{{"ekf_slam"}, {"robot_0"}, "world", ...}
);
```

**Step 6 — Collect estimate and evaluate:**
After all steps in a tick, or at a configurable eval rate:
```cpp
auto est = slam_mgr_.collectEstimate({"ekf_slam"});
auto eval = slam_mgr_.evaluate(gt, est);
// eval.euclidean_error replaces direct RMSE calculation
```

### 17.3 What must NOT be touched

- `ChPhysicsSystem::DoStepDynamics()` — physics is ground truth; never modified by SLAM.
- `body_.pos`, `body_.vel`, `body_.rot` — ground truth state; estimators never write these.
- `MotionModel::f()` and `jacobian()` — shared between EKF and future SLAM backends; keep static.
- `SimClock::tick()` step count — SLAM dispatch must occur **inside** the per-step loop, not outside.
- `SyntheticPoseSensor::measure()` — the only legal channel from ground truth to estimator.

---

## 18. Future Sensor Model Integration Points

The `GroundTruthInterface` and `TerrainGrid` query API are designed as the
correct entry point for future sensor models:

| Sensor type | Ground-truth source | Observation type |
|-------------|--------------------|--------------------|
| Synthetic pose (existing) | `body.pos`, `body.rot.toYaw()` | `SensorObservation {x,z,θ}` |
| Terrain height scanner | `GroundTruthInterface::trueTerrainHeight(x,z)` | Range measurement vector |
| Slope/normal sensor | `GroundTruthInterface::trueTerrainSlope(x,z)` | Inclination observation |
| Water depth sonar | `GroundTruthInterface::trueWaterDepth(x,z)` | Depth observation |
| Traversability classifier | `GroundTruthInterface::trueTraversability(x,z)` | Classification observation |

All future sensor models produce `SensorObservation` structs and dispatch via
`SlamIntegrationManager::dispatchObservation()`. The ground-truth source is
consumed at the sensor model and **never** passed onward.

---

*End of Assignment 003.01 Architecture Document.*
