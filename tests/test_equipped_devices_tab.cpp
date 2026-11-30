// tests/test_equipped_devices_tab.cpp
//
// Assignment 003.11 — Equipped Devices Interface and Capability Management
//
// Unit tests for:
//   - EquippedDevicesManager: add/remove, enable/disable, config update
//   - SamplingStats: recording, EMA rate, reset
//   - MeasurementStatus evaluation
//   - ConfigChangeImpact classification
//   - Capability evaluation (all nine algorithm capability slots)
//   - DeviceConfigChangeEvent publishing via SlamIntegrationManager
//   - Mounting transform updates and round-trip
//   - SlamComponentRegistry: equipped_devices entry exists and is Available
//
// Headless test — no GL, no GLUT, no display dependency.
// All includes are header-only; Eigen is the only external dependency.
//
#include "slam/EquippedDevices.hpp"
#include "slam/SlamComponentRegistry.hpp"
#include "slam/SlamIntegrationManager.hpp"
#include "devices/DeviceRegistry.hpp"
#include "devices/DeviceTypes.hpp"
#include "devices/DeviceConfig.hpp"
#include "devices/SE3Transform.hpp"
#include <iostream>
#include <string>
#include <cmath>
#include <cassert>

// ── Test harness ──────────────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* desc) {
    if (cond) {
        ++g_pass;
        std::cout << "  PASS  " << desc << "\n";
    } else {
        ++g_fail;
        std::cout << "  FAIL  " << desc << "\n";
    }
}

static bool nearlyEq(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

// ─────────────────────────────────────────────────────────────────────────────
// SamplingStats tests
// ─────────────────────────────────────────────────────────────────────────────

static void test_sampling_stats_basic() {
    std::cout << "\n[SamplingStats basic]\n";
    using slam::SamplingStats;

    SamplingStats s;
    check(s.samples_total == 0, "Initial samples_total == 0");
    check(s.samples_dropped == 0, "Initial samples_dropped == 0");
    check(s.effectiveHz() == 0.0, "Initial effectiveHz == 0");

    s.recordSample(0.0);
    check(s.samples_total == 1, "After first sample, total == 1");
    check(s.last_sample_t == 0.0, "last_sample_t == 0.0");

    s.recordSample(0.1);  // 10 Hz
    check(s.samples_total == 2, "After second sample, total == 2");
    check(s.mean_interval_s > 0.0, "mean_interval_s set after two samples");

    s.recordDropout();
    check(s.samples_dropped == 1, "recordDropout increments counter");

    s.recordOutlier();
    check(s.samples_outlier == 1, "recordOutlier increments counter");

    s.reset();
    check(s.samples_total == 0, "After reset, total == 0");
    check(s.effectiveHz() == 0.0, "After reset, effectiveHz == 0");
}

static void test_sampling_stats_rate() {
    std::cout << "\n[SamplingStats EMA rate]\n";
    using slam::SamplingStats;

    SamplingStats s;
    // Simulate 10 Hz (dt = 0.1 s)
    for (int i = 0; i < 20; ++i) {
        s.recordSample(i * 0.1);
    }
    // EMA should converge close to 10 Hz after 20 samples
    double hz = s.effectiveHz();
    check(hz > 5.0 && hz < 15.0, "EMA effective Hz ~10 Hz after 20 samples at 0.1s intervals");
}

// ─────────────────────────────────────────────────────────────────────────────
// ConfigChangeImpact classification
// ─────────────────────────────────────────────────────────────────────────────

static void test_config_change_impact() {
    std::cout << "\n[ConfigChangeImpact classification]\n";
    using slam::EquippedDevicesManager;
    using slam::ConfigChangeImpact;

    // Noise/bias — safe
    check(EquippedDevicesManager::classifyParamChange("noise_range_m")
              == ConfigChangeImpact::Safe,
          "noise_range_m -> Safe");
    check(EquippedDevicesManager::classifyParamChange("bias_bearing_rad")
              == ConfigChangeImpact::Safe,
          "bias_bearing_rad -> Safe");
    check(EquippedDevicesManager::classifyParamChange("dropout_prob")
              == ConfigChangeImpact::Safe,
          "dropout_prob -> Safe");
    check(EquippedDevicesManager::classifyParamChange("outlier_prob")
              == ConfigChangeImpact::Safe,
          "outlier_prob -> Safe");

    // Frequency / latency — requires estimator reset
    check(EquippedDevicesManager::classifyParamChange("sampling_hz")
              == ConfigChangeImpact::RequiresEstimatorReset,
          "sampling_hz -> RequiresEstimatorReset");
    check(EquippedDevicesManager::classifyParamChange("latency_s")
              == ConfigChangeImpact::RequiresEstimatorReset,
          "latency_s -> RequiresEstimatorReset");
    check(EquippedDevicesManager::classifyParamChange("tx_rate_hz")
              == ConfigChangeImpact::RequiresEstimatorReset,
          "tx_rate_hz -> RequiresEstimatorReset");

    // Range / FOV — compromises comparability
    check(EquippedDevicesManager::classifyParamChange("range_max_m")
              == ConfigChangeImpact::CompromisesComparability,
          "range_max_m -> CompromisesComparability");
    check(EquippedDevicesManager::classifyParamChange("fov_half_rad")
              == ConfigChangeImpact::CompromisesComparability,
          "fov_half_rad -> CompromisesComparability");
    check(EquippedDevicesManager::classifyParamChange("image_width_px")
              == ConfigChangeImpact::CompromisesComparability,
          "image_width_px -> CompromisesComparability");
}

// ─────────────────────────────────────────────────────────────────────────────
// EquippedDevicesManager: add, remove, enable/disable
// ─────────────────────────────────────────────────────────────────────────────

static void test_add_remove_devices() {
    std::cout << "\n[EquippedDevicesManager add/remove]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // Add a RangeBearingSensor
    std::string err = mgr.addDevice("rb_0", ConfigVariant::makeRangeBearing());
    check(err.empty(), "addDevice RangeBearing succeeds");
    check(mgr.registry().deviceCount() == 1, "Registry has 1 device");

    const devices::Device* d = mgr.registry().findDevice("rb_0");
    check(d != nullptr, "findDevice('rb_0') returns non-null");
    check(d->kind() == DeviceKind::RangeBearingSensor, "Kind == RangeBearingSensor");
    // After addDevice the device is Initialised (not Active yet)
    check(d->lifecycle() == DeviceLifecycleState::Initialised,
          "Device is Initialised after addDevice");
    check(d->isAvailable(), "Device is Available");

    // Duplicate id fails
    std::string err2 = mgr.addDevice("rb_0", ConfigVariant::makeRangeBearing());
    check(!err2.empty(), "Duplicate id returns error");
    check(mgr.registry().deviceCount() == 1, "Still 1 device after duplicate failure");

    // Add IMU
    mgr.addDevice("imu_0", ConfigVariant::makeImu());
    check(mgr.registry().deviceCount() == 2, "Registry has 2 devices");

    // Remove
    bool removed = mgr.removeDevice("rb_0");
    check(removed, "removeDevice returns true");
    check(mgr.registry().deviceCount() == 1, "Registry has 1 device after remove");
    check(mgr.registry().findDevice("rb_0") == nullptr, "findDevice returns null after remove");

    // Remove non-existent
    bool removed2 = mgr.removeDevice("nonexistent");
    check(!removed2, "removeDevice returns false for unknown id");
}

static void test_enable_disable() {
    std::cout << "\n[EquippedDevicesManager enable/disable]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("lidar", ConfigVariant::makeLidar2D());

    // Activate
    bool ok = mgr.activateDevice("lidar");
    check(ok, "activateDevice succeeds");
    const devices::Device* d = mgr.registry().findDevice("lidar");
    check(d->isActive(), "Device is Active");

    // Disable while active
    bool dis = mgr.disableDevice("lidar");
    check(dis, "disableDevice returns true");
    check(d->availability() == DeviceAvailability::Disabled, "Device is Disabled");
    check(!d->isActive(), "Disabled device is not Active");

    // Re-enable
    mgr.enableDevice("lidar");
    check(d->availability() == DeviceAvailability::Available, "Re-enabled device is Available");

    // Can activate again after re-enable
    bool ok2 = mgr.activateDevice("lidar");
    check(ok2, "activateDevice succeeds after re-enable");
}

// ─────────────────────────────────────────────────────────────────────────────
// Config update
// ─────────────────────────────────────────────────────────────────────────────

static void test_config_update() {
    std::cout << "\n[EquippedDevicesManager config update]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("rb", ConfigVariant::makeRangeBearing());

    devices::Device* d = mgr.registry().findDevice("rb");
    check(d != nullptr, "Device found");

    // Update noise (safe change)
    RangeBearingConfig new_rb = d->config().range_bearing;
    new_rb.noise_range_m = 0.1;
    new_rb.noise_bearing_rad = 0.02;
    ConfigVariant new_cfg = ConfigVariant::makeRangeBearing(new_rb);

    bool ok = mgr.updateConfig("rb", new_cfg, "noise_range_m");
    check(ok, "updateConfig succeeds");
    check(nearlyEq(d->config().range_bearing.noise_range_m, 0.1), "noise_range_m updated");
    check(nearlyEq(d->config().range_bearing.noise_bearing_rad, 0.02), "noise_bearing_rad updated");

    // Update with wrong kind fails
    ConfigVariant wrong = ConfigVariant::makeImu();
    bool fail = mgr.updateConfig("rb", wrong, "sampling_hz");
    check(!fail, "updateConfig with mismatched kind fails");

    // No pending warnings for safe changes
    check(mgr.pendingWarnings().empty(), "No pending warnings for safe noise change");
}

// ─────────────────────────────────────────────────────────────────────────────
// Mounting transform
// ─────────────────────────────────────────────────────────────────────────────

static void test_mount_transform() {
    std::cout << "\n[EquippedDevicesManager mounting transform]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("cam", ConfigVariant::makeMonocularCamera());

    devices::Device* d = mgr.registry().findDevice("cam");
    check(d != nullptr, "Device found");

    SE3Transform new_T;
    new_T.translation = Eigen::Vector3d(0.3, 0.1, 0.0);
    new_T.rotation    = SO3Rotation::fromYaw(0.5);

    bool ok = mgr.setMountTransform("cam", new_T);
    check(ok, "setMountTransform returns true");
    check(nearlyEq(d->mountTransform().translation.x(), 0.3), "tx updated");
    check(nearlyEq(d->mountTransform().translation.y(), 0.1), "ty updated");
    check(nearlyEq(d->mountTransform().yaw(), 0.5, 1e-6), "yaw updated");
}

// ─────────────────────────────────────────────────────────────────────────────
// Measurement status
// ─────────────────────────────────────────────────────────────────────────────

static void test_measurement_status() {
    std::cout << "\n[MeasurementStatus]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("sonar", ConfigVariant::makeUltrasonic());
    mgr.activateDevice("sonar");

    // Not started before first measurement
    MeasurementStatus s0 = mgr.measurementStatus("sonar", 0.0);
    check(s0 == MeasurementStatus::NotStarted, "Initially NotStarted");

    // Record at t=0.0
    mgr.recordMeasurement("sonar", 0.0);
    // Expected interval ~ 1/20 = 0.05 s; check at t=0.0 -> Active (age=0)
    MeasurementStatus s1 = mgr.measurementStatus("sonar", 0.0);
    check(s1 == MeasurementStatus::Active, "Active immediately after measurement");

    // Age exceeds 2× expected interval
    // sampling_hz default = 20, expected_interval = 0.05, stale threshold = 0.1
    MeasurementStatus s2 = mgr.measurementStatus("sonar", 10.0);  // 10 s later
    check(s2 == MeasurementStatus::Stale, "Stale when no recent measurement");

    // Disabled device
    mgr.disableDevice("sonar");
    MeasurementStatus s3 = mgr.measurementStatus("sonar", 10.0);
    check(s3 == MeasurementStatus::Disabled, "Disabled device shows Disabled status");
}

// ─────────────────────────────────────────────────────────────────────────────
// Capability evaluation — no backend wired
// ─────────────────────────────────────────────────────────────────────────────

static void test_capability_no_devices() {
    std::cout << "\n[Capability evaluation — no devices]\n";
    using namespace slam;

    EquippedDevicesManager mgr;
    auto caps = mgr.evaluateCapabilities();

    check(caps.size() == NUM_ALGORITHM_CAPABILITIES,
          "evaluateCapabilities returns all 9 slots");

    // All should be MissingDevice when registry is empty
    for (const auto& cap : caps) {
        std::string msg = std::string(algorithmCapabilityLabel(cap.capability))
                        + ": MissingDevice with no devices";
        check(cap.status == CapabilityStatus::MissingDevice, msg.c_str());
    }
}

static void test_capability_motion_estimation() {
    std::cout << "\n[Capability evaluation — MotionEstimation]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // Inactive device — still MissingDevice (not active)
    mgr.addDevice("odom", ConfigVariant::makeWheelOdometry());
    // Device is Initialised, not Active -> should not contribute
    auto ev1 = mgr.evaluateOne(AlgorithmCapability::MotionEstimation);
    check(ev1.status == CapabilityStatus::MissingDevice,
          "MotionEstimation MissingDevice when odom is Initialised (not Active)");

    // Activate the device
    mgr.activateDevice("odom");
    auto ev2 = mgr.evaluateOne(AlgorithmCapability::MotionEstimation);
    check(ev2.status == CapabilityStatus::Available,
          "MotionEstimation Available after activating WheelOdometry");
    check(!ev2.contributing_devices.empty(),
          "contributing_devices is non-empty");
    check(ev2.contributing_devices[0] == "odom",
          "Contributing device is 'odom'");
}

static void test_capability_landmark_ekf_slam() {
    std::cout << "\n[Capability evaluation — LandmarkEkfSlam]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // Add and activate a RangeBearingSensor
    mgr.addDevice("rb", ConfigVariant::makeRangeBearing());
    mgr.activateDevice("rb");

    // No backend registered -> MissingBackend
    auto ev1 = mgr.evaluateOne(AlgorithmCapability::LandmarkEkfSlam);
    check(ev1.status == CapabilityStatus::MissingBackend,
          "LandmarkEkfSlam MissingBackend when RangeBearing present but no EKF");
    check(!ev1.missing_backends.empty(), "missing_backends is non-empty");

    // Sensor absent (disable it) -> MissingDevice
    mgr.disableDevice("rb");
    auto ev2 = mgr.evaluateOne(AlgorithmCapability::LandmarkEkfSlam);
    check(ev2.status == CapabilityStatus::MissingDevice,
          "LandmarkEkfSlam MissingDevice when sensor disabled");
}

static void test_capability_lidar_mapping() {
    std::cout << "\n[Capability evaluation — LidarMapping]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // Add 2D LiDAR, activate
    mgr.addDevice("lidar", ConfigVariant::makeLidar2D());
    mgr.activateDevice("lidar");

    // No occupancy backend -> Degraded
    auto ev = mgr.evaluateOne(AlgorithmCapability::LidarMapping);
    check(ev.status == CapabilityStatus::Degraded,
          "LidarMapping Degraded when LiDAR active but no backend");

    // No LiDAR at all -> MissingDevice
    EquippedDevicesManager mgr2;
    auto ev2 = mgr2.evaluateOne(AlgorithmCapability::LidarMapping);
    check(ev2.status == CapabilityStatus::MissingDevice,
          "LidarMapping MissingDevice with no LiDAR");
}

static void test_capability_network_monitoring() {
    std::cout << "\n[Capability evaluation — NetworkMonitoring]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // No comm device -> MissingDevice
    auto ev1 = mgr.evaluateOne(AlgorithmCapability::NetworkMonitoring);
    check(ev1.status == CapabilityStatus::MissingDevice,
          "NetworkMonitoring MissingDevice with no comm device");

    // Add WirelessAdapter, activate
    mgr.addDevice("wifi", ConfigVariant::makeWirelessAdapter());
    mgr.activateDevice("wifi");

    auto ev2 = mgr.evaluateOne(AlgorithmCapability::NetworkMonitoring);
    check(ev2.status == CapabilityStatus::Degraded,
          "NetworkMonitoring Degraded with WirelessAdapter but no backend");
    check(!ev2.contributing_devices.empty(), "contributing_devices non-empty");
}

static void test_capability_visual_slam() {
    std::cout << "\n[Capability evaluation — VisualSlam]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("cam", ConfigVariant::makeMonocularCamera());
    mgr.activateDevice("cam");

    auto ev = mgr.evaluateOne(AlgorithmCapability::VisualSlam);
    check(ev.status == CapabilityStatus::Degraded,
          "VisualSlam Degraded with MonocularCamera but no backend");
}

static void test_capability_rgbd_mapping() {
    std::cout << "\n[Capability evaluation — RgbdMapping]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("rgbd", ConfigVariant::makeRgbdCamera());
    mgr.activateDevice("rgbd");

    auto ev = mgr.evaluateOne(AlgorithmCapability::RgbdMapping);
    check(ev.status == CapabilityStatus::Degraded,
          "RgbdMapping Degraded with RgbdCamera but no backend");
}

// ─────────────────────────────────────────────────────────────────────────────
// Event publishing via SlamIntegrationManager
// ─────────────────────────────────────────────────────────────────────────────

static void test_event_publishing() {
    std::cout << "\n[Event publishing through SlamIntegrationManager]\n";
    using namespace slam;
    using namespace devices;

    // Create SlamIntegrationManager
    SlamIntegrationManager slam_mgr(RunId{"test_run_001"});

    // Wire equipped devices manager
    EquippedDevicesManager mgr(&slam_mgr);

    // Add a device — should publish ObservationEvent
    uint64_t before = slam_mgr.observationQueue().pushedTotal();
    mgr.addDevice("gnss", ConfigVariant::makeGnss());
    uint64_t after = slam_mgr.observationQueue().pushedTotal();
    check(after > before, "Adding device publishes ObservationEvent");

    // Update config — should publish event
    devices::Device* d = mgr.registry().findDevice("gnss");
    GnssConfig c = d->config().gnss;
    c.position_noise_m = 1.5;
    ConfigVariant new_cfg = ConfigVariant::makeGnss(c);

    uint64_t before2 = slam_mgr.observationQueue().pushedTotal();
    mgr.updateConfig("gnss", new_cfg, "position_noise_m");
    uint64_t after2 = slam_mgr.observationQueue().pushedTotal();
    check(after2 > before2, "Config update publishes ObservationEvent");

    // Remove device
    uint64_t before3 = slam_mgr.observationQueue().pushedTotal();
    mgr.removeDevice("gnss");
    uint64_t after3 = slam_mgr.observationQueue().pushedTotal();
    check(after3 > before3, "Device removal publishes ObservationEvent");

    // The sensor was registered in SlamIntegrationManager on add.
    // SlamIntegrationManager has no remove-sensor API (by design), so the entry
    // persists even after the device is removed from EquippedDevicesManager.
    check(slam_mgr.hasSensor(SourceId{"device:gnss"}) == true,
          "GNSS sensor remains registered in SlamIntegrationManager after device removal "
          "(persistent by design — no remove-sensor API)");
}

// ─────────────────────────────────────────────────────────────────────────────
// SlamComponentRegistry — equipped_devices entry
// ─────────────────────────────────────────────────────────────────────────────

static void test_component_registry_entry() {
    std::cout << "\n[SlamComponentRegistry equipped_devices entry]\n";
    using namespace slam;

    // Find by exact id
    bool found = false;
    for (int i = 0; i < NUM_SLAM_COMPONENTS; ++i) {
        if (SLAM_COMPONENTS[i].id == "equipped_devices") {
            found = true;
            check(SLAM_COMPONENTS[i].status == Availability::Available,
                  "equipped_devices status == Available");
            check(SLAM_COMPONENTS[i].category == "Sensors and Devices",
                  "equipped_devices category == 'Sensors and Devices'");
            check(!SLAM_COMPONENTS[i].name.empty(),
                  "equipped_devices has non-empty name");
            check(!SLAM_COMPONENTS[i].description.empty(),
                  "equipped_devices has non-empty description");
            check(!SLAM_COMPONENTS[i].capabilities.empty(),
                  "equipped_devices has capabilities");
            check(!SLAM_COMPONENTS[i].config_opts.empty(),
                  "equipped_devices has config_opts");
            break;
        }
    }
    check(found, "equipped_devices component exists in SLAM_COMPONENTS");

    // isLaunchable should return true
    if (found) {
        for (int i = 0; i < NUM_SLAM_COMPONENTS; ++i) {
            if (SLAM_COMPONENTS[i].id == "equipped_devices") {
                check(isLaunchable(SLAM_COMPONENTS[i]),
                      "equipped_devices isLaunchable() returns true");
                break;
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Pending warnings for non-safe changes
// ─────────────────────────────────────────────────────────────────────────────

static void test_pending_warnings() {
    std::cout << "\n[Pending warnings for non-safe changes]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;
    mgr.addDevice("lidar", ConfigVariant::makeLidar2D());
    mgr.activateDevice("lidar");

    devices::Device* d = mgr.registry().findDevice("lidar");
    check(d != nullptr, "Device found");

    // Update sampling_hz — requires estimator reset
    Lidar2DConfig c = d->config().lidar_2d;
    c.sampling_hz = 20.0;
    ConfigVariant new_cfg = ConfigVariant::makeLidar2D(c);
    mgr.updateConfig("lidar", new_cfg, "sampling_hz");

    check(!mgr.pendingWarnings().empty(),
          "Pending warning created for sampling_hz change");
    if (!mgr.pendingWarnings().empty()) {
        check(mgr.pendingWarnings().back().impact
                  == ConfigChangeImpact::RequiresEstimatorReset,
              "Warning impact == RequiresEstimatorReset for sampling_hz");
    }

    mgr.clearPendingWarnings();
    check(mgr.pendingWarnings().empty(), "pendingWarnings cleared");

    // Update range_max_m — compromises comparability
    Lidar2DConfig c2 = d->config().lidar_2d;
    c2.range_max_m = 50.0;
    ConfigVariant new_cfg2 = ConfigVariant::makeLidar2D(c2);
    mgr.updateConfig("lidar", new_cfg2, "range_max_m");

    check(!mgr.pendingWarnings().empty(),
          "Pending warning created for range_max_m change");
    if (!mgr.pendingWarnings().empty()) {
        check(mgr.pendingWarnings().back().impact
                  == ConfigChangeImpact::CompromisesComparability,
              "Warning impact == CompromisesComparability for range_max_m");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// All device kinds can be added
// ─────────────────────────────────────────────────────────────────────────────

static void test_all_device_kinds() {
    std::cout << "\n[Add all device kinds]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    struct KindEntry {
        const char* id;
        ConfigVariant cfg;
    };
    std::vector<std::pair<std::string, ConfigVariant>> kinds = {
        {"wo",     ConfigVariant::makeWheelOdometry()},
        {"imu",    ConfigVariant::makeImu()},
        {"gyro",   ConfigVariant::makeGyroscope()},
        {"accel",  ConfigVariant::makeAccelerometer()},
        {"enc",    ConfigVariant::makeJointEncoder()},
        {"l2d",    ConfigVariant::makeLidar2D()},
        {"l3d",    ConfigVariant::makeLidar3D()},
        {"rf",     ConfigVariant::makeRangeFinder()},
        {"us",     ConfigVariant::makeUltrasonic()},
        {"rb",     ConfigVariant::makeRangeBearing()},
        {"mono",   ConfigVariant::makeMonocularCamera()},
        {"stereo", ConfigVariant::makeStereoCamera()},
        {"depth",  ConfigVariant::makeDepthCamera()},
        {"rgbd",   ConfigVariant::makeRgbdCamera()},
        {"gnss",   ConfigVariant::makeGnss()},
        {"pose",   ConfigVariant::makeAbsolutePose()},
        {"ctx",    ConfigVariant::makeCommTx()},
        {"crx",    ConfigVariant::makeCommRx()},
        {"wl",     ConfigVariant::makeWirelessAdapter()},
    };

    for (auto& [id, cfg] : kinds) {
        std::string err = mgr.addDevice(id, cfg);
        std::string msg = std::string("addDevice ") + id + " succeeds";
        check(err.empty(), msg.c_str());
    }

    check(mgr.registry().deviceCount() == (int)kinds.size(),
          "All device kinds added successfully");

    // All devices should be Available
    int available_count = mgr.registry().countByAvailability(DeviceAvailability::Available);
    check(available_count == (int)kinds.size(),
          "All devices are Available");
}

// ─────────────────────────────────────────────────────────────────────────────
// Loop closure capability (requires lidar or visual capability)
// ─────────────────────────────────────────────────────────────────────────────

static void test_capability_loop_closure() {
    std::cout << "\n[Capability evaluation — LoopClosure]\n";
    using namespace slam;
    using namespace devices;

    // No devices
    EquippedDevicesManager mgr0;
    auto ev0 = mgr0.evaluateOne(AlgorithmCapability::LoopClosure);
    check(ev0.status == CapabilityStatus::MissingDevice,
          "LoopClosure MissingDevice with no devices");

    // LiDAR present (Degraded lidar mapping -> MissingBackend for loop closure)
    EquippedDevicesManager mgr1;
    mgr1.addDevice("lidar", ConfigVariant::makeLidar2D());
    mgr1.activateDevice("lidar");
    auto ev1 = mgr1.evaluateOne(AlgorithmCapability::LoopClosure);
    // LidarMapping is Degraded → loop closure sees sensor, needs backend
    check(ev1.status == CapabilityStatus::MissingBackend,
          "LoopClosure MissingBackend when LiDAR present but no loop-closure backend");
}

// ─────────────────────────────────────────────────────────────────────────────
// Sensor world transform via registry
// ─────────────────────────────────────────────────────────────────────────────

static void test_sensor_world_transform() {
    std::cout << "\n[Sensor world transform]\n";
    using namespace slam;
    using namespace devices;

    EquippedDevicesManager mgr;

    // Mount a LiDAR at (1, 0, 0) in body frame
    SE3Transform T_BS;
    T_BS.translation = Eigen::Vector3d(1.0, 0.0, 0.0);
    T_BS.rotation    = SO3Rotation::identity();
    mgr.addDevice("lidar", ConfigVariant::makeLidar2D(), T_BS);

    // Body at world origin, facing forward
    SE3Transform T_WB = SE3Transform::identity();
    SE3Transform T_WS = mgr.registry().sensorWorldTransform("lidar", T_WB);

    check(nearlyEq(T_WS.translation.x(), 1.0), "Sensor world x == 1.0");
    check(nearlyEq(T_WS.translation.y(), 0.0), "Sensor world y == 0.0");
    check(nearlyEq(T_WS.translation.z(), 0.0), "Sensor world z == 0.0");

    // Body rotated 90° about Y (yaw = π/2)
    SE3Transform T_WB2;
    T_WB2.translation = Eigen::Vector3d(0, 0, 0);
    T_WB2.rotation    = SO3Rotation::fromYaw(M_PI / 2.0);
    SE3Transform T_WS2 = mgr.registry().sensorWorldTransform("lidar", T_WB2);

    // With body rotated 90° about Y: forward (body +X) maps to world -Z
    // so T_BS.translation (1,0,0) in body frame maps to (0,0,-1) in world
    check(nearlyEq(T_WS2.translation.x(), 0.0, 1e-6), "After 90° yaw, sensor x ~0");
    check(nearlyEq(T_WS2.translation.z(), -1.0, 1e-6), "After 90° yaw, sensor z ~-1");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== Assignment 003.11 Equipped Devices Tests ===\n";

    test_sampling_stats_basic();
    test_sampling_stats_rate();
    test_config_change_impact();
    test_add_remove_devices();
    test_enable_disable();
    test_config_update();
    test_mount_transform();
    test_measurement_status();
    test_capability_no_devices();
    test_capability_motion_estimation();
    test_capability_landmark_ekf_slam();
    test_capability_lidar_mapping();
    test_capability_network_monitoring();
    test_capability_visual_slam();
    test_capability_rgbd_mapping();
    test_event_publishing();
    test_component_registry_entry();
    test_pending_warnings();
    test_all_device_kinds();
    test_capability_loop_closure();
    test_sensor_world_transform();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail > 0) ? 1 : 0;
}
