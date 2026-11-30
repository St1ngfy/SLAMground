// test_equipped_devices.cpp — Automated tests for the Equipped Devices subsystem.
//
// Assignment 003.08 — Equipped Devices Architecture and Sensor Mounting
//
// Validates:
//  1.  SE3Transform identity and composition.
//  2.  SO3Rotation from yaw, RPY, matrix round-trip.
//  3.  T_WS = T_WB * T_BS decomposition and point transform.
//  4.  2D pose projection (toPose2D): position and heading extraction.
//  5.  makeBodyTransform builds a correct T_WB from position + yaw.
//  6.  DeviceKind labels and modality grouping.
//  7.  ConfigVariant construction, copy, and samplingHz dispatch.
//  8.  Device construction: availability, lifecycle state, kind.
//  9.  Unavailable device (Unknown kind) cannot be activated.
// 10.  Supported device full lifecycle: Created → Initialised → Active → Idle → Active.
// 11.  Faulted device: fault(), reset() recovery, re-activate.
// 12.  Disabled device: disable() blocks activation; enable() restores it.
// 13.  Config update fires onConfigChanged callback.
// 14.  Mount-transform update fires onConfigChanged callback.
// 15.  Lifecycle callback fired on each transition.
// 16.  DeviceRegistry: duplicate ID rejected.
// 17.  DeviceRegistry: non-finite T_BS translation rejected.
// 18.  DeviceRegistry: attach all supported device kinds.
// 19.  DeviceRegistry: registerUnsupported → Unavailable, cannot activate.
// 20.  DeviceRegistry: findDevice, devicesOfKind, devicesOfModality.
// 21.  DeviceRegistry: initialiseAll / activateAll / deactivateAll / resetAll.
// 22.  DeviceRegistry: removeDevice (lifecycle → Destroyed, index cleared).
// 23.  DeviceRegistry: sensorWorldTransform for a mounted LiDAR.
// 24.  Coordinate transform: T_WS for robot at θ=π/2, sensor offset +X in body → sensor in -Z world.
// 25.  Coordinate transform: sensor at identity mounting, T_WS equals T_WB.
// 26.  Coordinate transform: SE3 composition associativity (T_AB * T_BC * T_CD = T_AD).
// 27.  Coordinate transform: point transform matches manual rotation + translation.
// 28.  DeviceRegistry: summary() returns one line per device.
// 29.  Config schemas: default-constructed configs have sensible physical values.
// 30.  DeviceRegistry: global config-changed callback fires for any device update.
//
// No GL/Eigen/GLUT dependency — pure C++17 + Eigen (header-only math).
//
#include <iostream>
#include <cmath>
#include <string>
#include <vector>
#include <cassert>

#include "devices/SE3Transform.hpp"
#include "devices/DeviceTypes.hpp"
#include "devices/DeviceConfig.hpp"
#include "devices/Device.hpp"
#include "devices/DeviceRegistry.hpp"

using namespace devices;

// ── Test framework ────────────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* desc) {
    if (cond) {
        std::cout << "[PASS] " << desc << "\n";
        ++g_pass;
    } else {
        std::cout << "[FAIL] " << desc << "\n";
        ++g_fail;
    }
}

static bool nearly(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) < tol;
}

static bool nearlyVec(const Eigen::Vector3d& a, const Eigen::Vector3d& b, double tol = 1e-9) {
    return (a - b).norm() < tol;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 1: SE3Transform identity
// ─────────────────────────────────────────────────────────────────────────────
static void test_se3_identity() {
    SE3Transform I = SE3Transform::identity();
    Eigen::Vector3d p{1.0, 2.0, 3.0};
    Eigen::Vector3d p2 = I.transformPoint(p);
    check(nearlyVec(p, p2), "SE3 identity: transformPoint is no-op");
    check(nearly(I.yaw(), 0.0), "SE3 identity: yaw == 0");
    check(nearlyVec(I.translation, Eigen::Vector3d::Zero()), "SE3 identity: translation == 0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 2: SO3Rotation — fromYaw round-trip
// ─────────────────────────────────────────────────────────────────────────────
static void test_so3_from_yaw() {
    for (double theta : { 0.0, M_PI/4, M_PI/2, M_PI, -M_PI/3, -M_PI }) {
        double got = SO3Rotation::fromYaw(theta).toYaw();
        // atan2 may return -π for input π; both are valid
        bool ok = nearly(got, theta, 1e-9) ||
                  (nearly(std::abs(theta), M_PI, 1e-9) && nearly(std::abs(got), M_PI, 1e-9));
        check(ok, ("SO3 fromYaw round-trip theta=" + std::to_string(theta)).c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 3: SO3Rotation — fromRPY, toMatrix orthogonality
// ─────────────────────────────────────────────────────────────────────────────
static void test_so3_rpy_matrix() {
    SO3Rotation r = SO3Rotation::fromRPY(0.1, 0.2, 0.3);
    Eigen::Matrix3d R = r.toMatrix();
    // R^T R should be identity
    Eigen::Matrix3d err = R.transpose() * R - Eigen::Matrix3d::Identity();
    check(err.norm() < 1e-12, "SO3 RPY: rotation matrix is orthogonal");
    // det(R) should be +1
    check(nearly(R.determinant(), 1.0, 1e-12), "SO3 RPY: det(R) == 1");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 4: SE3 composition and point transform
// ─────────────────────────────────────────────────────────────────────────────
static void test_se3_compose_point() {
    // T1: translate by (1,0,0)
    SE3Transform T1{SO3Rotation::identity(), {1, 0, 0}};
    // T2: translate by (0,1,0)
    SE3Transform T2{SO3Rotation::identity(), {0, 1, 0}};
    SE3Transform T12 = T1.compose(T2);

    Eigen::Vector3d p{0, 0, 0};
    Eigen::Vector3d p2 = T12.transformPoint(p);
    // Should be (1,1,0): T1(T2(p)) = T1({0,1,0}) = {1,1,0}
    check(nearlyVec(p2, Eigen::Vector3d{1, 1, 0}), "SE3 compose: T1*T2 of origin");

    // With rotation: T_WB = yaw=π/2 at origin, T_BS = translate +1 along body X.
    // Body X at θ=π/2 points toward world -Z (Chrono convention).
    // So sensor should be at world (0, 0, -1).
    SE3Transform T_WB = makeBodyTransform({0,0,0}, M_PI/2.0);
    SE3Transform T_BS{SO3Rotation::identity(), {1, 0, 0}};  // +1 along body X
    SE3Transform T_WS = computeSensorWorldTransform(T_WB, T_BS);
    Eigen::Vector3d sensor_pos = T_WS.translation;
    check(nearly(sensor_pos.x(),  0.0, 1e-9), "T_WS x: robot at θ=π/2, sensor +1 body-X → world x≈0");
    check(nearly(sensor_pos.z(), -1.0, 1e-9), "T_WS z: robot at θ=π/2, sensor +1 body-X → world z≈-1");
    check(nearly(sensor_pos.y(),  0.0, 1e-9), "T_WS y: no vertical offset");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 5: 2D pose projection (toPose2D)
// ─────────────────────────────────────────────────────────────────────────────
static void test_pose2d_projection() {
    SE3Transform T = makeBodyTransform({3.0, 0.5, -2.0}, 1.1);
    auto p2d = T.toPose2D();
    check(nearly(p2d.x, 3.0),   "toPose2D: x");
    check(nearly(p2d.z, -2.0),  "toPose2D: z");
    check(nearly(p2d.theta, 1.1, 1e-9), "toPose2D: theta");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 6: makeBodyTransform — full-range yaw
// ─────────────────────────────────────────────────────────────────────────────
static void test_make_body_transform() {
    for (double yaw : { 0.0, 1.0, 2.0, -1.0, M_PI }) {
        SE3Transform T = makeBodyTransform({1, 0, 0}, yaw);
        double got = T.yaw();
        bool ok = nearly(got, yaw, 1e-9) ||
                  (nearly(std::abs(yaw), M_PI, 1e-9) && nearly(std::abs(got), M_PI, 1e-9));
        check(ok, ("makeBodyTransform yaw round-trip " + std::to_string(yaw)).c_str());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 7: SE3 associativity  T_AB * (T_BC * T_CD) == (T_AB * T_BC) * T_CD
// ─────────────────────────────────────────────────────────────────────────────
static void test_se3_associativity() {
    SE3Transform T_AB{SO3Rotation::fromYaw(0.5), {1, 0, 0}};
    SE3Transform T_BC{SO3Rotation::fromRPY(0, 0.1, 0.2), {0, 1, 0}};
    SE3Transform T_CD{SO3Rotation::fromYaw(-0.3), {0, 0, 2}};

    SE3Transform left  = T_AB.compose(T_BC.compose(T_CD));
    SE3Transform right = (T_AB.compose(T_BC)).compose(T_CD);

    Eigen::Vector3d p{1, 1, 1};
    Eigen::Vector3d pl = left.transformPoint(p);
    Eigen::Vector3d pr = right.transformPoint(p);
    check(nearlyVec(pl, pr, 1e-9), "SE3 associativity: T_AB*(T_BC*T_CD) == (T_AB*T_BC)*T_CD");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 8: Sensor at identity mounting → T_WS == T_WB
// ─────────────────────────────────────────────────────────────────────────────
static void test_identity_mounting() {
    SE3Transform T_WB = makeBodyTransform({2, 0.15, -3}, 0.7);
    SE3Transform T_BS = SE3Transform::identity();
    SE3Transform T_WS = computeSensorWorldTransform(T_WB, T_BS);

    Eigen::Vector3d p{1, 2, 3};
    check(nearlyVec(T_WS.transformPoint(p), T_WB.transformPoint(p), 1e-9),
          "Identity T_BS: T_WS == T_WB for all points");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 9: DeviceKind labels and modality grouping
// ─────────────────────────────────────────────────────────────────────────────
static void test_device_kind_labels() {
    check(std::string(deviceKindLabel(DeviceKind::WheelOdometry)) == "Wheel Odometry",
          "DeviceKind label: WheelOdometry");
    check(std::string(deviceKindLabel(DeviceKind::Lidar2D)) == "2D LiDAR",
          "DeviceKind label: Lidar2D");
    check(std::string(deviceKindLabel(DeviceKind::RgbdCamera)) == "RGB-D Camera",
          "DeviceKind label: RgbdCamera");
    check(std::string(deviceKindLabel(DeviceKind::Unknown)) == "Unknown Device",
          "DeviceKind label: Unknown");

    check(deviceModality(DeviceKind::Imu)             == DeviceModality::Proprioception,
          "Modality: IMU → Proprioception");
    check(deviceModality(DeviceKind::Lidar3D)         == DeviceModality::Range,
          "Modality: Lidar3D → Range");
    check(deviceModality(DeviceKind::StereoCamera)    == DeviceModality::Camera,
          "Modality: StereoCamera → Camera");
    check(deviceModality(DeviceKind::GnssSensor)      == DeviceModality::GlobalLocalisation,
          "Modality: GnssSensor → GlobalLocalisation");
    check(deviceModality(DeviceKind::CommTransmitter) == DeviceModality::Communication,
          "Modality: CommTransmitter → Communication");
    check(deviceModality(DeviceKind::Unknown)         == DeviceModality::Unknown,
          "Modality: Unknown → Unknown");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 10: ConfigVariant construction and samplingHz
// ─────────────────────────────────────────────────────────────────────────────
static void test_config_variant() {
    ConfigVariant cv_lidar = ConfigVariant::makeLidar2D();
    check(cv_lidar.kind == DeviceKind::Lidar2D, "ConfigVariant: Lidar2D kind");
    check(nearly(cv_lidar.samplingHz(), 10.0), "ConfigVariant: Lidar2D default hz=10");

    ConfigVariant cv_imu = ConfigVariant::makeImu();
    check(cv_imu.kind == DeviceKind::Imu, "ConfigVariant: Imu kind");
    check(nearly(cv_imu.samplingHz(), 200.0), "ConfigVariant: Imu default hz=200");

    ConfigVariant cv_unknown = ConfigVariant::makeUnknown();
    check(cv_unknown.kind == DeviceKind::Unknown, "ConfigVariant: Unknown kind");
    check(nearly(cv_unknown.samplingHz(), 0.0), "ConfigVariant: Unknown samplingHz==0");

    // Copy
    ConfigVariant cv2 = cv_lidar;
    check(cv2.kind == DeviceKind::Lidar2D, "ConfigVariant: copy preserves kind");
    check(nearly(cv2.lidar_2d.range_max_m, 30.0), "ConfigVariant: copy preserves range_max");

    // Custom config
    Lidar2DConfig custom;
    custom.range_max_m = 50.0;
    custom.sampling_hz = 20.0;
    ConfigVariant cv3 = ConfigVariant::makeLidar2D(custom);
    check(nearly(cv3.lidar_2d.range_max_m, 50.0), "ConfigVariant: custom range_max_m=50");
    check(nearly(cv3.samplingHz(), 20.0), "ConfigVariant: custom hz=20");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 11: Device construction — basic properties
// ─────────────────────────────────────────────────────────────────────────────
static void test_device_construction() {
    Device d{DeviceId{"imu_0"}, ConfigVariant::makeImu(), SE3Transform::identity()};
    check(d.id().value == "imu_0",   "Device: id");
    check(d.kind() == DeviceKind::Imu, "Device: kind");
    check(d.lifecycle() == DeviceLifecycleState::Created, "Device: initial lifecycle=Created");
    check(d.isAvailable(), "Device: Available");
    check(!d.isActive(), "Device: not Active after construction");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 12: Unavailable device (Unknown) cannot activate
// ─────────────────────────────────────────────────────────────────────────────
static void test_unavailable_device() {
    Device d{DeviceId{"mystery_sensor"}, ConfigVariant::makeUnknown(), SE3Transform::identity()};
    check(d.availability() == DeviceAvailability::Unavailable, "Unknown: Unavailable");
    d.initialise();
    bool activated = d.activate();
    check(!activated, "Unknown: activate() returns false");
    check(!d.isActive(), "Unknown: not Active");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 13: Full lifecycle — Created→Initialised→Active→Idle→Active
// ─────────────────────────────────────────────────────────────────────────────
static void test_full_lifecycle() {
    Device d{DeviceId{"lidar_front"}, ConfigVariant::makeLidar2D(), SE3Transform::identity()};

    check(d.lifecycle() == DeviceLifecycleState::Created, "lifecycle: Created");
    check(d.initialise(), "lifecycle: initialise() returns true");
    check(d.lifecycle() == DeviceLifecycleState::Initialised, "lifecycle: Initialised");

    check(d.activate(), "lifecycle: activate() returns true");
    check(d.isActive(), "lifecycle: Active");

    check(d.deactivate(), "lifecycle: deactivate() returns true");
    check(d.lifecycle() == DeviceLifecycleState::Idle, "lifecycle: Idle");

    check(d.activate(), "lifecycle: re-activate() from Idle");
    check(d.isActive(), "lifecycle: Active again");

    d.destroy();
    check(d.lifecycle() == DeviceLifecycleState::Destroyed, "lifecycle: Destroyed");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 14: Faulted device — fault(), reset(), re-activate
// ─────────────────────────────────────────────────────────────────────────────
static void test_fault_recovery() {
    Device d{DeviceId{"imu_1"}, ConfigVariant::makeImu(), SE3Transform::identity()};
    d.initialise();
    d.activate();
    check(d.isActive(), "fault: Active before fault");

    d.fault("test fault");
    check(d.lifecycle() == DeviceLifecycleState::Faulted, "fault: Faulted lifecycle");
    check(d.availability() == DeviceAvailability::Faulted, "fault: Faulted availability");
    check(d.faultReason() == "test fault", "fault: reason stored");

    bool reset_ok = d.reset();
    check(reset_ok, "fault: reset() returns true");
    check(d.lifecycle() == DeviceLifecycleState::Initialised, "fault: reset→Initialised");
    check(d.availability() == DeviceAvailability::Available, "fault: reset clears fault");

    check(d.activate(), "fault: re-activate after reset");
    check(d.isActive(), "fault: Active after recovery");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 15: Disabled device — disable() blocks activation; enable() restores
// ─────────────────────────────────────────────────────────────────────────────
static void test_disable_enable() {
    Device d{DeviceId{"gnss_0"}, ConfigVariant::makeGnss(), SE3Transform::identity()};
    d.initialise();

    d.disable();
    check(d.availability() == DeviceAvailability::Disabled, "disable: Disabled availability");
    check(!d.activate(), "disable: activate() returns false when Disabled");

    d.enable();
    check(d.availability() == DeviceAvailability::Available, "enable: Available restored");
    check(d.activate(), "enable: activate() succeeds after enable");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 16: Config update fires onConfigChanged callback
// ─────────────────────────────────────────────────────────────────────────────
static void test_config_changed_callback() {
    Device d{DeviceId{"range_0"}, ConfigVariant::makeRangeFinder(), SE3Transform::identity()};
    d.initialise();
    d.activate();

    int call_count = 0;
    std::string last_id;
    d.setConfigChangedCallback([&](const Device& dev) {
        ++call_count;
        last_id = dev.id().value;
    });

    RangeFinderConfig updated;
    updated.range_max_m = 10.0;
    d.updateConfig(ConfigVariant::makeRangeFinder(updated));

    check(call_count == 1, "configChanged: callback fired once on updateConfig");
    check(last_id == "range_0", "configChanged: callback receives correct device id");
    check(nearly(d.config().range_finder.range_max_m, 10.0),
          "configChanged: config updated to new value");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 17: Mount-transform update fires onConfigChanged callback
// ─────────────────────────────────────────────────────────────────────────────
static void test_mount_transform_callback() {
    Device d{DeviceId{"cam_0"}, ConfigVariant::makeMonocularCamera(), SE3Transform::identity()};
    d.initialise();

    int calls = 0;
    d.setConfigChangedCallback([&](const Device&){ ++calls; });

    SE3Transform T_new{SO3Rotation::fromYaw(0.1), {0.1, 0.05, 0.0}};
    d.setMountTransform(T_new);

    check(calls == 1, "mountTransform: callback fired on setMountTransform");
    check(nearly(d.mountTransform().translation.x(), 0.1),
          "mountTransform: translation updated");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 18: Lifecycle callback
// ─────────────────────────────────────────────────────────────────────────────
static void test_lifecycle_callback() {
    Device d{DeviceId{"enc_0"}, ConfigVariant::makeJointEncoder(), SE3Transform::identity()};

    std::vector<DeviceLifecycleState> transitions_to;
    d.setLifecycleCallback([&](const Device&, DeviceLifecycleState, DeviceLifecycleState to){
        transitions_to.push_back(to);
    });

    d.initialise();
    d.activate();
    d.deactivate();
    d.destroy();

    check(transitions_to.size() == 4, "lifecycle callback: 4 transitions recorded");
    check(transitions_to[0] == DeviceLifecycleState::Initialised, "transition 0: Initialised");
    check(transitions_to[1] == DeviceLifecycleState::Active,      "transition 1: Active");
    check(transitions_to[2] == DeviceLifecycleState::Idle,        "transition 2: Idle");
    check(transitions_to[3] == DeviceLifecycleState::Destroyed,   "transition 3: Destroyed");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 19: DeviceRegistry — duplicate ID rejected
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_duplicate_id() {
    DeviceRegistry reg;
    auto r1 = reg.attachImu("imu_0");
    check(r1.ok(), "registry: first attachment succeeds");

    auto r2 = reg.attachImu("imu_0");
    check(!r2.ok(), "registry: duplicate id rejected");
    check(!r2.error.message.empty(), "registry: error message set");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 20: DeviceRegistry — non-finite T_BS rejected
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_invalid_transform() {
    DeviceRegistry reg;
    SE3Transform bad_T{SO3Rotation::identity(), {std::numeric_limits<double>::quiet_NaN(), 0, 0}};
    auto r = reg.attachLidar2D("lidar_bad", {}, bad_T);
    check(!r.ok(), "registry: NaN T_BS translation rejected");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 21: DeviceRegistry — attach all supported device kinds
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_attach_all_kinds() {
    DeviceRegistry reg;
    check(reg.attachWheelOdometry  ("odo_0").ok(),     "attach: WheelOdometry");
    check(reg.attachImu            ("imu_0").ok(),     "attach: IMU");
    check(reg.attachGyroscope      ("gyro_0").ok(),    "attach: Gyroscope");
    check(reg.attachAccelerometer  ("accel_0").ok(),   "attach: Accelerometer");
    check(reg.attachJointEncoder   ("enc_0").ok(),     "attach: JointEncoder");
    check(reg.attachLidar2D        ("lidar2_0").ok(),  "attach: Lidar2D");
    check(reg.attachLidar3D        ("lidar3_0").ok(),  "attach: Lidar3D");
    check(reg.attachRangeFinder    ("range_0").ok(),   "attach: RangeFinder");
    check(reg.attachUltrasonic     ("us_0").ok(),      "attach: Ultrasonic");
    check(reg.attachMonocularCamera("cam_mono_0").ok(),"attach: MonocularCamera");
    check(reg.attachStereoCamera   ("cam_stereo_0").ok(),"attach: StereoCamera");
    check(reg.attachDepthCamera    ("cam_depth_0").ok(),"attach: DepthCamera");
    check(reg.attachRgbdCamera     ("cam_rgbd_0").ok(), "attach: RgbdCamera");
    check(reg.attachGnss           ("gnss_0").ok(),    "attach: GNSS");
    check(reg.attachAbsolutePose   ("pose_0").ok(),    "attach: AbsolutePose");
    check(reg.attachCommTx         ("tx_0").ok(),      "attach: CommTx");
    check(reg.attachCommRx         ("rx_0").ok(),      "attach: CommRx");
    check(reg.attachWirelessAdapter("wifi_0").ok(),    "attach: WirelessAdapter");
    check(reg.deviceCount() == 18, "registry: 18 devices registered");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 22: DeviceRegistry — registerUnsupported → Unavailable
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_unsupported() {
    DeviceRegistry reg;
    auto r = reg.registerUnsupported("fancy_sensor_7000", "FancySensor7000");
    check(r.ok(), "unsupported: registration succeeds");
    check(r.device->availability() == DeviceAvailability::Unavailable,
          "unsupported: Unavailable availability");
    check(r.device->kind() == DeviceKind::Unknown, "unsupported: Unknown kind");

    r.device->initialise();
    bool activated = r.device->activate();
    check(!activated, "unsupported: cannot activate");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 23: DeviceRegistry — findDevice, devicesOfKind, devicesOfModality
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_query() {
    DeviceRegistry reg;
    reg.attachImu("imu_0");
    reg.attachImu("imu_1");
    reg.attachLidar2D("lidar_0");
    reg.attachGnss("gnss_0");
    reg.registerUnsupported("mystery", "???");

    check(reg.findDevice("imu_0") != nullptr,     "findDevice: found imu_0");
    check(reg.findDevice("not_there") == nullptr, "findDevice: null for missing id");

    auto imus = reg.devicesOfKind(DeviceKind::Imu);
    check(imus.size() == 2, "devicesOfKind: 2 IMUs");

    auto lidars = reg.devicesOfKind(DeviceKind::Lidar2D);
    check(lidars.size() == 1, "devicesOfKind: 1 Lidar2D");

    auto prop = reg.devicesOfModality(DeviceModality::Proprioception);
    check(prop.size() == 2, "devicesOfModality: 2 Proprioception (IMUs)");

    auto avail = reg.availableDevices();
    // All attached except mystery (Unknown)
    check(avail.size() == 4, "availableDevices: 4 (not the Unknown one)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 24: DeviceRegistry — bulk lifecycle operations
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_bulk_lifecycle() {
    DeviceRegistry reg;
    reg.attachImu("imu_0");
    reg.attachLidar2D("lidar_0");
    reg.registerUnsupported("mystery", "???");

    reg.initialiseAll();
    for (const auto& d : reg.devices()) {
        check(d.lifecycle() == DeviceLifecycleState::Initialised,
              ("initialiseAll: " + d.id().value + " → Initialised").c_str());
    }

    reg.activateAll();
    // Available devices should be Active; Unavailable cannot activate
    int active_count = reg.countByAvailability(DeviceAvailability::Unavailable);
    // Count active devices
    auto active = reg.activeDevices();
    check(active.size() == 2, "activateAll: 2 available devices are Active");

    reg.deactivateAll();
    check(reg.activeDevices().empty(), "deactivateAll: no active devices");

    reg.resetAll();
    for (const auto& d : reg.devices()) {
        bool ok = d.lifecycle() == DeviceLifecycleState::Initialised;
        check(ok, ("resetAll: " + d.id().value + " → Initialised").c_str());
    }
    (void)active_count;
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 25: DeviceRegistry — removeDevice
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_remove() {
    DeviceRegistry reg;
    reg.attachImu("imu_0");
    reg.attachImu("imu_1");
    check(reg.deviceCount() == 2, "remove: 2 devices before");

    bool removed = reg.removeDevice("imu_0");
    check(removed, "remove: removeDevice returns true");
    check(reg.deviceCount() == 1, "remove: 1 device after");
    check(reg.findDevice("imu_0") == nullptr, "remove: imu_0 no longer findable");
    check(reg.findDevice("imu_1") != nullptr, "remove: imu_1 still present");

    bool remove_ghost = reg.removeDevice("imu_0");
    check(!remove_ghost, "remove: removing missing device returns false");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 26: DeviceRegistry — sensorWorldTransform for mounted LiDAR
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_sensor_world_transform() {
    DeviceRegistry reg;

    // LiDAR mounted 0.3 m forward (+X in body) and 0.2 m up (+Y in body)
    SE3Transform T_BS{SO3Rotation::identity(), {0.3, 0.2, 0.0}};
    reg.attachLidar2D("lidar_front", {}, T_BS);
    reg.initialiseAll();

    // Robot at world position (5, 0.15, -3), facing +X (θ=0)
    SE3Transform T_WB = makeBodyTransform({5.0, 0.15, -3.0}, 0.0);
    SE3Transform T_WS = reg.sensorWorldTransform("lidar_front", T_WB);

    // Expected: translation = {5+0.3, 0.15+0.2, -3+0} = {5.3, 0.35, -3.0}
    check(nearly(T_WS.translation.x(), 5.3,  1e-9), "sensor world: x=5.3");
    check(nearly(T_WS.translation.y(), 0.35, 1e-9), "sensor world: y=0.35");
    check(nearly(T_WS.translation.z(), -3.0, 1e-9), "sensor world: z=-3.0");
    check(nearly(T_WS.yaw(), 0.0, 1e-9), "sensor world: yaw=0 (no body rotation)");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 27: sensorWorldTransform with robot yaw — full Chrono convention check
// ─────────────────────────────────────────────────────────────────────────────
static void test_sensor_world_transform_with_yaw() {
    // Robot at origin, facing θ=-π/2 (forward toward +Z in Chrono convention).
    // Sensor mounted +1 m along body +X (the robot's forward direction).
    // Body X at θ=-π/2: fwd = {cos(-π/2), 0, -sin(-π/2)} = {0, 0, +1}.
    // So sensor world position should be {0, 0, +1}.
    SE3Transform T_WB = makeBodyTransform({0, 0, 0}, -M_PI / 2.0);
    SE3Transform T_BS{SO3Rotation::identity(), {1, 0, 0}};  // +1 along body X
    SE3Transform T_WS = computeSensorWorldTransform(T_WB, T_BS);

    check(nearly(T_WS.translation.x(),  0.0, 1e-9), "yaw=-π/2 T_BS(1,0,0): world x≈0");
    check(nearly(T_WS.translation.z(), +1.0, 1e-9), "yaw=-π/2 T_BS(1,0,0): world z≈+1");

    // And at θ=0 the same sensor should be at world +X=1.
    SE3Transform T_WB2 = makeBodyTransform({0, 0, 0}, 0.0);
    SE3Transform T_WS2 = computeSensorWorldTransform(T_WB2, T_BS);
    check(nearly(T_WS2.translation.x(), +1.0, 1e-9), "yaw=0 T_BS(1,0,0): world x≈+1");
    check(nearly(T_WS2.translation.z(),  0.0, 1e-9), "yaw=0 T_BS(1,0,0): world z≈0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 28: DeviceRegistry — summary output has one line per device
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_summary() {
    DeviceRegistry reg;
    reg.attachImu("imu_0");
    reg.attachLidar2D("lidar_0");
    reg.registerUnsupported("mystery", "???");
    reg.initialiseAll();

    auto lines = reg.summary();
    check(lines.size() == 3, "summary: 3 lines for 3 devices");
    // Each line should contain the device id
    check(lines[0].find("imu_0")   != std::string::npos, "summary: line 0 has imu_0");
    check(lines[1].find("lidar_0") != std::string::npos, "summary: line 1 has lidar_0");
    check(lines[2].find("mystery") != std::string::npos, "summary: line 2 has mystery");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 29: Config schemas — physical defaults are sensible
// ─────────────────────────────────────────────────────────────────────────────
static void test_config_schema_defaults() {
    ImuConfig imu;
    check(imu.sampling_hz > 0, "ImuConfig: sampling_hz > 0");
    check(imu.accel_noise_mps2 >= 0, "ImuConfig: accel_noise >= 0");
    check(imu.gyro_noise_rps >= 0, "ImuConfig: gyro_noise >= 0");

    Lidar2DConfig lidar;
    check(lidar.range_min_m < lidar.range_max_m, "Lidar2DConfig: range_min < range_max");
    check(lidar.angular_res_rad > 0, "Lidar2DConfig: angular_res > 0");
    check(lidar.fov_rad > 0 && lidar.fov_rad <= 2*M_PI + 1e-9, "Lidar2DConfig: fov in (0,2π]");

    StereoCameraConfig stereo;
    check(stereo.baseline_m > 0, "StereoCameraConfig: baseline > 0");
    check(stereo.image_width_px > 0, "StereoCameraConfig: width > 0");

    GnssConfig gnss;
    check(gnss.position_noise_m > 0, "GnssConfig: position_noise > 0");

    WheelOdometryConfig odo;
    check(odo.wheel_base_m > 0, "WheelOdometryConfig: wheel_base > 0");
    check(odo.wheel_radius_m > 0, "WheelOdometryConfig: wheel_radius > 0");

    AbsolutePoseSensorConfig oracle;
    check(oracle.position_noise_m == 0.0, "AbsolutePoseSensorConfig: oracle has zero noise");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 30: Global config-changed callback fires for any device update
// ─────────────────────────────────────────────────────────────────────────────
static void test_global_config_callback() {
    DeviceRegistry reg;
    int calls = 0;
    std::vector<std::string> updated_ids;

    // Set global callback before attaching (re-wired after each attach).
    reg.setGlobalConfigChangedCallback([&](const Device& d) {
        ++calls;
        updated_ids.push_back(d.id().value);
    });

    reg.attachImu("imu_0");
    reg.attachLidar2D("lidar_0");
    reg.initialiseAll();

    // Trigger config change on imu_0
    Device* imu = reg.findDevice("imu_0");
    imu->updateConfig(ConfigVariant::makeImu());  // same defaults, still triggers callback

    // Trigger mount-transform change on lidar_0
    Device* lidar = reg.findDevice("lidar_0");
    lidar->setMountTransform(SE3Transform{SO3Rotation::fromYaw(0.5), {0.1, 0.1, 0.0}});

    check(calls == 2, "global callback: fired twice (once per update)");
    check(updated_ids[0] == "imu_0",   "global callback: first from imu_0");
    check(updated_ids[1] == "lidar_0", "global callback: second from lidar_0");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 31: Config update rejected for wrong kind
// ─────────────────────────────────────────────────────────────────────────────
static void test_config_update_kind_mismatch() {
    Device d{DeviceId{"lidar_0"}, ConfigVariant::makeLidar2D(), SE3Transform::identity()};
    d.initialise();
    // Try to update with an IMU config (wrong kind)
    bool ok = d.updateConfig(ConfigVariant::makeImu());
    check(!ok, "config update: rejected for wrong kind");
    check(d.kind() == DeviceKind::Lidar2D, "config update: kind unchanged after rejection");
}

// ─────────────────────────────────────────────────────────────────────────────
// Test 32: DeviceRegistry — sensorWorldTransform returns identity for unknown id
// ─────────────────────────────────────────────────────────────────────────────
static void test_registry_transform_missing_id() {
    DeviceRegistry reg;
    SE3Transform T_WB = makeBodyTransform({1, 0, 2}, 0.5);
    SE3Transform T_WS = reg.sensorWorldTransform("not_registered", T_WB);

    // Should be identity
    Eigen::Vector3d p{3, 1, 2};
    check(nearlyVec(T_WS.transformPoint(p), p, 1e-9),
          "sensorWorldTransform: identity returned for missing device id");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Equipped Devices — Assignment 003.08 Tests ===\n\n";

    test_se3_identity();
    test_so3_from_yaw();
    test_so3_rpy_matrix();
    test_se3_compose_point();
    test_pose2d_projection();
    test_make_body_transform();
    test_se3_associativity();
    test_identity_mounting();
    test_device_kind_labels();
    test_config_variant();
    test_device_construction();
    test_unavailable_device();
    test_full_lifecycle();
    test_fault_recovery();
    test_disable_enable();
    test_config_changed_callback();
    test_mount_transform_callback();
    test_lifecycle_callback();
    test_registry_duplicate_id();
    test_registry_invalid_transform();
    test_registry_attach_all_kinds();
    test_registry_unsupported();
    test_registry_query();
    test_registry_bulk_lifecycle();
    test_registry_remove();
    test_registry_sensor_world_transform();
    test_sensor_world_transform_with_yaw();
    test_registry_summary();
    test_config_schema_defaults();
    test_global_config_callback();
    test_config_update_kind_mismatch();
    test_registry_transform_missing_id();

    std::cout << "\n=== Results: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
