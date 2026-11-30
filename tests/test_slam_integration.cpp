// test_slam_integration.cpp — Assignment 003.02: SLAM Integration Core Architecture
//
// Tests:
//  1.  SlamTypes — GroundTruthState is never equal to EstimatedState (type isolation)
//  2.  SlamTypes — SensorObservation carries independent stamp and seq
//  3.  SlamTypes — MotionCommand fields are distinct from SensorObservation
//  4.  SlamTypes — EvaluationSample — makeEvalSample computes correct residuals
//  5.  SlamTypes — makeEvalSample wraps angular error into [-π, π]
//  6.  SlamTypes — EvaluationSample euclidean_error is Euclidean norm of (err_x, err_z)
//  7.  ResearchEvent — GroundTruthEvent envelope fields round-trip correctly
//  8.  ResearchEvent — ObservationEvent envelope fields round-trip correctly
//  9.  EventQueue — push/pop preserves order (FIFO)
// 10.  EventQueue — push beyond capacity evicts oldest (oldest-evict policy)
// 11.  EventQueue — evictedTotal() increments on overflow
// 12.  EventQueue — drainAll() empties the queue
// 13.  EventQueue — peek() does not remove events
// 14.  EventQueue — size() reflects push/pop correctly
// 15.  ISlamBackend — interface contract: NullBackend init() transitions status
// 16.  ISlamBackend — NullBackend predict() accepted without crash when Running
// 17.  ISlamBackend — NullBackend processObservation() accepted without crash
// 18.  ISlamBackend — NullBackend currentEstimate() returns valid EstimatedState
// 19.  ISlamBackend — NullBackend reset() returns false (not Resettable)
// 20.  ISlamBackend — NullBackend teardown() transitions to Shutdown
// 21.  ISlamBackend — isAvailable() false before init, true after, false after teardown
// 22.  ISlamBackend — configure() accepted when Running
// 23.  ISlamBackend — diagnostics() returns non-empty when Running
// 24.  SlamSourceRegistry — registerSource() and query() round-trip
// 25.  SlamSourceRegistry — deactivateSource() makes query() return NaN
// 26.  SlamSourceRegistry — hasSource() reflects registration
// 27.  SlamSourceRegistry — activeSources() excludes deactivated entries
// 28.  SlamSourceRegistry — per-algorithm source keys do not collide with global
// 29.  SlamSourceRegistry — registerCapability() / capabilityRecord() round-trip
// 30.  SlamSourceRegistry — allCapabilityRecords() returns all registered records
// 31.  SlamSourceRegistry — schemaLines() contains id= and name=
// 32.  SlamIntegrationManager — registerSensor returns true on first call
// 33.  SlamIntegrationManager — registerSensor returns false on duplicate id
// 34.  SlamIntegrationManager — deactivateSensor returns false for unknown id
// 35.  SlamIntegrationManager — sensorCount() reflects registrations
// 36.  SlamIntegrationManager — addBackend wires registry sources
// 37.  SlamIntegrationManager — addBackend returns false for duplicate algorithm_id
// 38.  SlamIntegrationManager — dispatchMotionCommand increments predictCount
// 39.  SlamIntegrationManager — dispatchObservation increments obsCount
// 40.  SlamIntegrationManager — dispatchObservation stamps seq in increasing order
// 41.  SlamIntegrationManager — dispatchObservation skips inactive sensor
// 42.  SlamIntegrationManager — collectEstimate pushes to estQueue
// 43.  SlamIntegrationManager — evaluate() produces EvalSample, never touches backend
// 44.  SlamIntegrationManager — evaluate() does NOT feed ground truth back to backend
// 45.  SlamIntegrationManager — eval_queue contains evaluation events, not est events
// 46.  SlamIntegrationManager — totalEvictedEvents tracks queue overflow
// 47.  SlamIntegrationManager — removeBackend calls teardown() and returns true
// 48.  SlamIntegrationManager — diagnostics() is non-empty
// 49.  Ground-truth isolation — GT never appears in ObservationQueue or EstimateQueue
// 50.  BackendCapability — hasCapability() checks individual flags correctly
//
#include <cstdio>
#include <cmath>
#include <cassert>
#include <string>
#include <vector>
#include <memory>
#include <limits>

#include "slam/SlamTypes.hpp"
#include "slam/ResearchEvent.hpp"
#include "slam/ISlamBackend.hpp"
#include "slam/SlamSourceRegistry.hpp"
#include "slam/SlamIntegrationManager.hpp"

// ── Minimal test framework (matches existing tests in this project) ───────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;

#define CHECK(expr) do { \
    ++g_tests_run; \
    if (!(expr)) { \
        printf("FAIL  [%s:%d]  %s\n", __FILE__, __LINE__, #expr); \
    } else { \
        ++g_tests_passed; \
        printf("PASS  %s\n", #expr); \
    } \
} while(0)

#define CHECK_NEAR(a, b, eps) CHECK(std::abs((double)(a) - (double)(b)) < (eps))

// ── NullBackend — minimal concrete ISlamBackend for testing ───────────────────
// A dead-simple backend that keeps a running sum of predict() calls so tests
// can verify routing without depending on Eigen.
namespace {

class NullBackend final : public slam::ISlamBackend {
public:
    int predict_calls    {0};
    int obs_calls        {0};
    int configure_calls  {0};

    bool init(const slam::BackendConfig& cfg) override {
        cfg_    = cfg;
        status_ = slam::BackendStatus::Running;
        return true;
    }
    bool reset()     override { return false; }  // not Resettable
    void teardown()  override { status_ = slam::BackendStatus::Shutdown; }

    void predict(const slam::MotionCommand&) override {
        if (status_ != slam::BackendStatus::Running) return;
        ++predict_calls;
        est_.stamp.seconds += 0.01;   // advance mock time
    }
    void processObservation(const slam::SensorObservation& obs) override {
        if (status_ != slam::BackendStatus::Running) return;
        ++obs_calls;
        est_.x     = obs.x;
        est_.z     = obs.z;
        est_.theta = obs.theta;
    }

    slam::EstimatedState currentEstimate() const override {
        slam::EstimatedState e = est_;
        e.algorithm_id = cfg_.algorithm_id;
        e.robot_id     = cfg_.robot_id;
        e.valid        = (status_ == slam::BackendStatus::Running
                       || status_ == slam::BackendStatus::Degraded);
        return e;
    }

    bool configure(const slam::BackendConfig& cfg) override {
        ++configure_calls;
        cfg_ = cfg;
        return true;
    }

    slam::BackendCapability capabilities() const override {
        return slam::BackendCapability::OnlineIncremen;
    }
    slam::BackendStatus status() const override { return status_; }
    const std::string& name()   const override { return name_; }

    std::vector<std::string> diagnostics() const override {
        return {"NullBackend predicts=" + std::to_string(predict_calls)
              + " obs=" + std::to_string(obs_calls)};
    }

private:
    slam::BackendConfig     cfg_;
    slam::EstimatedState    est_;
    slam::BackendStatus     status_ {slam::BackendStatus::Uninitialized};
    std::string             name_   {"NullBackend"};
};

} // anonymous namespace

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────
static slam::BackendConfig makeCfg(const std::string& alg = "null_slam",
                                   const std::string& robot = "robot_0") {
    slam::BackendConfig cfg;
    cfg.algorithm_id = {alg};
    cfg.robot_id     = {robot};
    return cfg;
}

static slam::SensorObservation makeObs(double x, double z, double theta,
                                       double t = 1.0,
                                       const std::string& src = "sensor:pose") {
    slam::SensorObservation obs;
    obs.stamp.seconds = t;
    obs.x     = x;
    obs.z     = z;
    obs.theta = theta;
    obs.var_x = obs.var_z = obs.var_theta = 0.01;
    obs.source_id = {src};
    obs.robot_id  = {"robot_0"};
    return obs;
}

static slam::MotionCommand makeCmd(double v, double w, double dt, double t = 0.0) {
    slam::MotionCommand cmd;
    cmd.stamp.seconds = t;
    cmd.linear_vel    = v;
    cmd.angular_vel   = w;
    cmd.dt            = dt;
    cmd.source_id     = {"ctrl:drive"};
    cmd.robot_id      = {"robot_0"};
    return cmd;
}

static slam::GroundTruthState makeGt(double x, double z, double theta, double t = 0.0) {
    slam::GroundTruthState gt;
    gt.stamp.seconds = t;
    gt.x     = x;
    gt.z     = z;
    gt.theta = theta;
    gt.robot_id = {"robot_0"};
    return gt;
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

static void test_slam_types() {
    // 1. Type isolation: GroundTruthState and EstimatedState are distinct types
    slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.5);
    slam::EstimatedState   est;
    est.x = 1.1; est.z = 2.1; est.theta = 0.52;
    // They must not be assignable to each other — verified at compile time by
    // the type system.  At runtime we just check field access is independent.
    CHECK(gt.x != est.x);    // 1 — fields are distinct

    // 2. SensorObservation carries independent stamp and seq
    slam::SensorObservation obs = makeObs(3.0, 4.0, 0.1, 5.5);
    obs.seq = {42};
    CHECK(obs.stamp.seconds == 5.5);  // 2a
    CHECK(obs.seq.value == 42);        // 2b

    // 3. MotionCommand fields are distinct from SensorObservation
    slam::MotionCommand cmd = makeCmd(1.0, 0.1, 0.02, 2.0);
    CHECK(cmd.linear_vel == 1.0);      // 3a
    CHECK(cmd.dt == 0.02);             // 3b

    // 4. makeEvalSample computes correct residuals
    slam::EstimatedState est2;
    est2.x = 1.5; est2.z = 2.5; est2.theta = 0.3;
    est2.algorithm_id = {"alg_a"}; est2.robot_id = {"robot_0"};
    slam::GroundTruthState gt2 = makeGt(1.0, 2.0, 0.1, 3.0);
    slam::EvaluationSample es = slam::makeEvalSample(gt2, est2, {1});
    CHECK_NEAR(es.err_x, 0.5, 1e-10);    // 4a
    CHECK_NEAR(es.err_z, 0.5, 1e-10);    // 4b
    CHECK_NEAR(es.err_theta, 0.2, 1e-10);// 4c

    // 5. makeEvalSample wraps angular error into [-π, π]
    slam::GroundTruthState gt3 = makeGt(0, 0, -M_PI + 0.1);
    slam::EstimatedState   est3; est3.theta = M_PI - 0.1;
    est3.algorithm_id = {"a"}; est3.robot_id = {"r"};
    slam::EvaluationSample es3 = slam::makeEvalSample(gt3, est3, {2});
    CHECK(es3.err_theta >= -M_PI && es3.err_theta <= M_PI);  // 5

    // 6. euclidean_error is Euclidean norm
    CHECK_NEAR(es.euclidean_error,
               std::sqrt(0.5*0.5 + 0.5*0.5), 1e-10);  // 6
}

static void test_research_events() {
    // 7. GroundTruthEvent envelope round-trips
    slam::GroundTruthEvent gev;
    gev.run_id      = {"run_0001"};
    gev.seq         = {7};
    gev.stamp       = {3.14};
    gev.source_id   = {"sim:physics"};
    gev.robot_id    = {"robot_0"};
    gev.algorithm_id= {};
    gev.frame_id    = {"world"};
    gev.payload     = makeGt(1, 2, 0.5, 3.14);
    CHECK(gev.run_id.value == "run_0001");     // 7a
    CHECK(gev.seq.value == 7);                  // 7b
    CHECK(gev.frame_id.value == "world");       // 7c

    // 8. ObservationEvent envelope
    slam::ObservationEvent oev;
    oev.run_id    = {"run_0002"};
    oev.seq       = {99};
    oev.stamp     = {5.0};
    oev.source_id = {"sensor:pose_0"};
    oev.payload   = makeObs(1,1,0,5.0);
    CHECK(oev.run_id.value == "run_0002");      // 8a
    CHECK(oev.seq.value == 99);                  // 8b
    CHECK(oev.payload.x == 1.0);                // 8c
}

static void test_event_queue() {
    using Q = slam::EventQueue<slam::ObservationEvent>;

    // 9. FIFO order
    Q q(10);
    for (int i = 0; i < 3; ++i) {
        slam::ObservationEvent ev;
        ev.seq = {static_cast<uint64_t>(i)};
        ev.payload = makeObs(static_cast<double>(i), 0, 0);
        q.push(ev);
    }
    slam::ObservationEvent out;
    CHECK(q.pop(out) && out.seq.value == 0);  // 9a
    CHECK(q.pop(out) && out.seq.value == 1);  // 9b
    CHECK(q.pop(out) && out.seq.value == 2);  // 9c

    // 10. Oldest-evict when at capacity
    Q q2(3);
    for (int i = 0; i < 4; ++i) {
        slam::ObservationEvent ev;
        ev.seq = {static_cast<uint64_t>(i + 10)};
        ev.payload = makeObs(0, 0, 0);
        q2.push(ev);
    }
    // oldest (seq=10) should have been evicted; first remaining is seq=11
    slam::ObservationEvent first;
    CHECK(q2.pop(first));
    CHECK(first.seq.value == 11);  // 10

    // 11. evictedTotal() increments on overflow
    Q q3(2);
    slam::ObservationEvent ev3; ev3.seq={1}; ev3.payload=makeObs(0,0,0);
    q3.push(ev3); q3.push(ev3); q3.push(ev3);  // 1 eviction
    CHECK(q3.evictedTotal() == 1);  // 11

    // 12. drainAll() empties the queue
    Q q4(5);
    q4.push(ev3); q4.push(ev3);
    auto drained = q4.drainAll();
    CHECK(drained.size() == 2);    // 12a
    CHECK(q4.empty());             // 12b

    // 13. peek() does not remove events
    Q q5(5);
    q5.push(ev3); q5.push(ev3);
    auto peeked = q5.peek();
    CHECK(peeked.size() == 2);     // 13a
    CHECK(q5.size() == 2);         // 13b (still there)

    // 14. size() reflects push/pop
    Q q6(5);
    CHECK(q6.size() == 0);         // 14a
    q6.push(ev3);
    CHECK(q6.size() == 1);         // 14b
    slam::ObservationEvent tmp;
    q6.pop(tmp);
    CHECK(q6.size() == 0);         // 14c
}

static void test_null_backend() {
    NullBackend nb;
    // 15. init() transitions Uninitialized → Running
    CHECK(nb.status() == slam::BackendStatus::Uninitialized);
    CHECK(nb.init(makeCfg("ekf_slam")));
    CHECK(nb.status() == slam::BackendStatus::Running);  // 15

    // 16. predict() accepted without crash when Running
    nb.predict(makeCmd(1.0, 0.0, 0.02));
    CHECK(nb.predict_calls == 1);  // 16

    // 17. processObservation() accepted without crash
    nb.processObservation(makeObs(1.0, 2.0, 0.3));
    CHECK(nb.obs_calls == 1);  // 17

    // 18. currentEstimate() returns valid EstimatedState
    auto est = nb.currentEstimate();
    CHECK(est.valid);                        // 18a
    CHECK_NEAR(est.x, 1.0, 1e-9);           // 18b (absorbed from obs)

    // 19. reset() returns false (not Resettable)
    CHECK(!nb.reset());  // 19

    // 20. teardown() transitions to Shutdown
    nb.teardown();
    CHECK(nb.status() == slam::BackendStatus::Shutdown);  // 20

    // 21. isAvailable() lifecycle
    NullBackend nb2;
    CHECK(!nb2.isAvailable());                   // 21a: before init
    nb2.init(makeCfg("fs"));
    CHECK(nb2.isAvailable());                    // 21b: Running
    nb2.teardown();
    CHECK(!nb2.isAvailable());                   // 21c: Shutdown

    // 22. configure() accepted when Running
    NullBackend nb3; nb3.init(makeCfg("g"));
    CHECK(nb3.configure(makeCfg("g")));
    CHECK(nb3.configure_calls == 1);  // 22

    // 23. diagnostics() returns non-empty when Running
    NullBackend nb4; nb4.init(makeCfg("h"));
    CHECK(!nb4.diagnostics().empty());  // 23
}

static void test_slam_source_registry() {
    slam::SlamSourceRegistry reg;

    // 24. registerSource and query round-trip
    double live_val = 42.0;
    reg.registerSource(slam::SlamSourceId::SLAM_EST_X, {},
                       [&live_val]{ return live_val; });
    CHECK_NEAR(reg.query(slam::SlamSourceId::SLAM_EST_X), 42.0, 1e-9);  // 24a
    live_val = 7.5;
    CHECK_NEAR(reg.query(slam::SlamSourceId::SLAM_EST_X), 7.5, 1e-9);   // 24b (live)

    // 25. deactivateSource makes query return NaN
    reg.deactivateSource(slam::SlamSourceId::SLAM_EST_X);
    CHECK(std::isnan(reg.query(slam::SlamSourceId::SLAM_EST_X)));  // 25

    // 26. hasSource reflects registration
    CHECK(reg.hasSource(slam::SlamSourceId::SLAM_EST_X));         // 26a registered
    CHECK(!reg.hasSource(slam::SlamSourceId::SLAM_EST_Z));        // 26b not registered

    // 27. activeSources() excludes deactivated entries
    auto active = reg.activeSources();
    // EST_X was deactivated — should not appear
    bool found_x = false;
    for (auto& ds : active) if (ds.id == slam::SlamSourceId::SLAM_EST_X) found_x = true;
    CHECK(!found_x);  // 27

    // 28. per-algorithm keys do not collide with global
    slam::AlgorithmId alg_a{"ekf"}, alg_b{"fs"};
    double va = 1.0, vb = 2.0;
    reg.registerSource(slam::SlamSourceId::SLAM_EST_Z, alg_a, [&va]{ return va; });
    reg.registerSource(slam::SlamSourceId::SLAM_EST_Z, alg_b, [&vb]{ return vb; });
    CHECK_NEAR(reg.query(slam::SlamSourceId::SLAM_EST_Z, alg_a), 1.0, 1e-9);  // 28a
    CHECK_NEAR(reg.query(slam::SlamSourceId::SLAM_EST_Z, alg_b), 2.0, 1e-9);  // 28b

    // 29. registerCapability / capabilityRecord round-trip
    slam::CapabilityRecord rec;
    rec.algorithm_id = alg_a;
    rec.display_name = "EKF-SLAM";
    rec.capabilities = slam::BackendCapability::OnlineIncremen;
    reg.registerCapability(rec);
    CHECK(reg.hasCapabilityRecord(alg_a));                          // 29a
    auto got = reg.capabilityRecord(alg_a);
    CHECK(got.display_name == "EKF-SLAM");                          // 29b
    CHECK(slam::hasCapability(got.capabilities,
            slam::BackendCapability::OnlineIncremen));              // 29c

    // 30. allCapabilityRecords returns all
    slam::CapabilityRecord rec2; rec2.algorithm_id = alg_b;
    reg.registerCapability(rec2);
    CHECK(reg.allCapabilityRecords().size() >= 2);  // 30

    // 31. schemaLines contains id= and name=
    auto schema = reg.schemaLines();
    bool found_id = false, found_name = false;
    for (auto& line : schema) {
        if (line.find("id=") != std::string::npos)   found_id   = true;
        if (line.find("name=") != std::string::npos) found_name = true;
    }
    CHECK(found_id);    // 31a
    CHECK(found_name);  // 31b
}

static void test_slam_manager() {
    slam::SlamIntegrationManager mgr({"run_0001"});

    // 32. registerSensor returns true on first call
    slam::SensorDescriptor sd;
    sd.id = {"sensor:pose_0"};
    sd.display_name = "Pose Sensor 0";
    sd.sensor_type  = "pose";
    sd.robot_id     = {"robot_0"};
    CHECK(mgr.registerSensor(sd));  // 32

    // 33. registerSensor returns false on duplicate id
    CHECK(!mgr.registerSensor(sd));  // 33

    // 34. deactivateSensor returns false for unknown id
    CHECK(!mgr.deactivateSensor({"sensor:unknown"}));  // 34

    // 35. sensorCount() reflects registrations
    slam::SensorDescriptor sd2; sd2.id = {"sensor:pose_1"};
    mgr.registerSensor(sd2);
    CHECK(mgr.sensorCount() == 2);  // 35

    // Add a backend for the remaining tests
    auto nb = std::make_shared<NullBackend>();
    CHECK(mgr.addBackend(nb, makeCfg("null_slam")));  // 36a

    // 36. addBackend wires registry sources
    CHECK(mgr.registry().hasSource(slam::SlamSourceId::SLAM_EST_X, {"null_slam"}));  // 36b

    // 37. addBackend returns false for duplicate algorithm_id
    auto nb2 = std::make_shared<NullBackend>();
    CHECK(!mgr.addBackend(nb2, makeCfg("null_slam")));  // 37

    // 38. dispatchMotionCommand increments predictCount
    mgr.dispatchMotionCommand(makeCmd(1.0, 0.0, 0.02, 0.0));
    mgr.dispatchMotionCommand(makeCmd(1.0, 0.0, 0.02, 0.02));
    CHECK(mgr.predictCount() == 2);  // 38

    // 39. dispatchObservation increments obsCount
    mgr.dispatchObservation(makeObs(1.0, 2.0, 0.1, 0.1));
    CHECK(mgr.obsCount() == 1);  // 39

    // 40. dispatchObservation stamps seq in increasing order
    for (int i = 0; i < 3; ++i)
        mgr.dispatchObservation(makeObs(1.0, 1.0, 0.0, 0.1 + i*0.05));
    auto evs = mgr.observationQueue().peek();
    bool order_ok = true;
    uint64_t last_seq = 0;
    for (auto& ev : evs) {
        if (ev.seq.value <= last_seq) { order_ok = false; break; }
        last_seq = ev.seq.value;
    }
    CHECK(order_ok);  // 40

    // 41. dispatchObservation skips inactive sensor
    mgr.deactivateSensor({"sensor:pose_0"});
    NullBackend* raw_nb = nb.get();
    int obs_before = raw_nb->obs_calls;
    slam::SensorObservation obs41 = makeObs(5.0, 5.0, 1.0, 1.0, "sensor:pose_0");
    mgr.dispatchObservation(obs41);
    CHECK(raw_nb->obs_calls == obs_before);  // 41 — not forwarded

    // 42. collectEstimate pushes to estQueue
    std::size_t eq_before = mgr.estimateQueue().size();
    mgr.collectEstimate({"null_slam"});
    CHECK(mgr.estimateQueue().size() == eq_before + 1);  // 42

    // 43. evaluate() produces EvalSample
    slam::GroundTruthState gt = makeGt(1.0, 2.0, 0.1, 1.0);
    auto est_state = nb->currentEstimate();
    auto sample = mgr.evaluate(gt, est_state);
    CHECK(mgr.evalCount() == 1);                           // 43a
    CHECK_NEAR(sample.true_x, 1.0, 1e-9);                 // 43b
    CHECK(mgr.evalQueue().size() == 1);                    // 43c

    // 44. Ground truth is NEVER forwarded to any backend
    // After evaluate(), the backend predict_calls should be unchanged
    // (evaluate must not call predict or processObservation on any backend).
    int pred_before = raw_nb->predict_calls;
    int obs_before2 = raw_nb->obs_calls;
    slam::GroundTruthState gt2 = makeGt(99.0, 99.0, 1.5, 2.0);
    slam::EstimatedState   est2 = nb->currentEstimate();
    mgr.evaluate(gt2, est2);
    CHECK(raw_nb->predict_calls == pred_before);  // 44a — not called
    CHECK(raw_nb->obs_calls     == obs_before2);  // 44b — not called

    // 45. eval_queue events are EvalEvents (payload has true_x != est_x for the
    //     second evaluate call with gt2 and the last estimate from nb)
    slam::EvalEvent eev;
    // Drain until we find one with true_x == 99
    bool found_gt = false;
    auto eval_evs = mgr.evalQueue().drainAll();
    for (auto& e : eval_evs) {
        if (std::abs(e.payload.true_x - 99.0) < 0.1) { found_gt = true; break; }
    }
    CHECK(found_gt);  // 45

    // 46. totalEvictedEvents tracks overflow (use tiny capacity queue)
    slam::SlamIntegrationManager mgr2({"run_tiny"}, 2);
    auto nb3 = std::make_shared<NullBackend>();
    mgr2.addBackend(nb3, makeCfg("tiny_alg"));
    for (int i = 0; i < 5; ++i)
        mgr2.dispatchObservation(makeObs(1,1,0, i*0.1));
    CHECK(mgr2.totalEvictedEvents() > 0);  // 46

    // 47. removeBackend calls teardown() and returns true
    NullBackend* raw3 = nb3.get();
    CHECK(mgr2.removeBackend({"tiny_alg"}));                       // 47a
    CHECK(raw3->status() == slam::BackendStatus::Shutdown);        // 47b

    // 48. diagnostics() is non-empty
    CHECK(!mgr.diagnostics().empty());  // 48

    // 49. Ground-truth isolation — GT never appears in ObservationQueue or EstimateQueue
    // Ground truth has field set to a sentinel value 999.0.
    // Check that no ObservationEvent or EstimateEvent carries that value at x.
    slam::GroundTruthState gt_sentinel = makeGt(999.0, 999.0, 0, 5.0);
    // Calling evaluate() sends it only to eval_queue.
    auto est_s = nb->currentEstimate();
    mgr.evaluate(gt_sentinel, est_s);
    bool obs_contaminated = false, est_contaminated = false;
    auto obs_evs = mgr.observationQueue().peek();
    for (auto& e : obs_evs)
        if (std::abs(e.payload.x - 999.0) < 0.1) obs_contaminated = true;
    auto est_evs = mgr.estimateQueue().peek();
    for (auto& e : est_evs)
        if (std::abs(e.payload.x - 999.0) < 0.1) est_contaminated = true;
    CHECK(!obs_contaminated);  // 49a — GT not in ObservationQueue
    CHECK(!est_contaminated);  // 49b — GT not in EstimateQueue
}

static void test_backend_capability() {
    // 50. hasCapability() checks individual flags correctly
    using BC = slam::BackendCapability;
    BC caps = BC::OnlineIncremen | BC::LoopClosure;
    CHECK( slam::hasCapability(caps, BC::OnlineIncremen));  // 50a
    CHECK( slam::hasCapability(caps, BC::LoopClosure));     // 50b
    CHECK(!slam::hasCapability(caps, BC::MultiRobot));      // 50c
    CHECK(!slam::hasCapability(caps, BC::MapBuilding));     // 50d
    CHECK(!slam::hasCapability(caps, BC::Resettable));      // 50e
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    printf("=== SLAM Integration Core Architecture Tests ===\n\n");

    test_slam_types();
    test_research_events();
    test_event_queue();
    test_null_backend();
    test_slam_source_registry();
    test_slam_manager();
    test_backend_capability();

    printf("\n%d/%d tests passed\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
