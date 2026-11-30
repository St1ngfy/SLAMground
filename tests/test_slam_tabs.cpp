// test_slam_tabs.cpp — Headless tests for the browser-style tab management system.
//
// Assignment 003.05 — Browser-Style Research Tab Management
//
// Validates:
//   1. Opening new tabs (openNew, openForComponent).
//   2. Closing tabs and the guard against closing the last tab.
//   3. Switching between tabs.
//   4. Drag-and-drop tab reordering (reorder).
//   5. Tab configuration duplication (duplicate).
//   6. Reopening recently closed tabs (reopenLastClosed).
//   7. Pinning and unpinning tabs (pin, unpin, togglePin).
//   8. Preserving component presentation state when switching views.
//   9. Multiple instances of the same component (independent tabs).
//  10. Saving and restoring workspace layouts (WorkspaceLayout serialise/deserialise).
//  11. Persistent tab IDs — open/close/switch never reuses an existing live ID.
//  12. Shared simulation state isolation — TabManager never creates or destroys
//      SimulationManager2 instances (structural check only).
//
// No GL/GLUT/Eigen dependency — pure C++17.
//
#include <cassert>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
#include "slam/SlamTabManager.hpp"
#include "slam/SlamComponentRegistry.hpp"

// ── Helpers ───────────────────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* desc) {
    if (cond) {
        std::cout << "  [PASS] " << desc << "\n";
        ++g_pass;
    } else {
        std::cerr << "  [FAIL] " << desc << "\n";
        ++g_fail;
    }
}

// ── 1. Opening tabs ───────────────────────────────────────────────────────────

static void test_open_new_tab() {
    std::cout << "\n--- 1. Opening new tabs ---\n";
    slam::SlamTabManager mgr;

    // Constructor opens one default "New Tab"
    check(mgr.tabCount() == 1, "initial tab count == 1");
    check(mgr.activeId() != slam::kInvalidTabId, "initial active id is valid");

    const slam::Tab* first = mgr.tab(mgr.activeId());
    check(first != nullptr, "initial tab pointer is non-null");
    check(first->title == "New Tab", "initial tab title == 'New Tab'");
    check(!first->pinned, "initial tab is not pinned");

    // Open a second blank tab
    uint32_t id2 = mgr.openNew();
    check(id2 != slam::kInvalidTabId, "openNew returns valid id");
    check(mgr.tabCount() == 2, "tab count == 2 after openNew");
    check(mgr.activeId() == id2, "new tab becomes active");

    // Open a component-specific tab
    uint32_t id3 = mgr.openForComponent("ekf_pose_estimator", "EKF Pose Estimator");
    check(id3 != slam::kInvalidTabId, "openForComponent returns valid id");
    check(mgr.tabCount() == 3, "tab count == 3");
    check(mgr.activeId() == id3, "component tab becomes active");

    const slam::Tab* comp_tab = mgr.tab(id3);
    check(comp_tab != nullptr, "component tab found");
    check(comp_tab->title == "EKF Pose Estimator", "title set from component name");
    check(comp_tab->component_id == "ekf_pose_estimator", "component_id set");
    check(comp_tab->pstate.selected_component_id == "ekf_pose_estimator",
          "pstate.selected_component_id set");

    // All IDs must be unique
    std::unordered_set<uint32_t> ids;
    for (uint32_t id : mgr.order()) ids.insert(id);
    check(ids.size() == 3, "all 3 tab IDs are distinct");
}

// ── 2. Closing tabs ───────────────────────────────────────────────────────────

static void test_close_tabs() {
    std::cout << "\n--- 2. Closing tabs ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();
    uint32_t id2 = mgr.openNew();
    uint32_t id3 = mgr.openNew();

    // Close middle tab
    bool ok = mgr.close(id2);
    check(ok, "close(id2) returns true");
    check(mgr.tabCount() == 2, "tab count == 2 after close");
    check(mgr.tab(id2) == nullptr, "closed tab is no longer in map");

    // Active tab should have shifted to id1 (previous)
    check(mgr.activeId() == id1 || mgr.activeId() == id3,
          "active tab is one of the remaining tabs");

    // Cannot close the last tab
    mgr.close(mgr.activeId()); // close one of remaining two
    bool refused = !mgr.close(mgr.activeId()); // should refuse last tab
    check(refused, "closing last tab is refused");
    check(mgr.tabCount() == 1, "tab count stays 1 after refused close");

    // Close non-existent id returns false
    bool bad = mgr.close(99999);
    check(!bad, "close(invalid id) returns false");
}

// ── 3. Switching between tabs ─────────────────────────────────────────────────

static void test_switch_tabs() {
    std::cout << "\n--- 3. Switching between tabs ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();
    uint32_t id2 = mgr.openNew();
    uint32_t id3 = mgr.openNew();

    check(mgr.activeId() == id3, "last opened tab is active");

    bool ok = mgr.switchTo(id1);
    check(ok, "switchTo(id1) returns true");
    check(mgr.activeId() == id1, "active is id1 after switchTo");

    ok = mgr.switchTo(id2);
    check(ok, "switchTo(id2) returns true");
    check(mgr.activeId() == id2, "active is id2 after switchTo");

    // Switch to invalid id
    bool bad = mgr.switchTo(99999);
    check(!bad, "switchTo(invalid) returns false");
    check(mgr.activeId() == id2, "active unchanged after bad switchTo");
}

// ── 4. Drag-and-drop tab reordering ──────────────────────────────────────────

static void test_reorder_tabs() {
    std::cout << "\n--- 4. Drag-and-drop tab reordering ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();     // vi=0
    uint32_t id2 = mgr.openNew();      // vi=1
    uint32_t id3 = mgr.openNew();      // vi=2

    // Move id1 (vi=0) to vi=2
    bool ok = mgr.reorder(0, 2);
    check(ok, "reorder(0, 2) returns true");
    check(mgr.order()[0] == id2, "order[0] == id2 after reorder");
    check(mgr.order()[1] == id3, "order[1] == id3 after reorder");
    check(mgr.order()[2] == id1, "order[2] == id1 after reorder");

    // Move last back to first
    ok = mgr.reorder(2, 0);
    check(ok, "reorder(2, 0) returns true");
    check(mgr.order()[0] == id1, "order[0] == id1 after reverse reorder");

    // Out-of-bounds returns false
    bool bad = mgr.reorder(-1, 1);
    check(!bad, "reorder(-1, 1) returns false");
    bad = mgr.reorder(0, 10);
    check(!bad, "reorder(0, 10) returns false");

    // Reorder pinned tab into unpinned zone is refused
    mgr.pin(id1);  // id1 is now pinned at vi=0
    bool cross = mgr.reorder(0, 1); // try move pinned into unpinned
    // id2 and id3 are unpinned; this crosses boundary → false
    check(!cross, "cross-pin-boundary reorder is refused");
}

// ── 5. Tab duplication ────────────────────────────────────────────────────────

static void test_duplicate_tabs() {
    std::cout << "\n--- 5. Tab duplication ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();

    // Set some presentation state on id1
    slam::Tab* t1 = mgr.tab(id1);
    t1->pstate.search_query    = "ekf";
    t1->pstate.selected_category = 3;
    t1->pstate.scroll_y        = 42.5f;
    t1->pstate.selected_component_id = "ekf_pose_estimator";

    uint32_t dup_id = mgr.duplicate(id1);
    check(dup_id != slam::kInvalidTabId, "duplicate returns valid id");
    check(dup_id != id1, "duplicate id differs from source");
    check(mgr.tabCount() == 2, "tab count == 2 after duplicate");
    check(mgr.activeId() == dup_id, "duplicated tab is active");

    const slam::Tab* dup = mgr.tab(dup_id);
    check(dup != nullptr, "duplicate tab found");
    check(dup->pstate.search_query == "ekf", "search_query copied");
    check(dup->pstate.selected_category == 3, "selected_category copied");
    check(dup->pstate.scroll_y == 42.5f, "scroll_y copied");
    check(dup->pstate.selected_component_id == "ekf_pose_estimator",
          "selected_component_id copied");
    check(!dup->pinned, "duplicated tab is not pinned");

    // Mutations to duplicate do not affect source
    mgr.tab(dup_id)->pstate.search_query = "particle";
    check(mgr.tab(id1)->pstate.search_query == "ekf",
          "source tab unaffected by duplicate mutation");

    // Duplicate of invalid id returns kInvalidTabId
    uint32_t bad = mgr.duplicate(99999);
    check(bad == slam::kInvalidTabId, "duplicate(invalid) returns kInvalidTabId");
}

// ── 6. Reopening recently closed tabs ────────────────────────────────────────

static void test_reopen_closed_tabs() {
    std::cout << "\n--- 6. Reopening recently closed tabs ---\n";
    slam::SlamTabManager mgr;
    (void)mgr.activeId();  // initial tab — kept alive so we can close id2

    // Open and configure a second tab
    uint32_t id2 = mgr.openForComponent("trajectory_logger", "Trajectory Logger");
    slam::Tab* t2 = mgr.tab(id2);
    t2->pstate.search_query = "trajectory";
    t2->pstate.scroll_y     = 100.0f;

    check(!mgr.canReopenClosed(), "no closed history initially");

    mgr.close(id2);
    check(mgr.canReopenClosed(), "closed history non-empty after close");
    check(mgr.tabCount() == 1, "tab count == 1 after close");

    uint32_t restored_id = mgr.reopenLastClosed();
    check(restored_id != slam::kInvalidTabId, "reopenLastClosed returns valid id");
    check(restored_id != id2, "restored tab gets a new id");
    check(mgr.tabCount() == 2, "tab count == 2 after reopen");
    check(mgr.activeId() == restored_id, "restored tab is active");

    const slam::Tab* restored = mgr.tab(restored_id);
    check(restored != nullptr, "restored tab found");
    check(restored->title == "Trajectory Logger", "title restored");
    check(restored->pstate.search_query == "trajectory", "search_query restored");
    check(restored->pstate.scroll_y == 100.0f, "scroll_y restored");
    check(!restored->pinned, "restored tab starts unpinned");

    // History exhausted after one reopen
    check(!mgr.canReopenClosed(), "history empty after reopen");

    // reopenLastClosed when empty returns kInvalidTabId
    uint32_t none = mgr.reopenLastClosed();
    check(none == slam::kInvalidTabId, "reopen on empty history returns kInvalidTabId");

    // History ring capacity: close kMaxClosedHistory+2 tabs, check only last kMax are kept
    slam::SlamTabManager mgr2;
    std::vector<uint32_t> closedIds;
    for (int i = 0; i < slam::kMaxClosedHistory + 2; ++i)
        closedIds.push_back(mgr2.openNew());
    for (uint32_t id : closedIds)
        mgr2.close(id);
    // Reopen up to kMaxClosedHistory times
    int reopened = 0;
    while (mgr2.canReopenClosed()) {
        mgr2.reopenLastClosed();
        ++reopened;
    }
    check(reopened == slam::kMaxClosedHistory,
          "closed ring capacity == kMaxClosedHistory");
}

// ── 7. Pinning and unpinning ──────────────────────────────────────────────────

static void test_pin_unpin() {
    std::cout << "\n--- 7. Pinning and unpinning ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();     // vi=0
    uint32_t id2 = mgr.openNew();      // vi=1
    uint32_t id3 = mgr.openNew();      // vi=2

    // Pin id3 (currently at vi=2)
    bool ok = mgr.pin(id3);
    check(ok, "pin(id3) returns true");
    check(mgr.tab(id3)->pinned, "id3 is pinned");
    check(mgr.order()[0] == id3, "pinned tab moves to front");
    check(mgr.pinnedCount() == 1, "pinnedCount == 1");

    // Pin id1 (now at vi=1 or 2)
    ok = mgr.pin(id1);
    check(ok, "pin(id1) returns true");
    check(mgr.tab(id1)->pinned, "id1 is pinned");
    check(mgr.pinnedCount() == 2, "pinnedCount == 2");
    // Both pinned tabs are at the front
    check(mgr.order()[0] == id3 || mgr.order()[0] == id1, "pinned tab at vi=0");
    check(mgr.order()[1] == id3 || mgr.order()[1] == id1, "pinned tab at vi=1");
    check(!mgr.tab(mgr.order()[2])->pinned, "unpinned tab at vi=2");

    // Unpin id3
    ok = mgr.unpin(id3);
    check(ok, "unpin(id3) returns true");
    check(!mgr.tab(id3)->pinned, "id3 is unpinned");
    check(mgr.pinnedCount() == 1, "pinnedCount == 1 after unpin");

    // Toggle pin on id2
    ok = mgr.togglePin(id2);
    check(ok, "togglePin(id2) returns true");
    check(mgr.tab(id2)->pinned, "id2 is pinned after toggle");
    ok = mgr.togglePin(id2);
    check(ok, "second togglePin(id2) returns true");
    check(!mgr.tab(id2)->pinned, "id2 is unpinned after second toggle");

    // pin on already-pinned returns false
    mgr.pin(id1);
    bool dup = mgr.pin(id1);
    check(!dup, "pin on already-pinned returns false");
}

// ── 8. State preservation when switching views ────────────────────────────────

static void test_state_preservation() {
    std::cout << "\n--- 8. State preservation across tab switches ---\n";
    slam::SlamTabManager mgr;
    uint32_t id1 = mgr.activeId();
    uint32_t id2 = mgr.openNew();
    uint32_t id3 = mgr.openNew();

    // Set distinct states in each tab
    mgr.tab(id1)->pstate.search_query = "lidar";
    mgr.tab(id1)->pstate.selected_category = 0;
    mgr.tab(id1)->pstate.scroll_y = 10.0f;

    mgr.tab(id2)->pstate.search_query = "ekf";
    mgr.tab(id2)->pstate.selected_category = 3;
    mgr.tab(id2)->pstate.scroll_y = 50.0f;

    mgr.tab(id3)->pstate.search_query = "datahub";
    mgr.tab(id3)->pstate.selected_category = 9;
    mgr.tab(id3)->pstate.scroll_y = 200.0f;

    // Switch to id1 — verify id2 and id3 are unaffected
    mgr.switchTo(id1);
    check(mgr.tab(id1)->pstate.search_query == "lidar", "id1 state: search_query");
    check(mgr.tab(id1)->pstate.selected_category == 0, "id1 state: selected_category");
    check(mgr.tab(id1)->pstate.scroll_y == 10.0f, "id1 state: scroll_y");
    check(mgr.tab(id2)->pstate.search_query == "ekf", "id2 state unaffected");
    check(mgr.tab(id3)->pstate.search_query == "datahub", "id3 state unaffected");

    // Switch to id2, mutate, switch back to id1 — id1 state unchanged
    mgr.switchTo(id2);
    mgr.tab(id2)->pstate.scroll_y = 999.0f;
    mgr.switchTo(id1);
    check(mgr.tab(id1)->pstate.scroll_y == 10.0f,
          "id1 scroll_y unchanged after id2 mutation");

    // updatePresentationState helper
    slam::TabPresentationState ps;
    ps.search_query = "particle";
    ps.selected_category = 7;
    ps.scroll_y = 77.0f;
    bool ok = mgr.updatePresentationState(id3, ps);
    check(ok, "updatePresentationState returns true");
    check(mgr.tab(id3)->pstate.search_query == "particle", "pstate updated: search_query");
    check(mgr.tab(id3)->pstate.selected_category == 7, "pstate updated: selected_category");
    check(mgr.tab(id3)->pstate.scroll_y == 77.0f, "pstate updated: scroll_y");
}

// ── 9. Multiple instances of the same component ───────────────────────────────

static void test_multiple_component_instances() {
    std::cout << "\n--- 9. Multiple instances of same component ---\n";
    slam::SlamTabManager mgr;

    uint32_t ta = mgr.openForComponent("ekf_pose_estimator", "EKF Pose Estimator");
    uint32_t tb = mgr.openForComponent("ekf_pose_estimator", "EKF Pose Estimator");

    check(ta != tb, "two EKF tabs have distinct IDs");
    check(mgr.tabCount() == 3, "3 tabs after opening 2 EKF instances");

    // Configure them differently
    slam::ComponentInstanceConfig cfg_a;
    cfg_a.component_id = "ekf_pose_estimator";
    cfg_a.params["proc_noise_xy"] = "0.01";
    cfg_a.params["proc_noise_th"] = "0.005";
    mgr.recordLaunch(ta, "ekf_pose_estimator", "EKF A", cfg_a);

    slam::ComponentInstanceConfig cfg_b;
    cfg_b.component_id = "ekf_pose_estimator";
    cfg_b.params["proc_noise_xy"] = "0.1";
    cfg_b.params["proc_noise_th"] = "0.05";
    mgr.recordLaunch(tb, "ekf_pose_estimator", "EKF B", cfg_b);

    // Verify independent configs
    check(mgr.tab(ta)->pstate.instance_config.params.at("proc_noise_xy") == "0.01",
          "tab A proc_noise_xy == 0.01");
    check(mgr.tab(tb)->pstate.instance_config.params.at("proc_noise_xy") == "0.1",
          "tab B proc_noise_xy == 0.1");
    check(mgr.tab(ta)->title == "EKF A", "tab A title is EKF A");
    check(mgr.tab(tb)->title == "EKF B", "tab B title is EKF B");
}

// ── 10. Workspace layout save / restore ───────────────────────────────────────

static void test_workspace_layout() {
    std::cout << "\n--- 10. Workspace layout save / restore ---\n";
    slam::SlamTabManager src;

    uint32_t id1 = src.activeId();
    uint32_t id2 = src.openNew();
    uint32_t id3 = src.openForComponent("trajectory_logger", "Trajectory Logger");

    // Configure tab states
    src.tab(id1)->pstate.search_query       = "lidar";
    src.tab(id1)->pstate.selected_category  = 0;
    src.tab(id1)->pstate.scroll_y           = 15.0f;

    src.tab(id2)->pstate.search_query       = "ekf";
    src.tab(id2)->pstate.selected_category  = 3;
    src.tab(id2)->pstate.scroll_y           = 55.5f;
    src.pin(id2);

    slam::ComponentInstanceConfig cfg;
    cfg.component_id       = "trajectory_logger";
    cfg.params["log_hz"]   = "50";
    cfg.params["output_path"] = "/tmp/traj.csv";
    src.recordLaunch(id3, "trajectory_logger", "Trajectory Logger", cfg);

    src.switchTo(id2);  // set id2 as active

    // Capture layout
    slam::WorkspaceLayout layout = src.captureLayout();
    check(layout.tabs.size() == 3, "layout has 3 tabs");
    check(layout.active_tab_id == id2, "layout records id2 as active");

    // Serialise and deserialise in-memory
    std::string serialised = layout.serialise();
    check(!serialised.empty(), "serialised layout is non-empty");
    slam::WorkspaceLayout restored_layout = slam::WorkspaceLayout::deserialise(serialised);
    check(restored_layout.tabs.size() == 3, "restored layout has 3 tabs");
    check(restored_layout.active_tab_id == id2, "restored active_tab_id == id2");

    // Apply to a fresh manager
    slam::SlamTabManager dst;
    dst.applyLayout(restored_layout);

    check(dst.tabCount() == 3, "restored manager has 3 tabs");
    check(dst.activeId() == id2, "restored active id == id2");

    // Find each tab by its original id
    const slam::Tab* r1 = dst.tab(id1);
    const slam::Tab* r2 = dst.tab(id2);
    const slam::Tab* r3 = dst.tab(id3);

    check(r1 != nullptr, "restored tab id1 found");
    check(r2 != nullptr, "restored tab id2 found");
    check(r3 != nullptr, "restored tab id3 found");

    if (r1) {
        check(r1->pstate.search_query == "lidar",
              "r1 search_query restored");
        check(r1->pstate.selected_category == 0,
              "r1 selected_category restored");
        check(r1->pstate.scroll_y == 15.0f,
              "r1 scroll_y restored");
    }
    if (r2) {
        check(r2->pinned, "r2 pinned flag restored");
        check(r2->pstate.search_query == "ekf",
              "r2 search_query restored");
        check(r2->pstate.scroll_y == 55.5f,
              "r2 scroll_y restored");
    }
    if (r3) {
        check(r3->component_id == "trajectory_logger",
              "r3 component_id restored");
        check(r3->pstate.has_launched, "r3 has_launched restored");
        check(r3->pstate.instance_config.params.count("log_hz") &&
              r3->pstate.instance_config.params.at("log_hz") == "50",
              "r3 param log_hz restored");
        check(r3->pstate.instance_config.params.count("output_path") &&
              r3->pstate.instance_config.params.at("output_path") == "/tmp/traj.csv",
              "r3 param output_path restored");
    }

    // Visual order is preserved
    std::vector<uint32_t> src_order = src.order();
    std::vector<uint32_t> dst_order = dst.order();
    check(src_order.size() == dst_order.size(), "order size preserved");
    bool order_match = true;
    for (size_t i = 0; i < src_order.size(); ++i)
        if (src_order[i] != dst_order[i]) { order_match = false; break; }
    check(order_match, "visual tab order preserved after restore");
}

// ── 11. Persistent IDs — no ID reuse ─────────────────────────────────────────

static void test_no_id_reuse() {
    std::cout << "\n--- 11. Persistent IDs — no reuse within session ---\n";
    slam::SlamTabManager mgr;
    std::unordered_set<uint32_t> seen;

    for (int i = 0; i < 20; ++i) {
        uint32_t id = mgr.openNew();
        check(seen.find(id) == seen.end(), "new tab id not reused");
        seen.insert(id);
    }
    // Close half and open more — no reuse
    auto order_copy = mgr.order();
    for (size_t i = 0; i < order_copy.size() / 2; ++i)
        mgr.close(order_copy[i]);

    for (int i = 0; i < 10; ++i) {
        uint32_t id = mgr.openNew();
        check(seen.find(id) == seen.end(), "reopened-slot id not reused");
        seen.insert(id);
    }
}

// ── 12. Layout file round-trip ────────────────────────────────────────────────

static void test_layout_file_roundtrip() {
    std::cout << "\n--- 12. WorkspaceLayout file round-trip ---\n";
    slam::SlamTabManager src;
    src.openNew();
    src.tab(src.activeId())->pstate.search_query = "roundtrip_test";

    const std::string path = "/tmp/test_slam_tabs_layout.txt";
    bool saved = src.saveLayout(path);
    check(saved, "saveLayout succeeds");

    slam::SlamTabManager dst;
    bool loaded = dst.loadLayout(path);
    check(loaded, "loadLayout succeeds");
    check(dst.tabCount() == src.tabCount(), "tab count matches after file round-trip");
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== test_slam_tabs ===\n";

    test_open_new_tab();
    test_close_tabs();
    test_switch_tabs();
    test_reorder_tabs();
    test_duplicate_tabs();
    test_reopen_closed_tabs();
    test_pin_unpin();
    test_state_preservation();
    test_multiple_component_instances();
    test_workspace_layout();
    test_no_id_reuse();
    test_layout_file_roundtrip();

    std::cout << "\n=== Results: "
              << g_pass << " passed, " << g_fail << " failed ===\n";
    return g_fail > 0 ? 1 : 0;
}
