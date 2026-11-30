// test_slam_split_views.cpp — Headless tests for the SLAM split-view workspace.
//
// Assignment 003.07 — Independent Research Split Views
//
// Validates:
//   1.  Single-pane layout (default state).
//   2.  Switching to vertical and horizontal split layouts.
//   3.  Adjustable divider position (clamping, storage).
//   4.  Moving tabs between panes (view state transferred; sim state untouched).
//   5.  Independent scrolling per pane.
//   6.  Independent zooming per pane (zoom in/out/reset).
//   7.  Independent tab-level selections (each pane has its own active tab).
//   8.  Optional synchronised object selection.
//   9.  Temporarily maximising one pane and restoring the previous split.
//  10.  Saving and restoring split configurations (SplitViewConfig round-trip).
//  11.  Active-pane focus routing: KeyboardShortcutManager is wired to the
//       focused pane and tab-lifecycle actions do not affect the other pane.
//  12.  Switching, moving, and closing tabs across panes does not alter the
//       tab strip of the other pane (simulation-isolation structural check).
//  13.  Pane visibility helpers (isPaneVisible, singleVisiblePane).
//  14.  SplitViewConfig serialise/deserialise round-trip (file and in-memory).
//
// No GL/GLUT/Eigen dependency — pure C++17.
//
#include <cassert>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
#include <cmath>

#include "slam/SlamSplitView.hpp"
#include "slam/KeyboardShortcutManager.hpp"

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

static bool approx(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

// ── 1. Single-pane default state ──────────────────────────────────────────────

static void test_single_pane_default() {
    std::cout << "\n--- 1. Single-pane default state ---\n";
    slam::SplitViewManager sv;
    check(sv.layout() == slam::SplitLayout::Single,
          "default layout is Single");
    check(!sv.isSplit(),
          "isSplit() is false for Single layout");
    check(sv.activePaneIndex() == 0,
          "default active pane is 0");
    check(sv.pane(0).tabCount() == 1,
          "pane 0 starts with one tab");
    check(sv.pane(1).tabCount() == 1,
          "pane 1 also has one initial tab (hidden)");
    check(sv.isPaneVisible(0),
          "pane 0 is visible in Single layout");
    check(!sv.isPaneVisible(1),
          "pane 1 is not visible in Single layout");
    check(sv.singleVisiblePane() == 0,
          "singleVisiblePane() == 0 in Single layout");
}

// ── 2. Layout switching ───────────────────────────────────────────────────────

static void test_layout_switching() {
    std::cout << "\n--- 2. Layout switching ---\n";
    slam::SplitViewManager sv;

    sv.setSplit(slam::SplitLayout::Vertical);
    check(sv.layout() == slam::SplitLayout::Vertical,
          "layout becomes Vertical after setSplit(Vertical)");
    check(sv.isSplit(), "isSplit() is true for Vertical");
    check(sv.isPaneVisible(0), "pane 0 visible in Vertical");
    check(sv.isPaneVisible(1), "pane 1 visible in Vertical");
    check(sv.singleVisiblePane() == slam::kNoPaneIndex,
          "singleVisiblePane() == kNoPaneIndex when split");

    sv.setSplit(slam::SplitLayout::Horizontal);
    check(sv.layout() == slam::SplitLayout::Horizontal,
          "layout becomes Horizontal after setSplit(Horizontal)");

    sv.setSingle();
    check(sv.layout() == slam::SplitLayout::Single,
          "layout returns to Single after setSingle()");
    check(!sv.isSplit(), "isSplit() is false after setSingle()");
    check(sv.activePaneIndex() == 0,
          "active pane is 0 after collapsing to Single");
}

// ── 3. Divider position ───────────────────────────────────────────────────────

static void test_divider_position() {
    std::cout << "\n--- 3. Divider position ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical, 0.3f);
    check(approx(sv.dividerRatio(), 0.3f),
          "dividerRatio stores supplied value 0.3");

    sv.setDividerRatio(0.75f);
    check(approx(sv.dividerRatio(), 0.75f),
          "setDividerRatio updates to 0.75");

    // Clamping
    sv.setDividerRatio(0.0f);
    check(approx(sv.dividerRatio(), 0.1f),
          "dividerRatio clamped to 0.1 when set to 0.0");

    sv.setDividerRatio(1.0f);
    check(approx(sv.dividerRatio(), 0.9f),
          "dividerRatio clamped to 0.9 when set to 1.0");

    sv.setDividerRatio(-0.5f);
    check(approx(sv.dividerRatio(), 0.1f),
          "dividerRatio clamped to 0.1 for negative input");
}

// ── 4. Moving tabs between panes ─────────────────────────────────────────────

static void test_move_tab_between_panes() {
    std::cout << "\n--- 4. Moving tabs between panes ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Open an extra tab in pane 0
    uint32_t tab_a = sv.pane(0).openForComponent("ekf_pose_estimator", "EKF Pose");
    check(sv.pane(0).tabCount() == 2,
          "pane 0 has 2 tabs after openForComponent");
    int pane1_initial_count = sv.pane(1).tabCount();

    // Move the new tab to pane 1
    uint32_t new_id = sv.moveTabToOtherPane(0, tab_a);
    check(new_id != slam::kInvalidTabId,
          "moveTabToOtherPane returns valid id");
    check(sv.pane(0).tabCount() == 1,
          "pane 0 has 1 tab after move");
    check(sv.pane(1).tabCount() == pane1_initial_count + 1,
          "pane 1 gained one tab from the move");

    // Check the presentation state was transferred
    const slam::Tab* moved = sv.pane(1).tab(new_id);
    check(moved != nullptr,
          "moved tab exists in pane 1");
    if (moved) {
        check(moved->component_id == "ekf_pose_estimator",
              "moved tab carries correct component_id");
        check(moved->title == "EKF Pose",
              "moved tab carries correct title");
        check(!moved->pinned,
              "moved tab is unpinned");
    }

    // Active pane should be pane 1 after the move
    check(sv.activePaneIndex() == 1,
          "focus moves to destination pane after moveTabToOtherPane");

    // Moving fails in Single layout
    sv.setSingle();
    uint32_t bad_id = sv.moveTabToOtherPane(0, sv.pane(0).activeId());
    check(bad_id == slam::kInvalidTabId,
          "moveTabToOtherPane returns kInvalidTabId in Single layout");
}

// ── 5. Independent scrolling ─────────────────────────────────────────────────

static void test_independent_scrolling() {
    std::cout << "\n--- 5. Independent scrolling ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    sv.setScroll(0, 100.0f, 200.0f);
    sv.setScroll(1,  50.0f,  75.0f);

    check(approx(sv.presentation(0).scroll_x, 100.0f),
          "pane 0 scroll_x == 100");
    check(approx(sv.presentation(0).scroll_y, 200.0f),
          "pane 0 scroll_y == 200");
    check(approx(sv.presentation(1).scroll_x,  50.0f),
          "pane 1 scroll_x == 50");
    check(approx(sv.presentation(1).scroll_y,  75.0f),
          "pane 1 scroll_y == 75");

    // Scroll in one pane must not affect the other
    sv.setScroll(0, 999.0f, 999.0f);
    check(approx(sv.presentation(1).scroll_x, 50.0f),
          "pane 1 scroll_x unchanged after pane 0 scroll update");
}

// ── 6. Independent zooming ───────────────────────────────────────────────────

static void test_independent_zooming() {
    std::cout << "\n--- 6. Independent zooming ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Both start at 1.0
    check(approx(sv.presentation(0).zoom, 1.0f), "pane 0 initial zoom == 1.0");
    check(approx(sv.presentation(1).zoom, 1.0f), "pane 1 initial zoom == 1.0");

    sv.zoomIn(0);
    float z0_after_in = sv.presentation(0).zoom;
    check(z0_after_in > 1.0f,
          "pane 0 zoom increases after zoomIn");
    check(approx(sv.presentation(1).zoom, 1.0f),
          "pane 1 zoom unchanged after pane 0 zoomIn");

    sv.zoomOut(1);
    float z1_after_out = sv.presentation(1).zoom;
    check(z1_after_out < 1.0f,
          "pane 1 zoom decreases after zoomOut");
    check(approx(sv.presentation(0).zoom, z0_after_in),
          "pane 0 zoom unchanged after pane 1 zoomOut");

    sv.resetZoom(0);
    check(approx(sv.presentation(0).zoom, 1.0f),
          "pane 0 zoom resets to 1.0 after resetZoom");
    check(z1_after_out < 1.0f,
          "pane 1 zoom still different after pane 0 reset");

    // Clamp min
    for (int i = 0; i < 100; ++i) sv.zoomOut(1);
    check(sv.presentation(1).zoom >= slam::PanePresentation::kZoomMin,
          "pane 1 zoom never goes below kZoomMin");

    // Clamp max
    for (int i = 0; i < 200; ++i) sv.zoomIn(0);
    check(sv.presentation(0).zoom <= slam::PanePresentation::kZoomMax,
          "pane 0 zoom never exceeds kZoomMax");
}

// ── 7. Independent tab-level selections ──────────────────────────────────────

static void test_independent_tab_selections() {
    std::cout << "\n--- 7. Independent tab-level selections ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Open two more tabs in pane 0
    uint32_t t1 = sv.pane(0).openNew();
    uint32_t t2 = sv.pane(0).openNew();
    sv.pane(0).switchTo(t1);
    check(sv.pane(0).activeId() == t1, "pane 0 active tab is t1");

    // Pane 1 still has its own independent active tab
    uint32_t p1_active = sv.pane(1).activeId();
    check(p1_active != slam::kInvalidTabId, "pane 1 has its own active tab");
    check(p1_active != t1,                 "pane 1 active tab differs from pane 0");

    // Switching in pane 0 does not affect pane 1
    sv.pane(0).switchTo(t2);
    check(sv.pane(1).activeId() == p1_active,
          "pane 1 active tab unchanged after pane 0 switch");
}

// ── 8. Synchronized object selection ─────────────────────────────────────────

static void test_synced_object_selection() {
    std::cout << "\n--- 8. Synchronized object selection ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Off by default
    check(!sv.syncSelectionEnabled(),
          "sync selection is off by default");

    // Without sync: each pane selects independently
    sv.selectObject(0, "landmark_42");
    sv.selectObject(1, "landmark_99");
    check(sv.presentation(0).selected_object_id == "landmark_42",
          "pane 0 selects landmark_42");
    check(sv.presentation(1).selected_object_id == "landmark_99",
          "pane 1 selects landmark_99 independently");

    // Enable sync
    sv.setSyncSelection(true);
    check(sv.syncSelectionEnabled(), "sync selection is now enabled");

    sv.selectObject(0, "landmark_01");
    check(sv.presentation(0).selected_object_id == "landmark_01",
          "pane 0 selected landmark_01");
    check(sv.presentation(1).selected_object_id == "landmark_01",
          "pane 1 also shows landmark_01 (synced)");

    sv.selectObject(1, "landmark_02");
    check(sv.presentation(1).selected_object_id == "landmark_02",
          "pane 1 selected landmark_02");
    check(sv.presentation(0).selected_object_id == "landmark_02",
          "pane 0 also shows landmark_02 (synced from pane 1)");

    // Scroll remains independent even when selection is synced
    sv.setScroll(0, 10.0f, 20.0f);
    sv.setScroll(1, 30.0f, 40.0f);
    sv.selectObject(0, "landmark_03");
    check(approx(sv.presentation(1).scroll_x, 30.0f),
          "pane 1 scroll_x not changed by synced selection");

    // Disable sync and clear
    sv.setSyncSelection(false);
    sv.clearSelection(0);
    check(sv.presentation(0).selected_object_id.empty(),
          "pane 0 selection cleared");
    check(sv.presentation(1).selected_object_id == "landmark_03",
          "pane 1 selection unchanged after clearing pane 0 without sync");
}

// ── 9. Maximize and restore ───────────────────────────────────────────────────

static void test_maximize_restore() {
    std::cout << "\n--- 9. Maximize and restore ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical, 0.4f);

    check(!sv.isMaximized(), "not maximized initially");
    check(sv.maximizedPane() == slam::kNoPaneIndex,
          "maximizedPane() == kNoPaneIndex initially");

    // Maximize pane 1
    bool ok = sv.maximizePane(1);
    check(ok, "maximizePane(1) succeeds in Vertical layout");
    check(sv.isMaximized(), "isMaximized() is true after maximize");
    check(sv.maximizedPane() == 1, "maximizedPane() == 1");
    check(!sv.isPaneVisible(0), "pane 0 not visible when pane 1 is maximized");
    check(sv.isPaneVisible(1),  "pane 1 is visible when maximized");
    check(sv.singleVisiblePane() == 1,
          "singleVisiblePane() == 1 when pane 1 is maximized");
    check(sv.activePaneIndex() == 1,
          "active pane set to maximized pane");

    // Can't maximize again while already maximized
    bool ok2 = sv.maximizePane(0);
    check(!ok2, "can't maximize again while one pane is already maximized");

    // Restore
    bool res = sv.restoreMaximized();
    check(res, "restoreMaximized() succeeds");
    check(!sv.isMaximized(), "not maximized after restore");
    check(sv.layout() == slam::SplitLayout::Vertical,
          "layout restored to Vertical");
    check(approx(sv.dividerRatio(), 0.4f),
          "dividerRatio restored to 0.4");
    check(sv.isPaneVisible(0), "pane 0 visible after restore");
    check(sv.isPaneVisible(1), "pane 1 visible after restore");

    // Restore on non-maximized is a no-op
    bool bad = sv.restoreMaximized();
    check(!bad, "restoreMaximized() returns false when not maximized");

    // Maximize in Single layout is not allowed
    sv.setSingle();
    bool bad2 = sv.maximizePane(0);
    check(!bad2, "maximizePane in Single layout returns false");
}

// ── 10. Config save / restore ─────────────────────────────────────────────────

static void test_config_save_restore() {
    std::cout << "\n--- 10. Config save / restore ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Horizontal, 0.6f);
    sv.setActivePaneIndex(1);
    sv.setSyncSelection(true);
    sv.setScroll(0, 11.0f, 22.0f);
    sv.setScroll(1, 33.0f, 44.0f);
    sv.zoomIn(0);
    sv.zoomOut(1);
    sv.selectObject(0, "robot_A");

    // Add a tab with a component in pane 0
    uint32_t t0 = sv.pane(0).openForComponent("lidar_2d_sim", "2-D LiDAR");
    sv.pane(0).recordLaunch(t0, "lidar_2d_sim", "2-D LiDAR", {});

    // Capture and restore into a fresh manager
    slam::SplitViewConfig cfg = sv.captureConfig();

    slam::SplitViewManager sv2;
    sv2.applyConfig(cfg);

    check(sv2.layout() == slam::SplitLayout::Horizontal,
          "layout restored: Horizontal");
    check(approx(sv2.dividerRatio(), 0.6f),
          "dividerRatio restored: 0.6");
    check(sv2.activePaneIndex() == 1,
          "active pane restored: 1");
    check(sv2.syncSelectionEnabled(),
          "sync_selection restored: true");
    check(approx(sv2.presentation(0).scroll_x, 11.0f),
          "pane 0 scroll_x restored");
    check(approx(sv2.presentation(0).scroll_y, 22.0f),
          "pane 0 scroll_y restored");
    check(approx(sv2.presentation(1).scroll_x, 33.0f),
          "pane 1 scroll_x restored");
    check(sv2.presentation(0).selected_object_id == "robot_A",
          "pane 0 selected_object_id restored");

    // Check that the pane 0 tab with the component was restored
    bool found_lidar = false;
    for (uint32_t id : sv2.pane(0).order()) {
        const slam::Tab* tab = sv2.pane(0).tab(id);
        if (tab && tab->component_id == "lidar_2d_sim") { found_lidar = true; break; }
    }
    check(found_lidar, "lidar_2d_sim tab restored in pane 0");

    // Zoom values round-trip
    check(approx(sv2.presentation(0).zoom, sv.presentation(0).zoom),
          "pane 0 zoom restored");
}

// ── 11. Shortcut manager wiring to active pane ────────────────────────────────

static void test_shortcut_active_pane() {
    std::cout << "\n--- 11. Shortcut manager wired to active pane ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Wire shortcut manager to pane 0 (active)
    slam::KeyboardShortcutManager ksm0(sv.pane(0), slam::defaultBindings());
    slam::WorkspaceCapabilities caps{};

    // Ctrl+T opens a new tab in pane 0
    slam::KeyChord ctrl_t{slam::MOD_CTRL, slam::Key::KeyT};
    int pane0_before = sv.pane(0).tabCount();
    int pane1_before = sv.pane(1).tabCount();
    auto res = sv.dispatchShortcut(ksm0, ctrl_t, caps);
    check(res.status == slam::DispatchStatus::Handled,
          "Ctrl+T dispatched via active pane's shortcut manager");
    check(sv.pane(0).tabCount() == pane0_before + 1,
          "pane 0 gained one tab from Ctrl+T");
    check(sv.pane(1).tabCount() == pane1_before,
          "pane 1 tab count unchanged after Ctrl+T on pane 0");

    // Switch focus to pane 1
    sv.setActivePaneIndex(1);
    check(sv.activePaneIndex() == 1, "focus switched to pane 1");
    check(&sv.activeTabManager() == &sv.pane(1),
          "activeTabManager() returns pane 1 reference");

    // Wire a separate shortcut manager to pane 1
    slam::KeyboardShortcutManager ksm1(sv.pane(1), slam::defaultBindings());
    int pane0_mid = sv.pane(0).tabCount();
    int pane1_mid = sv.pane(1).tabCount();

    auto res2 = sv.dispatchShortcut(ksm1, ctrl_t, caps);
    check(res2.status == slam::DispatchStatus::Handled,
          "Ctrl+T dispatched via pane 1's shortcut manager");
    check(sv.pane(1).tabCount() == pane1_mid + 1,
          "pane 1 gained one tab from Ctrl+T");
    check(sv.pane(0).tabCount() == pane0_mid,
          "pane 0 tab count unchanged after Ctrl+T on pane 1");
}

// ── 12. Cross-pane isolation for switch / move / close ────────────────────────

static void test_cross_pane_isolation() {
    std::cout << "\n--- 12. Cross-pane isolation ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Vertical);

    // Build up pane 0 with several tabs
    uint32_t ta = sv.pane(0).openForComponent("ekf_pose_estimator", "EKF");
    uint32_t tb = sv.pane(0).openForComponent("trajectory_logger",   "Traj");
    int p0_tabs = sv.pane(0).tabCount();
    int p1_tabs = sv.pane(1).tabCount();

    // Switch in pane 0
    sv.pane(0).switchTo(ta);
    check(sv.pane(1).tabCount() == p1_tabs,
          "pane 1 tab count unchanged after switch in pane 0");

    // Reorder in pane 0
    sv.pane(0).reorder(0, 1);
    check(sv.pane(1).tabCount() == p1_tabs,
          "pane 1 tab count unchanged after reorder in pane 0");

    // Close a tab in pane 0
    sv.pane(0).close(tb);
    check(sv.pane(0).tabCount() == p0_tabs - 1,
          "pane 0 lost one tab after close");
    check(sv.pane(1).tabCount() == p1_tabs,
          "pane 1 tab count still unchanged after close in pane 0");

    // IDs in pane 1 must all still be reachable
    for (uint32_t id : sv.pane(1).order()) {
        check(sv.pane(1).tab(id) != nullptr,
              (std::string("pane 1 tab still reachable: id=") +
               std::to_string(id)).c_str());
    }

    // The two tab managers must be distinct objects
    check(&sv.pane(0) != &sv.pane(1),
          "pane 0 and pane 1 are distinct SlamTabManager instances");
}

// ── 13. Pane visibility helpers ───────────────────────────────────────────────

static void test_pane_visibility() {
    std::cout << "\n--- 13. Pane visibility helpers ---\n";
    slam::SplitViewManager sv;

    // Single
    check(sv.isPaneVisible(0),  "pane 0 visible in Single");
    check(!sv.isPaneVisible(1), "pane 1 hidden in Single");
    check(sv.singleVisiblePane() == 0, "singleVisiblePane==0 in Single");

    // Vertical split
    sv.setSplit(slam::SplitLayout::Vertical);
    check(sv.isPaneVisible(0), "pane 0 visible in Vertical");
    check(sv.isPaneVisible(1), "pane 1 visible in Vertical");
    check(sv.singleVisiblePane() == slam::kNoPaneIndex,
          "singleVisiblePane==kNoPaneIndex in Vertical");

    // Maximize pane 0
    sv.maximizePane(0);
    check(sv.isPaneVisible(0),  "pane 0 visible when it is maximized");
    check(!sv.isPaneVisible(1), "pane 1 hidden when pane 0 is maximized");
    check(sv.singleVisiblePane() == 0, "singleVisiblePane==0 when pane 0 maximized");

    sv.restoreMaximized();

    // Maximize pane 1
    sv.maximizePane(1);
    check(!sv.isPaneVisible(0), "pane 0 hidden when pane 1 is maximized");
    check(sv.isPaneVisible(1),  "pane 1 visible when it is maximized");
    check(sv.singleVisiblePane() == 1, "singleVisiblePane==1 when pane 1 maximized");

    sv.restoreMaximized();

    // Out-of-range index
    check(!sv.isPaneVisible(-1), "isPaneVisible(-1) == false");
    check(!sv.isPaneVisible(2),  "isPaneVisible(2) == false");
}

// ── 14. SplitViewConfig serialise/deserialise round-trip ──────────────────────

static void test_config_serialise_roundtrip() {
    std::cout << "\n--- 14. SplitViewConfig serialise/deserialise round-trip ---\n";
    slam::SplitViewManager sv;
    sv.setSplit(slam::SplitLayout::Horizontal, 0.35f);
    sv.setSyncSelection(true);
    sv.setScroll(0, 7.0f,  14.0f);
    sv.setScroll(1, 21.0f, 28.0f);
    sv.zoomIn(0); sv.zoomIn(0);  // zoom pane 0 up by 2 steps
    sv.selectObject(0, "node_7");
    sv.selectObject(1, "node_8");

    // Pane 1: add a tab so the layout is non-trivial
    sv.pane(1).openForComponent("nees_evaluator", "NEES");
    sv.setActivePaneIndex(1);

    // Round-trip through serialise/deserialise
    slam::SplitViewConfig cfg = sv.captureConfig();
    std::string text = cfg.serialise();
    slam::SplitViewConfig cfg2 = slam::SplitViewConfig::deserialise(text);

    check(cfg2.layout == slam::SplitLayout::Horizontal,
          "layout round-trips: Horizontal");
    check(approx(cfg2.divider_ratio, 0.35f),
          "divider_ratio round-trips: 0.35");
    check(cfg2.active_pane == 1,
          "active_pane round-trips: 1");
    check(cfg2.sync_selection == true,
          "sync_selection round-trips: true");
    check(approx(cfg2.pane0_presentation.scroll_x, 7.0f),
          "pane0 scroll_x round-trips");
    check(approx(cfg2.pane0_presentation.scroll_y, 14.0f),
          "pane0 scroll_y round-trips");
    check(approx(cfg2.pane1_presentation.scroll_x, 21.0f),
          "pane1 scroll_x round-trips");
    check(approx(cfg2.pane1_presentation.scroll_y, 28.0f),
          "pane1 scroll_y round-trips");
    // With sync enabled, selectObject(1,"node_8") propagated to pane 0 as well,
    // so both panes end up with "node_8" before capture.
    check(cfg2.pane0_presentation.selected_object_id == "node_8",
          "pane0 selected_object_id round-trips (synced to node_8)");
    check(cfg2.pane1_presentation.selected_object_id == "node_8",
          "pane1 selected_object_id round-trips");

    // Verify pane 1's extra tab appears in the layout
    bool found_nees = false;
    for (const auto& lt : cfg2.pane1_layout.tabs) {
        if (lt.component_id == "nees_evaluator") { found_nees = true; break; }
    }
    check(found_nees, "pane1 layout contains nees_evaluator tab after round-trip");

    // Apply deserialized config to a fresh manager and verify
    slam::SplitViewManager sv3;
    sv3.applyConfig(cfg2);
    check(sv3.layout() == slam::SplitLayout::Horizontal,
          "applyConfig: layout is Horizontal");
    check(approx(sv3.dividerRatio(), 0.35f),
          "applyConfig: dividerRatio is 0.35");
    check(sv3.activePaneIndex() == 1,
          "applyConfig: active pane is 1");

    // File round-trip
    const std::string tmp_path = "/tmp/test_split_config.txt";
    bool saved = sv.saveConfig(tmp_path);
    check(saved, "saveConfig writes file successfully");
    if (saved) {
        slam::SplitViewManager sv4;
        sv4.loadConfig(tmp_path);
        check(sv4.layout() == slam::SplitLayout::Horizontal,
              "loadConfig restores layout: Horizontal");
        check(approx(sv4.dividerRatio(), 0.35f),
              "loadConfig restores dividerRatio: 0.35");
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== test_slam_split_views ===\n";

    test_single_pane_default();
    test_layout_switching();
    test_divider_position();
    test_move_tab_between_panes();
    test_independent_scrolling();
    test_independent_zooming();
    test_independent_tab_selections();
    test_synced_object_selection();
    test_maximize_restore();
    test_config_save_restore();
    test_shortcut_active_pane();
    test_cross_pane_isolation();
    test_pane_visibility();
    test_config_serialise_roundtrip();

    std::cout << "\n=== Results: "
              << g_pass << " passed, " << g_fail << " failed ===\n";
    return g_fail > 0 ? 1 : 0;
}
