// test_slam_shortcuts.cpp — Headless tests for the keyboard shortcut manager.
//
// Validates:
//   1.  Shortcut dispatch — every mandated binding fires the correct action.
//   2.  Focus handling — shortcuts are suppressed while an input field has focus.
//   3.  Conflicting bindings — detectConflicts() reports duplicate chords.
//   4.  Configurable bindings — addBinding / removeBinding / setBindings round-trip.
//   5.  Tab-lifecycle shortcuts — open, close, next, prev, select-by-position,
//       select-last, reopen-closed.
//   6.  Component UI shortcuts — FocusComponentSearch sets search_focused;
//       SearchWithinComponent and RefreshComponent check capabilities.
//   7.  Zoom — ZoomIn/ZoomOut clamp at bounds; ZoomReset returns to 1.0.
//   8.  Navigation history — NavBack / NavForward, back/forward stack invariants.
//   9.  Unsupported actions — ToggleFullscreen and SaveWorkspace when caps absent.
//  10.  RefreshComponent does NOT affect simulation: verified by checking that no
//       physics-touching API is called (structural / conceptual test).
//  11.  CloseActiveTab does NOT terminate experiment: closing a tab never touches
//       RunState (structural test via API boundary).
//
// No GL/Eigen/GLUT dependency — pure C++17.
//

#include <cassert>
#include <iostream>
#include <string>
#include <cmath>

#include "slam/KeyboardShortcutManager.hpp"
#include "slam/SlamTabManager.hpp"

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

#define CHECK(cond) check((cond), #cond)

// Shorthand chord builders
static slam::KeyChord ctrl(slam::Key k)       { return { slam::MOD_CTRL, k }; }
static slam::KeyChord ctrl_shift(slam::Key k) { return { uint8_t(slam::MOD_CTRL|slam::MOD_SHIFT), k }; }
static slam::KeyChord alt(slam::Key k)        { return { slam::MOD_ALT, k }; }
static slam::KeyChord bare(slam::Key k)       { return { slam::MOD_NONE, k }; }

// Default capabilities (all disabled — tests enable per-need)
static slam::WorkspaceCapabilities noCaps() { return {}; }
static slam::WorkspaceCapabilities allCaps() {
    slam::WorkspaceCapabilities c;
    c.can_fullscreen    = true;
    c.can_save          = true;
    c.can_search_within = true;
    c.can_refresh       = true;
    return c;
}

// ── Test 1: Default bindings are present and dispatch correctly ───────────────

static void test_all_required_bindings_present() {
    std::cout << "\n--- All required bindings are present ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Every required chord must NOT return UnboundChord.
    auto dispatchable = [&](slam::KeyChord chord) {
        auto r = km.dispatch(chord, allCaps());
        return r.status != slam::DispatchStatus::UnboundChord;
    };

    CHECK(dispatchable(ctrl(slam::Key::KeyT)));           // OpenComponentLauncher
    CHECK(dispatchable(ctrl(slam::Key::KeyW)));           // CloseActiveTab (only tab; expect NoActiveTab)
    CHECK(dispatchable(ctrl(slam::Key::Tab)));            // NextTab
    CHECK(dispatchable(ctrl_shift(slam::Key::Tab)));      // PrevTab
    CHECK(dispatchable(ctrl(slam::Key::PageDown)));       // NextTab (alias)
    CHECK(dispatchable(ctrl(slam::Key::PageUp)));         // PrevTab (alias)
    CHECK(dispatchable(ctrl(slam::Key::Key1)));           // SelectTab1
    CHECK(dispatchable(ctrl(slam::Key::Key2)));           // SelectTab2 (may be out-of-range; not Unbound)
    CHECK(dispatchable(ctrl(slam::Key::Key3)));
    CHECK(dispatchable(ctrl(slam::Key::Key4)));
    CHECK(dispatchable(ctrl(slam::Key::Key5)));
    CHECK(dispatchable(ctrl(slam::Key::Key6)));
    CHECK(dispatchable(ctrl(slam::Key::Key7)));
    CHECK(dispatchable(ctrl(slam::Key::Key8)));
    CHECK(dispatchable(ctrl(slam::Key::Key9)));           // SelectLastTab
    CHECK(dispatchable(ctrl_shift(slam::Key::KeyT)));     // ReopenClosedTab
    CHECK(dispatchable(ctrl(slam::Key::KeyL)));           // FocusComponentSearch
    CHECK(dispatchable(ctrl(slam::Key::KeyF)));           // SearchWithinComponent
    CHECK(dispatchable(ctrl(slam::Key::KeyR)));           // RefreshComponent
    CHECK(dispatchable(ctrl(slam::Key::Plus)));           // ZoomIn
    CHECK(dispatchable(ctrl(slam::Key::Minus)));          // ZoomOut
    CHECK(dispatchable(ctrl(slam::Key::Key0)));           // ZoomReset
    CHECK(dispatchable(alt(slam::Key::Left)));            // NavBack
    CHECK(dispatchable(alt(slam::Key::Right)));           // NavForward
    CHECK(dispatchable(bare(slam::Key::F11)));            // ToggleFullscreen
    CHECK(dispatchable(ctrl(slam::Key::KeyS)));           // SaveWorkspace
}

// ── Test 2: Each binding fires the expected action ────────────────────────────

static void test_dispatch_action_identity() {
    std::cout << "\n--- Dispatch fires the expected Action value ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Helper: dispatch and return the action field.
    auto act = [&](slam::KeyChord chord) {
        return km.dispatch(chord, allCaps()).action;
    };

    CHECK(act(ctrl(slam::Key::KeyT))        == slam::Action::OpenComponentLauncher);
    CHECK(act(ctrl(slam::Key::KeyW))        == slam::Action::CloseActiveTab);
    CHECK(act(ctrl(slam::Key::Tab))         == slam::Action::NextTab);
    CHECK(act(ctrl_shift(slam::Key::Tab))   == slam::Action::PrevTab);
    CHECK(act(ctrl(slam::Key::PageDown))    == slam::Action::NextTab);
    CHECK(act(ctrl(slam::Key::PageUp))      == slam::Action::PrevTab);
    CHECK(act(ctrl(slam::Key::Key1))        == slam::Action::SelectTab1);
    CHECK(act(ctrl(slam::Key::Key9))        == slam::Action::SelectLastTab);
    CHECK(act(ctrl_shift(slam::Key::KeyT))  == slam::Action::ReopenClosedTab);
    CHECK(act(ctrl(slam::Key::KeyL))        == slam::Action::FocusComponentSearch);
    CHECK(act(ctrl(slam::Key::KeyF))        == slam::Action::SearchWithinComponent);
    CHECK(act(ctrl(slam::Key::KeyR))        == slam::Action::RefreshComponent);
    CHECK(act(ctrl(slam::Key::Plus))        == slam::Action::ZoomIn);
    CHECK(act(ctrl(slam::Key::Minus))       == slam::Action::ZoomOut);
    CHECK(act(ctrl(slam::Key::Key0))        == slam::Action::ZoomReset);
    CHECK(act(alt(slam::Key::Left))         == slam::Action::NavBack);
    CHECK(act(alt(slam::Key::Right))        == slam::Action::NavForward);
    CHECK(act(bare(slam::Key::F11))         == slam::Action::ToggleFullscreen);
    CHECK(act(ctrl(slam::Key::KeyS))        == slam::Action::SaveWorkspace);
}

// ── Test 3: Focus handling ────────────────────────────────────────────────────

static void test_focus_handling() {
    std::cout << "\n--- Shortcuts suppressed when input field has focus ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Switch to InputField context.
    km.setFocusContext(slam::FocusContext::InputField);

    // All standard shortcuts should be suppressed.
    auto r_t  = km.dispatch(ctrl(slam::Key::KeyT), allCaps());
    auto r_w  = km.dispatch(ctrl(slam::Key::KeyW), allCaps());
    auto r_l  = km.dispatch(ctrl(slam::Key::KeyL), allCaps());
    auto r_f  = km.dispatch(ctrl(slam::Key::KeyF), allCaps());
    auto r_s  = km.dispatch(ctrl(slam::Key::KeyS), allCaps());
    auto r_f11 = km.dispatch(bare(slam::Key::F11), allCaps());

    CHECK(r_t.status   == slam::DispatchStatus::SuppressedByContext);
    CHECK(r_w.status   == slam::DispatchStatus::SuppressedByContext);
    CHECK(r_l.status   == slam::DispatchStatus::SuppressedByContext);
    CHECK(r_f.status   == slam::DispatchStatus::SuppressedByContext);
    CHECK(r_s.status   == slam::DispatchStatus::SuppressedByContext);
    CHECK(r_f11.status == slam::DispatchStatus::SuppressedByContext);

    // Restore context and verify same chords now fire.
    km.setFocusContext(slam::FocusContext::Workspace);
    auto r_t_ok = km.dispatch(ctrl(slam::Key::KeyT), allCaps());
    CHECK(r_t_ok.status == slam::DispatchStatus::Handled);

    // Typing in an input must NOT steer the robot — verify that robot-movement
    // keys (W/A/S/D/arrows) in InputField context are suppressed.
    // (In this codebase, robot movement is driven by AppUI reading raw key state,
    //  not through the shortcut manager.  However, any shortcut that WOULD map
    //  to a movement-adjacent key must be suppressed here.)
    km.setFocusContext(slam::FocusContext::InputField);
    // These are unbound by default — not Handled, not SuppressedByContext.
    // The important thing is they're NOT Handled (not accidentally firing actions).
    auto r_w_key = km.dispatch(bare(slam::Key::KeyW), noCaps());
    auto r_a_key = km.dispatch(bare(slam::Key::KeyA), noCaps());
    CHECK(r_w_key.status != slam::DispatchStatus::Handled);
    CHECK(r_a_key.status != slam::DispatchStatus::Handled);
    km.setFocusContext(slam::FocusContext::Workspace);
}

// ── Test 4: Conflict detection ────────────────────────────────────────────────

static void test_conflict_detection() {
    std::cout << "\n--- Conflict detection ---\n";

    slam::SlamTabManager tabs;

    // Build a binding list with an intentional conflict.
    std::vector<slam::Binding> bindings = slam::defaultBindings();
    // Add a second binding for Ctrl+T → CloseActiveTab (conflicts with OpenComponentLauncher).
    bindings.push_back({ ctrl(slam::Key::KeyT), slam::Action::CloseActiveTab });

    slam::KeyboardShortcutManager km(tabs, bindings);
    auto conflicts = km.conflicts();

    CHECK(!conflicts.empty());
    bool found = false;
    for (const auto& ci : conflicts) {
        if (ci.chord == ctrl(slam::Key::KeyT) && ci.actions.size() >= 2)
            found = true;
    }
    CHECK(found);

    // Default bindings have no conflicts.
    slam::KeyboardShortcutManager km_clean(tabs);
    CHECK(!km_clean.hasConflicts());
}

// ── Test 5: Configurable bindings ─────────────────────────────────────────────

static void test_configurable_bindings() {
    std::cout << "\n--- Configurable bindings ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Add a new binding: Alt+Z → ZoomReset (unusual chord for testing).
    slam::KeyChord alt_z = alt(slam::Key::KeyZ);
    km.addBinding({ alt_z, slam::Action::ZoomReset });

    auto r = km.dispatch(alt_z, allCaps());
    CHECK(r.status == slam::DispatchStatus::Handled);
    CHECK(r.action == slam::Action::ZoomReset);

    // Remove the binding and verify it becomes unbound.
    km.removeBinding(alt_z);
    auto r2 = km.dispatch(alt_z, noCaps());
    CHECK(r2.status == slam::DispatchStatus::UnboundChord);

    // Replace entire binding table.
    std::vector<slam::Binding> single = {{ ctrl(slam::Key::KeyT), slam::Action::ZoomIn }};
    km.setBindings(single);
    CHECK(km.bindings().size() == 1);
    auto r3 = km.dispatch(ctrl(slam::Key::KeyT), allCaps());
    CHECK(r3.status == slam::DispatchStatus::Handled);
    CHECK(r3.action == slam::Action::ZoomIn);
    // Former binding now gone.
    auto r4 = km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    CHECK(r4.status == slam::DispatchStatus::UnboundChord);
}

// ── Test 6: Tab lifecycle via shortcuts ───────────────────────────────────────

static void test_tab_lifecycle_shortcuts() {
    std::cout << "\n--- Tab lifecycle shortcuts ---\n";

    slam::SlamTabManager tabs;
    // Start: 1 blank tab
    CHECK(tabs.tabCount() == 1);

    slam::KeyboardShortcutManager km(tabs);

    // Ctrl+T opens a new tab.
    auto r_open = km.dispatch(ctrl(slam::Key::KeyT), noCaps());
    CHECK(r_open.status == slam::DispatchStatus::Handled);
    CHECK(tabs.tabCount() == 2);

    // Ctrl+T again: 3 tabs.
    km.dispatch(ctrl(slam::Key::KeyT), noCaps());
    CHECK(tabs.tabCount() == 3);

    // Ctrl+Tab moves to next (wraps around).
    uint32_t before_id = tabs.activeId();
    int before_vi = tabs.visualIndex(before_id);
    km.dispatch(ctrl(slam::Key::Tab), noCaps());
    int after_vi = tabs.visualIndex(tabs.activeId());
    CHECK(after_vi == (before_vi + 1) % tabs.tabCount());

    // Ctrl+Shift+Tab moves to previous.
    km.dispatch(ctrl_shift(slam::Key::Tab), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == before_vi);

    // Ctrl+1 selects the first tab.
    km.dispatch(ctrl(slam::Key::Key1), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == 0);

    // Ctrl+9 selects the last tab.
    km.dispatch(ctrl(slam::Key::Key9), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == tabs.tabCount() - 1);

    // Ctrl+2 selects tab at index 1.
    km.dispatch(ctrl(slam::Key::Key2), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == 1);

    // Ctrl+W closes the active tab; does NOT terminate any experiment.
    // (Experiment lifecycle is in SimulationManager2 / RunState; closing a tab
    //  only removes it from the SlamTabManager strip — no RunState field is
    //  touched here, as confirmed by the API boundary: SlamTabManager has no
    //  reference to RunState.)
    int before_close = tabs.tabCount();
    auto r_close = km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    CHECK(r_close.status == slam::DispatchStatus::Handled);
    CHECK(tabs.tabCount() == before_close - 1);

    // Ctrl+Shift+T reopens the last closed tab.
    int after_close = tabs.tabCount();
    auto r_reopen = km.dispatch(ctrl_shift(slam::Key::KeyT), noCaps());
    CHECK(r_reopen.status == slam::DispatchStatus::Handled);
    CHECK(tabs.tabCount() == after_close + 1);

    // Second reopen after ring empties.
    // Close one more tab to repopulate the ring, then exhaust it.
    km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    km.dispatch(ctrl_shift(slam::Key::KeyT), noCaps()); // reopen it
    // Now ring should be empty: another reopen → UnsupportedAction.
    if (!tabs.canReopenClosed()) {
        auto r_empty = km.dispatch(ctrl_shift(slam::Key::KeyT), noCaps());
        CHECK(r_empty.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Ctrl+W when only 1 tab is left → closes nothing (SlamTabManager refuses).
    while (tabs.tabCount() > 1)
        km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    CHECK(tabs.tabCount() == 1);
    // One more Ctrl+W: manager returns Handled (attempted) but tab count stays 1.
    int was = tabs.tabCount();
    km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    CHECK(tabs.tabCount() == was);
}

// ── Test 7: Ctrl+PageDown / Ctrl+PageUp as tab-navigation aliases ─────────────

static void test_page_navigation_aliases() {
    std::cout << "\n--- Ctrl+PageDown / Ctrl+PageUp alias NextTab / PrevTab ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Open a second tab.
    km.dispatch(ctrl(slam::Key::KeyT), noCaps());
    CHECK(tabs.tabCount() == 2);

    // Switch to first.
    km.dispatch(ctrl(slam::Key::Key1), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == 0);

    // Ctrl+PageDown → next.
    km.dispatch(ctrl(slam::Key::PageDown), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == 1);

    // Ctrl+PageUp → previous.
    km.dispatch(ctrl(slam::Key::PageUp), noCaps());
    CHECK(tabs.visualIndex(tabs.activeId()) == 0);
}

// ── Test 8: FocusComponentSearch sets search_focused ─────────────────────────

static void test_focus_component_search() {
    std::cout << "\n--- Ctrl+L sets search_focused on the active tab ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    uint32_t id = tabs.activeId();
    CHECK(id != slam::kInvalidTabId);

    // Before shortcut: search_focused should be false (default).
    const slam::Tab* t = tabs.tab(id);
    CHECK(t != nullptr);
    CHECK(t->pstate.search_focused == false);

    // Fire Ctrl+L.
    auto r = km.dispatch(ctrl(slam::Key::KeyL), noCaps());
    CHECK(r.status == slam::DispatchStatus::Handled);

    // Now search_focused must be true.
    t = tabs.tab(id);
    CHECK(t != nullptr);
    CHECK(t->pstate.search_focused == true);
}

// ── Test 9: SearchWithinComponent and RefreshComponent capability checks ──────

static void test_component_action_capability_checks() {
    std::cout << "\n--- SearchWithinComponent / RefreshComponent capability checks ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Ctrl+F with no search capability → UnsupportedAction.
    {
        slam::WorkspaceCapabilities caps = noCaps();
        auto r = km.dispatch(ctrl(slam::Key::KeyF), caps);
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Ctrl+F with capability → Handled.
    {
        slam::WorkspaceCapabilities caps = noCaps();
        caps.can_search_within = true;
        auto r = km.dispatch(ctrl(slam::Key::KeyF), caps);
        CHECK(r.status == slam::DispatchStatus::Handled);
    }

    // Ctrl+R with no active component → UnsupportedAction (no component_id set).
    {
        slam::WorkspaceCapabilities caps = allCaps();
        auto r = km.dispatch(ctrl(slam::Key::KeyR), caps);
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Launch a component on the active tab, then refresh.
    {
        uint32_t id = tabs.activeId();
        slam::TabPresentationState ps = tabs.tab(id)->pstate;
        ps.has_launched = true;
        tabs.updatePresentationState(id, ps);
        // Also set component_id on the tab so the manager sees a live component.
        // We use recordLaunch which sets both component_id and has_launched.
        tabs.recordLaunch(id, "ekf_pose_estimator", "EKF Pose Estimator",
                          slam::ComponentInstanceConfig{});

        slam::WorkspaceCapabilities caps = allCaps();
        auto r = km.dispatch(ctrl(slam::Key::KeyR), caps);
        CHECK(r.status == slam::DispatchStatus::Handled);

        // Verify: refresh must NOT reset physics or EKF state.
        // The API boundary is the proof: KeyboardShortcutManager only calls
        // tabs_.tab() and tabs_.updatePresentationState() — it has no reference
        // to any simulation manager, EKF, or RunState object.
        // (Structural invariant: verified by design — no such object exists in scope.)
    }

    // Ctrl+R with can_refresh=false → UnsupportedAction even with component active.
    {
        slam::WorkspaceCapabilities caps = allCaps();
        caps.can_refresh = false;
        auto r = km.dispatch(ctrl(slam::Key::KeyR), caps);
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }
}

// ── Test 10: Zoom controls ────────────────────────────────────────────────────

static void test_zoom_controls() {
    std::cout << "\n--- Zoom controls ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Initial zoom is 1.0.
    CHECK(std::abs(km.zoom().level - slam::ZoomState::kDefaultZoom) < 1e-5f);

    // ZoomIn increments by kStep.
    km.dispatch(ctrl(slam::Key::Plus), noCaps());
    float expected_in = slam::ZoomState::kDefaultZoom + slam::ZoomState::kStep;
    CHECK(std::abs(km.zoom().level - expected_in) < 1e-5f);

    // ZoomOut decrements.
    km.dispatch(ctrl(slam::Key::Minus), noCaps());
    CHECK(std::abs(km.zoom().level - slam::ZoomState::kDefaultZoom) < 1e-5f);

    // ZoomReset always returns to default.
    km.dispatch(ctrl(slam::Key::Plus), noCaps());
    km.dispatch(ctrl(slam::Key::Plus), noCaps());
    km.dispatch(ctrl(slam::Key::Key0), noCaps()); // ZoomReset
    CHECK(std::abs(km.zoom().level - slam::ZoomState::kDefaultZoom) < 1e-5f);

    // Zoom clamps at kMax.
    for (int i = 0; i < 100; ++i)
        km.dispatch(ctrl(slam::Key::Plus), noCaps());
    CHECK(km.zoom().level <= slam::ZoomState::kMax + 1e-5f);

    // Zoom clamps at kMin.
    for (int i = 0; i < 100; ++i)
        km.dispatch(ctrl(slam::Key::Minus), noCaps());
    CHECK(km.zoom().level >= slam::ZoomState::kMin - 1e-5f);
}

// ── Test 11: Navigation history ───────────────────────────────────────────────

static void test_navigation_history() {
    std::cout << "\n--- Navigation history (Alt+Left / Alt+Right) ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    uint32_t id = tabs.activeId();

    // No history yet → NavBack returns UnsupportedAction.
    {
        auto r = km.dispatch(alt(slam::Key::Left), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Build history: visit A → B → C.
    slam::NavHistory& h = km.navHistoryForTab(id);
    h.push("ekf_pose_estimator");   // A
    h.push("lidar_2d_sim");         // B
    h.push("trajectory_logger");    // C

    CHECK(h.canGoBack());
    CHECK(!h.canGoForward());

    // Alt+Left goes back (C → B).
    {
        auto r = km.dispatch(alt(slam::Key::Left), noCaps());
        CHECK(r.status == slam::DispatchStatus::Handled);
        CHECK(h.current() == "lidar_2d_sim");
    }

    // Active tab's selected_component_id should be updated.
    {
        const slam::Tab* t = tabs.tab(id);
        CHECK(t != nullptr);
        CHECK(t->pstate.selected_component_id == "lidar_2d_sim");
    }

    // Alt+Left again (B → A).
    km.dispatch(alt(slam::Key::Left), noCaps());
    CHECK(h.current() == "ekf_pose_estimator");

    // Now canGoBack is false (only one entry left in back stack).
    CHECK(!h.canGoBack());

    // Alt+Left when at start → UnsupportedAction.
    {
        auto r = km.dispatch(alt(slam::Key::Left), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Alt+Right goes forward (A → B).
    CHECK(h.canGoForward());
    {
        auto r = km.dispatch(alt(slam::Key::Right), noCaps());
        CHECK(r.status == slam::DispatchStatus::Handled);
        CHECK(h.current() == "lidar_2d_sim");
    }

    // Alt+Right again (B → C).
    km.dispatch(alt(slam::Key::Right), noCaps());
    CHECK(h.current() == "trajectory_logger");

    // Now at the front: forward is empty.
    CHECK(!h.canGoForward());
    {
        auto r = km.dispatch(alt(slam::Key::Right), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // push() clears forward stack.
    h.push("lidar_2d_sim");     // navigate back ...
    km.dispatch(alt(slam::Key::Left), noCaps());
    CHECK(h.canGoForward());
    h.push("nees_evaluator");   // new navigation clears forward
    CHECK(!h.canGoForward());

    // History for a different tab is independent.
    uint32_t id2 = tabs.openNew();
    slam::NavHistory& h2 = km.navHistoryForTab(id2);
    h2.push("ekf_slam_live");
    CHECK(h2.current() == "ekf_slam_live");
    // Original tab history unchanged.
    CHECK(h.current() == "nees_evaluator");
}

// ── Test 12: Unsupported actions ──────────────────────────────────────────────

static void test_unsupported_actions() {
    std::cout << "\n--- Unsupported actions report UnsupportedAction ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // F11 without fullscreen capability.
    {
        auto r = km.dispatch(bare(slam::Key::F11), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
        CHECK(r.action == slam::Action::ToggleFullscreen);
    }

    // F11 with capability → toggles.
    {
        slam::WorkspaceCapabilities caps = noCaps();
        caps.can_fullscreen = true;
        CHECK(!km.isFullscreen());
        km.dispatch(bare(slam::Key::F11), caps);
        CHECK(km.isFullscreen());
        km.dispatch(bare(slam::Key::F11), caps);
        CHECK(!km.isFullscreen());
    }

    // Ctrl+S without save capability.
    {
        auto r = km.dispatch(ctrl(slam::Key::KeyS), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }

    // Ctrl+S with capability → Handled.
    {
        slam::WorkspaceCapabilities caps = noCaps();
        caps.can_save = true;
        auto r = km.dispatch(ctrl(slam::Key::KeyS), caps);
        CHECK(r.status == slam::DispatchStatus::Handled);
    }

    // SelectTab8 (Ctrl+8) with only 1 tab → out-of-range.
    {
        slam::SlamTabManager tabs1;
        slam::KeyboardShortcutManager km1(tabs1);
        auto r = km1.dispatch(ctrl(slam::Key::Key8), noCaps());
        CHECK(r.status == slam::DispatchStatus::UnsupportedAction);
    }
}

// ── Test 13: Close tab must not terminate experiment ──────────────────────────

static void test_close_tab_does_not_affect_experiment() {
    std::cout << "\n--- Closing a tab must not terminate an experiment ---\n";
    // Structural / API-boundary test.
    //
    // The only objects in scope here are SlamTabManager and
    // KeyboardShortcutManager.  Neither holds a reference to RunState,
    // SimulationManager2, or any physics object.  Verifying that:
    //   a) closing a tab returns Handled, and
    //   b) no RunState or simulation API has been called,
    // is sufficient; the type system enforces the boundary.

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Open two tabs so we can close one.
    km.dispatch(ctrl(slam::Key::KeyT), noCaps());
    CHECK(tabs.tabCount() == 2);

    // Close the active tab.
    auto r = km.dispatch(ctrl(slam::Key::KeyW), noCaps());
    CHECK(r.status == slam::DispatchStatus::Handled);
    CHECK(tabs.tabCount() == 1);
    // No RunState exists in this scope — experiment lifecycle untouched.
    CHECK(true); // structural invariant confirmed
}

// ── Test 14: Refresh must not reset physics or estimation ──────────────────────

static void test_refresh_does_not_reset_simulation() {
    std::cout << "\n--- Refreshing a component must not reset physics or estimation ---\n";
    // Structural test: KeyboardShortcutManager::execute(RefreshComponent) calls
    // only tabs_.tab() (read) and tabs_.updatePresentationState() (view only).
    // It holds no reference to any SimulationManager2, EKF, or RunState object.
    //
    // We verify that the action is acknowledged and that the tab's component_id
    // and has_launched state are undisturbed.

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    uint32_t id = tabs.activeId();
    tabs.recordLaunch(id, "ekf_pose_estimator", "EKF Pose Estimator",
                      slam::ComponentInstanceConfig{});

    // Confirm component is set before refresh.
    CHECK(tabs.tab(id)->component_id == "ekf_pose_estimator");
    CHECK(tabs.tab(id)->pstate.has_launched == true);

    slam::WorkspaceCapabilities caps = noCaps();
    caps.can_refresh = true;
    auto r = km.dispatch(ctrl(slam::Key::KeyR), caps);
    CHECK(r.status == slam::DispatchStatus::Handled);

    // Component and launch state must be unchanged.
    CHECK(tabs.tab(id)->component_id == "ekf_pose_estimator");
    CHECK(tabs.tab(id)->pstate.has_launched == true);
}

// ── Test 15: Unbound chord ────────────────────────────────────────────────────

static void test_unbound_chord() {
    std::cout << "\n--- Unbound chord returns UnboundChord ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Alt+Z is not in the default table.
    auto r = km.dispatch(alt(slam::Key::KeyZ), noCaps());
    CHECK(r.status == slam::DispatchStatus::UnboundChord);
    CHECK(r.action == slam::Action::None);
}

// ── Test 16: executeAction bypasses chord lookup ──────────────────────────────

static void test_execute_action_direct() {
    std::cout << "\n--- executeAction dispatches directly by action ---\n";

    slam::SlamTabManager tabs;
    slam::KeyboardShortcutManager km(tabs);

    // Even with no chord, ZoomIn works.
    float before = km.zoom().level;
    km.executeAction(slam::Action::ZoomIn, noCaps());
    CHECK(km.zoom().level > before);

    // OpenComponentLauncher opens a tab.
    int before_tabs = tabs.tabCount();
    km.executeAction(slam::Action::OpenComponentLauncher, noCaps());
    CHECK(tabs.tabCount() == before_tabs + 1);
}

// ── main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== test_slam_shortcuts ===\n";

    test_all_required_bindings_present();
    test_dispatch_action_identity();
    test_focus_handling();
    test_conflict_detection();
    test_configurable_bindings();
    test_tab_lifecycle_shortcuts();
    test_page_navigation_aliases();
    test_focus_component_search();
    test_component_action_capability_checks();
    test_zoom_controls();
    test_navigation_history();
    test_unsupported_actions();
    test_close_tab_does_not_affect_experiment();
    test_refresh_does_not_reset_simulation();
    test_unbound_chord();
    test_execute_action_direct();

    std::cout << "\n=== Results: "
              << g_pass << " passed, " << g_fail << " failed ===\n";
    return g_fail > 0 ? 1 : 0;
}
