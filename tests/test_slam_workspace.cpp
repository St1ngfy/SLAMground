// test_slam_workspace.cpp — Headless tests for the SLAM Integration workspace.
//
// Validates:
//   1. Registry completeness: all 10 categories are populated.
//   2. Each component has the required fields (id, name, description, capabilities,
//      config_opts, status, category).
//   3. Availability states are correctly assigned for specific known components.
//   4. Registry query helpers (componentsInCategory, searchComponents, isLaunchable).
//   5. AppState: NUM_CARDS == 9, the new SLAM Integration card is available at index 2.
//   6. Category sidebar: SLAM_CATEGORIES contains exactly 10 entries.
//   7. No duplicate component IDs in the registry.
//
// No GL/GLUT/Eigen dependency — pure C++17.
//
#include <cassert>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
#include "slam/SlamComponentRegistry.hpp"
#include "AppState.hpp"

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

// ── Tests ─────────────────────────────────────────────────────────────────────

static void test_registry_non_empty() {
    std::cout << "\n--- Registry non-empty ---\n";
    check(slam::NUM_SLAM_COMPONENTS > 0,
          "NUM_SLAM_COMPONENTS > 0");
}

static void test_all_categories_represented() {
    std::cout << "\n--- All 10 categories have at least one component ---\n";
    for (int ci = 0; ci < 10; ++ci) {
        std::string cat = slam::SLAM_CATEGORIES[ci];
        auto comps = slam::componentsInCategory(cat);
        check(!comps.empty(),
              (std::string("category non-empty: ") + cat).c_str());
    }
}

static void test_component_fields_non_empty() {
    std::cout << "\n--- Each component has non-empty required fields ---\n";
    for (int i = 0; i < slam::NUM_SLAM_COMPONENTS; ++i) {
        const slam::SlamComponent& c = slam::SLAM_COMPONENTS[i];
        check(!c.id.empty(),
              (std::string("id non-empty: ") + c.id).c_str());
        check(!c.name.empty(),
              (std::string("name non-empty: id=") + c.id).c_str());
        check(!c.description.empty(),
              (std::string("description non-empty: id=") + c.id).c_str());
        check(!c.capabilities.empty(),
              (std::string("capabilities non-empty: id=") + c.id).c_str());
        check(!c.config_opts.empty(),
              (std::string("config_opts non-empty: id=") + c.id).c_str());
        check(!c.category.empty(),
              (std::string("category non-empty: id=") + c.id).c_str());
    }
}

static void test_no_duplicate_ids() {
    std::cout << "\n--- No duplicate component IDs ---\n";
    std::unordered_set<std::string> seen;
    bool ok = true;
    for (int i = 0; i < slam::NUM_SLAM_COMPONENTS; ++i) {
        const std::string& id = slam::SLAM_COMPONENTS[i].id;
        if (seen.count(id)) {
            std::cerr << "  [FAIL] duplicate id: " << id << "\n";
            ++g_fail;
            ok = false;
        }
        seen.insert(id);
    }
    if (ok) {
        std::cout << "  [PASS] all " << slam::NUM_SLAM_COMPONENTS
                  << " IDs are unique\n";
        ++g_pass;
    }
}

static void test_known_availability() {
    std::cout << "\n--- Known availability assignments ---\n";

    // Available components
    for (int i = 0; i < slam::NUM_SLAM_COMPONENTS; ++i) {
        const slam::SlamComponent& c = slam::SLAM_COMPONENTS[i];
        if (c.id == "lidar_2d_sim") {
            check(c.status == slam::Availability::Available,
                  "lidar_2d_sim is Available");
        }
        if (c.id == "range_bearing_sensor") {
            check(c.status == slam::Availability::Available,
                  "range_bearing_sensor is Available");
        }
        if (c.id == "ekf_pose_estimator") {
            check(c.status == slam::Availability::Available,
                  "ekf_pose_estimator is Available");
        }
        if (c.id == "nees_evaluator") {
            check(c.status == slam::Availability::Available,
                  "nees_evaluator is Available");
        }
        if (c.id == "trajectory_logger") {
            check(c.status == slam::Availability::Available,
                  "trajectory_logger is Available");
        }
        if (c.id == "datahub_replay") {
            check(c.status == slam::Availability::Available,
                  "datahub_replay is Available");
        }

        // MissingDevice
        if (c.id == "depth_camera_sim") {
            check(c.status == slam::Availability::MissingDevice,
                  "depth_camera_sim is MissingDevice");
        }

        // RequiresAlgorithmActivation
        if (c.id == "ekf_slam_live") {
            check(c.status == slam::Availability::RequiresAlgorithmActivation,
                  "ekf_slam_live is RequiresAlgorithmActivation");
        }
        if (c.id == "loop_closure_detector") {
            check(c.status == slam::Availability::RequiresAlgorithmActivation,
                  "loop_closure_detector is RequiresAlgorithmActivation");
        }

        // NotYetImplemented
        if (c.id == "particle_slam_live") {
            check(c.status == slam::Availability::NotYetImplemented,
                  "particle_slam_live is NotYetImplemented");
        }
        if (c.id == "fastslam1") {
            check(c.status == slam::Availability::NotYetImplemented,
                  "fastslam1 is NotYetImplemented");
        }

        // IncompatibleConfiguration
        if (c.id == "covariance_consistency") {
            check(c.status == slam::Availability::IncompatibleConfiguration,
                  "covariance_consistency is IncompatibleConfiguration");
        }
        if (c.id == "datahub_live_plot") {
            check(c.status == slam::Availability::IncompatibleConfiguration,
                  "datahub_live_plot is IncompatibleConfiguration");
        }
    }
}

static void test_is_launchable() {
    std::cout << "\n--- isLaunchable returns true only for Available ---\n";
    int available_count = 0;
    int unavailable_count = 0;
    for (int i = 0; i < slam::NUM_SLAM_COMPONENTS; ++i) {
        const slam::SlamComponent& c = slam::SLAM_COMPONENTS[i];
        bool launch = slam::isLaunchable(c);
        bool should = (c.status == slam::Availability::Available);
        check(launch == should,
              (std::string("isLaunchable correct for: ") + c.id).c_str());
        if (should) ++available_count; else ++unavailable_count;
    }
    check(available_count > 0, "at least one Available component");
    check(unavailable_count > 0, "at least one unavailable component");
    std::cout << "    Available: " << available_count
              << "  Unavailable: " << unavailable_count << "\n";
}

static void test_availability_label() {
    std::cout << "\n--- availabilityLabel strings are non-empty ---\n";
    using slam::Availability;
    const Availability all_states[] = {
        Availability::Available,
        Availability::MissingDevice,
        Availability::RequiresAlgorithmActivation,
        Availability::NotYetImplemented,
        Availability::IncompatibleConfiguration,
    };
    for (auto s : all_states) {
        const char* label = slam::availabilityLabel(s);
        check(label && label[0] != '\0',
              (std::string("label non-empty for state ") +
               std::to_string(static_cast<int>(s))).c_str());
    }
}

static void test_search() {
    std::cout << "\n--- searchComponents ---\n";
    // Search for "ekf" should find at least one result
    auto res_ekf = slam::searchComponents("ekf");
    check(!res_ekf.empty(), "search('ekf') returns results");

    // Search for a unique exact name word
    auto res_fast = slam::searchComponents("FastSLAM");
    check(!res_fast.empty(), "search('FastSLAM') returns results");

    // Case-insensitive
    auto res_net = slam::searchComponents("NETWORK");
    auto res_net_lc = slam::searchComponents("network");
    check(res_net.size() == res_net_lc.size(),
          "search is case-insensitive");

    // Non-matching query
    auto res_none = slam::searchComponents("zzz_no_match_zzz");
    check(res_none.empty(), "search('zzz_no_match_zzz') returns empty");
}

static void test_components_in_category() {
    std::cout << "\n--- componentsInCategory ---\n";
    auto datahub = slam::componentsInCategory("DataHub");
    check(!datahub.empty(), "DataHub category non-empty");

    for (const auto* p : datahub) {
        check(p->category == "DataHub",
              (std::string("category field matches: ") + p->id).c_str());
    }

    auto none = slam::componentsInCategory("NonExistentXYZ");
    check(none.empty(), "unknown category returns empty vector");
}

static void test_slam_categories_count() {
    std::cout << "\n--- SLAM_CATEGORIES has exactly 10 entries ---\n";
    check(slam::SLAM_CATEGORIES.size() == 10,
          "SLAM_CATEGORIES.size() == 10");
}

static void test_appstate_cards() {
    std::cout << "\n--- AppState: NUM_CARDS == 9, SLAM Integration at index 2 ---\n";
    check(NUM_CARDS == 9, "NUM_CARDS == 9");
    check(std::string(PROJECT_CARDS[2].title) == "SLAM Integration",
          "PROJECT_CARDS[2].title == \"SLAM Integration\"");
    check(PROJECT_CARDS[2].available == true,
          "PROJECT_CARDS[2].available == true");
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== test_slam_workspace ===\n";

    test_registry_non_empty();
    test_all_categories_represented();
    test_component_fields_non_empty();
    test_no_duplicate_ids();
    test_known_availability();
    test_is_launchable();
    test_availability_label();
    test_search();
    test_components_in_category();
    test_slam_categories_count();
    test_appstate_cards();

    std::cout << "\n=== Results: "
              << g_pass << " passed, " << g_fail << " failed ===\n";
    return g_fail > 0 ? 1 : 0;
}
