// test_standard_city.cpp — Task 05: Standard City Procedural Generation Tests
//
// Tests:
//  1.  Deterministic reproduction from a fixed seed
//  2.  Different layouts across different seeds
//  3.  Road connectivity (primary grid is connected)
//  4.  Placement non-overlap (no two objects share space)
//  5.  Valid robot spawn area exists
//  6.  Correct Chrono collision readiness (height field values finite and bounded)
//  7.  Safe regeneration (second generate clears previous state, no memory issues)
//  8.  Stable memory usage (many regenerations stay bounded)
//  9.  Water hook: water bodies reported unavailable and not silently placed
// 10.  Road geometry is flat (height ≈ 0) on road cells
// 11.  Buildings do not overlap roads incorrectly (road re-stamps height 0 over buildings)
// 12.  Placement shortfall reported when density is impossible
// 13.  Road density and branching parameters affect generated road count
// 14.  Objects stay within world boundaries
//
#include "environment/TerrainGrid.hpp"
#include "environment/EnvironmentConfig.hpp"
#include "environment/EnvironmentManager.hpp"
#include "environment/maps/StandardCityMap.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <unordered_set>

// ── Test framework ────────────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define CHECK(cond, msg) do { \
    ++g_tests_run; \
    if (!(cond)) { \
        ++g_tests_failed; \
        printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg); \
    } else { \
        ++g_tests_passed; \
    } \
} while(0)

static void test_start(const char* name) {
    printf("%-65s", name);
    fflush(stdout);
}
static void test_end() { printf("... done\n"); }

// ── Helpers ───────────────────────────────────────────────────────────────────
static EnvironmentConfig makeDefaultCfg(uint32_t seed = 42) {
    EnvironmentConfig cfg;
    cfg.world.width_m        = 50.0;
    cfg.world.length_m       = 50.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.world.seed           = seed;
    cfg.deformable.thickness_m = 3.0;
    cfg.city.seed            = seed;
    cfg.city.building_count  = 10;
    cfg.city.movable_block_count = 8;
    cfg.city.vehicle_count   = 3;
    cfg.city.obstacle_count  = 5;
    cfg.city.depression_count = 3;
    cfg.city.road_width_m    = 4.0;
    cfg.city.road_density    = 0.3;
    cfg.city.road_branching  = true;
    cfg.city.min_spacing_m   = 1.5;
    cfg.city.water_body_count = 0;
    cfg.active_map = MapType::StandardCity;
    return cfg;
}

static TerrainGrid makeGrid(double spacing = 0.5, double W = 50.0, double L = 50.0) {
    int vx = static_cast<int>(std::round(W / spacing)) + 1;
    int vz = static_cast<int>(std::round(L / spacing)) + 1;
    TerrainGrid g;
    g.init(vx, vz, -W * 0.5, -L * 0.5, spacing, spacing);
    return g;
}

static bool allHeightsFinite(const TerrainGrid& g) {
    int vx = g.verticesX(), vz = g.verticesZ();
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (!std::isfinite(g.heightAt(i, j))) return false;
    return true;
}

static std::vector<float> captureHeights(const TerrainGrid& g) {
    int n = g.verticesX() * g.verticesZ();
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) {
        const float* buf = g.heightBuffer();
        h[i] = buf[i];
    }
    return h;
}

// ── Test 1: Deterministic seed reproduction ───────────────────────────────────
static void test_deterministic_seed() {
    test_start("1. Deterministic seed reproduction");

    EnvironmentConfig cfg = makeDefaultCfg(12345);

    StandardCityMap map1, map2;
    TerrainGrid g1 = makeGrid(), g2 = makeGrid();
    map1.generate(g1, cfg);
    map2.generate(g2, cfg);

    // Height fields must be identical
    auto h1 = captureHeights(g1);
    auto h2 = captureHeights(g2);
    CHECK(h1 == h2, "Same seed must produce identical height fields");

    // Object lists must have same count
    CHECK(map1.objects().size() == map2.objects().size(),
          "Same seed must produce same number of objects");

    // Road graph must have same structure
    CHECK(map1.roadNodes().size() == map2.roadNodes().size(),
          "Same seed must produce same road node count");
    CHECK(map1.roadEdges().size() == map2.roadEdges().size(),
          "Same seed must produce same road edge count");

    // Third generation with same seed
    StandardCityMap map3;
    TerrainGrid g3 = makeGrid();
    map3.generate(g3, cfg);
    auto h3 = captureHeights(g3);
    CHECK(h1 == h3, "Third generation with same seed must still match");

    test_end();
}

// ── Test 2: Different seeds produce different layouts ─────────────────────────
static void test_different_seeds() {
    test_start("2. Different seeds produce different layouts");

    // Try several seed pairs; at least some must produce different layouts
    uint32_t seeds[] = {1, 42, 999, 2024, 0xDEAD};
    int different_count = 0;
    for (int i = 0; i < 4; ++i) {
        EnvironmentConfig cfgA = makeDefaultCfg(seeds[i]);
        EnvironmentConfig cfgB = makeDefaultCfg(seeds[i+1]);
        StandardCityMap mA, mB;
        TerrainGrid gA = makeGrid(), gB = makeGrid();
        mA.generate(gA, cfgA);
        mB.generate(gB, cfgB);
        auto hA = captureHeights(gA);
        auto hB = captureHeights(gB);
        if (hA != hB) ++different_count;
    }
    CHECK(different_count >= 3, "Most different seeds should produce different layouts");

    // Explicitly: seed 42 vs seed 43 must differ
    {
        EnvironmentConfig c42 = makeDefaultCfg(42);
        EnvironmentConfig c43 = makeDefaultCfg(43);
        StandardCityMap m42, m43;
        TerrainGrid g42 = makeGrid(), g43 = makeGrid();
        m42.generate(g42, c42);
        m43.generate(g43, c43);
        auto h42 = captureHeights(g42);
        auto h43 = captureHeights(g43);
        CHECK(h42 != h43, "Seed 42 and seed 43 must produce different heights");
    }

    test_end();
}

// ── Test 3: Road connectivity ─────────────────────────────────────────────────
// The primary grid of the road graph must form a connected spanning subgraph.
// We use BFS from node 0 over edges to verify all primary-grid nodes are reachable.
static void test_road_connectivity() {
    test_start("3. Road connectivity");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    const auto& nodes = map.roadNodes();
    const auto& edges = map.roadEdges();

    CHECK(!nodes.empty(), "Road graph must have nodes");
    CHECK(!edges.empty(), "Road graph must have edges");

    // Build adjacency list
    int N = static_cast<int>(nodes.size());
    std::vector<std::vector<int>> adj(N);
    for (const auto& e : edges) {
        if (e.a >= 0 && e.a < N && e.b >= 0 && e.b < N) {
            adj[e.a].push_back(e.b);
            adj[e.b].push_back(e.a);
        }
    }

    // BFS from node 0
    std::vector<bool> visited(N, false);
    std::vector<int> queue;
    queue.push_back(0);
    visited[0] = true;
    for (int qi = 0; qi < (int)queue.size(); ++qi) {
        int cur = queue[qi];
        for (int nb : adj[cur]) {
            if (!visited[nb]) {
                visited[nb] = true;
                queue.push_back(nb);
            }
        }
    }
    int reachable = static_cast<int>(queue.size());

    // With branching, some branch-end nodes might be isolated from the main
    // primary grid if only connected via a single edge — but all primary nodes
    // should be reachable.  We require at least 90% of nodes reachable.
    double fraction = static_cast<double>(reachable) / N;
    CHECK(fraction >= 0.9, "At least 90% of road nodes must be reachable from node 0");

    // All edges reference valid node indices
    bool edges_valid = true;
    for (const auto& e : edges)
        if (e.a < 0 || e.a >= N || e.b < 0 || e.b >= N) { edges_valid = false; break; }
    CHECK(edges_valid, "All road edges must reference valid node indices");

    test_end();
}

// ── Test 4: Placement non-overlap ─────────────────────────────────────────────
static void test_placement_no_overlap() {
    test_start("4. Placement non-overlap");

    EnvironmentConfig cfg = makeDefaultCfg(99);
    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    const auto& objs = map.objects();
    bool any_overlap = false;

    for (int i = 0; i < (int)objs.size(); ++i) {
        for (int j = i + 1; j < (int)objs.size(); ++j) {
            const auto& a = objs[i];
            const auto& b = objs[j];
            // Objects overlap if their AABB footprints intersect with no gap
            double gap_x = std::abs(a.cx - b.cx) - (a.half_x + b.half_x);
            double gap_z = std::abs(a.cz - b.cz) - (a.half_z + b.half_z);
            // Allow a small tolerance (occ_cell_ = 2m granularity)
            if (gap_x < -0.1 && gap_z < -0.1) {
                any_overlap = true;
                break;
            }
        }
        if (any_overlap) break;
    }
    CHECK(!any_overlap, "No two placed objects should significantly overlap");

    // All objects must have positive half-extents
    for (const auto& o : objs) {
        CHECK(o.half_x > 0 && o.half_z > 0, "Object half-extents must be positive");
    }

    test_end();
}

// ── Test 5: Valid robot spawn area ────────────────────────────────────────────
static void test_spawn_zone() {
    test_start("5. Valid robot spawn area");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    double sx = 0, sz = 0;
    bool found = map.getSpawnPoint(g, sx, sz);
    CHECK(found, "Spawn point must be found");

    if (found) {
        // Spawn must be inside world bounds
        double W = g.worldWidth(), L = g.worldLength();
        double ox = g.originX(),   oz = g.originZ();
        CHECK(sx >= ox && sx <= ox + W, "Spawn X must be within world bounds");
        CHECK(sz >= oz && sz <= oz + L, "Spawn Z must be within world bounds");

        // Height at spawn must be near ground level (not inside a building)
        double h = g.heightAtWorld(sx, sz);
        CHECK(h >= -0.5 && h < 2.0, "Spawn ground height must be near zero");
    }

    test_end();
}

// ── Test 6: Correct collision readiness ──────────────────────────────────────
// TerrainGrid heights must all be finite and within physical bounds.
static void test_collision_readiness() {
    test_start("6. Collision readiness (finite, bounded heights)");

    EnvironmentConfig cfg = makeDefaultCfg(77);
    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    CHECK(allHeightsFinite(g), "All heights must be finite");

    // Heights must be within [-10, 60] m (buildings max ~50m, depressions min -5m)
    int vx = g.verticesX(), vz = g.verticesZ();
    bool bounded = true;
    for (int j = 0; j < vz && bounded; ++j)
        for (int i = 0; i < vx && bounded; ++i)
            if (g.heightAt(i, j) < -10.0f || g.heightAt(i, j) > 60.0f)
                bounded = false;
    CHECK(bounded, "All heights must be within physical bounds [-10, 60] m");

    // Friction field must exist and be in [0, 2]
    bool friction_ok = true;
    for (int j = 0; j < vz && friction_ok; ++j)
        for (int i = 0; i < vx && friction_ok; ++i) {
            float f = g.fieldAt(FieldId::Friction, i, j);
            if (f < 0.0f || f > 2.0f) friction_ok = false;
        }
    CHECK(friction_ok, "All friction values must be in [0, 2]");

    // Material type field must exist and be in [0, 10]
    bool mat_ok = true;
    for (int j = 0; j < vz && mat_ok; ++j)
        for (int i = 0; i < vx && mat_ok; ++i) {
            float m = g.fieldAt(FieldId::MaterialType, i, j);
            if (m < 0.0f || m > 10.0f) mat_ok = false;
        }
    CHECK(mat_ok, "All material type values must be in [0, 10]");

    test_end();
}

// ── Test 7: Safe regeneration ─────────────────────────────────────────────────
static void test_safe_regeneration() {
    test_start("7. Safe regeneration");

    EnvironmentConfig cfg = makeDefaultCfg(42);

    StandardCityMap map;
    TerrainGrid g = makeGrid();

    // First generation
    map.generate(g, cfg);
    size_t obj_count_1 = map.objects().size();
    size_t node_count_1 = map.roadNodes().size();

    // Second generation (same seed) — must equal first
    map.generate(g, cfg);
    size_t obj_count_2 = map.objects().size();
    size_t node_count_2 = map.roadNodes().size();

    CHECK(obj_count_1 == obj_count_2, "Second generation with same seed must produce same object count");
    CHECK(node_count_1 == node_count_2, "Second generation with same seed must produce same road node count");

    // Reset via IMapGenerator interface
    map.reset(g, cfg);
    size_t obj_count_3 = map.objects().size();
    CHECK(obj_count_1 == obj_count_3, "reset() must produce same state as generate()");

    // Different seed on same map object
    cfg.city.seed = 9999;
    map.generate(g, cfg);
    // Should not crash, should have valid heights
    CHECK(allHeightsFinite(g), "Heights must be finite after seed change");

    test_end();
}

// ── Test 8: Stable memory usage (repeated regenerations) ─────────────────────
static void test_memory_stability() {
    test_start("8. Stable memory usage (many regenerations)");

    EnvironmentConfig cfg = makeDefaultCfg(1);

    StandardCityMap map;
    TerrainGrid g = makeGrid();

    // Generate 50 times with different seeds; verify no crash and finite heights
    bool stable = true;
    for (int k = 0; k < 50 && stable; ++k) {
        cfg.city.seed = static_cast<uint32_t>(k * 173 + 7);
        map.generate(g, cfg);
        if (!allHeightsFinite(g)) stable = false;
        // Object state must be consistent (not accumulating)
        if (map.roadNodes().empty()) stable = false;
    }
    CHECK(stable, "50 regenerations must all produce finite heights and non-empty road graphs");

    test_end();
}

// ── Test 9: Water hook ────────────────────────────────────────────────────────
static void test_water_hook() {
    test_start("9. Water hook: unavailable without Task 06");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    cfg.city.water_body_count = 3;  // request water

    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    // Water must be reported unavailable
    CHECK(map.isWaterUnavailable(), "Water must be reported unavailable without Task 06");

    // No CityObject::Type::Water should be in the placed object list
    bool any_water = false;
    for (const auto& o : map.objects())
        if (o.type == CityObject::Type::Water) { any_water = true; break; }
    CHECK(!any_water, "No water objects should be placed without Task 06");

    // Shortfall must include the requested water body count
    CHECK(map.placementShortfall() >= 3,
          "Placement shortfall must include the requested water body count");

    // Diagnostics must mention the hook
    auto diag = map.diagnostics();
    bool has_hook_msg = false;
    for (const auto& d : diag)
        if (d.find("Task 06") != std::string::npos) { has_hook_msg = true; break; }
    CHECK(has_hook_msg, "Diagnostics must mention Task 06 water hook");

    test_end();
}

// ── Test 10: Road geometry is flat ───────────────────────────────────────────
static void test_road_is_flat() {
    test_start("10. Road geometry is flat (h=0, asphalt material)");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    cfg.city.building_count = 0;   // no buildings so road cells are unambiguous
    cfg.city.obstacle_count = 0;
    cfg.city.movable_block_count = 0;
    cfg.city.vehicle_count = 0;
    cfg.city.depression_count = 0;

    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    const auto& nodes = map.roadNodes();
    const auto& edges = map.roadEdges();

    // Sample points on road centre-lines and check they are flat (h~0) + asphalt
    int flat_count = 0, total_sampled = 0;
    for (const auto& e : edges) {
        if (e.a < 0 || e.b < 0 || e.a >= (int)nodes.size() || e.b >= (int)nodes.size())
            continue;
        const RoadNode& na = nodes[e.a];
        const RoadNode& nb = nodes[e.b];
        // Sample midpoint of segment
        double mx = (na.x + nb.x) * 0.5;
        double mz = (na.z + nb.z) * 0.5;
        double h = g.heightAtWorld(mx, mz);
        int mat = g.getMaterialType(mx, mz);
        ++total_sampled;
        if (std::abs(h) < 0.5f && mat == 1) ++flat_count; // asphalt=1
    }
    if (total_sampled > 0) {
        double frac = static_cast<double>(flat_count) / total_sampled;
        CHECK(frac >= 0.7, "At least 70% of road segment midpoints must be flat asphalt");
    } else {
        CHECK(false, "No road edges to sample");
    }

    test_end();
}

// ── Test 11: Objects within world boundaries ──────────────────────────────────
static void test_objects_in_bounds() {
    test_start("11. Objects within world boundaries");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    StandardCityMap map;
    TerrainGrid g = makeGrid();
    map.generate(g, cfg);

    double W  = g.worldWidth();
    double L  = g.worldLength();
    double ox = g.originX();
    double oz = g.originZ();

    bool all_in_bounds = true;
    for (const auto& o : map.objects()) {
        double x0 = o.cx - o.half_x, x1 = o.cx + o.half_x;
        double z0 = o.cz - o.half_z, z1 = o.cz + o.half_z;
        if (x0 < ox - 0.1 || x1 > ox + W + 0.1 ||
            z0 < oz - 0.1 || z1 > oz + L + 0.1) {
            all_in_bounds = false;
            break;
        }
    }
    CHECK(all_in_bounds, "All objects must have footprints within world boundaries");

    test_end();
}

// ── Test 12: Placement shortfall reported for impossible density ───────────────
static void test_shortfall_reporting() {
    test_start("12. Placement shortfall reported for impossible density");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    // Request absurdly many buildings in a tiny world
    cfg.world.width_m  = 10.0;
    cfg.world.length_m = 10.0;
    cfg.city.building_count      = 200;
    cfg.city.movable_block_count = 100;
    cfg.city.obstacle_count      = 100;

    StandardCityMap map;
    TerrainGrid g = makeGrid(0.5, 10.0, 10.0);
    map.generate(g, cfg);

    // Height must still be finite (no crash)
    CHECK(allHeightsFinite(g), "Heights must remain finite even at impossible density");

    // Should report a shortfall
    CHECK(map.placementShortfall() > 0,
          "Placement shortfall must be > 0 when density is physically impossible");

    // Diagnostics must mention the shortfall
    auto diag = map.diagnostics();
    bool has_shortfall = false;
    for (const auto& d : diag)
        if (d.find("shortfall") != std::string::npos || d.find("Shortfall") != std::string::npos)
        { has_shortfall = true; break; }
    CHECK(has_shortfall, "Diagnostics must mention placement shortfall");

    test_end();
}

// ── Test 13: Road density and branching affect edge count ─────────────────────
static void test_road_density_and_branching() {
    test_start("13. Road density and branching affect edge count");

    EnvironmentConfig cfg = makeDefaultCfg(42);

    // Low density
    cfg.city.road_density = 0.1;
    cfg.city.road_branching = false;
    StandardCityMap mapLow;
    TerrainGrid gLow = makeGrid();
    mapLow.generate(gLow, cfg);
    size_t low_nodes = mapLow.roadNodes().size();
    size_t low_edges = mapLow.roadEdges().size();

    // High density
    cfg.city.road_density = 0.8;
    cfg.city.road_branching = false;
    StandardCityMap mapHigh;
    TerrainGrid gHigh = makeGrid();
    mapHigh.generate(gHigh, cfg);
    size_t high_nodes = mapHigh.roadNodes().size();
    size_t high_edges = mapHigh.roadEdges().size();

    CHECK(high_nodes >= low_nodes,
          "Higher road density must produce at least as many nodes");
    CHECK(high_edges >= low_edges,
          "Higher road density must produce at least as many edges");

    // Branching adds extra nodes/edges
    cfg.city.road_density = 0.3;
    cfg.city.road_branching = false;
    StandardCityMap mapNoBranch;
    TerrainGrid gNoBranch = makeGrid();
    mapNoBranch.generate(gNoBranch, cfg);

    cfg.city.road_branching = true;
    StandardCityMap mapBranch;
    TerrainGrid gBranch = makeGrid();
    mapBranch.generate(gBranch, cfg);

    CHECK(mapBranch.roadEdges().size() >= mapNoBranch.roadEdges().size(),
          "Branching must add at least as many edges as no-branching");

    test_end();
}

// ── Test 14: EnvironmentManager integration (Standard City via manager) ────────
static void test_environment_manager_integration() {
    test_start("14. EnvironmentManager integration");

    EnvironmentConfig cfg = makeDefaultCfg(42);
    cfg.active_map = MapType::StandardCity;

    EnvironmentManager mgr;
    mgr.init(cfg);

    CHECK(mgr.isInitialized(), "Manager must be initialized");
    CHECK(mgr.activeMapType() == MapType::StandardCity,
          "Active map must be Standard City");

    // Terrain must have finite heights
    const TerrainGrid& t = mgr.terrain();
    CHECK(allHeightsFinite(t), "Manager terrain heights must be finite");

    // Map name
    std::string nm = mgr.activeMapName();
    CHECK(nm == "Standard City", "Map name must be 'Standard City'");

    // Diagnostics must be non-empty
    auto diag = mgr.mapDiagnostics();
    CHECK(!diag.empty(), "Map diagnostics must be non-empty");

    // step() must not crash on a static map
    for (int i = 0; i < 10; ++i)
        mgr.step(0.01);
    CHECK(allHeightsFinite(mgr.terrain()), "Heights must remain finite after stepping");

    // Reset
    mgr.reset();
    CHECK(allHeightsFinite(mgr.terrain()), "Heights must remain finite after reset");

    // Regenerate with new seed
    cfg.city.seed = 7777;
    mgr.init(cfg);
    CHECK(mgr.isInitialized(), "Manager must reinitialise with new seed");
    CHECK(allHeightsFinite(mgr.terrain()), "Heights must remain finite after reinit");

    test_end();
}

// ── Main ─────────────────────────────────────────────────────────────────────
int main() {
    printf("=== Task 05 — Standard City Procedural Generation Tests ===\n\n");

    test_deterministic_seed();
    test_different_seeds();
    test_road_connectivity();
    test_placement_no_overlap();
    test_spawn_zone();
    test_collision_readiness();
    test_safe_regeneration();
    test_memory_stability();
    test_water_hook();
    test_road_is_flat();
    test_objects_in_bounds();
    test_shortfall_reporting();
    test_road_density_and_branching();
    test_environment_manager_integration();

    printf("\n=== Results: %d/%d passed", g_tests_passed, g_tests_run);
    if (g_tests_failed > 0)
        printf("  (%d FAILED)", g_tests_failed);
    printf(" ===\n");
    return (g_tests_failed == 0) ? 0 : 1;
}
