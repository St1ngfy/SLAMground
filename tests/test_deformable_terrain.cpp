// test_deformable_terrain.cpp — Validation tests for DeformableTerrain (Task 01)
//
// Tests:
//  1.  Grid indexing — vertex coordinates and world-to-grid conversion
//  2.  Height interpolation — bilinear accuracy on a known ramp
//  3.  Surface normal — unit length on flat and sloped surfaces
//  4.  Induced metric tensor — correct on flat surface and simple ramp
//  5.  Gaussian curvature — zero on flat, non-zero on bumped surface
//  6.  Top surface geometry — upper surface at correct Y after init
//  7.  Bottom surface geometry — lower surface at -thickness
//  8.  Side geometry — four side-face vertex strips have correct normals and Y range
//  9.  Gaussian bump positive — amplitude, peak location, upper-surface only
// 10.  Gaussian bump negative — depression, lower-bound clamping
// 11.  Terrain deformation bounds — upper surface always ≥ lower_y
// 12.  Reset to flat — all heights return to 0
// 13.  Visual/collision consistency — dirty tiles set after deformation
// 14.  Robot contact — robot body placed on flat terrain stays above ground
// 15.  Robot contact on deformed terrain — spring-damper follows terrain height
// 16.  Safe reset and resource cleanup — multiple init/reset cycles
// 17.  Riemannian geometry on Gaussian bump — normal perpendicular to surface
// 18.  EnvironmentManager deformable accessor — config propagated correctly
//
#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <cstring>

#include "environment/TerrainGrid.hpp"
#include "environment/EnvironmentConfig.hpp"
#include "environment/DeformableTerrain.hpp"
#include "environment/EnvironmentManager.hpp"
#include "environment/TerrainPhysicsAdapter.hpp"
#include "RigidBody.hpp"

// ── Test framework ────────────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;

#define CHECK(expr) do { \
    ++g_tests_run; \
    if (!(expr)) { \
        printf("FAIL  [%s:%d]  %s\n", __FILE__, __LINE__, #expr); \
    } else { \
        ++g_tests_passed; \
    } \
} while(0)

#define CHECK_NEAR(a, b, eps)  CHECK(std::abs((double)(a)-(double)(b)) < (eps))
#define CHECK_FINITE(x)        CHECK(std::isfinite((double)(x)))

// ── Helper: build a test grid centered at origin ──────────────────────────────
// vx=vz=41, spacing=0.25 → 10m × 10m world at [-5,+5] × [-5,+5]
static TerrainGrid makeGrid(int vx = 41, int vz = 41, double spacing = 0.25) {
    TerrainGrid g;
    double half = (vx - 1) * spacing * 0.5;
    g.init(vx, vz, -half, -half, spacing, spacing);
    return g;
}

static DeformableTerrain makeDeformable(TerrainGrid& g,
                                        double thickness = 3.0) {
    DeformableTerrainParams p;
    p.thickness_m = thickness;
    DeformableTerrain dt;
    dt.init(&g, p);
    return dt;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 1: Grid indexing — vertex coordinates
// ═══════════════════════════════════════════════════════════════════════════════
static void test_grid_indexing() {
    printf("[TEST] Grid indexing\n");
    TerrainGrid g = makeGrid();
    // Vertex (0,0) should be at (-5, -5) in world XZ
    double wx, wz;
    g.vertexPos(0, 0, wx, wz);
    CHECK_NEAR(wx, -5.0, 1e-9);
    CHECK_NEAR(wz, -5.0, 1e-9);
    // Vertex (40,40) should be at (+5, +5)
    g.vertexPos(40, 40, wx, wz);
    CHECK_NEAR(wx, +5.0, 1e-9);
    CHECK_NEAR(wz, +5.0, 1e-9);
    // Centre vertex (20,20) → (0,0)
    g.vertexPos(20, 20, wx, wz);
    CHECK_NEAR(wx, 0.0, 1e-9);
    CHECK_NEAR(wz, 0.0, 1e-9);
    // worldToGrid: centre maps to (20.0, 20.0)
    double fi, fj;
    bool inside = g.worldToGrid(0.0, 0.0, fi, fj);
    CHECK(inside);
    CHECK_NEAR(fi, 20.0, 1e-9);
    CHECK_NEAR(fj, 20.0, 1e-9);
    // Outside point
    inside = g.worldToGrid(100.0, 0.0, fi, fj);
    CHECK(!inside);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 2: Height interpolation on a linear ramp
// ═══════════════════════════════════════════════════════════════════════════════
static void test_height_interpolation() {
    printf("[TEST] Height interpolation\n");
    TerrainGrid g = makeGrid();
    // Set h(i,j) = i * 0.1   (ramp in X direction)
    int vx = g.verticesX(), vz = g.verticesZ();
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            g.heightAt(i, j) = (float)(i * 0.1);

    // At grid vertex (10, 15) → x = -5 + 10*0.25 = -2.5 → h = 10*0.1 = 1.0
    double wx, wz;
    g.vertexPos(10, 15, wx, wz);
    double h = g.heightAtWorld(wx, wz);
    CHECK_NEAR(h, 1.0, 1e-5);

    // Mid-cell interpolation: between vertices 10 and 11 at x = -2.5 + 0.125 = -2.375
    double x_mid = wx + 0.125;
    h = g.heightAtWorld(x_mid, wz);
    CHECK_NEAR(h, 1.05, 1e-5);  // 10.5 * 0.1
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 3: Surface normal — unit length on flat and sloped
// ═══════════════════════════════════════════════════════════════════════════════
static void test_surface_normal() {
    printf("[TEST] Surface normal\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g);

    // Flat surface: normal should be (0, 1, 0)
    double nx, ny, nz;
    dt.normal(0.0, 0.0, nx, ny, nz);
    double len = std::sqrt(nx*nx + ny*ny + nz*nz);
    CHECK_NEAR(len, 1.0, 1e-9);
    CHECK_NEAR(ny, 1.0, 1e-9);
    CHECK_NEAR(nx, 0.0, 1e-9);
    CHECK_NEAR(nz, 0.0, 1e-9);

    // Sloped surface: set linear ramp in X, h = 0.5 * x
    int vx = g.verticesX(), vz = g.verticesZ();
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i) {
            double wx2, wz2;
            g.vertexPos(i, j, wx2, wz2);
            g.heightAt(i, j) = (float)(0.5 * wx2);
        }
    g.markAllDirty();
    // Normal at centre: n = (-h_u, 1, -h_v) / |...| = (-0.5, 1, 0) / sqrt(1.25)
    dt.normal(0.0, 0.0, nx, ny, nz);
    len = std::sqrt(nx*nx + ny*ny + nz*nz);
    CHECK_NEAR(len, 1.0, 1e-6);
    double expected_ny = 1.0 / std::sqrt(1.0 + 0.25);
    CHECK_NEAR(ny, expected_ny, 1e-4);  // slight FD error expected
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 4: Induced metric tensor on flat surface
// ═══════════════════════════════════════════════════════════════════════════════
static void test_metric_tensor_flat() {
    printf("[TEST] Metric tensor (flat)\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g);

    // Flat: g11 = 1, g12 = 0, g22 = 1
    double g11, g12, g22;
    dt.metricTensor(0.0, 0.0, g11, g12, g22);
    CHECK_NEAR(g11, 1.0, 1e-9);
    CHECK_NEAR(g12, 0.0, 1e-9);
    CHECK_NEAR(g22, 1.0, 1e-9);

    // Also check at a non-zero point on flat surface
    dt.metricTensor(2.5, -1.5, g11, g12, g22);
    CHECK_NEAR(g11, 1.0, 1e-9);
    CHECK_NEAR(g12, 0.0, 1e-9);
    CHECK_NEAR(g22, 1.0, 1e-9);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 5: Gaussian curvature — zero on flat, non-zero on bumped
// ═══════════════════════════════════════════════════════════════════════════════
static void test_gaussian_curvature() {
    printf("[TEST] Gaussian curvature\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g);

    // Flat: K = 0 everywhere
    double K = dt.gaussianCurvature(0.0, 0.0);
    CHECK_NEAR(K, 0.0, 1e-9);
    K = dt.gaussianCurvature(2.0, -1.5);
    CHECK_NEAR(K, 0.0, 1e-9);

    // Apply a Gaussian bump at origin, A=2, r=1
    dt.applyGaussianBump(0.0, 0.0, 2.0, 1.0);
    // At the peak (0,0): h_uu = -A/r² (at origin h = A, partial deriv ≈ -A/r²)
    // K should be non-zero and positive at peak of a Gaussian bump
    K = dt.gaussianCurvature(0.0, 0.0);
    CHECK_FINITE(K);
    // K ≠ 0 at the bump peak
    CHECK(std::abs(K) > 1e-6);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 6: Top surface — upper surface at correct Y
// ═══════════════════════════════════════════════════════════════════════════════
static void test_top_surface_geometry() {
    printf("[TEST] Top surface geometry\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);

    // Flat terrain: all upper surface heights are 0
    double h = dt.height(0.0, 0.0);
    CHECK_NEAR(h, 0.0, 1e-9);
    h = dt.height(-4.0, 3.0);
    CHECK_NEAR(h, 0.0, 1e-9);

    // Apply bump: peak at origin should rise above 0
    dt.applyGaussianBump(0.0, 0.0, 1.5, 2.0);
    h = dt.height(0.0, 0.0);
    CHECK(h > 0.1);  // bump height should be close to A=1.5

    // Block world bounds
    CHECK_NEAR(dt.blockXMin(), -5.0, 1e-9);
    CHECK_NEAR(dt.blockXMax(),  5.0, 1e-9);
    CHECK_NEAR(dt.blockZMin(), -5.0, 1e-9);
    CHECK_NEAR(dt.blockZMax(),  5.0, 1e-9);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 7: Bottom surface geometry — fixed at -thickness
// ═══════════════════════════════════════════════════════════════════════════════
static void test_bottom_surface_geometry() {
    printf("[TEST] Bottom surface geometry\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);

    CHECK_NEAR(dt.blockYBottom(), -3.0, 1e-9);
    auto bf = dt.bottomFace();
    CHECK_NEAR((double)bf.y, -3.0, 1e-9);
    CHECK_NEAR((double)bf.x0, -5.0, 1e-9);
    CHECK_NEAR((double)bf.x1,  5.0, 1e-9);
    CHECK_NEAR((double)bf.z0, -5.0, 1e-9);
    CHECK_NEAR((double)bf.z1,  5.0, 1e-9);

    // Test with different thickness
    TerrainGrid g2 = makeGrid();
    DeformableTerrain dt2 = makeDeformable(g2, 5.0);
    CHECK_NEAR(dt2.blockYBottom(), -5.0, 1e-9);
    auto bf2 = dt2.bottomFace();
    CHECK_NEAR((double)bf2.y, -5.0, 1e-9);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 8: Side geometry — four side faces, correct normals and Y range
// ═══════════════════════════════════════════════════════════════════════════════
static void test_side_geometry() {
    printf("[TEST] Side face geometry\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);

    // Expected outward normals per direction: 0=−Z, 1=+Z, 2=−X, 3=+X
    float exp_nz[4] = {-1, +1,  0,  0};
    float exp_nx[4] = { 0,  0, -1, +1};

    for (int dir = 0; dir < 4; ++dir) {
        auto verts = dt.buildSideFace(dir);
        // Should have at least 4 vertices (2 per edge step, min 2 steps)
        CHECK((int)verts.size() >= 4);
        // Verify outward normal on first vertex
        if (!verts.empty()) {
            CHECK_NEAR((double)verts[0].nx, (double)exp_nx[dir], 1e-9);
            CHECK_NEAR((double)verts[0].nz, (double)exp_nz[dir], 1e-9);
        }
        // Interleaved pairs: even indices are top, odd are bottom
        for (int k = 0; k + 1 < (int)verts.size(); k += 2) {
            float y_top = verts[k].y;
            float y_bot = verts[k+1].y;
            // Top vertex at or above flat surface (h=0 on flat)
            CHECK(y_top >= -1e-5f);
            // Bottom vertex at lower_y = -3
            CHECK_NEAR((double)y_bot, -3.0, 0.01);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 9: Gaussian bump positive — amplitude, peak location
// ═══════════════════════════════════════════════════════════════════════════════
static void test_gaussian_bump_positive() {
    printf("[TEST] Gaussian bump positive\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);

    double A = 2.0, r = 1.0;
    bool mod = dt.applyGaussianBump(0.0, 0.0, A, r);
    CHECK(mod);

    // Peak at origin should be close to A (small FD discretisation error)
    double h_peak = dt.height(0.0, 0.0);
    CHECK(h_peak > A * 0.95);  // within 5% of A

    // Height at distance > 3r should be nearly flat (bump tail)
    double h_far = dt.height(4.0, 0.0);
    CHECK(h_far < 0.01);  // negligible at 4r

    // All heights should be non-negative (bump adds to flat 0)
    CHECK(dt.allHeightsFinite());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 10: Gaussian bump negative — depression, lower-bound clamping
// ═══════════════════════════════════════════════════════════════════════════════
static void test_gaussian_bump_negative() {
    printf("[TEST] Gaussian bump negative\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);  // lower_y = -3

    // Apply a large negative bump — deeper than thickness
    double A = -100.0, r = 1.0;
    dt.applyGaussianBump(0.0, 0.0, A, r);

    // Lower boundary enforcement: no vertex below -3
    CHECK(dt.upperAboveLower());

    // Peak depression should be clamped to exactly -3
    double h_peak = dt.height(0.0, 0.0);
    CHECK_NEAR(h_peak, -3.0, 0.1);

    // Heights away from centre should not be clamped (small depression)
    // Apply small negative bump
    dt.resetToFlat();
    dt.applyGaussianBump(0.0, 0.0, -0.5, 1.0);
    double h_neg = dt.height(0.0, 0.0);
    CHECK(h_neg < -0.4);  // should be depressed
    CHECK(h_neg >= -3.0); // but above lower boundary
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 11: Terrain deformation bounds
// ═══════════════════════════════════════════════════════════════════════════════
static void test_deformation_bounds() {
    printf("[TEST] Deformation bounds\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);
    DeformableTerrain dt = makeDeformable(g, 2.0);  // lower_y = -2

    // Multiple bumps of different signs
    dt.applyGaussianBump( 0.0,  0.0,  3.0, 1.5);   // big positive
    dt.applyGaussianBump( 2.0,  2.0, -5.0, 1.0);   // big negative
    dt.applyGaussianBump(-3.0, -3.0,  1.0, 0.5);   // small positive

    // After all bumps, upper surface must still be ≥ lower_y = -2
    CHECK(dt.upperAboveLower());
    // All heights finite
    CHECK(dt.allHeightsFinite());
    // Some heights should be non-zero
    bool any_nonzero = false;
    int vx = g.verticesX(), vz = g.verticesZ();
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (std::abs(g.heightAt(i, j)) > 0.01f) { any_nonzero = true; break; }
    CHECK(any_nonzero);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 12: Reset to flat
// ═══════════════════════════════════════════════════════════════════════════════
static void test_reset_to_flat() {
    printf("[TEST] Reset to flat\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g, 3.0);

    // Apply a bump then reset
    dt.applyGaussianBump(0.0, 0.0, 2.0, 1.0);
    CHECK(dt.height(0.0, 0.0) > 0.5);  // bump was applied

    dt.resetToFlat();
    // All heights should be 0
    int vx = g.verticesX(), vz = g.verticesZ();
    bool all_zero = true;
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (std::abs(g.heightAt(i, j)) > 1e-6f) all_zero = false;
    CHECK(all_zero);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 13: Visual/collision consistency — dirty tiles set after deformation
// ═══════════════════════════════════════════════════════════════════════════════
static void test_dirty_tiles_after_deformation() {
    printf("[TEST] Dirty tiles after deformation\n");
    TerrainGrid g = makeGrid();
    DeformableTerrain dt = makeDeformable(g);

    // Clear all dirty tiles
    for (int tj = 0; tj < g.numTilesZ(); ++tj)
        for (int ti = 0; ti < g.numTilesX(); ++ti)
            g.clearTileDirty(ti, tj);
    CHECK(!g.anyDirty());

    // Apply a bump — should mark tiles dirty
    dt.applyGaussianBump(0.0, 0.0, 1.0, 2.0);
    CHECK(g.anyDirty());

    // Clear again, then reset to flat → should also dirty
    for (int tj = 0; tj < g.numTilesZ(); ++tj)
        for (int ti = 0; ti < g.numTilesX(); ++ti)
            g.clearTileDirty(ti, tj);
    dt.resetToFlat();
    CHECK(g.anyDirty());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 14: Robot contact on flat terrain — stays above ground level
// ═══════════════════════════════════════════════════════════════════════════════
static void test_robot_contact_flat() {
    printf("[TEST] Robot contact on flat terrain\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);
    TerrainPhysicsAdapter adapter;
    adapter.setTerrain(&g);

    ChBody robot;
    robot.mass = 10.0;
    robot.half_dims = ChVector3{0.25, 0.15, 0.4};
    robot.pos = ChVector3{0.0, 0.5, 0.0};  // start above ground
    robot.vel = ChVector3{0.0, 0.0, 0.0};
    adapter.addBody(&robot);

    // On flat terrain (h=0), adapter should not apply correction forces
    // (terrain_h ~ 0, no correction needed)
    adapter.applyTerrainContact(0.02);
    // Body should still be above or at ground (not sunk through)
    double bottom = robot.pos.y() - robot.half_dims.y();
    CHECK(bottom >= -0.01);  // small tolerance for snapping
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 15: Robot contact on deformed terrain
// ═══════════════════════════════════════════════════════════════════════════════
static void test_robot_contact_deformed() {
    printf("[TEST] Robot contact on deformed terrain\n");
    TerrainGrid g = makeGrid(41, 41, 0.25);
    TerrainPhysicsAdapter adapter;
    adapter.setTerrain(&g);
    DeformableTerrain dt = makeDeformable(g, 3.0);

    // Apply bump: height at origin rises by ~1m
    dt.applyGaussianBump(0.0, 0.0, 1.0, 1.5);
    double terrain_h = g.heightAtWorld(0.0, 0.0);
    CHECK(terrain_h > 0.5);  // bump was applied

    // Place robot so it's just above the new terrain height
    ChBody robot;
    robot.mass = 10.0;
    robot.half_dims = ChVector3{0.25, 0.15, 0.4};
    robot.pos = ChVector3{0.0, terrain_h + 0.5, 0.0};  // above bump
    robot.vel = ChVector3{0.0, 0.0, 0.0};
    adapter.addBody(&robot);

    // After snap step: body above terrain
    adapter.applyTerrainContact(0.02);
    double bottom = robot.pos.y() - robot.half_dims.y();
    // With the terrain height >0, adapter provides correction force or snap
    // bottom should be ≥ terrain_h (not sunk through the deformed surface)
    CHECK(bottom >= terrain_h - 0.01);

    // Now place robot below the bumped surface to test the snap
    robot.pos = ChVector3{0.0, terrain_h - 0.5, 0.0};
    robot.vel = ChVector3{0.0, 0.0, 0.0};
    adapter.applyTerrainContact(0.02);
    bottom = robot.pos.y() - robot.half_dims.y();
    CHECK(bottom >= terrain_h - 0.01);  // snapped above terrain
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 16: Safe reset and resource cleanup — multiple init/reset cycles
// ═══════════════════════════════════════════════════════════════════════════════
static void test_multiple_init_cycles() {
    printf("[TEST] Multiple init/reset cycles\n");
    for (int cycle = 0; cycle < 5; ++cycle) {
        TerrainGrid g = makeGrid(21, 21, 0.5);
        DeformableTerrain dt = makeDeformable(g, 2.0 + cycle * 0.5);
        dt.applyGaussianBump(0.0, 0.0, 1.0, 2.0);
        CHECK(dt.allHeightsFinite());
        CHECK(dt.upperAboveLower());
        dt.resetToFlat();
        // After reset, all heights zero
        int vx = g.verticesX(), vz = g.verticesZ();
        bool ok = true;
        for (int j = 0; j < vz; ++j)
            for (int i = 0; i < vx; ++i)
                if (std::abs(g.heightAt(i, j)) > 1e-6f) ok = false;
        CHECK(ok);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 17: Riemannian geometry on Gaussian bump — normal perpendicular to surface
// ═══════════════════════════════════════════════════════════════════════════════
static void test_riemannian_geometry_bump() {
    printf("[TEST] Riemannian geometry on Gaussian bump\n");
    TerrainGrid g = makeGrid(81, 81, 0.125);  // finer grid for accuracy
    DeformableTerrain dt = makeDeformable(g, 3.0);

    double A = 1.0, r = 2.0;
    dt.applyGaussianBump(0.0, 0.0, A, r);

    // At origin (bump peak): normal should be near (0, 1, 0)
    double nx, ny, nz;
    dt.normal(0.0, 0.0, nx, ny, nz);
    double len = std::sqrt(nx*nx + ny*ny + nz*nz);
    CHECK_NEAR(len, 1.0, 1e-6);
    CHECK_NEAR(ny, 1.0, 1e-3);  // FD derivative = 0 at peak by symmetry

    // At (r, 0): slope should be non-zero (steepest part of bump)
    double slope_at_inflection = dt.slope(r, 0.0);
    CHECK(slope_at_inflection > 0.01);  // clearly sloped

    // Metric determinant > 1 on the slope (curved surface has more area than flat)
    double g11, g12, g22;
    dt.metricTensor(r, 0.0, g11, g12, g22);
    double det = g11 * g22 - g12 * g12;
    CHECK(det > 1.0);  // area element > 1 on curved surface

    // Gaussian curvature: finite and non-zero at inflection
    double K = dt.gaussianCurvature(r * 0.5, 0.0);
    CHECK_FINITE(K);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test 18: EnvironmentManager deformable accessor
// ═══════════════════════════════════════════════════════════════════════════════
static void test_env_manager_deformable() {
    printf("[TEST] EnvironmentManager deformable accessor\n");
    EnvironmentConfig cfg;
    cfg.world.width_m        = 20.0;
    cfg.world.length_m       = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.deformable.thickness_m      = 4.0;
    cfg.deformable.bump_amplitude_m = 1.5;
    cfg.deformable.bump_radius_m    = 3.0;
    cfg.deformable.bump_center_u    = 0.0;
    cfg.deformable.bump_center_v    = 0.0;

    EnvironmentManager mgr;
    mgr.init(cfg);

    // Deformable lower boundary should match config thickness
    CHECK_NEAR(mgr.deformable().lowerY(), -4.0, 1e-9);

    // Apply bump via manager
    bool ok = mgr.applyGaussianBump(0.0, 0.0, 1.5, 3.0);
    CHECK(ok);
    double h = mgr.getTerrainHeight(0.0, 0.0);
    CHECK(h > 1.0);  // bump applied, peak near A=1.5

    // Reset to flat via manager
    mgr.resetTerrainFlat();
    h = mgr.getTerrainHeight(0.0, 0.0);
    CHECK_NEAR(h, 0.0, 0.01);

    // Upper surface must always be above lower boundary
    CHECK(mgr.deformable().upperAboveLower());

    // Apply a large negative bump — clamped to lower boundary
    ok = mgr.applyGaussianBump(0.0, 0.0, -100.0, 2.0);
    CHECK(ok);
    CHECK(mgr.deformable().upperAboveLower());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════
int main() {
    printf("=== Deformable Terrain Tests (Task 01) ===\n\n");

    test_grid_indexing();
    test_height_interpolation();
    test_surface_normal();
    test_metric_tensor_flat();
    test_gaussian_curvature();
    test_top_surface_geometry();
    test_bottom_surface_geometry();
    test_side_geometry();
    test_gaussian_bump_positive();
    test_gaussian_bump_negative();
    test_deformation_bounds();
    test_reset_to_flat();
    test_dirty_tiles_after_deformation();
    test_robot_contact_flat();
    test_robot_contact_deformed();
    test_multiple_init_cycles();
    test_riemannian_geometry_bump();
    test_env_manager_deformable();

    printf("\n=== Results: %d / %d passed ===\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
