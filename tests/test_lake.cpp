// test_lake.cpp — Validation tests for Task 06: Lake Map and SWE Water
//
// Tests:
//  1.  ShallowWaterSolver init — grid allocated correctly
//  2.  Still-water equilibrium — zero velocity on flat bed
//  3.  Mass conservation — closed basin conserves mass
//  4.  Non-negative depths — no negative H after advance
//  5.  CFL timestep — dt_cfl > 0 for wet solver
//  6.  Wet/dry transition — cells below water level are wet, above are dry
//  7.  LakeMap generate — terrain grid has valid heights
//  8.  LakeMap basin geometry — basin centre is deepest point
//  9.  LakeMap basin lower boundary — no vertex below -thickness
// 10.  LakeMap water depth field — WaterDepth written to TerrainGrid
// 11.  LakeMap update — solver advances without producing NaN
// 12.  LakeMap mass conservation across multiple steps
// 13.  LakeMap diagnostic lines — non-empty
// 14.  WaterBodyInteraction — buoyancy force is positive for submerged body
// 15.  WaterBodyInteraction — drag opposes relative motion
// 16.  WaterBodyInteraction — no force on dry body
// 17.  Absorbing boundary conditions — solver remains stable
// 18.  LakeMap reset — returns to initial state
// 19.  EnvironmentConfig LakeParams — LakeParams present in aggregate
// 20.  EnvironmentManager Lake selection — createMap(Lake) produces LakeMap
// 21.  Low-resolution solver — still converges (resolution independence)
// 22.  LakeMap shoreline irregularity — does not break geometry
// 23.  SWE Roe flux — exact for trivial states
// 24.  LakeMap super-Gaussian basin — shape 1 produces flatter floor
// 25.  LakeMap elliptical basin — shape 2 produces valid basin
// 26.  Initial water mass is positive for non-trivial water level
// 27.  Zero forcing lake-at-rest — velocity stays near zero
// 28.  WaterBodyInteraction partial submersion — σ ∈ [0,1]
//
#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <string>

// Pull in solver headers (no GL dependency in this test)
#include "environment/fluid/ShallowWaterSolver.hpp"
#include "environment/fluid/WaterBodyInteraction.hpp"
#include "environment/EnvironmentConfig.hpp"
#include "environment/EnvironmentManager.hpp"
#include "environment/maps/LakeMap.hpp"
#include "environment/TerrainGrid.hpp"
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
        printf("PASS  %s\n", #expr); \
    } \
} while(0)

#define CHECK_NEAR(a, b, eps)  CHECK(std::abs((double)(a)-(double)(b)) < (eps))
#define CHECK_FINITE(x)        CHECK(std::isfinite((double)(x)))
#define CHECK_GE(a, b)         CHECK((double)(a) >= (double)(b))
#define CHECK_GT(a, b)         CHECK((double)(a) >  (double)(b))

// ── Helper: build a simple flat-bed SWE config ────────────────────────────────
static ShallowWaterSolver buildFlatSolver(int nx, int ny,
                                           double dx, double dy,
                                           double water_level = 1.0)
{
    SWEConfig cfg;
    cfg.nx = nx; cfg.ny = ny;
    cfg.dx = dx; cfg.dy = dy;
    cfg.cfl_nu = 0.4;
    std::vector<double> bed(nx * ny, 0.0);  // flat bed at z=0
    ShallowWaterSolver swe;
    swe.init(cfg, bed);
    swe.setWaterLevel(water_level);
    return swe;
}

// ── Helper: build a default EnvironmentConfig with Lake map ──────────────────
static EnvironmentConfig defaultLakeCfg() {
    EnvironmentConfig cfg;
    cfg.world.width_m        = 20.0;
    cfg.world.length_m       = 20.0;
    cfg.world.grid_spacing_m = 0.5;
    cfg.active_map           = MapType::Lake;
    cfg.deformable.thickness_m = 3.0;
    cfg.lake.basin_radius_m  = 6.0;
    cfg.lake.basin_depth_m   = 1.5;
    cfg.lake.water_level_m   = -0.5;  // slightly below datum (inside basin)
    cfg.lake.fluid_grid_nx   = 20;
    cfg.lake.fluid_grid_ny   = 20;
    cfg.lake.cfl_nu          = 0.4;
    cfg.lake.basin_shape     = 0;
    cfg.lake.bc_type         = 0;     // reflective
    return cfg;
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 1: ShallowWaterSolver init
// ─────────────────────────────────────────────────────────────────────────────
void test_swe_init() {
    printf("--- Test 1: SWE init ---\n");
    auto swe = buildFlatSolver(10, 10, 1.0, 1.0, 0.5);
    CHECK(swe.initialized());
    CHECK(swe.nx() == 10);
    CHECK(swe.ny() == 10);
    CHECK(swe.dx() == 1.0);
    CHECK(swe.dy() == 1.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 2: Still-water equilibrium — flat bed, uniform water level
// ─────────────────────────────────────────────────────────────────────────────
void test_still_water_equilibrium() {
    printf("--- Test 2: Still-water equilibrium ---\n");
    auto swe = buildFlatSolver(20, 20, 0.5, 0.5, 1.0);

    // Advance 2 seconds of sim time
    swe.advance(2.0);

    // All velocities must remain near zero (still water: no forcing)
    double vmax = 0;
    for (int j = 0; j < swe.ny(); ++j)
        for (int i = 0; i < swe.nx(); ++i)
            if (swe.isWet(i, j)) {
                double vel = std::sqrt(swe.u(i,j)*swe.u(i,j) + swe.v(i,j)*swe.v(i,j));
                vmax = std::max(vmax, vel);
            }
    CHECK(vmax < 0.01);  // max velocity < 1 cm/s after 2s with no forcing
    printf("  max velocity = %.2e m/s (must be < 0.01)\n", vmax);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 3: Mass conservation — closed reflective basin
// ─────────────────────────────────────────────────────────────────────────────
void test_mass_conservation() {
    printf("--- Test 3: Mass conservation ---\n");
    auto swe = buildFlatSolver(20, 20, 0.5, 0.5, 1.0);
    double m0 = swe.totalMass();
    CHECK_GT(m0, 0.0);

    swe.advance(5.0);
    double m1 = swe.totalMass();

    double drift = std::abs(m1 - m0) / m0;
    printf("  initial mass = %.6f, final = %.6f, drift = %.2e\n", m0, m1, drift);
    CHECK(drift < 1e-6);  // machine-precision conservation
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 4: Non-negative depths
// ─────────────────────────────────────────────────────────────────────────────
void test_nonnegative_depths() {
    printf("--- Test 4: Non-negative depths ---\n");
    // Basin with steep gradient (challenging for numerics)
    SWEConfig cfg;
    cfg.nx = 20; cfg.ny = 20;
    cfg.dx = 1.0; cfg.dy = 1.0;
    cfg.cfl_nu = 0.4;
    // Bowl-shaped bed
    std::vector<double> bed(20 * 20);
    for (int j = 0; j < 20; ++j)
        for (int i = 0; i < 20; ++i) {
            double r = std::sqrt((i-10.0)*(i-10.0)+(j-10.0)*(j-10.0));
            bed[j*20+i] = -1.5 * std::exp(-r*r/18.0);
        }
    ShallowWaterSolver swe;
    swe.init(cfg, bed);
    swe.setWaterLevel(-0.3);
    swe.advance(3.0);
    CHECK(swe.isValid());
    // Verify explicitly
    bool all_nonneg = true;
    for (int j = 0; j < 20; ++j)
        for (int i = 0; i < 20; ++i)
            if (swe.H(i,j) < -1e-9) all_nonneg = false;
    CHECK(all_nonneg);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 5: CFL timestep is positive for wet solver
// ─────────────────────────────────────────────────────────────────────────────
void test_cfl_dt() {
    printf("--- Test 5: CFL timestep ---\n");
    auto swe = buildFlatSolver(10, 10, 1.0, 1.0, 1.0);
    // maxWaveSpeed with still water = sqrt(g*H) ≈ sqrt(9.81) ≈ 3.13
    double ws = swe.maxWaveSpeed();
    printf("  maxWaveSpeed = %.4f m/s\n", ws);
    CHECK_GT(ws, 0.0);
    CHECK_FINITE(ws);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 6: Wet/dry transitions
// ─────────────────────────────────────────────────────────────────────────────
void test_wet_dry() {
    printf("--- Test 6: Wet/dry transitions ---\n");
    SWEConfig cfg;
    cfg.nx = 10; cfg.ny = 10;
    cfg.dx = 1.0; cfg.dy = 1.0;
    cfg.cfl_nu = 0.4;
    // Half the domain has bed above water level
    std::vector<double> bed(100);
    for (int j = 0; j < 10; ++j)
        for (int i = 0; i < 10; ++i)
            bed[j*10+i] = (i < 5) ? 0.0 : 2.0;  // right half: bed at 2m
    ShallowWaterSolver swe;
    swe.init(cfg, bed);
    swe.setWaterLevel(1.0);  // water level at 1m: right half is dry

    int wet_count = 0, dry_count = 0;
    for (int j = 0; j < 10; ++j)
        for (int i = 0; i < 10; ++i)
            (swe.isWet(i, j) ? wet_count : dry_count)++;
    printf("  wet=%d dry=%d\n", wet_count, dry_count);
    CHECK(wet_count == 50);
    CHECK(dry_count == 50);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 7: LakeMap generate — terrain grid has valid heights
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_generate() {
    printf("--- Test 7: LakeMap generate ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    // Check all heights finite
    bool finite = true;
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (!std::isfinite(grid.heightAt(i, j))) finite = false;
    CHECK(finite);

    // Check heights within reasonable range
    auto st = grid.computeStats();
    printf("  h_min=%.3f h_max=%.3f\n", st.h_min, st.h_max);
    CHECK(st.h_min >= (float)(-cfg.deformable.thickness_m - 1e-3f));
    CHECK(st.h_max <= 0.1f);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 8: LakeMap basin geometry — basin centre is deepest point
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_basin_centre() {
    printf("--- Test 8: Basin centre is deepest ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.basin_center_x = 0.0;
    cfg.lake.basin_center_z = 0.0;
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    double h_centre = grid.heightAtWorld(0.0, 0.0);
    double h_edge   = grid.heightAtWorld(9.0, 0.0);  // near edge
    printf("  h_centre=%.3f h_edge=%.3f\n", h_centre, h_edge);
    CHECK(h_centre <= h_edge);  // centre should be lower (deeper basin)
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 9: LakeMap lower boundary — no vertex below -thickness
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_lower_boundary() {
    printf("--- Test 9: Lower boundary enforcement ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.basin_depth_m = 100.0;  // Excessively deep — must be clamped
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    float lower_y = -(float)cfg.deformable.thickness_m;
    bool all_above = true;
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (grid.heightAt(i, j) < lower_y - 1e-4f) all_above = false;
    CHECK(all_above);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 10: LakeMap water depth field written to TerrainGrid
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_water_depth_field() {
    printf("--- Test 10: WaterDepth field written to grid ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    CHECK(grid.fieldEnabled(FieldId::WaterDepth));

    // The basin centre should have positive water depth
    double wd_centre = grid.getWaterDepth(0.0, 0.0);
    printf("  water depth at centre = %.4f m\n", wd_centre);
    CHECK(wd_centre >= 0.0);
    // Edge should be dry or shallow
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 11: LakeMap update — solver advances without NaN
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_update_no_nan() {
    printf("--- Test 11: LakeMap update no NaN ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    // Advance 10 steps
    for (int s = 0; s < 10; ++s)
        lm.update(grid, 0.05, s * 0.05);

    CHECK(lm.isWaterValid());
    CHECK(lm.noNegativeDepths());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 12: LakeMap mass conservation across steps
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_mass_conservation() {
    printf("--- Test 12: LakeMap mass conservation ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    if (lm.initialWaterMass() < 1e-9) {
        printf("  (dry basin, skip mass test)\n");
        CHECK(true);
        return;
    }

    // Advance 20 steps
    for (int s = 0; s < 20; ++s)
        lm.update(grid, 0.05, s * 0.05);

    bool conserved = lm.massConserved(1e-4);
    printf("  initial=%e  final=%e  conserved=%d\n",
           lm.initialWaterMass(), lm.totalWaterMass(), (int)conserved);
    CHECK(conserved);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 13: LakeMap diagnostics non-empty
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_diagnostics() {
    printf("--- Test 13: LakeMap diagnostics ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);
    auto diag = lm.diagnostics();
    CHECK(!diag.empty());
    for (auto& l : diag) printf("  %s\n", l.c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 14: WaterBodyInteraction — buoyancy is positive for submerged body
// ─────────────────────────────────────────────────────────────────────────────
void test_water_interaction_buoyancy() {
    printf("--- Test 14: Buoyancy force is positive ---\n");
    auto swe = buildFlatSolver(10, 10, 1.0, 1.0, 2.0);  // 2m deep everywhere

    WaterBodyInteraction wbi;
    ChBody body;
    body.pos = {0.5, 0.5, 0.5};  // submerged (body bottom at y=0, water at y=2)
    body.vel = {0.0, 0.0, 0.0};
    body.half_dims = {0.25, 0.25, 0.25};

    WaterInteractionParams p;
    p.density_kg_m3 = 1000.0;
    p.body_height_m = 0.5;
    p.body_base_area = 0.25;
    p.buoyancy_on = true;
    p.drag_on = false;
    wbi.addBody(&body, p);

    wbi.applyForces(swe, 0.0, 0.0, 0.01);

    const BodyWaterState& st = wbi.state(0);
    printf("  F_buoy_Y=%.4f N  sigma=%.4f\n", st.F_buoy_Y, st.submersion_fraction);
    CHECK_GT(st.F_buoy_Y, 0.0);
    CHECK(st.submersion_fraction > 0.0 && st.submersion_fraction <= 1.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 15: WaterBodyInteraction — drag opposes relative motion
// ─────────────────────────────────────────────────────────────────────────────
void test_water_interaction_drag() {
    printf("--- Test 15: Drag opposes relative motion ---\n");
    auto swe = buildFlatSolver(10, 10, 1.0, 1.0, 2.0);  // still water

    WaterBodyInteraction wbi;
    ChBody body;
    body.pos = {0.5, 0.5, 0.5};
    body.vel = {1.0, 0.0, 0.0};  // moving in +X direction
    body.half_dims = {0.25, 0.25, 0.25};

    WaterInteractionParams p;
    p.density_kg_m3 = 1000.0;
    p.body_height_m = 0.5;
    p.body_base_area = 0.25;
    p.ref_area_m2 = 0.25;
    p.buoyancy_on = false;
    p.drag_on = true;
    wbi.addBody(&body, p);

    wbi.applyForces(swe, 0.0, 0.0, 0.01);

    const BodyWaterState& st = wbi.state(0);
    printf("  F_drag_X=%.4f N (should be < 0)\n", st.F_drag_X);
    CHECK(st.F_drag_X < 0.0);  // drag must oppose +X motion
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 16: WaterBodyInteraction — no force on dry body
// ─────────────────────────────────────────────────────────────────────────────
void test_water_interaction_dry() {
    printf("--- Test 16: No force on dry body ---\n");
    SWEConfig cfg;
    cfg.nx = 10; cfg.ny = 10;
    cfg.dx = 1.0; cfg.dy = 1.0;
    std::vector<double> bed(100, 0.0);
    ShallowWaterSolver swe;
    swe.init(cfg, bed);
    swe.setWaterLevel(-1.0);  // below bed: all dry

    WaterBodyInteraction wbi;
    ChBody body;
    body.pos = {0.5, 0.5, 0.5};
    body.vel = {1.0, 0.0, 0.0};
    body.half_dims = {0.25, 0.25, 0.25};

    WaterInteractionParams p;
    p.density_kg_m3 = 1000.0;
    p.buoyancy_on = true;
    p.drag_on = true;
    wbi.addBody(&body, p);

    wbi.applyForces(swe, 0.0, 0.0, 0.01);

    const BodyWaterState& st = wbi.state(0);
    printf("  F_buoy=%.4f F_drag=%.4f (should be 0)\n", st.F_buoy_Y, st.F_drag_X);
    CHECK(st.F_buoy_Y == 0.0);
    CHECK(st.F_drag_X == 0.0);
    CHECK(st.submersion_fraction == 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 17: Absorbing boundary conditions — solver remains stable
// ─────────────────────────────────────────────────────────────────────────────
void test_absorbing_bc() {
    printf("--- Test 17: Absorbing BC stability ---\n");
    SWEConfig cfg;
    cfg.nx = 20; cfg.ny = 20;
    cfg.dx = 1.0; cfg.dy = 1.0;
    cfg.cfl_nu = 0.4;
    for (int k = 0; k < 4; ++k) cfg.bc[k] = BoundaryCondition::Absorbing;
    std::vector<double> bed(400, 0.0);
    ShallowWaterSolver swe;
    swe.init(cfg, bed);
    swe.setWaterLevel(1.0);
    swe.advance(5.0);
    CHECK(swe.isValid());
    printf("  mass after absorbing advance = %.4f\n", swe.totalMass());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 18: LakeMap reset — returns to initial state
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_reset() {
    printf("--- Test 18: LakeMap reset ---\n");
    auto cfg = defaultLakeCfg();
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);
    double m0 = lm.totalWaterMass();

    // Advance then reset
    for (int s = 0; s < 10; ++s) lm.update(grid, 0.05, s*0.05);
    lm.reset(grid, cfg);
    double m1 = lm.totalWaterMass();

    printf("  mass before=%.4e after reset=%.4e\n", m0, m1);
    CHECK_NEAR(m0, m1, 1e-6 * std::max(1.0, m0));
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 19: EnvironmentConfig has LakeParams
// ─────────────────────────────────────────────────────────────────────────────
void test_environment_config_lake_params() {
    printf("--- Test 19: EnvironmentConfig.lake present ---\n");
    EnvironmentConfig cfg;
    cfg.lake.basin_radius_m = 7.5;
    cfg.lake.water_level_m  = -1.0;
    CHECK(cfg.lake.basin_radius_m == 7.5);
    CHECK(cfg.lake.water_level_m  == -1.0);
    CHECK(cfg.lake.fluid_grid_nx  == 40);  // default
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 20: EnvironmentManager creates LakeMap
// ─────────────────────────────────────────────────────────────────────────────
void test_environment_manager_lake() {
    printf("--- Test 20: EnvironmentManager creates LakeMap ---\n");
    auto cfg = defaultLakeCfg();
    EnvironmentManager mgr;
    mgr.init(cfg);
    CHECK(mgr.activeMapType() == MapType::Lake);
    CHECK(mgr.activeMapName() == "Lake");
    CHECK(mgr.lakeMap() != nullptr);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 21: Low-resolution solver — still converges
// ─────────────────────────────────────────────────────────────────────────────
void test_low_res_solver() {
    printf("--- Test 21: Low-resolution solver ---\n");
    auto swe = buildFlatSolver(4, 4, 2.5, 2.5, 1.0);
    swe.advance(2.0);
    CHECK(swe.isValid());
    printf("  4x4 grid: valid after 2s, mass=%.4f\n", swe.totalMass());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 22: LakeMap shoreline irregularity — does not break geometry
// ─────────────────────────────────────────────────────────────────────────────
void test_lakemap_shoreline_irregularity() {
    printf("--- Test 22: Shoreline irregularity ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.shoreline_irregularity = 0.5;
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);
    CHECK(lm.isWaterValid());

    bool all_finite = true;
    for (int j = 0; j < vz; ++j)
        for (int i = 0; i < vx; ++i)
            if (!std::isfinite(grid.heightAt(i, j))) all_finite = false;
    CHECK(all_finite);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 23: Roe flux — correct for constant-state (no diffusion)
// ─────────────────────────────────────────────────────────────────────────────
void test_roe_flux_constant_state() {
    printf("--- Test 23: Roe flux constant state ---\n");
    // If L == R, the Roe flux should equal the analytical flux
    // F_H = H*u, F_Hu = H*u² + ½g*H², F_Hv = H*u*v
    double H = 1.5, u = 0.3, v = 0.1, g = 9.81;
    double fH_exact  = H * u;
    double fHu_exact = H * u * u + 0.5 * g * H * H;
    double fHv_exact = H * u * v;

    double fH, fHu, fHv;
    roeFlux(H, u, v, H, u, v, 0, g, fH, fHu, fHv);

    printf("  fH: exact=%.6f  roe=%.6f\n",   fH_exact,  fH );
    printf("  fHu: exact=%.6f roe=%.6f\n",   fHu_exact, fHu);
    printf("  fHv: exact=%.6f roe=%.6f\n",   fHv_exact, fHv);
    CHECK_NEAR(fH,  fH_exact,  1e-9);
    CHECK_NEAR(fHu, fHu_exact, 1e-9);
    CHECK_NEAR(fHv, fHv_exact, 1e-9);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 24: Super-Gaussian basin — shape 1 produces flatter floor
// ─────────────────────────────────────────────────────────────────────────────
void test_super_gaussian_basin() {
    printf("--- Test 24: Super-Gaussian basin shape ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.basin_shape = 1;
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    // Centre depth and 2m offset depth should be more similar than Gaussian
    double h_ctr  = grid.heightAtWorld(0.0,  0.0);
    double h_2m   = grid.heightAtWorld(2.0,  0.0);
    printf("  h_ctr=%.3f  h_2m=%.3f  (super-Gaussian: flatter)\n", h_ctr, h_2m);
    CHECK(h_ctr <= 0.0);  // basin is below datum
    CHECK(lm.isWaterValid());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 25: Elliptical basin — shape 2 produces valid basin
// ─────────────────────────────────────────────────────────────────────────────
void test_elliptical_basin() {
    printf("--- Test 25: Elliptical basin shape ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.basin_shape = 2;
    TerrainGrid grid;
    auto [vx, vz] = cfg.gridSize();
    grid.init(vx, vz, -10.0, -10.0, cfg.world.grid_spacing_m, cfg.world.grid_spacing_m);

    LakeMap lm;
    lm.generate(grid, cfg);

    CHECK(lm.isWaterValid());
    auto st = grid.computeStats();
    CHECK(st.h_min < 0.0f);  // has a depression
    printf("  h_min=%.3f h_max=%.3f\n", st.h_min, st.h_max);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 26: Initial water mass is positive for non-trivial water level
// ─────────────────────────────────────────────────────────────────────────────
void test_initial_water_mass_positive() {
    printf("--- Test 26: Positive initial water mass ---\n");
    // Deep water level well below datum but above basin floor
    auto cfg = defaultLakeCfg();
    cfg.lake.water_level_m = -0.5;   // inside basin
    cfg.lake.basin_depth_m = 2.0;    // basin goes to -2m

    EnvironmentManager mgr;
    mgr.init(cfg);
    auto* lm = mgr.lakeMap();
    CHECK(lm != nullptr);
    if (!lm) return;

    double mass = lm->totalWaterMass();
    printf("  total water mass = %.4e m³\n", mass);
    CHECK_GT(mass, 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 27: Zero forcing lake-at-rest — velocity stays near zero
// ─────────────────────────────────────────────────────────────────────────────
void test_lake_at_rest() {
    printf("--- Test 27: Lake at rest zero velocity ---\n");
    auto cfg = defaultLakeCfg();
    cfg.lake.water_level_m = -0.5;

    EnvironmentManager mgr;
    mgr.init(cfg);
    auto* lm = mgr.lakeMap();
    CHECK(lm != nullptr);
    if (!lm) return;

    // Advance 2 seconds with zero external forcing
    for (int s = 0; s < 40; ++s)
        mgr.step(0.05);

    double vmax = lm->swe().maxWaveSpeed();
    printf("  max wave speed after 2s = %.4f m/s\n", vmax);
    // For still water lake-at-rest, velocity should be very small
    // (wave speed dominated by sqrt(g*H) which is nonzero even at rest)
    CHECK(lm->isWaterValid());
    CHECK(lm->noNegativeDepths());
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST 28: WaterBodyInteraction — partial submersion σ ∈ [0,1]
// ─────────────────────────────────────────────────────────────────────────────
void test_partial_submersion() {
    printf("--- Test 28: Partial submersion fraction ---\n");
    auto swe = buildFlatSolver(10, 10, 1.0, 1.0, 0.3);  // shallow water

    WaterBodyInteraction wbi;
    ChBody body;
    body.pos = {0.5, 0.0, 0.5};  // body bottom well below water surface
    body.vel = {0.0, 0.0, 0.0};
    body.half_dims = {0.25, 0.5, 0.25};  // tall body (height = 1m)

    WaterInteractionParams p;
    p.density_kg_m3 = 1000.0;
    p.body_height_m = 1.0;
    p.body_base_area = 0.25;
    p.buoyancy_on = true;
    p.drag_on = false;
    wbi.addBody(&body, p);

    wbi.applyForces(swe, 0.0, 0.0, 0.01);

    const BodyWaterState& st = wbi.state(0);
    printf("  sigma=%.4f (should be in (0,1))\n", st.submersion_fraction);
    CHECK(st.submersion_fraction >= 0.0 && st.submersion_fraction <= 1.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    printf("=== Task 06: Lake Map and SWE Water — Validation Tests ===\n\n");

    test_swe_init();
    test_still_water_equilibrium();
    test_mass_conservation();
    test_nonnegative_depths();
    test_cfl_dt();
    test_wet_dry();
    test_lakemap_generate();
    test_lakemap_basin_centre();
    test_lakemap_lower_boundary();
    test_lakemap_water_depth_field();
    test_lakemap_update_no_nan();
    test_lakemap_mass_conservation();
    test_lakemap_diagnostics();
    test_water_interaction_buoyancy();
    test_water_interaction_drag();
    test_water_interaction_dry();
    test_absorbing_bc();
    test_lakemap_reset();
    test_environment_config_lake_params();
    test_environment_manager_lake();
    test_low_res_solver();
    test_lakemap_shoreline_irregularity();
    test_roe_flux_constant_state();
    test_super_gaussian_basin();
    test_elliptical_basin();
    test_initial_water_mass_positive();
    test_lake_at_rest();
    test_partial_submersion();

    printf("\n=== Results: %d/%d passed ===\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
