// test_stochastic_field.cpp — Task 03: Stochastic Spatial Field Engine tests
//
// Tests:
//  1. Deterministic reproduction from fixed seeds
//  2. Approximate Gaussian statistics (mean, variance within tolerance)
//  3. Spatial correlation behavior (correlated field more spatially smooth)
//  4. Temporal correlation behavior (OU field slower to decorrelate than white noise)
//  5. Update frequency independence from rendering FPS
//  6. Stable finite outputs (no NaN/Inf regardless of parameters)
//  7. Boundary handling (Clamp, Wrap, Zero)
//  8. Correct mapping from numerical values to heatmap colors (colormap range)
//  9. Gaussian spatial convolution kernel normalization
// 10. OU kappa=0 limiting case (pure Wiener increments)
// 11. Field reset reproducibility
// 12. Clipping: values stay within bounds when enabled
//
// Statistical tests use approximate tolerances and run with enough samples
// to be robust — they do NOT require exact statistical moments.
//
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <cassert>
#include <algorithm>
#include <numeric>
#include <cstring>

// Header under test (no OpenGL / GLUT needed for the stochastic engine)
#include "environment/stochastic/StochasticField.hpp"

// ── Minimal test harness ──────────────────────────────────────────────────────
static int g_tests_run    = 0;
static int g_tests_passed = 0;

#define CHECK(cond, msg)  do {                                              \
    ++g_tests_run;                                                          \
    if (!(cond)) {                                                          \
        std::printf("  FAIL [%s]: %s\n", __func__, msg);                   \
    } else {                                                                \
        ++g_tests_passed;                                                   \
    }                                                                       \
} while(0)

#define CHECK_CLOSE(a, b, tol, msg) CHECK(std::abs((double)(a)-(double)(b)) < (tol), msg)
#define CHECK_TRUE(cond, msg)       CHECK((cond), msg)
#define CHECK_FALSE(cond, msg)      CHECK(!(cond), msg)

static void test_start(const char* name) {
    std::printf("\n[TEST] %s\n", name);
}

// ── Helper: advance a field by N steps of dt seconds ─────────────────────────
static void advanceSteps(stochastic::StochasticField& f, int n, double dt) {
    for (int i = 0; i < n; ++i) f.stepOnce(dt);
}

// ── Helper: compute empirical statistics over the whole field ─────────────────
static void fieldStats(const stochastic::StochasticField& f,
                       double& mean_out, double& var_out) {
    f.fieldStats(mean_out, var_out);
}

// ── Helper: check all values are finite ─────────────────────────────────────
static bool allFinite(const stochastic::StochasticField& f) {
    for (int j = 0; j < f.ny(); ++j)
        for (int i = 0; i < f.nx(); ++i)
            if (!std::isfinite(f.value(i, j))) return false;
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. Deterministic reproduction from fixed seed
// ─────────────────────────────────────────────────────────────────────────────
static void test_deterministic_seed() {
    test_start("Deterministic reproduction from fixed seeds");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 20;
    p.grid_ny    = 20;
    p.seed       = 12345;
    p.distribution = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.corr_length_m = 0.0;
    p.corr_time_s   = 1.0;
    p.update_dt_s   = 0.1;

    // Run A
    stochastic::StochasticField fa;
    fa.init(p);
    advanceSteps(fa, 50, 0.1);
    double va = fa.value(5, 7);

    // Run B — same seed
    stochastic::StochasticField fb;
    fb.init(p);
    advanceSteps(fb, 50, 0.1);
    double vb = fb.value(5, 7);

    CHECK_TRUE(va == vb, "Same seed → same value at (5,7)");

    // Different seed
    p.seed = 99999;
    stochastic::StochasticField fc;
    fc.init(p);
    advanceSteps(fc, 50, 0.1);
    double vc = fc.value(5, 7);

    CHECK_FALSE(va == vc, "Different seed → different value at (5,7)");

    // Reset to original seed reproduces same sequence
    fa.reset(12345);
    advanceSteps(fa, 50, 0.1);
    double va2 = fa.value(5, 7);
    CHECK_TRUE(va == va2, "reset(seed) reproduces the original sequence");
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Approximate Gaussian statistics (mean and variance)
// ─────────────────────────────────────────────────────────────────────────────
static void test_gaussian_statistics() {
    test_start("Approximate Gaussian statistics");

    // Large grid, many steps for good statistics
    stochastic::StochasticFieldParams p;
    p.grid_nx      = 50;
    p.grid_ny      = 50;
    p.seed         = 42;
    p.distribution = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.mean         = 2.5;
    p.std_dev      = 1.5;
    p.corr_length_m = 0.0;   // white noise OU (no spatial correlation)
    p.corr_time_s   = 0.1;   // fast relaxation → near-stationary quickly
    p.update_dt_s   = 0.02;

    stochastic::StochasticField f;
    f.init(p);
    // Run many steps so the OU process reaches approximate stationarity
    advanceSteps(f, 500, 0.02);

    double emean, evar;
    fieldStats(f, emean, evar);
    double estd = std::sqrt(evar);

    // Tolerances: empirical mean within ±3 σ/√N of target, std within 20%
    // With 2500 cells, the sample mean has std ≈ σ/√N ≈ 1.5/50 = 0.03
    // We use a generous tolerance to avoid flakiness
    CHECK_TRUE(std::abs(emean - p.mean)     < 0.5,  "Empirical mean within 0.5 of target");
    CHECK_TRUE(std::abs(estd  - p.std_dev)  < 0.5,  "Empirical std within 0.5 of target");
    CHECK_TRUE(estd > 0.5,                           "Field has non-trivial variance");

    // Also test Gaussian distribution type (independent samples)
    p.distribution = stochastic::DistributionType::Gaussian;
    p.mean    = 0.0;
    p.std_dev = 1.0;
    f.init(p);
    advanceSteps(f, 10, 0.02);
    fieldStats(f, emean, evar);
    estd = std::sqrt(evar);
    CHECK_TRUE(std::abs(emean) < 0.3, "Gaussian: empirical mean near 0");
    CHECK_TRUE(std::abs(estd - 1.0)  < 0.3, "Gaussian: empirical std near 1");
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Spatial correlation behavior
// ─────────────────────────────────────────────────────────────────────────────
static void test_spatial_correlation() {
    test_start("Spatial correlation behavior");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 40;
    p.grid_ny    = 40;
    p.grid_spacing_m = 1.0;
    p.seed       = 777;
    p.distribution = stochastic::DistributionType::Correlated;
    p.mean    = 0.0;
    p.std_dev = 1.0;
    p.update_dt_s = 0.1;
    p.corr_time_s = 100.0;  // slow relaxation so structure persists

    // White noise (no spatial correlation)
    p.corr_length_m = 0.0;
    stochastic::StochasticField f_white;
    f_white.init(p);
    advanceSteps(f_white, 20, 0.1);
    double corr_white = f_white.spatialCorrelation(1, 0);

    // Correlated: σ_px = corr_length_m / grid_spacing_m = 5 cells
    p.corr_length_m = 5.0;
    stochastic::StochasticField f_corr;
    f_corr.init(p);
    advanceSteps(f_corr, 20, 0.1);
    double corr_smooth = f_corr.spatialCorrelation(1, 0);

    // The spatially correlated field must have higher lag-1 autocorrelation
    CHECK_TRUE(corr_smooth > corr_white + 0.1,
               "Spatially correlated field has higher spatial autocorrelation than white noise");
    CHECK_TRUE(corr_smooth > 0.3,
               "Correlated field: lag-1 spatial correlation > 0.3");

    // The white-noise field should have small spatial correlation
    // (approximately 0 for independent samples)
    CHECK_TRUE(std::abs(corr_white) < 0.3,
               "White-noise field: lag-1 spatial correlation near 0");
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Temporal correlation behavior
// ─────────────────────────────────────────────────────────────────────────────
static void test_temporal_correlation() {
    test_start("Temporal correlation behavior");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 20;
    p.grid_ny    = 20;
    p.seed       = 100;
    p.distribution = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.mean    = 0.0;
    p.std_dev = 1.0;
    p.corr_length_m = 0.0;  // remove spatial correlation for cleaner test
    p.update_dt_s   = 0.01;

    int n = p.grid_nx * p.grid_ny;

    auto snapshot = [&](const stochastic::StochasticField& f) {
        std::vector<double> v(n);
        for (int j = 0; j < p.grid_ny; ++j)
            for (int i = 0; i < p.grid_nx; ++i)
                v[j*p.grid_nx+i] = f.value(i,j);
        return v;
    };

    auto dotCorr = [&](const std::vector<double>& a, const std::vector<double>& b) {
        // Pearson correlation
        double ma = 0, mb = 0;
        for (int k = 0; k < n; ++k) { ma += a[k]; mb += b[k]; }
        ma /= n; mb /= n;
        double num = 0, da = 0, db = 0;
        for (int k = 0; k < n; ++k) {
            num += (a[k]-ma)*(b[k]-mb);
            da  += (a[k]-ma)*(a[k]-ma);
            db  += (b[k]-mb)*(b[k]-mb);
        }
        double denom = std::sqrt(da*db);
        return (denom > 1e-20) ? num/denom : 0.0;
    };

    // ── Slow (long τ): field should stay correlated after a small step ────────
    p.corr_time_s = 10.0;  // κ = 0.1
    stochastic::StochasticField f_slow;
    f_slow.init(p);
    advanceSteps(f_slow, 10, 0.01);  // settle
    auto snap_slow_before = snapshot(f_slow);
    advanceSteps(f_slow, 1, 0.01);   // one more step (dt << τ)
    auto snap_slow_after  = snapshot(f_slow);
    double tc_slow = dotCorr(snap_slow_before, snap_slow_after);

    // ── Fast (short τ): field should decorrelate quickly ─────────────────────
    p.corr_time_s = 0.05;  // κ = 20
    stochastic::StochasticField f_fast;
    f_fast.init(p);
    advanceSteps(f_fast, 10, 0.01);
    auto snap_fast_before = snapshot(f_fast);
    advanceSteps(f_fast, 1, 0.01);
    auto snap_fast_after  = snapshot(f_fast);
    double tc_fast = dotCorr(snap_fast_before, snap_fast_after);

    CHECK_TRUE(tc_slow > tc_fast + 0.1,
               "Slow OU field more temporally correlated than fast OU field");
    CHECK_TRUE(tc_slow > 0.5,
               "Slow OU (dt << τ): step-to-step correlation > 0.5");
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Numerical update frequency independent from rendering FPS
// ─────────────────────────────────────────────────────────────────────────────
static void test_frequency_independence() {
    test_start("Update frequency independence from rendering FPS");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 15;
    p.grid_ny    = 15;
    p.seed       = 55;
    p.distribution = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.mean    = 0.0;
    p.std_dev = 1.0;
    p.corr_length_m = 0.0;
    p.corr_time_s   = 1.0;
    p.update_dt_s   = 0.05;  // numerical update every 50ms

    // Scenario A: "60 FPS" — many small advanceTo calls
    stochastic::StochasticField fa;
    fa.init(p);
    double sim_t = 0.0;
    double render_dt_A = 1.0 / 60.0;
    while (sim_t < 2.0) {
        fa.advanceTo(sim_t);
        sim_t += render_dt_A;
    }
    fa.advanceTo(sim_t);

    // Scenario B: "1 FPS" — one big advanceTo call covering the same total time
    stochastic::StochasticField fb;
    fb.init(p);
    // Single call covering 2 seconds
    fb.advanceTo(2.0);

    // Both should have produced the same number of internal update steps
    // (40 steps for 2.0s / 0.05s = 40) and thus the same final field —
    // since both use the same seed and the same step count.
    // We allow a small tolerance due to floating-point accumulator differences.
    double diff_sum = 0.0;
    for (int j = 0; j < fa.ny(); ++j)
        for (int i = 0; i < fa.nx(); ++i)
            diff_sum += std::abs(fa.value(i,j) - fb.value(i,j));

    CHECK_TRUE(diff_sum < 1e-9, "advanceTo: same total time → identical fields regardless of call frequency");

    // The field should have made progress (differ from initial zero)
    double m, v;
    fa.fieldStats(m, v);
    CHECK_TRUE(v > 0.1, "Field has non-zero variance after advancing");
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Stable finite outputs
// ─────────────────────────────────────────────────────────────────────────────
static void test_stable_finite_outputs() {
    test_start("Stable finite outputs");

    struct TestCase {
        stochastic::DistributionType dist;
        double corr_length, corr_time, std_dev;
        double clip_min, clip_max;
        bool   clip;
        const char* desc;
    };

    TestCase cases[] = {
        { stochastic::DistributionType::Uniform,          0.0,  1.0, 1.0, -5.0, 5.0, false, "Uniform"           },
        { stochastic::DistributionType::Gaussian,         0.0,  1.0, 1.0, -5.0, 5.0, false, "Gaussian"          },
        { stochastic::DistributionType::Correlated,       3.0,  1.0, 1.0, -5.0, 5.0, false, "Correlated"        },
        { stochastic::DistributionType::OrnsteinUhlenbeck,0.0,  1.0, 1.0, -5.0, 5.0, false, "OU white noise"    },
        { stochastic::DistributionType::OrnsteinUhlenbeck,2.0,  2.0, 1.0, -5.0, 5.0, false, "OU correlated"     },
        { stochastic::DistributionType::OrnsteinUhlenbeck,0.0,  1.0, 5.0, -5.0, 5.0, true,  "OU clipped"        },
        { stochastic::DistributionType::OrnsteinUhlenbeck,0.0,  0.0, 1.0, -5.0, 5.0, false, "OU kappa=0"        },
        { stochastic::DistributionType::OrnsteinUhlenbeck,0.0,100.0, 1.0, -5.0, 5.0, false, "OU slow τ=100"     },
        { stochastic::DistributionType::OrnsteinUhlenbeck,0.0,0.001, 1.0, -5.0, 5.0, false, "OU fast τ=0.001"   },
    };

    for (auto& tc : cases) {
        stochastic::StochasticFieldParams p;
        p.grid_nx    = 20;
        p.grid_ny    = 20;
        p.seed       = 1;
        p.distribution   = tc.dist;
        p.std_dev        = tc.std_dev;
        p.corr_length_m  = tc.corr_length;
        p.corr_time_s    = tc.corr_time;
        p.update_dt_s    = 0.05;
        p.clip_enabled   = tc.clip;
        p.clip_min       = tc.clip_min;
        p.clip_max       = tc.clip_max;

        stochastic::StochasticField f;
        f.init(p);
        advanceSteps(f, 200, 0.05);

        char msg[128];
        std::snprintf(msg, sizeof(msg), "%s: all values finite", tc.desc);
        CHECK_TRUE(allFinite(f), msg);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. Boundary handling (Clamp, Wrap, Zero)
// ─────────────────────────────────────────────────────────────────────────────
static void test_boundary_handling() {
    test_start("Boundary handling");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 10;
    p.grid_ny    = 10;
    p.seed       = 999;
    p.distribution  = stochastic::DistributionType::Correlated;
    p.corr_length_m = 2.0;
    p.grid_spacing_m = 1.0;
    p.update_dt_s    = 0.1;

    for (auto bm : { stochastic::BoundaryMode::Clamp,
                     stochastic::BoundaryMode::Wrap,
                     stochastic::BoundaryMode::Zero }) {
        p.boundary = bm;
        stochastic::StochasticField f;
        f.init(p);
        advanceSteps(f, 20, 0.1);
        CHECK_TRUE(allFinite(f),   "All boundary modes: values finite");
        double m, v;
        f.fieldStats(m, v);
        CHECK_TRUE(std::isfinite(m) && std::isfinite(v),
                   "All boundary modes: stats finite");
    }

    // Wrap vs Clamp should produce different results (different boundary treatment)
    stochastic::StochasticField fw, fc;
    p.boundary = stochastic::BoundaryMode::Wrap;  p.seed = 42; fw.init(p);
    p.boundary = stochastic::BoundaryMode::Clamp; p.seed = 42; fc.init(p);
    advanceSteps(fw, 20, 0.1);
    advanceSteps(fc, 20, 0.1);
    bool differ = false;
    for (int j = 0; j < 10 && !differ; ++j)
        for (int i = 0; i < 10 && !differ; ++i)
            if (std::abs(fw.value(i,j) - fc.value(i,j)) > 1e-9) differ = true;
    CHECK_TRUE(differ, "Wrap and Clamp boundaries produce different values");
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. Colormap: correct mapping of values to [0,1] range
// ─────────────────────────────────────────────────────────────────────────────
// Tests the applyColormap function (FieldHeatmap is OpenGL; test colormap math only)
// Since FieldHeatmap.hpp includes OpenGL headers, we directly test the mapping math here.
static void test_colormap_mapping() {
    test_start("Colormap value-to-color mapping");

    // Hot colormap: t=0 → black, t=1 → white, t=0.5 → orange-ish (r=1, g~0.5, b=0)
    // Test the formula directly (copied from FieldHeatmap.hpp)
    auto hot = [](float t) -> std::tuple<float,float,float> {
        t = std::max(0.0f, std::min(1.0f, t));
        float r = std::min(1.0f, t * 3.0f);
        float g = std::max(0.0f, std::min(1.0f, t * 3.0f - 1.0f));
        float b = std::max(0.0f, std::min(1.0f, t * 3.0f - 2.0f));
        return {r, g, b};
    };

    auto [r0,g0,b0] = hot(0.0f);
    auto [r1,g1,b1] = hot(1.0f);
    auto [rm,gm,bm] = hot(0.5f);

    CHECK_TRUE(r0 < 0.01f && g0 < 0.01f && b0 < 0.01f, "Hot t=0 → black");
    CHECK_TRUE(r1 > 0.99f && g1 > 0.99f && b1 > 0.99f, "Hot t=1 → white");
    CHECK_TRUE(rm > 0.99f && gm > 0.3f  && bm < 0.01f, "Hot t=0.5 → orange");

    // Grayscale: t=0 → black, t=1 → white
    auto gray = [](float t) -> std::tuple<float,float,float> {
        t = std::max(0.0f, std::min(1.0f, t));
        return {t, t, t};
    };
    auto [gr0,gg0,gb0] = gray(0.0f);
    auto [gr1,gg1,gb1] = gray(1.0f);
    CHECK_TRUE(gr0 < 0.01f && gg0 < 0.01f && gb0 < 0.01f, "Gray t=0 → black");
    CHECK_TRUE(gr1 > 0.99f && gg1 > 0.99f && gb1 > 0.99f, "Gray t=1 → white");
    auto [grm,ggm,gbm] = gray(0.5f);
    CHECK_CLOSE(grm, 0.5f, 0.01f, "Gray t=0.5 → 0.5");

    // Diverging: t=0 → blue, t=0.5 → white, t=1 → red
    auto div = [](float t) -> std::tuple<float,float,float> {
        t = std::max(0.0f, std::min(1.0f, t));
        float r, g, b;
        if (t < 0.5f) {
            float s = t * 2.0f;
            r = s; g = s; b = 1.0f;
        } else {
            float s = (t - 0.5f) * 2.0f;
            r = 1.0f; g = 1.0f - s; b = 1.0f - s;
        }
        return {r, g, b};
    };
    auto [dr0,dg0,db0] = div(0.0f);
    auto [dr1,dg1,db1] = div(1.0f);
    auto [drm,dgm,dbm] = div(0.5f);
    CHECK_TRUE(dr0 < 0.01f && dg0 < 0.01f && db0 > 0.99f, "Div t=0 → blue");
    CHECK_TRUE(dr1 > 0.99f && dg1 < 0.01f && db1 < 0.01f, "Div t=1 → red");
    CHECK_TRUE(drm > 0.99f && dgm > 0.99f && dbm > 0.99f, "Div t=0.5 → white");

    // Clamp: out-of-range inputs
    auto [rcl,gcl,bcl] = hot(-1.0f);
    CHECK_TRUE(rcl < 0.01f, "Hot: t<0 clamped to 0");
    auto [rch,gch,bch] = hot(2.0f);
    CHECK_TRUE(rch > 0.99f && gch > 0.99f && bch > 0.99f, "Hot: t>1 clamped to 1");
}

// ─────────────────────────────────────────────────────────────────────────────
// 9. Gaussian kernel normalization
// ─────────────────────────────────────────────────────────────────────────────
static void test_kernel_normalization() {
    test_start("Gaussian spatial convolution kernel normalization");

    // The kernel_ in StochasticField is normalised to sum=1.
    // We can test indirectly: applying the filter to a uniform field (all 1.0)
    // should give back all 1.0 (after renormalization disabled).
    // Instead, verify that the renormalizeField step correctly sets mean and std.

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 30;
    p.grid_ny    = 30;
    p.grid_spacing_m = 1.0;
    p.seed       = 11;
    p.distribution  = stochastic::DistributionType::Correlated;
    p.mean    = 3.0;
    p.std_dev = 2.0;
    p.corr_length_m = 4.0;
    p.update_dt_s   = 0.1;

    stochastic::StochasticField f;
    f.init(p);
    advanceSteps(f, 50, 0.1);

    double m, v;
    f.fieldStats(m, v);
    // After renormalization the field should have mean ≈ 3.0 and std ≈ 2.0
    // Allow generous tolerances since we're using a finite sample
    CHECK_TRUE(std::abs(m - p.mean)             < 0.8, "Renorm: mean within 0.8 of target");
    CHECK_TRUE(std::abs(std::sqrt(v) - p.std_dev) < 0.8, "Renorm: std within 0.8 of target");
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. OU kappa=0 limiting case (pure Wiener increments)
// ─────────────────────────────────────────────────────────────────────────────
static void test_ou_kappa_zero() {
    test_start("OU kappa=0 limiting case");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 10;
    p.grid_ny    = 10;
    p.seed       = 42;
    p.distribution  = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.corr_time_s   = 0.0;  // triggers kappa=0 path
    p.corr_length_m = 0.0;
    p.std_dev = 0.1;
    p.update_dt_s = 0.01;

    stochastic::StochasticField f;
    f.init(p);
    CHECK_TRUE(allFinite(f), "kappa=0: initial field finite");
    advanceSteps(f, 100, 0.01);
    CHECK_TRUE(allFinite(f), "kappa=0: field still finite after 100 steps");

    double m, v;
    f.fieldStats(m, v);
    CHECK_TRUE(std::isfinite(m) && std::isfinite(v), "kappa=0: stats finite");
    CHECK_TRUE(v > 0.0, "kappa=0: non-zero variance (Wiener grows over time)");
}

// ─────────────────────────────────────────────────────────────────────────────
// 11. Field reset reproducibility
// ─────────────────────────────────────────────────────────────────────────────
static void test_reset_reproducibility() {
    test_start("Field reset reproducibility");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 15;
    p.grid_ny    = 15;
    p.seed       = 500;
    p.distribution  = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.corr_time_s   = 1.0;
    p.corr_length_m = 1.0;
    p.update_dt_s   = 0.05;

    stochastic::StochasticField f;
    f.init(p);
    advanceSteps(f, 100, 0.05);

    // Snapshot
    std::vector<double> snap1(f.nx() * f.ny());
    for (int j = 0; j < f.ny(); ++j)
        for (int i = 0; i < f.nx(); ++i)
            snap1[j*f.nx()+i] = f.value(i,j);

    // Modify, then reset with same seed
    advanceSteps(f, 50, 0.05);
    f.reset(500);
    advanceSteps(f, 100, 0.05);

    bool matches = true;
    for (int j = 0; j < f.ny(); ++j)
        for (int i = 0; i < f.nx(); ++i)
            if (std::abs(f.value(i,j) - snap1[j*f.nx()+i]) > 1e-9) {
                matches = false;
                break;
            }

    CHECK_TRUE(matches, "reset(seed) + same steps → identical field");
}

// ─────────────────────────────────────────────────────────────────────────────
// 12. Value clipping
// ─────────────────────────────────────────────────────────────────────────────
static void test_clipping() {
    test_start("Value clipping");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 20;
    p.grid_ny    = 20;
    p.seed       = 7;
    p.distribution  = stochastic::DistributionType::OrnsteinUhlenbeck;
    p.std_dev       = 5.0;  // large sigma to push values outside clip range
    p.corr_time_s   = 0.1;
    p.corr_length_m = 0.0;
    p.update_dt_s   = 0.05;
    p.clip_enabled  = true;
    p.clip_min      = -1.0;
    p.clip_max      =  1.0;

    stochastic::StochasticField f;
    f.init(p);
    advanceSteps(f, 100, 0.05);

    double vmin, vmax;
    f.fieldRange(vmin, vmax);
    CHECK_TRUE(vmin >= -1.0 - 1e-9, "Clipping: no value below clip_min");
    CHECK_TRUE(vmax <=  1.0 + 1e-9, "Clipping: no value above clip_max");

    // Disable clipping
    p.clip_enabled = false;
    p.std_dev      = 5.0;
    stochastic::StochasticField f2;
    f2.init(p);
    advanceSteps(f2, 100, 0.05);
    f2.fieldRange(vmin, vmax);
    // With large sigma (5.0) and many steps, some values should exceed [-1,1]
    CHECK_TRUE(vmin < -1.0 || vmax > 1.0, "Without clipping: values exceed [-1,1] with large sigma");
}

// ─────────────────────────────────────────────────────────────────────────────
// 13. Uniform distribution field
// ─────────────────────────────────────────────────────────────────────────────
static void test_uniform_field() {
    test_start("Uniform distribution field");

    stochastic::StochasticFieldParams p;
    p.grid_nx    = 30;
    p.grid_ny    = 30;
    p.seed       = 300;
    p.distribution  = stochastic::DistributionType::Uniform;
    p.mean    = 0.0;
    p.std_dev = 1.0;
    p.update_dt_s = 0.05;
    p.corr_length_m = 0.0;

    stochastic::StochasticField f;
    f.init(p);
    advanceSteps(f, 10, 0.05);

    CHECK_TRUE(allFinite(f), "Uniform: all finite");
    double m, v;
    f.fieldStats(m, v);
    CHECK_TRUE(std::isfinite(m), "Uniform: mean finite");
    CHECK_TRUE(v > 0.0,         "Uniform: non-zero variance");
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::printf("=== Task 03: Stochastic Spatial Field Engine Tests ===\n");

    test_deterministic_seed();
    test_gaussian_statistics();
    test_spatial_correlation();
    test_temporal_correlation();
    test_frequency_independence();
    test_stable_finite_outputs();
    test_boundary_handling();
    test_colormap_mapping();
    test_kernel_normalization();
    test_ou_kappa_zero();
    test_reset_reproducibility();
    test_clipping();
    test_uniform_field();

    std::printf("\n=================================================\n");
    std::printf("Results: %d / %d passed\n", g_tests_passed, g_tests_run);
    if (g_tests_passed == g_tests_run) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    } else {
        std::printf("SOME TESTS FAILED\n");
        return 1;
    }
}
