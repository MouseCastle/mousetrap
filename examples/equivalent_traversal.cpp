/**
 * Equivalent-workload A/B traversal comparison for MouseTrap.
 *
 * Both implementations compute the exact same elementwise formula on a
 * row-major 2D array (index = row * cols + col):
 *   dst[i] = src[i] * gain[i] + 0.5f;
 *
 *   - traverse_col_major (A): outer loop over columns, inner loop over rows (strided)
 *   - traverse_row_major (B): outer loop over rows, inner loop over columns (contiguous)
 *
 * Identical types, layout, pointer contracts (MT_RESTRICT), optimization flags,
 * floating-point semantics, thread count (1), and element count.
 *
 * Optional CLI flags (or compile-time macros MT_ROWS / MT_COLS / MT_WARMUP / MT_MEASURE):
 *   --rows <R>       Number of rows (default 256)
 *   --cols <C>       Number of columns (default 521; non-square, non-power-of-2)
 *   --warmup <W>     Warmup iterations per run (default 8)
 *   --measure <M>    Measured iterations per run (default 32)
 *   --order <ab|ba>  Execution order of the two runs (default ab)
 *   --inject-drift   Negative control: perturb one output element of B to verify SEMANTIC_DRIFT
 */
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "mousetrap_probe.h"

#ifndef MT_ROWS
#define MT_ROWS 256
#endif
#ifndef MT_COLS
#define MT_COLS 521
#endif
#ifndef MT_WARMUP
#define MT_WARMUP 8
#endif
#ifndef MT_MEASURE
#define MT_MEASURE 32
#endif

MT_NOINLINE void traverse_col_major(
    float* MT_RESTRICT dst,
    const float* MT_RESTRICT src,
    const float* MT_RESTRICT gain,
    int rows,
    int cols
) {
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            const size_t i = static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col);
            dst[i] = src[i] * gain[i] + 0.5f;
        }
    }
}

MT_NOINLINE void traverse_row_major(
    float* MT_RESTRICT dst,
    const float* MT_RESTRICT src,
    const float* MT_RESTRICT gain,
    int rows,
    int cols
) {
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const size_t i = static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col);
            dst[i] = src[i] * gain[i] + 0.5f;
        }
    }
}

static std::vector<float> reference_scale_bias(
    const float* src,
    const float* gain,
    int rows,
    int cols
) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        out[i] = src[i] * gain[i] + 0.5f;
    }
    return out;
}

static std::vector<float> pack_case(int rows, int cols, uint32_t seed) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> packed;
    packed.reserve(2 + 2 * n);
    packed.push_back(static_cast<float>(rows));
    packed.push_back(static_cast<float>(cols));
    for (size_t i = 0; i < 2 * n; ++i) {
        packed.push_back(dist(rng));
    }
    return packed;
}

int main(int argc, char** argv) {
    int rows = MT_ROWS;
    int cols = MT_COLS;
    int warmup = MT_WARMUP;
    int measure = MT_MEASURE;
    bool run_b_first = false;
    bool inject_drift = false;
#ifdef MT_ORDER_BA
    run_b_first = true;
#endif
#ifdef MT_INJECT_DRIFT
    inject_drift = true;
#endif

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (arg == "--cols" && i + 1 < argc) cols = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--measure" && i + 1 < argc) measure = std::atoi(argv[++i]);
        else if (arg == "--order" && i + 1 < argc) run_b_first = (std::string(argv[++i]) == "ba");
        else if (arg == "--inject-drift") inject_drift = true;
    }

    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const uint64_t logical_bytes = static_cast<uint64_t>(n) * sizeof(float) * 3ULL;

    // 1. Deterministic finite, distinct inputs (outside timed regions)
    const std::vector<float> tiny_case = pack_case(7, 13, 20261225u);
    const std::vector<float> main_case = pack_case(rows, cols, 20261226u);
    const std::vector<std::vector<float>> verify_cases = { tiny_case, main_case };

    const float* main_src = main_case.data() + 2;
    const float* main_gain = main_case.data() + 2 + n;
    std::vector<float> dst_col(n, 0.0f);
    std::vector<float> dst_row(n, 0.0f);

    // 2. Full-output exact equivalence checks against an independent reference (outside timed regions)
    auto run_ref = [](const std::vector<float>& packed) {
        const int r = static_cast<int>(packed[0]);
        const int c = static_cast<int>(packed[1]);
        const size_t cnt = static_cast<size_t>(r) * static_cast<size_t>(c);
        return reference_scale_bias(packed.data() + 2, packed.data() + 2 + cnt, r, c);
    };
    auto run_col_fn = [](const std::vector<float>& packed) {
        const int r = static_cast<int>(packed[0]);
        const int c = static_cast<int>(packed[1]);
        const size_t cnt = static_cast<size_t>(r) * static_cast<size_t>(c);
        std::vector<float> out(cnt, 0.0f);
        traverse_col_major(out.data(), packed.data() + 2, packed.data() + 2 + cnt, r, c);
        return out;
    };
    auto run_row_fn = [inject_drift](const std::vector<float>& packed) {
        const int r = static_cast<int>(packed[0]);
        const int c = static_cast<int>(packed[1]);
        const size_t cnt = static_cast<size_t>(r) * static_cast<size_t>(c);
        std::vector<float> out(cnt, 0.0f);
        traverse_row_major(out.data(), packed.data() + 2, packed.data() + 2 + cnt, r, c);
        if (inject_drift && !out.empty()) {
            out[cnt / 2] += 1.0f;
        }
        return out;
    };

    // Exact match contract (rtol = 0, atol = 0) + FNV-1a input immutability check on tiny (7x13) and full sizes
    const auto eq_ref_a = mousetrap::verify_equivalence(run_ref, run_col_fn, verify_cases, 0.0, 0.0, true);
    const auto eq_ref_b = mousetrap::verify_equivalence(run_ref, run_row_fn, verify_cases, 0.0, 0.0, true);
    const auto eq_a_b   = mousetrap::verify_equivalence(run_col_fn, run_row_fn, verify_cases, 0.0, 0.0, true);

    volatile float sink = 0.0f;
    auto measure_a = [&]() {
        mousetrap::Run run("Equiv_ColMajor_A", warmup, measure, static_cast<int>(n));
        auto& st = run.stage("Traversal · ColMajor", "traverse_col_major", "T1");
        for (int it = 0; it < warmup + measure; ++it) {
            if (it == warmup) run.mark_measure_start();
            const bool rec = it >= warmup;
            {
                auto w = st.work_scope(rec, logical_bytes);
                traverse_col_major(dst_col.data(), main_src, main_gain, rows, cols);
            }
            sink = dst_col[it % n];
        }
        run.attach_equivalence(eq_ref_a);
        run.finish(eq_ref_a.pass);
    };

    auto measure_b = [&]() {
        mousetrap::Run run("Equiv_RowMajor_B", warmup, measure, static_cast<int>(n));
        auto& st = run.stage("Traversal · RowMajor", "traverse_row_major", "T1");
        for (int it = 0; it < warmup + measure; ++it) {
            if (it == warmup) run.mark_measure_start();
            const bool rec = it >= warmup;
            {
                auto w = st.work_scope(rec, logical_bytes);
                traverse_row_major(dst_row.data(), main_src, main_gain, rows, cols);
            }
            sink = dst_row[it % n];
        }
        run.attach_equivalence(eq_a_b);
        run.finish(eq_ref_b.pass && eq_a_b.pass);
    };

    if (run_b_first) {
        measure_b();
        measure_a();
    } else {
        measure_a();
        measure_b();
    }

    (void)sink;
    mousetrap::emit_json();
    return 0;
}
