# Equivalent-Workload A/B Case Study: 2D Traversal Order

This document records a reproducible A/B comparison of two implementations that compute the **exact same result**, analyzed end to end with MouseTrap ([`examples/equivalent_traversal.cpp`](../examples/equivalent_traversal.cpp)).

It is intentionally separate from [`examples/pipeline_bench.cpp`](../examples/pipeline_bench.cpp), which compares two different workloads to illustrate how diagnosis changes when a stage is dropped.

---

## 1. Environment & Versions

| Item | Value |
| :--- | :--- |
| **CPU** | Intel(R) Xeon(R) CPU @ 2.30GHz (4 vCPUs, AVX2 + FMA, virtualized) |
| **Caches** | L1d 64 KiB (2 × 32 KiB), L1i 64 KiB, L2 512 KiB (2 × 256 KiB), **L3 45 MiB** |
| **OS** | Linux 6.18.65 (`x86_64`) |
| **Compiler & Flags** | Ubuntu Clang 18.1.3 (`-O3 -std=c++17 -march=native -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize`) |
| **Node.js** | `v22.23.5` |
| **MouseTrap** | `v0.9.3` (baseline commit `2c968ad`) |
| **Threads** | 1 (single-threaded) |

---

## 2. Comparison Contract & Formula

Both implementations operate on the same row-major 2D float arrays (`src`, `gain`, `dst`) of shape `rows × cols` and compute the exact same elementwise formula (`i = row * cols + col`):

```cpp
dst[i] = src[i] * gain[i] + 0.5f;
```

- **A (`traverse_col_major`)**: outer loop over `col`, inner loop over `row` (stride = `cols * sizeof(float)` bytes).
- **B (`traverse_row_major`)**: outer loop over `row`, inner loop over `col` (stride = `sizeof(float)` = 4 bytes).
- **Held constant**: Same translation unit, same compiler flags and floating-point rules, same `MT_NOINLINE` and `MT_RESTRICT` pointer contracts, same single thread, deterministic fixed-seed finite distinct inputs (`std::mt19937`, uniform `[-4.0f, 4.0f]`), and separate output buffers (`dst_col`, `dst_row`, plus independent reference buffer).
- **Non-square, non-power-of-2 shapes**:
  - Boundary check case: `7 × 13` (91 elements)
  - Small measured working set: `256 × 521` (133,376 elements × 3 arrays × 4 B = **1.53 MiB** — exceeds L2, fits inside 45 MiB L3)
  - Large measured working set: `2048 × 4103` (8,402,944 elements × 3 arrays × 4 B = **96.16 MiB** — exceeds 45 MiB L3 by >2×, non-power-of-2 column count avoids 4 KiB cache-set aliasing)

Input generation, allocation, equivalence verification, and JSON emission all happen outside the timed loops.

---

## 3. Equivalence Verification & Negative Control

Before timing begins, `examples/equivalent_traversal.cpp` invokes `mousetrap::verify_equivalence(...)` with **exact floating-point equality (`rtol = 0.0`, `atol = 0.0`)** and **`check_input_immutability = true`** (FNV-1a 64-bit input digest covering both `src` and `gain`) across both the `7 × 13` tiny case and the full measured dimensions:

- `eq_ref_a`: independent linear reference vs. `traverse_col_major` → attached to `Equiv_ColMajor_A`
- `eq_ref_b`: independent linear reference vs. `traverse_row_major`
- `eq_a_b`: `traverse_col_major` vs. `traverse_row_major` → attached to `Equiv_RowMajor_B`

### Positive result (all 20 measured trials)
- `Equivalence Gate: PASS (2/2 cases, maxAbsDiff=0, inputImmutability=OK)`

### Negative control (single-element drift injection)
Perturbing one output element (`--inject-drift`, adding `1.0f` to `out[cnt / 2]` in `run_row_fn`):

```bash
node src/cli.mjs check examples/equivalent_traversal.cpp \
  --bin /tmp/mt-equiv/build/equivalent_traversal \
  --bin-args "--rows 256 --cols 521 --warmup 4 --measure 8 --inject-drift" \
  --out /tmp/mt-equiv/drift.json
# Exit code: 2
# Plan Status: CONTRACT_FAILED
# Gate Failure: SEMANTIC_DRIFT: run `Equiv_RowMajor_B` failed verify_equivalence().
# VALUE_DRIFT@case#0: output[45]: float drift |8.37849 - 7.37849| = 1 > atol(0) + rtol(0)*|base|
# VALUE_DRIFT@case#1: output[66688]: float drift |14.3738 - 13.3738| = 1 > atol(0) + rtol(0)*|base|

node src/cli.mjs diff /tmp/mt-equiv/small_ab.json /tmp/mt-equiv/drift.json
# Exit code: 2 (SEMANTIC_DRIFT)
```

Equivalence guarantees apply **only** to the declared contract (`rtol = 0, atol = 0`, input immutability, output length) and the tested inputs (`7 × 13` and measured `rows × cols`).

---

## 4. Compiler Diagnostics & Emitted Assembly

Clang 18 printed `-Rpass=loop-vectorize` (`vectorization width: 8, interleaved count: 4`) for **both** `traverse_col_major` and `traverse_row_major` and did **not** interchange the loops.

Inspecting the emitted assembly (`equivalent_traversal.s`) explains what actually runs:

- **`traverse_col_major` (287 lines)**: Clang 18 generated a **runtime versioned guard** (`cmpl $32, %r10d` and `cmpl $1, %r8d` → `rows >= 32 && cols == 1`) in front of its AVX2 `vmovups`/`vfmadd132ps` loop. Whenever `cols > 1` (`521` or `4103`), the guard fails and execution branches to a 4×-unrolled **scalar strided loop** (`vmovss` / `vfmadd132ss`).
- **`traverse_row_major` (138 lines)**: Inner loop stride is unconditionally 1, so execution enters the **contiguous 8-wide AVX2 FMA loop** (`vmovups` / `vfmadd132ps`) directly without a `cols == 1` check.
- Because both the scalar FMA (`vfmadd132ss`) and vector FMA (`vfmadd132ps`) execute the same single-precision fused multiply-add on each element, the outputs remain bit-identical (`maxAbsDiff = 0`).

---

## 5. Measurements (10 Alternating Independent Trials per Size)

Each size was measured across 10 independent process invocations alternating execution order (`5× ab`, `5× ba`). Each invocation reports the mean wall time per iteration over `measure` iterations (after `warmup` iterations). Summary statistics below report the **median of per-run means**, full min–max range, and ratio **`A / B` (`Equiv_ColMajor_A / Equiv_RowMajor_B`)**.

### Summary

| Working Set | Shape (3 Arrays) | Warmup / Measure | `Equiv_ColMajor_A` Median (Min–Max) | `Equiv_RowMajor_B` Median (Min–Max) | Median of `A / B` Ratios (AB / BA order) | Equivalence | MouseTrap Scale Warning |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Small** | `256 × 521` (1.53 MiB) | `8 / 64` | 420.33 µs (370.33–589.01 µs) | 72.06 µs (59.65–123.98 µs) | **5.81×** (`6.10×` / `5.37×`) | PASS (`maxAbsDiff=0`, 10/10) | `CACHE_RESIDENT_WORKING_SET` |
| **Large** | `2048 × 4103` (96.16 MiB) | `3 / 10` | 388,921.86 µs (359,510.50–422,946.78 µs) | 8,891.38 µs (8,566.62–9,457.92 µs) | **44.28×** (`41.75×` / `45.76×`) | PASS (`maxAbsDiff=0`, 10/10) | None |

*(Ratio of medians `median(A) / median(B)` is `5.83×` on Small and `43.74×` on Large.)*

### Per-Run Raw Data

#### Small (`256 × 521`, 1.53 MiB, `warmup=8`, `measure=64`)

| Trial | Order | `Equiv_ColMajor_A` (µs/iter) | `Equiv_RowMajor_B` (µs/iter) | `A / B` Ratio |
| ---: | :---: | ---: | ---: | ---: |
| 1 | `ab` | 374.60 | 62.21 | 6.02× |
| 2 | `ba` | 374.95 | 64.64 | 5.80× |
| 3 | `ab` | 381.97 | 76.78 | 4.98× |
| 4 | `ba` | 463.95 | 79.77 | 5.82× |
| 5 | `ab` | 545.19 | 69.20 | 7.88× |
| 6 | `ba` | 589.01 | 123.98 | 4.75× |
| 7 | `ab` | 478.38 | 62.62 | 7.64× |
| 8 | `ba` | 412.21 | 92.03 | 4.48× |
| 9 | `ab` | 370.33 | 59.65 | 6.21× |
| 10 | `ba` | 428.46 | 74.92 | 5.72× |

#### Large (`2048 × 4103`, 96.16 MiB, `warmup=3`, `measure=10`)

| Trial | Order | `Equiv_ColMajor_A` (µs/iter) | `Equiv_RowMajor_B` (µs/iter) | `A / B` Ratio |
| ---: | :---: | ---: | ---: | ---: |
| 1 | `ab` | 360,696.05 | 9,457.92 | 38.14× |
| 2 | `ba` | 397,990.64 | 8,625.42 | 46.14× |
| 3 | `ab` | 388,625.73 | 9,298.67 | 41.79× |
| 4 | `ba` | 422,946.78 | 8,942.10 | 47.30× |
| 5 | `ab` | 388,828.49 | 8,860.41 | 43.88× |
| 6 | `ba` | 389,015.24 | 8,697.60 | 44.73× |
| 7 | `ab` | 376,579.39 | 8,922.34 | 42.21× |
| 8 | `ba` | 399,353.11 | 8,566.62 | 46.62× |
| 9 | `ab` | 359,510.50 | 9,020.30 | 39.86× |
| 10 | `ba` | 393,426.53 | 8,807.06 | 44.67× |

---

## 6. Interpretation & Limitations

1. **Observed facts**: Switching from column-major (`A`) to row-major (`B`) preserved bit-exact outputs (`maxAbsDiff = 0`), reduced per-iteration median wall time by `5.81×` at `1.53 MiB` and `44.28×` at `96.16 MiB`, and held consistently across both `ab` and `ba` execution orders.
2. **Do not attribute the gain to one cause**: Changing loop order altered **both** memory access locality (stride `2,084 B` / `16,412 B` → contiguous `4 B`) **and** active runtime SIMD execution (Clang's `cols == 1` guard forced `traverse_col_major` onto the scalar fallback while `traverse_row_major` executed 8-wide AVX2 FMA). Separating the individual contributions of cache/TLB misses vs. SIMD width requires hardware performance counters (e.g., `perf stat` L1/L2/LLC/dTLB misses and retired vector uops).
3. **MouseTrap's own diagnostic limitation on this case**: Because Clang emitted `Rpass:vec(w8)` for `traverse_col_major` and no hardware cache-miss profiler was attached, MouseTrap's heuristic classified both runs as `COMPUTE_BOUND` (`NO_ACTIONABLE_FINDINGS`). Inspecting the generated assembly (`cmpl $1, %r8d`) was required to see that the vectorized loop never ran for `cols > 1`.
4. **Working-set size vs. proven DRAM bottleneck**: Although `96.16 MiB` exceeds the host's `45 MiB` L3 cache (and clears MouseTrap's `CACHE_RESIDENT_WORKING_SET` warning), array size alone does not prove DRAM bandwidth saturation without hardware memory-controller counters—especially on a virtualized single-thread CPU (where `B` observed ~11.3 GB/s logical throughput and Small trials showed higher virtualized scheduling spread).

---

## 7. Reproduction Commands

```bash
# 1. Single-command default run (256 x 521, 1.53 MiB)
node src/cli.mjs analyze examples/equivalent_traversal.cpp \
  --build-dir /tmp/mt-equiv/build \
  --out /tmp/mt-equiv/small_ab.json

# 2. Large working set (2048 x 4103, 96.16 MiB) in both orders using the compiled binary
node src/cli.mjs analyze examples/equivalent_traversal.cpp \
  --bin /tmp/mt-equiv/build/equivalent_traversal \
  --bin-args "--rows 2048 --cols 4103 --warmup 3 --measure 10 --order ab"
node src/cli.mjs analyze examples/equivalent_traversal.cpp \
  --bin /tmp/mt-equiv/build/equivalent_traversal \
  --bin-args "--rows 2048 --cols 4103 --warmup 3 --measure 10 --order ba"

# 3. Negative control (single-element drift injection -> exit 2 / SEMANTIC_DRIFT)
node src/cli.mjs check examples/equivalent_traversal.cpp \
  --bin /tmp/mt-equiv/build/equivalent_traversal \
  --bin-args "--rows 256 --cols 521 --warmup 4 --measure 8 --inject-drift" \
  --out /tmp/mt-equiv/drift.json
```
