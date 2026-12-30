# Accelerator-Agnostic Performance Boundary (`v0.10.0`)

MouseTrap extends its deterministic safety & evidence gate across **GPU, NPU, TPU, LPU, and FPGA→ASIC** accelerators through a neutral execution-lane boundary—preserving **zero npm dependencies** and **zero hardcoded vendor, chip, runtime, or SDK strings** in core (`src/adapters/accel/*`, `src/analyzer/accel-verdict.mjs`).

---

## 1. Architecture & Zero-Vendor-Hardcoding Invariant

All runtime- and vendor-specific event names, execution providers, and hardware ceilings live in external declarative JSON profiles (`templates/accel/*.accel.json`), validated strictly by `validateAccelProfile()`:

1. **Declarative Accelerator Profile (`mousetrap-accel/1`, `--accel-profile`)**
   - `target`: `{ kind: 'gpu'|'npu'|'tpu'|'lpu'|'fpga'|'custom', sramBytes, dramBandwidthGBs, peakMatrixFlops, peakSfuFlops, tileAlignDims, dmaAlignBytes, dmaBoundaryBytes, ptrAlignBytes }` (covers AXI4 64B/128B alignment and 4 KB DMA boundaries).
   - `traceMapping`: Maps trace events onto **8 neutral execution lanes** (`matrix_compute`, `special_fn`, `dma_dram_sram`, `dma_h2d`, `dma_d2h`, `host_fallback`, `compile_or_capture`, `sync_wait`) via positive (`catRegex`, `nameRegex`, `providerRegex`, `opNameRegex`, `pidRegex`, `tidRegex`) and negative (`exclude*Regex`) matchers. Empty matchers, exclude-only matchers, unknown keys, and invalid regexes fail immediately.
   - Shipped starter templates (`templates/accel/`): `generic-transformer-gpu.accel.json`, `generic-systolic-npu.accel.json`, `generic-static-lpu.accel.json`, `generic-ort-ep.accel.json`.

2. **Chrome Trace / Execution-Provider Interval Engine (`--accel-trace`)**
   - Accepts both `{ traceEvents: [...] }` and top-level JSON array `[...]` formats, supporting both Complete (`X`) and Duration Pair (`B`/`E`) events.
   - Computes $O(N \log N)$ sweep-line union intervals per lane (preventing `> 100%` utilization across parallel streams), separates cold initialization (`coldInitCompileUs`) from the steady-state execution window (**`steadyWallUs`**), and subtracts active device compute + DMA overlap from host sync wait (**`syncIdleUs`**) so normal asynchronous drain calls do not false-trigger `ACCEL_SYNC_STALL`.
   - Emits deterministic verdicts (`ACCEL_SRAM_WORKING_SET_SPILL`, `ACCEL_RECOMPILE_STORM`, `ACCEL_CPU_FALLBACK_SPLIT`, `ACCEL_UNFUSED_DRAM_ROUNDTRIP`, `ACCEL_SFU_DOMINATED`, `ACCEL_DMA_SERIALIZED`, `ACCEL_SYNC_STALL`, `ACCEL_HOST_STARVATION`, `ACCEL_BALANCED_OK`) and abstains honestly (`VERIFY_SCHEMA` on compile-only or unmatched traces; `ACCEL_VERIFY_OVERLAP` / `VERIFY_CAUSE` when DMA exists without compute lane telemetry).

3. **Pluggable Low-Level IR Contract & Text IR Adapters (`mousetrap-accel-ir/1`, `--accel-ir`)**
   - `ir-contract.mjs` defines a neutral `AccelIrFact` schema (`opKind`, `memSpace`, `bytes`, `workingSetBytes`, `durationUs`, `name`, `sourceLoc`) and adapter registry.
   - Built-in `text-ir.mjs` parses standard **MLIR** (`linalg`/`math`/`memref`/`tosa`/`affine`, `.mlir`) and **HLO** (`.hlo`) text IR into static working-set and memory-space facts—either standalone (`mousetrap analyze --accel-ir model.mlir --accel-profile ...`) or fused with `--accel-trace`.

---

## 2. Two-Machine Live Hardware Verification Summary

| Platform & Workload | Profile & Evidence | Diagnosis & Gate Verdict | Measured Steady-State & E2E Delta | Integrity & Anti-Bypass Gates |
| :--- | :--- | :--- | :--- | :--- |
| **Linux RTX 4070 (`sm_89`)** — PyTorch 2.7 Unfused vs. Fused SDPA | `generic-transformer-gpu.accel.json` · GPU kernel coverage `89.6%` / `96.8%`, `cpu_op` leakage `0` | `unfusedDramRoundtrips 40 → 0` · `ACCEL_UNFUSED_DRAM_ROUNDTRIP → ACCEL_BALANCED_OK` | `diff 4.48×` · Thermal-controlled `A-B-B-A` `p50 4.26×` (`55.26 → 12.96 ms`), Peak VRAM **`-552.0 MB` (`-69.6%`)** | `verify_equivalence`: safe patch `exit 0`; drift & contract weakening `exit 2` |
| **macOS Apple M4 (`arm64`)** — ONNX Runtime `CoreMLExecutionProvider` (ANE/GPU) | `generic-ort-ep.accel.json` · Cold-init (`84.3%` / `97.7%`) separated into `coldInitCompileUs` | `fallbackSplits 40 → 0`, `deviceUtil 59.0% → 99.1%` · `ACCEL_CPU_FALLBACK_SPLIT → ACCEL_BALANCED_OK` | `steadyWallUs 365.2 → 43.0 ms` (`diff 8.5×`) · `A-B-B-A` `p50 6.03×` (`12.93 → 2.14 ms`) | `maxAbsDiff = 0.0`; safe patch `exit 0`; drift & contract weakening `exit 2` |

---

## 3. Scope Boundary (`v0.10.0` Sequential Bottleneck Model vs. System-Level Harmony)

- **What `v0.10.0` models**: A **sequential, one-change-at-a-time optimization loop**—identify the single dominant mechanical bottleneck, block unsafe edits, apply one atomic fix, and re-measure with equivalence and regression gates.
- **What single-kernel / single-trace saturation does NOT guarantee**: Achieving `99%` utilization on one kernel, subgraph, or isolated trace does **not** automatically yield system-wide optimum. Multi-threaded or IPC queuing latency, co-tenant `p99` interference, VRAM capacity vs. batch-size tradeoffs, and sustained thermal throttling live above a single kernel or short capture window.
- **How to use MouseTrap safely in production loops**: Treat `NO_ACTIONABLE_FINDINGS` as *"no remaining ranked mechanical bottleneck within the captured scope"* (never as *"global system target met"*), and pair MouseTrap's `steadyWallUs` regression gate (`diff` / `check --baseline`) with your own end-to-end `A-B-B-A` latency, throughput, and peak VRAM budgets.

---

## 4. Quick CLI Recipes

```bash
# Standalone Chrome Trace / Execution-Provider analysis
node src/cli.mjs analyze --accel-trace trace.json \
  --accel-profile templates/accel/generic-ort-ep.accel.json \
  --out build/base.ir.json --export-html build/accel.html

# Standalone static MLIR / HLO working-set & SRAM-spill check
node src/cli.mjs analyze --accel-ir kernel.mlir \
  --accel-profile templates/accel/generic-systolic-npu.accel.json --json

# Regression & contract gate against baseline
node src/cli.mjs check --accel-trace candidate.json \
  --accel-profile templates/accel/generic-ort-ep.accel.json \
  --baseline build/base.ir.json
```
