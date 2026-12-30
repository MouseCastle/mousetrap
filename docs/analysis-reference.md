# MouseTrap — Analysis Reference, Toolchains & Internals

This reference documents the toolchain adapters, Nsight/PTX/Python analysis mechanics, IR v0.4 / `agentPlan` v2 contract, probe instrumentation, and version-by-version capabilities referenced from [`README.md`](../README.md).

---

## 1. Supported Toolchains (Cross-Platform)

| Platform | Compiler / Profiler | Vectorization / Counters | Assembly / ISA / Evidence |
| :--- | :--- | :--- | :--- |
| **Windows** | MSVC (`cl.exe`) | `/Qvec-report:2` (`C5001` / `C5002:*`) | `/FAs` (`x86_64` AVX2) |
| **Linux** | Clang (`clang++`) / GCC (`g++`) | `-Rpass=loop-vectorize`, `-fopt-info-vec-*` | `-S -fverbose-asm` (`x86_64` / `ARM64`) |
| **macOS** | Apple Clang (`clang++`) | `-Rpass=loop-vectorize` / `-Rpass-analysis` | `-S -fverbose-asm` (Apple Silicon ARM64 NEON / `x86_64`) |
| **GPU (Static)** | NVIDIA CUDA (`nvcc` / `.ptx`) | `-Xptxas -v` (registers, spills, smem, barriers) | `-ptx -lineinfo` / direct `.ptx` (`mma`/`wgmma`, `cp.async`/TMA, `dp4a`/`cvt`, 4-factor arch occupancy) |
| **GPU (Profiler)** | Nsight Compute (`ncu --csv`) / Nsight Systems (`nsys stats --format csv`) | Hardware counters + Host-GPU API timeline | SM/Tensor/DRAM %, L1/L2 hit, global sectors/req, bank conflicts, warp stalls, launch/sync/transfer timeline |
| **Python (AST + LUT + Profilers)** | Library-agnostic Python 3 `ast` (+ JS fallback) + Kineto / `torch._dynamo` / Scalene / `py-spy` / stdlib `cProfile` (`--profile-cpu`) | Declarative project JSON LUT (`mousetrap-lut/1`, zero hardcoded libs in core; [`docs/LUT_GUIDE.md`](./LUT_GUIDE.md)) + Op-Chain Fast-Route | Profiler-first `<5%` cold guard (`PY_NON_CRITICAL_COLD`), implicit GPU sync, launch overhead, pageable copy, `PY_NATIVE_KERNEL_HANDOFF` → `.cu`/`.ptx`/`ncu` |

---

## 2. Analysis Capabilities & Hardening Details (`mousetrap-ir/0.4`)

### 2.1 Nsight Compute (`2024.3`–`2025.2`) & Nsight Systems (`2025.1`)
- **Metric normalization & validation**: Scales SI units (`Mbyte`/`Kbyte` on sector counts), derives `sectors/req` from `.sum` counters when `.ratio` is absent, validates `%` units on throughput metrics, aggregates Tensor Core sub-pipes via `Math.max`, deduplicates shared-memory bank conflicts, and flags `>= 25%` L2 excessive sectors (`>= 6.0` sectors/req for FP16/BF16/INT8, `>= 8.0` general).
- **Per-line source attribution (`--ncu-source-csv`)**: Supports legacy, NCU 2025.2 two-row (`"File Name"`), and NCU 2024.3.2 `--print-source cuda,sass` (`"File Path"` + `"Function Name"` preamble, duplicate `"Source"` disambiguation, `"Ideal"` exclusion) into `agentPlan.primaryTarget.line`. Emits structured `VERIFY_SCHEMA` JSON on NCU error preambles (`ERR_NVGPUCTRPERM`) or standalone invalid `--ncu-source-csv` (never 0-byte stdout).
- **PTX ↔ NCU architecture matching**: Enforces strict `.target` architecture matching (`arch_mismatch` abstention without `--gpu-preset` overwriting `.ptx` headers).
- **Nsight Systems overlap, graph & alloc-churn guards**: Separates cold `cudaMalloc` and `Avg >> Med` lazy-load `cudaLaunchKernel` skew, supports versioned CUDA API suffixes (`cudaGraphLaunch_v10000`), surfaces paired pinned-host and synchronous device allocation overhead (`PINNED_HOST_ALLOC_CHURN` / `GPU_ALLOC_CHURN` with `causeConfirmed: false` / `VERIFY_CAUSE` on summary-only CSVs, excluding `*Async` and `<= 2`-pair startup pools), guards steady-state CUDA Graph replay against false `GPU_LAUNCH_BOUND` and warmup-only `ratioSyncSignal` false `GPU_SYNC_STALL`, and emits `GPU_VERIFY_OVERLAP` when host sync is `<= 1.15x` combined GPU kernel+transfer work instead of assuming synchronization stalls.

### 2.2 CPU, CUDA, PTX & Host-Device Diagnostics
- **Multi-domain & dual-Roofline classification**: Separates `SIMD_BLOCKED`, `MEMORY_BW_BOUND` (including shared DRAM bus pressure and decode-regime HBM limits), `TENSOR_COMPUTE_BOUND`, `PINNED_HOST_ALLOC_CHURN`, `GPU_ALLOC_CHURN`, `GPU_LAUNCH_BOUND`, `GPU_SYNC_STALL`, `GPU_VERIFY_OVERLAP`, `COMM_EXPOSED_BOUND` (PCIe/NVLink overlap), `SYNC_LOCK_BOUND`, `NUMA_REMOTE_BOUND`, `PCIE_BAR_BOUND`, and `COMPUTE_BOUND`.
- **Conservative PTX scanner**: Handles `mul.wide.s32`/`u32` + `cvta.to.global` stride propagation with explicit partial unknowns (`unproven_32bit_wrap`, `unknown_block_dim_or_pitch`), conservatively invalidates stride and lane-uniformity across loop-header backward branches, `rem.s32`/`u32`, and `selp`/predication, tracks `%tid.x * %param` provenance (`GPU_RUNTIME_STRIDE_RISK`), and separates CPU vs. GPU affine stride advice (`DEFINITE_STRIDED_VAR`, `PARAMETRIC_RUNTIME_STRIDE`, `INDIRECT_RUNTIME_GATHER`, `float4`/`__m256` alignment risk).
- **Compiler dual-loop versioning ("fake vectorization")**: Segments x86/ARM64 ASM basic blocks to surface vector + scalar fallback versioning behind runtime trip-count or pointer-alias guards (`SIMD_VERSIONED_SCALAR_FALLBACK_RISK`), marks external C++ wrappers without local loop remarks as `external call (SIMD unknown)`, and reports `fpsCeiling: null` + `VERIFY_CAUSE` on uncertain multi-thread topology.
- **Launch geometry, warp divergence & atomics**: Extracts `grid`/`block`/`shared memory`/`registers` from Kineto and NCU to surface `GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF`, `GPU_TINY_GRID_UNDERUTILIZED`, and `GPU_WAVE_QUANTIZATION_TAIL` on hot kernels (`>= 10%` GPU time); resolves PTX back-edge branch and `atom/red.global` risks via NCU `activeThreadsPerWarp < 22` (`NCU_RUNTIME_WARP_DIVERGENCE`) and `lts__t_sectors_op_atom.sum` / `lg_throttle` (`NCU_GLOBAL_ATOMIC_CONTENTION`).
- **Context-aware Host-Device & retention awareness**: Separates cold lifecycle code (`init()`, constructors, destructors) from hot loops to detect synchronous `cudaMemcpy`, hot-path `cudaMalloc`/`cudaFree`, in-loop `cudaStreamSynchronize`/`cudaDeviceSynchronize`, default-stream serialization, ungraphed decode launch fanout, and hot-loop lock/heap churn. Tracks `#ifdef DEBUG`/`#ifndef NDEBUG`/`#if 0` and periodic/flag/early-exit guards, protects pre-reserved containers (`vec.reserve(n)` + `push_back`) and ring-buffer slots (`ring[i % cap]`), suppresses `observability-guarded` sinks by default (`suppressedSinksCount`, opt-in via `--include-sinks` / MCP `includeSinks: true`), and isolates unguarded D2H/sync log readbacks (`UNGUARDED_OBSERVABILITY_SYNC`).
- **Live hardware calibration & cache-resident guard**: Optional non-fatal `nvidia-smi` probe (`--live-hw` / `--no-live-hw`) disambiguates PCIe vs. SXM bandwidth (e.g., H100 PCIe `2000 GB/s` vs. SXM `3350 GB/s`), scales throttled SM clocks (`HW_CLOCK_THROTTLED`) and degraded PCIe links (`HW_PCIE_LINK_DEGRADED`), and attaches `CACHE_RESIDENT_WORKING_SET` on `NO_ACTIONABLE_FINDINGS` when smoke working sets fit inside L2/LLC.

### 2.3 Python Analysis, LUT Validation & Memory Lineage
- **PEP 669 native attribution & import-dilution guard**: Tracks non-builtin C callables (array dispatchers/ufuncs/`functools.partial`) in Python 3.12+ PEP 669 while preserving high-fanout Python pixel loop detection, bounds `cProfile` copy shares by native copy frames, and detects/excludes `importlib` + transitive import-time bootstrap dilution.
- **Zero-touch runtime layout sniffer & Kineto**: Inspects tensor/ndarray layouts on calls #1–#2 inside `--profile-cpu` without importing `mousetrap_probe` in user code, and correlates offline Kineto `Input Dims`/`Input Strides`, hidden `aten::contiguous`, and misaligned FP16/BF16 GEMMs (`PY_RUNTIME_NON_CONTIGUOUS_VIEW`, `PY_TENSORCORE_MISALIGNED_SHAPE`).
- **Strict declarative LUT validation (`mousetrap-lut/1`)**: Rejects unknown or empty LUT `match` keys (`VALID_MATCH_KEYS`) so typos never act as wildcards, tags explicit `--lut` findings with `provenance: "local-pinned"`, and sorts unprofiled `--static` candidates deterministically by `(severity, hotContext, loopDepth, line)` while keeping `causeConfirmed: false` and `VERIFY_CAUSE`.
- **Compute-spine, defensive-copy & typed 5-hop lineage guards**: Computes backward `spineVars` in `py_ast_scan.py`, classifies `dataflowRole` (`compute-spine` | `state-retention` | `observability-guarded` | `observability-unguarded`), isolates defensive/snapshot/escaping copies into `safetyBlocks` (`BLOCK_DEFENSIVE_COPY`, `BLOCK_LIVE_OUT_ALIAS`, `BLOCK_LOOP_SLOT_CLOBBER`, `RETENTION_SNAPSHOT_PROTECTED`), tracks 5-hop lineage (`direct_write`, `handle_share`, `zero_copy_view`, `alloc_copy`, `retention_copy`), detects static/runtime loop slot clobbers (`LOOP_SLOT_CLOBBER` / `RUNTIME_LOOP_SLOT_CLOBBER`) and pointer-stability violations (`RUNTIME_PTR_STABILITY_VIOLATION`), and catches `SILENT_FUSION_REGRESSION` in `mousetrap diff`.

---

## 3. Objective-Agnostic `agentPlan` v2, Evidence Boundaries & Exit Codes

Every JSON IR, Markdown, and HTML report emits one `agentPlan` (`schemaVersion: 2`) containing `primaryTarget`, separated `safetyBlocks` and `lowRoiWarnings` (plus compatible `doNotTouch`), `status`, and `verificationSteps`:

| Status | Meaning |
| :--- | :--- |
| `ACTION_REQUIRED` | Evidence supports a ranked bottleneck candidate (`primaryTarget`) |
| `VERIFY_CAUSE` | Hot location, topology, or overlap is unresolved — run the single probe in `verificationSteps` first |
| `VERIFY_SCHEMA` | Profiler CSV/trace schema is incomplete, malformed, or blocked by permissions (e.g., `ERR_NVGPUCTRPERM`) |
| `NO_USABLE_EVIDENCE` | No usable evidence was supplied or extracted |
| `CONTRACT_FAILED` | Semantic equivalence (`SEMANTIC_DRIFT`), equivalence contract weakening (`CONTRACT_WEAKENED`), or required safety contract failed |
| `STATIC_CLEAN` | Static scan found zero architectural defects; runtime profiling is still required |
| `NO_ACTIONABLE_FINDINGS` | Verified runtime evidence shows no remaining ranked mechanical bottlenecks within MouseTrap heuristics; evaluate against your own objective |

**Runtime equivalence & anti-bypass triggers (`exit 2`)**:
- `SEMANTIC_DRIFT`: Fails on input-immutability mutation, output schema/shape/dtype/device mismatch, `rtol`/`atol`/`topk` numerical drift, downstream parity mismatch, or repeat-run race nondeterminism. Guarantees apply strictly to the declared contract and caller-supplied inputs.
- `CONTRACT_WEAKENED`: Fires when a candidate edit relaxes `rtol`/`atol`, shrinks `casesTested`, disables `inputImmutabilityChecked`, weakens `repeatRuns`/`unordered`, or drops `verify_equivalence()`.
- **Evidence separation principles**: MouseTrap explicitly separates (1) **latency vs. throughput**, (2) **async launch submission vs. proven compute-transfer overlap**, (3) **memory allocation vs. intentional frame-retention copies**, and (4) **static candidates vs. profiler-confirmed causes**.

**`mousetrap check` exit codes**:
- `0`: Pass
- `1`: `NO_USABLE_EVIDENCE`, incomplete schema (`VERIFY_SCHEMA`), or safety block (`safetyBlocks`)
- `2`: `SEMANTIC_DRIFT`, `CONTRACT_WEAKENED`, or wall-time / vectorization regression
- `3`: High-severity host-device architecture defect exceeded (`--max-arch-defects`)

---

## 4. Minimal-Invasion Probe Header (`include/mousetrap_probe.h`)

Drop `#include "mousetrap_probe.h"` into a C++17 benchmark or unit test (zero locks and zero heap allocations inside hot loops; prefer one `StageMeter` per thread to avoid 64B cache-line bouncing, with lock-free atomic fallback when workers share a meter). For Python, use [`include/mousetrap_probe.py`](../include/mousetrap_probe.py).

```cpp
#include "mousetrap_probe.h"

mousetrap::Run run("Pipeline_Before", /*warmup=*/16, /*measure=*/64);
auto& s1 = run.stage("T1 · Capture", "capture_work", "T1", "SafeQueue");
auto& s2 = run.stage("T2 · Calib",   "line_calib",   "T2");

// Optional extensible hardware-topology metadata (NUMA / PCIe BAR):
// s1.set_domain("pcie-bar");
// s2.set_numa(/*exec_node=*/0, /*data_node=*/1);

// Inside worker loops:
if (iter == warmup) run.mark_measure_start();
{ auto w = s1.wait_scope(iter >= warmup); item = queue.pop(); }
{ auto c = s1.work_scope(iter >= warmup, bytesPerIter); capture_work(item); }

// Optional CUDA event probe (compile with -DMOUSETRAP_ENABLE_CUDA):
//   - Sync microbenchmark (single kernel):
//     { auto g = s1.cuda_scope(stream, iter >= warmup, bytesPerIter, flopsPerIter, /*usesTensorCore=*/true); kernel<<<...>>>(); }
//   - Deferred async pipeline (zero per-iter sync, preserves multi-stream overlap; Run::finish() flushes in batch):
//     s1.reserve_cuda_events(measure);
//     { auto g = s1.cuda_async_scope(stream, iter >= warmup, bytesPerIter, flopsPerIter, /*usesTensorCore=*/true); kernel<<<...>>>(); }

// Optional Runtime Semantic Equivalence Gate (catches unsafe in-place mutation, float drift, or multi-thread races in `mousetrap diff`):
// auto eq = mousetrap::verify_equivalence(slow_fn, fast_fn, cases, /*rtol=*/1e-5, /*atol=*/1e-6, /*check_input_immutability=*/true, /*topk=*/0, /*unordered=*/false, /*repeat_runs=*/3);
// run.attach_equivalence(eq);

run.finish(true);
mousetrap::emit_json();
```

---

## 5. Additional CLI Workflows & Planned Directions

```bash
# CUDA kernel / standalone PTX analysis (Triton / CUTLASS / llama.cpp)
node src/cli.mjs analyze examples/kernels_cuda.cu --arch sm_86 --block-dim 256
node src/cli.mjs analyze kernel.ptx --arch sm_90 --dynamic-smem 98304

# Nsight Compute / Nsight Systems CSV analysis (or fuse with .cu/.ptx / --page source)
node src/cli.mjs analyze ncu_export.csv --ncu-source-csv ncu_source.csv --export-html build/ncu.html
node src/cli.mjs analyze nsys_stats.csv --export-html build/nsys.html
node src/cli.mjs analyze kernel.ptx --ncu-csv ncu_export.csv --gpu-preset h100

# Python: Profiler-First + project-local declarative LUT (`.mousetrap.lut.json` / `--lut`)
node src/cli.mjs init-lut .mousetrap.lut.json --template minimal   # or: pytorch | data-etl
node src/cli.mjs analyze examples/python_pipeline_bench.py --static --lut templates/lut/pytorch.lut.json
node src/cli.mjs analyze etl.py --profile-cpu --lut templates/lut/data-etl.lut.json
node src/cli.mjs analyze model.py --kineto trace.json --export-html build/py_kineto.html
node src/cli.mjs analyze model.py --dynamo-log explain.log
node src/cli.mjs analyze etl.py --scalene scalene.json
node src/cli.mjs analyze pyspy_speedscope.json

# Multi-file CMake project static audit, pre-built binary fusion, CI/agent check gate, and workflow bootstrap
node src/cli.mjs analyze ./src --static --compile-commands build/compile_commands.json
node src/cli.mjs analyze ./src --bin ./build/bench_smoke --out .mousetrap/baseline.json
node src/cli.mjs check ./src --static
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
node src/cli.mjs init-agent . --domain cpp-cuda --with-bench
```

### Planned Directions
- **Rust & Additional Native Toolchains**: Rust (`rustc --emit=asm` / LLVM remarks) and automated host STREAM bandwidth calibration.
- **Multi-GPU Collective Overlap**: Distributed NCCL trace window correlation across ranks (AllReduce/AllGather compute overlap).
