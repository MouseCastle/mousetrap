# MouseTrap

**Find the bottleneck. Verify the improvement.**

MouseTrap is an evidence-driven CPU and GPU performance analysis engine for engineers and AI coding agents (`CLI` + `MCP` + `--export-html`). It combines compiler output, assembly, PTX, static analysis, and runtime profiling evidence across **C/C++, CUDA / PTX / Nsight (`ncu`/`nsys`), and Python** (AST + declarative project LUT `mousetrap-lut/1` + Kineto / `torch._dynamo` / Scalene / `py-spy` / stdlib `cProfile` + Op-Chain Fast-Route + Runtime Equivalence Gate) through a unified IR (`mousetrap-ir/0.4`) to investigate bottlenecks, identify optimization opportunities, and validate changes against caller-defined correctness and performance requirements.

---

## Why MouseTrap?

- **Real-Workload CPU & Live GPU Hardening + Honest `agentPlan` v2 (`v0.9.3`, `mousetrap-ir/0.4`)**:
  - **Nsight Compute (`2024.3`–`2025.2`) & Nsight Systems (`2025.1`) Accuracy**: SI unit scaling (`Mbyte`/`Kbyte` on sector counts) & `.sum`-derived `sectors/req` when `.ratio` is absent, `%`-unit validation on throughput metrics, `Math.max` Tensor Core sub-pipe aggregation, `--page source` parsing for both NCU 2025.2 two-row (`"File Name"`) and NCU 2024.3.2 `--print-source cuda,sass` (`"File Path"` + `"Function Name"` preamble, duplicate `"Source"` disambiguation, `"Ideal"` exclusion), structured `VERIFY_SCHEMA` JSON on NCU error preambles (`ERR_NVGPUCTRPERM`) & standalone invalid `--ncu-source-csv` escalation (never 0-byte stdout), strict PTX↔NCU architecture matching (`arch_mismatch` abstention without `--gpu-preset` overwriting `.ptx` `.target` headers), shared-memory bank-conflict deduplication, `25%` L2 excessive-sector threshold, versioned CUDA API suffixes (`cudaGraphLaunch_v10000`), NSYS `Med`/`Max` cold lazy-load `cudaLaunchKernel` skew separation + steady-state CUDA Graph replay guards (preventing false `GPU_LAUNCH_BOUND` and warmup-only `ratioSyncSignal` false `GPU_SYNC_STALL`), and honest NSYS summary overlap gating (`GPU_VERIFY_OVERLAP` when host sync `<= 1.15x` combined GPU kernel+transfer work).
  - **Python PEP 669 Native Attribution, Strict LUT Validation, Defensive Copy Protection & Import-Dilution Guard**: Tracks non-builtin C callables (array dispatchers/ufuncs/`functools.partial`) in Python 3.12+ PEP 669 while preserving high-fanout Python pixel loop detection, strictly rejects unknown/empty LUT `match` keys (`VALID_MATCH_KEYS`) so typos never act as wildcards, sorts unprofiled `--static` candidates by `(severity, hotContext, loopDepth, line)` while preserving `VERIFY_CAUSE`, gates GPU sync verdicts to observed GPU execution, isolates defensive/snapshot/escaping parameter copies into `safetyBlocks` (`BLOCK_DEFENSIVE_COPY`), bounds `cProfile` copy shares by native copy frames, detects & excludes `importlib` + transitive import-time bootstrap dilution, and tags explicit `--lut` findings with `provenance: "local-pinned"`.
  - **Conservative PTX Scanner & CPU↔GPU Domain Separation**: Loop-header backward-branch, `rem.s32`/`u32`, and `selp`/predication invalidation of both stride and lane-uniformity in PTX, `mul.wide.s32`/`u32` + `cvta.to.global` stride propagation with separated partial unknowns (`unproven_32bit_wrap`, `unknown_block_dim_or_pitch`), strict CPU vs GPU gating for affine stride advice, `external call (SIMD unknown)` for external C++ wrappers without local loop remarks, and explicit `fpsCeiling: null` / `VERIFY_CAUSE` on uncertain multi-thread topology.
- **Compiler Fact × Runtime Truth in One Pass**: Combines real compiler vectorization diagnostics (`/Qvec-report:2`, `-Rpass-analysis`, `-fopt-info-vec`), generated assembly (`/FAs`, `-S -fverbose-asm`, `ptxas`), and low-overhead thread timing (`computeUs` + `waitUs` + `wallUs`).
- **Exact Root-Cause Pinpointing**: When auto-vectorization fails (e.g., MSVC `C5002:1105`, Clang FP-reorder, GCC reduction), MouseTrap locates the exact offending source line inside the loop body.
- **Multi-Domain & Dual-Roofline Classification**: Automatically separates `SIMD_BLOCKED`, `MEMORY_BW_BOUND` (including shared DRAM bus pressure & decode-regime HBM limits), `TENSOR_COMPUTE_BOUND`, `GPU_LAUNCH_BOUND`, `GPU_SYNC_STALL`, `GPU_VERIFY_OVERLAP`, `COMM_EXPOSED_BOUND` (PCIe/NVLink overlap), `SYNC_LOCK_BOUND`, `NUMA_REMOTE_BOUND`, `PCIE_BAR_BOUND`, and `COMPUTE_BOUND`.
- **Wasted-Effort Guard (`NON_CRITICAL_IDLE` / `PY_NON_CRITICAL_COLD`)**: Flags non-critical threads and `<5%` cold Python sites so you don't waste hours optimizing stages that yield `~0%` wall-time gain.
- **Runtime Semantic Equivalence Gate (`SEMANTIC_DRIFT`)**: Both C++17 ([`include/mousetrap_probe.h`](./include/mousetrap_probe.h)) and Python ([`include/mousetrap_probe.py`](./include/mousetrap_probe.py)) ship zero-dependency `verify_equivalence()` helpers checking input immutability (catches unsafe in-place buffer mutation), output contract, numerical `rtol`/`atol` + `topk`, and downstream parity—automatically failing `mousetrap diff` with exit code `2` on any drift.
- **Typed Memory Lineage, Loop Slot-Clobber & Pointer-Stability Guards (`v0.8`)**:
  - Tracks closed 5-hop memory lineage (`direct_write`, `handle_share`, `zero_copy_view`, `alloc_copy`, `retention_copy`), detects static & zero-probe runtime loop buffer slot clobbers (`LOOP_SLOT_CLOBBER` / `RUNTIME_LOOP_SLOT_CLOBBER`) and backing-storage relocations (`RUNTIME_PTR_STABILITY_VIOLATION`, incl. persistent attribute rebinds), and catches `SILENT_FUSION_REGRESSION` in `mousetrap diff`.
- **Compute-Spine Isolation, Frame-Retention Copy Protection & Observability-Sink Gating (`v0.7`)**:
  - **Python Backward Output Slice & Retention Protection**: Computes backward `spineVars` from `return`/`yield`/output params in `py_ast_scan.py`, tags every step/site with `dataflowRole` (`compute-spine` | `state-retention` | `observability-guarded` | `observability-unguarded`), exempts live snapshot copies (`self.frames.append(frame.clone())`, `ring[slot] = obs.copy()`, `save_q.put(frame.copy())`) from `CHAIN_REDUNDANT_COPY` (`RETENTION_SNAPSHOT_PROTECTED`), and isolates unguarded logger syncs (`logger.debug(f"{logits.max().item()}")`) as `PY_UNGUARDED_OBSERVABILITY_SYNC`.
  - **C++/CUDA Guard & Retention Awareness**: Tracks `#ifdef DEBUG`/`#ifndef NDEBUG`/`#if 0` preprocessor blocks and periodic/flag/early-exit `if` guards, protects pre-reserved containers (`vec.reserve(n)` + `push_back`) and ring-buffer slots (`ring[i % cap]`), separates unguarded D2H/sync log readbacks as `UNGUARDED_OBSERVABILITY_SYNC`, suppresses `observability-guarded` sinks by default (`suppressedSinksCount`), and exposes them on demand via `--include-sinks` (MCP `includeSinks: true`).
- **Runtime Launch Geometry, Divergence/Atomics, Fake-Vectorization & Live HW Roofline Calibration (`v0.6`)**:
  - **Runtime Launch Geometry Cliffs (Kineto & NCU)**: Extracts `grid`/`block`/`shared memory`/`registers` from Kineto & NCU plus SM counts (`--gpu-preset` incl. `h100pcie` or `device__attribute_multiprocessor_count`) to catch `GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF`, `GPU_TINY_GRID_UNDERUTILIZED`, and `GPU_WAVE_QUANTIZATION_TAIL` on hot kernels (`>= 10%` GPU time).
  - **Data-Dependent Warp Divergence & Global Atomic Contention**: Static PTX loop back-edge branch & `atom/red.global` risk tagging resolved at runtime via NCU `activeThreadsPerWarp < 22` (`NCU_RUNTIME_WARP_DIVERGENCE`) and `lts__t_sectors_op_atom.sum` / `lg_throttle` (`NCU_GLOBAL_ATOMIC_CONTENTION`).
  - **Compiler Dual-Loop Versioning ("Fake Vectorization")**: Segments x86/ARM64 ASM basic blocks to detect vector + scalar fallback loop versioning behind runtime trip-count or pointer-alias checks (`SIMD_VERSIONED_SCALAR_FALLBACK_RISK`).
  - **Zero-Permission Live HW Auto-Calibration & Cache-Resident Guard**: Optional non-fatal `nvidia-smi` probe (`--live-hw` / `--no-live-hw`) auto-disambiguates PCIe vs SXM (e.g. H100 PCIe `2000 GB/s` vs SXM `3350 GB/s`), scales throttled SM clocks (`HW_CLOCK_THROTTLED`) and degraded PCIe links (`HW_PCIE_LINK_DEGRADED`), and attaches `CACHE_RESIDENT_WORKING_SET` on `NO_ACTIONABLE_FINDINGS` when smoke working sets fit inside L2/LLC.
- **Zero-Touch Runtime Stride, Coalescing & Tensor Layout Detection (`v0.5`)**:
  - **Python**: 1-shot zero-touch tensor/ndarray layout sniffer inside `--profile-cpu` (zero `import mousetrap_probe` in user code, inspects calls #1–#2 only) + offline Kineto `Input Dims`/`Input Strides`, hidden `aten::contiguous`, and misaligned FP16/BF16 GEMM (`align1`/`align2`) detection (`PY_RUNTIME_NON_CONTIGUOUS_VIEW`, `PY_TENSORCORE_MISALIGNED_SHAPE`).
  - **C++ / CUDA / PTX**: Compile-time affine lane/loop stride classifier (`DEFINITE_STRIDED_VAR`, `PARAMETRIC_RUNTIME_STRIDE`, `INDIRECT_RUNTIME_GATHER`, `float4`/`__m256` + symbolic `lda` `alignmentRisk`) + PTX `%tid.x * %param` register-provenance pass (`GPU_RUNTIME_STRIDE_RISK`).
  - **NCU & Zero-Probe `--bin`**: Dtype/excessive-sector-aware NCU coalescing (`>= 6.0` for FP16/BF16/INT8, `>= 8.0` general, `>= 25%` L2 excessive sectors), `ncu --csv --page source` per-line attribution (`--ncu-source-csv`, supporting legacy, NCU 2025.2 two-row, and NCU 2024.3.2 `cuda,sass` preambles with structured `VERIFY_SCHEMA` on error/malformed CSVs) into `agentPlan.primaryTarget.line`, and zero-probe `--bin` (`mode: 'binary-unprobed'` + optional Linux `--auto-profile` `perf` fusion).
- **Context-Aware C++/CUDA Host-Device Orchestration Scanner**: Separates cold lifecycle code (`init()`, constructors, destructors) from hot loops/step methods to catch synchronous `cudaMemcpy`, hot-path `cudaMalloc`/`cudaFree`, in-loop `cudaStreamSynchronize`/`cudaDeviceSynchronize`, default-stream serialization, ungraphed decode launch fanout, and hot-loop lock/heap churn with zero cold false positives.
- **Multi-File CMake & Pre-Built Binary Fusion (`compile_commands.json` + `--bin`)**: Analyzes full source directories (`project-static`) with automatic `compile_commands.json` + `@response.rsp` flag discovery, or executes pre-built CMake benchmarks (`--bin <exe> --bin-args "..."`) and compiles only matched critical-path TUs for compiler/ASM fusion.
- **Deterministic Objective-Agnostic `agentPlan` v2, `mousetrap check` Gate & `init-agent`**: Every report emits a single `agentPlan` (`schemaVersion: 2`, `primaryTarget`, separated `safetyBlocks` + `lowRoiWarnings` plus compatible `doNotTouch`, objective-agnostic `status: ACTION_REQUIRED | VERIFY_CAUSE | VERIFY_SCHEMA | NO_USABLE_EVIDENCE | CONTRACT_FAILED | STATIC_CLEAN | NO_ACTIONABLE_FINDINGS`, `verificationSteps`) rendered consistently in JSON IR, Markdown, and HTML. `mousetrap check` gates CI/agent loops with exit codes (`0` pass, `1` `NO_USABLE_EVIDENCE`/incomplete schema/safety block, `2` `SEMANTIC_DRIFT`/regression, `3` high-severity arch defect), and `mousetrap init-agent` scaffolds `.agents/skills/mousetrap-workflow/SKILL.md` (+ optional `--with-bench` smoke harness).
- **Agent-Native MCP Server + Static HTML Export**: Exposes `mousetrap_analyze`, `mousetrap_static_scan`, `mousetrap_check`, and `mousetrap_diff` over stdio JSON-RPC 2.0 (NDJSON + `Content-Length`), plus `--export-html` for shareable single-file reports.

---

## Supported Toolchains (Cross-Platform)

| Platform | Compiler | Vectorization Remarks | Assembly / ISA |
|---|---|---|---|
| **Windows** | MSVC (`cl.exe`) | `/Qvec-report:2` (`C5001` / `C5002:*`) | `/FAs` (`x86_64` AVX2) |
| **Linux** | Clang (`clang++`) / GCC (`g++`) | `-Rpass=loop-vectorize`, `-fopt-info-vec-*` | `-S -fverbose-asm` (`x86_64` / `ARM64`) |
| **macOS** | Apple Clang (`clang++`) | `-Rpass=loop-vectorize` / `-Rpass-analysis` | `-S -fverbose-asm` (**Apple Silicon ARM64 NEON** / `x86_64`) |
| **GPU (Static)** | NVIDIA CUDA (`nvcc` / `.ptx`) | `-Xptxas -v` (registers, spills, smem, barriers) | `-ptx -lineinfo` / direct `.ptx` (Tensor Core `mma`/`wgmma`, `cp.async`/TMA, `dp4a`/`cvt`, 4-factor arch occupancy) |
| **GPU (Profiler)** | Nsight Compute (`ncu --csv`) / Nsight Systems (`nsys stats --format csv`) | Hardware counters + Host-GPU timeline | SM/Tensor/DRAM %, L1/L2 hit, global sectors/req, bank conflicts, warp stalls, launch/sync/transfer timeline |
| **Python (AST + Project LUT + Profilers)** | Library-agnostic Python 3 `ast` (+ JS fallback) + Kineto / `torch._dynamo` / Scalene / `py-spy` / stdlib `cProfile` (`--profile-cpu`) | Declarative project JSON LUT (`mousetrap-lut/1`, zero hardcoded libs in core; `init-lut`) + Op-Chain Fast-Route & static in-place safety | Profiler-first `<5%` cold guard (`PY_NON_CRITICAL_COLD`), implicit GPU sync, launch overhead, pageable copy, `PY_NATIVE_KERNEL_HANDOFF` -> `.cu`/`.ptx`/`ncu` |

---

## Quick Start

Requires **Node.js 18+** and any supported C++ or CUDA compiler (`cl.exe`, `clang++`, `g++`, or `nvcc`). Zero npm dependencies.

```bash
# 1. Run self-verification test suite
npm test

# 2. Compile-only static compiler audit (no execution required)
node src/cli.mjs analyze examples/pipeline_bench.cpp --static

# 3. Full runtime bottleneck analysis + A/B diff + static HTML report
node src/cli.mjs analyze examples/pipeline_bench.cpp \
  --out build/ir.json \
  --export-html build/report.html

# 4. CUDA kernel / standalone PTX analysis (Triton / CUTLASS / llama.cpp)
node src/cli.mjs analyze examples/kernels_cuda.cu --arch sm_86 --block-dim 256
node src/cli.mjs analyze kernel.ptx --arch sm_90 --dynamic-smem 98304

# 5. Nsight Compute / Nsight Systems CSV analysis (or fuse with .cu/.ptx / --page source)
node src/cli.mjs analyze ncu_export.csv --ncu-source-csv ncu_source.csv --export-html build/ncu.html
node src/cli.mjs analyze nsys_stats.csv --export-html build/nsys.html
node src/cli.mjs analyze kernel.ptx --ncu-csv ncu_export.csv --gpu-preset h100

# 6. Python: zero-hardcoding Profiler-First + project-local declarative LUT (`.mousetrap.lut.json` / `--lut`)
node src/cli.mjs init-lut .mousetrap.lut.json --template minimal   # or: pytorch | data-etl (see docs/LUT_GUIDE.md)
node src/cli.mjs analyze examples/python_pipeline_bench.py --static --lut templates/lut/pytorch.lut.json
node src/cli.mjs analyze etl.py --profile-cpu --lut templates/lut/data-etl.lut.json
node src/cli.mjs analyze model.py --kineto trace.json --export-html build/py_kineto.html
node src/cli.mjs analyze model.py --dynamo-log explain.log
node src/cli.mjs analyze etl.py --scalene scalene.json
node src/cli.mjs analyze pyspy_speedscope.json

# 7. Multi-file CMake project static audit, pre-built binary fusion, CI/agent check gate, and workflow bootstrap
node src/cli.mjs analyze ./src --static --compile-commands build/compile_commands.json
node src/cli.mjs analyze ./src --bin ./build/bench_smoke --out .mousetrap/baseline.json
node src/cli.mjs check ./src --static                                     # exit 0 clean | 3 high-severity arch defect
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json  # exit 2 on SEMANTIC_DRIFT/regression
node src/cli.mjs init-agent . --domain cpp-cuda --with-bench              # scaffolds .agents/skills/mousetrap-workflow/SKILL.md + bench/mousetrap_smoke.cpp

# 8. Compare two saved IR snapshots (exits with code 2 on vectorization regression or SEMANTIC_DRIFT)
node src/cli.mjs diff build/base.json build/head.json
```

---

## Minimal-Invasion Probe Header (`include/mousetrap_probe.h`)

Drop `#include "mousetrap_probe.h"` into any C++17 benchmark or unit test (zero locks and zero heap allocations inside hot loops; prefer one `StageMeter` per thread in tight loops to avoid 64B cache-line bouncing, with lock-free atomic accumulation as a safe fallback when workers share a meter):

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

## Honest Boundary: Static Analysis vs Runtime Profilers & Equivalence Gate

MouseTrap separates what static analysis can prove from what requires hardware counters or runtime verification, instead of guessing runtime behavior from regexes:

| Layer | Guaranteed Mechanical Facts | Requires Next Layer |
| :--- | :--- | :--- |
| **Static CUDA / PTX** (`nvcc` or `.ptx`) | Exact `ptxas` registers, spill bytes, static smem, `.reqntid`/`.maxntid`, 4-factor arch occupancy + `limitingFactor`, Tensor Core (`mma`/`wgmma`), `cp.async`/TMA, `dp4a`/`cvt` dequant density, conservative PTX stride provenance (`mul.wide.s32`/`u32` + `cvta.to.global` with `unproven_32bit_wrap`; `rem.s32`/`selp`/loop-header invalidation), vectorized vs scalar global loads | Dynamic smem size (if not passed via `--dynamic-smem`), actual global coalescing sectors/req, L1/L2 hit rate, smem bank conflicts, warp stalls |
| **Nsight Compute** (`ncu --csv`, `--ncu-csv`, `--ncu-source-csv`) | SM/Tensor/DRAM throughput %, L1/L2 hit %, global load sectors/request, smem bank conflicts, achieved occupancy, top warp stall reason (`long_scoreboard`, `short_scoreboard`, `barrier`, `math_pipe_throttle`), `--page source` (`cuda` / `cuda,sass`) line attribution, and structured `VERIFY_SCHEMA` / `sourceSchemaHealth` on `ERR_NVGPUCTRPERM` or malformed CSVs | Host-side launch gaps, cross-stream sync barriers, CUDA Graph re-instantiation, PCIe/NVLink overlap |
| **Nsight Systems** (`nsys stats --format csv`) | Host CUDA API sync/launch breakdown (cold `cudaMalloc` and `Avg >> Med` lazy-load `cudaLaunchKernel` tail separated; versioned API suffixes like `cudaGraphLaunch_v10000`), steady-state CUDA Graph replay guards (preventing false `GPU_LAUNCH_BOUND` and warmup-only `ratioSyncSignal` false `GPU_SYNC_STALL`), tiny-kernel launch overhead (`GPU_LAUNCH_BOUND`), exposed sync stalls (`GPU_SYNC_STALL` only when sync materially exceeds combined GPU kernel+transfer work or `>= 35%` steady share; otherwise `GPU_VERIFY_OVERLAP`), repeated `cudaGraphInstantiate` rebuilds, H2D/D2H/P2P transfer share | Stream timeline intervals (`cuda_gpu_trace`) to prove overlap; per-kernel microarchitectural stalls (`ncu`) |
| **Python Static & Op-Chain** (`.py --static`, `--lut`) | Library-agnostic Python AST + strictly validated declarative JSON LUT (`mousetrap-lut/1` / `VALID_MATCH_KEYS`, zero hardcoded library rules in core; explicit `--lut` tagged `provenance: "local-pinned"`; see [`docs/LUT_GUIDE.md`](./docs/LUT_GUIDE.md)) + context-enforced single-function & cross-channel Op-Chain Fast-Route & static in-place safety pre-check (`BLOCK_SHARED_BOUNDARY_ESCAPE` / `BLOCK_SIDE_EFFECT` / `BLOCK_LIVE_OUT_ALIAS` / `BLOCK_DEFENSIVE_COPY` / `WARN_PARAM_ALIAS`); static-only LUT hits sort by `(severity, hotContext, loopDepth, line)` and emit `VERIFY_CAUSE` (`causeConfirmed: false`) | Actual wall-time share (`--profile-cpu`, `--kineto`, `--scalene`, `--pyspy`, `--dynamo-log`, or `mousetrap_probe.py`) + runtime equivalence proof |
| **Python + Profilers** (`--profile-cpu`, `--kineto`, `--dynamo-log`, `--scalene`, `--pyspy`, `--cprofile`) | Works even with zero LUT: PEP 669 non-builtin C-callable native attribution, import-bootstrap dilution detection & exclusion, multi-thread `--profile-cpu` merge, `with`/`async with` probe scopes, profiler-confirmed hot lines (`>=5%` wall), `<5%` cold suppression (`PY_NON_CRITICAL_COLD`), `corr`-linked CUDA sync/launch/pageable H2D, `torch.compile` graph breaks/recompiles, and `PY_NATIVE_KERNEL_HANDOFF` into C++/CUDA/NCU | Kernel microarchitecture (`ncu` / PTX) once handed off to native |
| **Runtime Equivalence Gate** (`mousetrap_probe.h` / `mousetrap_probe.py` + `diff`) | Input immutability (`INPUT_MUTATION_VIOLATION`), output structure/type/shape/dtype/device contract (`CONTRACT_MISMATCH`), exact/`rtol`+`atol`/`topk` values (`VALUE_DRIFT`), downstream parity (`DOWNSTREAM_DRIFT`), async/unordered & repeat-run race checks (`CONCURRENCY_FLAKE`) -> `SEMANTIC_DRIFT` exit code `2` & `agentPlan.status = CONTRACT_FAILED` | Representative service/edge-case test inputs supplied by the caller |

---

## MCP Integration (For AI Coding Agents)

Start the zero-dependency stdio MCP server:

```bash
node src/cli.mjs mcp
```

Example MCP client config:

```json
{
  "mcpServers": {
    "mousetrap": {
      "command": "node",
      "args": ["/path/to/mousetrap/src/cli.mjs", "mcp"]
    }
  }
}
```

Exposed tools:
- `mousetrap_analyze` — Analyze `.cpp`, `.cu`/`.ptx`, `ncu`/`nsys` `.csv`, `.py` / profiler traces, or multi-file project directories (supports `compileCommandsPath`, `binPath`, `binArgs`, `gpuPreset`, `ncuCsvPath`, `ncuSourceCsvPath`, `nsysCsvPath`, `kinetoPath`, `dynamoLogPath`, `scalenePath`, `pyspyPath`, `cprofilePath`, `profileCpu`, `lutPaths`) and return compact Markdown diagnosis + `agentPlan` v2.
- `mousetrap_static_scan` — Compile-only single-file or directory (`project-static`) C++/CUDA/PTX + Host-Device orchestration audit or Python AST + declarative LUT (`lutPaths`) + Op-Chain Fast-Route scan without execution.
- `mousetrap_check` — Run the deterministic Roofline & Host-Device Architecture Gate returning structured JSON `{ pass, exitCode, reasons, agentPlan, markdown }` (`0` pass, `1` `NO_USABLE_EVIDENCE`/incomplete schema/safety block, `2` `SEMANTIC_DRIFT`/regression, `3` high-severity arch defect exceeded).
- `mousetrap_diff` — Compare two saved IR snapshots for wall-time speedup, bottleneck shifts, vectorization regressions, `SILENT_FUSION_REGRESSION`, and `SEMANTIC_DRIFT` equivalence gate failures.

---

## Extensibility & Roadmap

MouseTrap's normalized IR (`mousetrap-ir/0.4`) decouples **language/toolchain/profiler adapters** from **bottleneck diagnosis** so new languages and hardware domains plug into the same Roofline, critical-path, and MCP pipeline:

- **Now (`v0.9.3`)**: Normalized IR **`mousetrap-ir/0.4`** + objective-agnostic **`agentPlan` v2** (`schemaVersion: 2`, separated `safetyBlocks`/`lowRoiWarnings`, `notes`, HTML rendering), hardened real-workload Nsight Compute (`2024.3`–`2025.2`, incl. `--page source --print-source cuda,sass` and structured `VERIFY_SCHEMA` on `ERR_NVGPUCTRPERM`) & Nsight Systems (`2025.1`, incl. cold lazy-load `cudaLaunchKernel` skew separation and CUDA Graph replay launch/sync guards), strict PTX↔NCU architecture matching & conservative PTX scanner (`mul.wide`/`cvta`/`rem`/loop-header/`selp`), Python 3.12+ PEP 669 C-callable native attribution, strict LUT `VALID_MATCH_KEYS` validation & deterministic static candidate ordering, defensive/escaping copy protection (`BLOCK_DEFENSIVE_COPY`), import-dilution normalization, typed 5-hop memory lineage + loop slot-clobber / pointer-stability guards, live `nvidia-smi` roofline calibration, and `provenance: "local-pinned"` LUT tracking.
- **Planned**:
  - **Rust & Additional Native Toolchains**: Rust (`rustc --emit=asm` / LLVM remarks) and automated host STREAM bandwidth calibration.
  - **Multi-GPU Collective Overlap**: Distributed NCCL trace window correlation across ranks (AllReduce/AllGather compute overlap).

---

## Related Projects

- **[MousePeek](https://github.com/MouseCastle/mousepeek)** — Lightweight code intelligence and Tree-sitter AST navigation (CLI + MCP) for exploring codebases, retrieving symbols, and verifying changes.
- **[MouseLens](https://github.com/MouseCastle/mouselens)** — Inline CPU and GPU performance visualization (VS Code / Cursor + CLI) showing how C/C++, CUDA, and Python code maps to SIMD lanes, cache access, GPU warps, and profiler overlays.
- **[MousePad](https://github.com/MouseCastle/mousepad)** — General-purpose knowledge authoring and interactive visualization toolkit for creating connected explanations, learning materials, SVG diagrams, and offline HTML simulations.

## License

MIT — see [LICENSE](./LICENSE).
