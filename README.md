# MouseTrap

> Zero-dependency, cross-platform **mechanical bottleneck analysis engine** for engineers and AI coding agents (`CLI` + `MCP` + `--export-html`).  
> Targets **C/C++, CUDA / PTX / Nsight (`ncu`/`nsys`), and Python (AST + declarative project LUT `mousetrap-lut/1` + Kineto / `torch._dynamo` / Scalene / `py-spy` / stdlib `cProfile` + Op-Chain Fast-Route + Runtime Equivalence Gate)** through a unified IR (`mousetrap-ir/0.3`).

**MouseTrap** bridges the gap between raw compiler output and runtime measurements without installing heavyweight external profilers (VTune/Advisor/Tracy). It feeds compact, factual diagnosis directly to humans or coding agents so optimization stops guessing and targets the real bottleneck.

---

## Why MouseTrap?

- **Compiler Fact × Runtime Truth in One Pass**: Combines real compiler vectorization diagnostics (`/Qvec-report:2`, `-Rpass-analysis`, `-fopt-info-vec`), generated assembly (`/FAs`, `-S -fverbose-asm`, `ptxas`), and low-overhead thread timing (`computeUs` + `waitUs` + `wallUs`).
- **Exact Root-Cause Pinpointing**: When auto-vectorization fails (e.g., MSVC `C5002:1105`, Clang FP-reorder, GCC reduction), MouseTrap locates the exact offending source line inside the loop body.
- **Multi-Domain & Dual-Roofline Classification**: Automatically separates `SIMD_BLOCKED`, `MEMORY_BW_BOUND` (including shared DRAM bus pressure & decode-regime HBM limits), `TENSOR_COMPUTE_BOUND`, `GPU_LAUNCH_BOUND`, `GPU_SYNC_STALL`, `COMM_EXPOSED_BOUND` (PCIe/NVLink overlap), `SYNC_LOCK_BOUND`, `NUMA_REMOTE_BOUND`, `PCIE_BAR_BOUND`, and `COMPUTE_BOUND`.
- **Wasted-Effort Guard (`NON_CRITICAL_IDLE` / `PY_NON_CRITICAL_COLD`)**: Flags non-critical threads and `<5%` cold Python sites so you don't waste hours optimizing stages that yield `~0%` wall-time gain.
- **Runtime Semantic Equivalence Gate (`SEMANTIC_DRIFT`)**: Both C++17 ([`include/mousetrap_probe.h`](./include/mousetrap_probe.h)) and Python ([`include/mousetrap_probe.py`](./include/mousetrap_probe.py)) ship zero-dependency `verify_equivalence()` helpers checking input immutability (catches unsafe in-place buffer mutation), output contract, numerical `rtol`/`atol` + `topk`, and downstream parity—automatically failing `mousetrap diff` with exit code `2` on any drift.
- **Compute-Spine Isolation, Frame-Retention Copy Protection & Observability-Sink Gating (`v0.7`)**:
  - **Python Backward Output Slice & Retention Protection**: Computes backward `spineVars` from `return`/`yield`/output params in `py_ast_scan.py`, tags every step/site with `dataflowRole` (`compute-spine` | `state-retention` | `observability-guarded` | `observability-unguarded`), exempts live snapshot copies (`self.frames.append(frame.clone())`, `ring[slot] = obs.copy()`, `save_q.put(frame.copy())`) from `CHAIN_REDUNDANT_COPY` (`RETENTION_SNAPSHOT_PROTECTED`), and isolates unguarded logger syncs (`logger.debug(f"{logits.max().item()}")`) as `PY_UNGUARDED_OBSERVABILITY_SYNC`.
  - **C++/CUDA Guard & Retention Awareness**: Tracks `#ifdef DEBUG`/`#ifndef NDEBUG`/`#if 0` preprocessor blocks and periodic/flag/early-exit `if` guards, protects pre-reserved containers (`vec.reserve(n)` + `push_back`) and ring-buffer slots (`ring[i % cap]`), separates unguarded D2H/sync log readbacks as `UNGUARDED_OBSERVABILITY_SYNC`, suppresses `observability-guarded` sinks by default (`suppressedSinksCount`), and exposes them on demand via `--include-sinks` (MCP `includeSinks: true`).
- **Runtime Launch Geometry, Divergence/Atomics, Fake-Vectorization & Live HW Roofline Calibration (`v0.6`)**:
  - **Runtime Launch Geometry Cliffs (Kineto & NCU)**: Extracts `grid`/`block`/`shared memory`/`registers` from Kineto & NCU plus SM counts (`--gpu-preset` incl. `h100pcie` or `device__attribute_multiprocessor_count`) to catch `GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF`, `GPU_TINY_GRID_UNDERUTILIZED`, and `GPU_WAVE_QUANTIZATION_TAIL` on hot kernels (`>= 10%` GPU time).
  - **Data-Dependent Warp Divergence & Global Atomic Contention**: Static PTX loop back-edge branch & `atom/red.global` risk tagging resolved at runtime via NCU `activeThreadsPerWarp < 22` (`NCU_RUNTIME_WARP_DIVERGENCE`) and `lts__t_sectors_op_atom.sum` / `lg_throttle` (`NCU_GLOBAL_ATOMIC_CONTENTION`).
  - **Compiler Dual-Loop Versioning ("Fake Vectorization")**: Segments x86/ARM64 ASM basic blocks to detect vector + scalar fallback loop versioning behind runtime trip-count or pointer-alias checks (`SIMD_VERSIONED_SCALAR_FALLBACK_RISK`).
  - **Zero-Permission Live HW Auto-Calibration & Cache-Resident Guard**: Optional non-fatal `nvidia-smi` probe (`--live-hw` / `--no-live-hw`) auto-disambiguates PCIe vs SXM (e.g. H100 PCIe `2000 GB/s` vs SXM `3350 GB/s`), scales throttled SM clocks (`HW_CLOCK_THROTTLED`) and degraded PCIe links (`HW_PCIE_LINK_DEGRADED`), and attaches `CACHE_RESIDENT_WORKING_SET` on `TARGET_MET` when smoke working sets fit inside L2/LLC.
- **Zero-Touch Runtime Stride, Coalescing & Tensor Layout Detection (`v0.5`)**:
  - **Python**: 1-shot zero-touch tensor/ndarray layout sniffer inside `--profile-cpu` (zero `import mousetrap_probe` in user code, inspects calls #1–#2 only) + offline Kineto `Input Dims`/`Input Strides`, hidden `aten::contiguous`, and misaligned FP16/BF16 GEMM (`align1`/`align2`) detection (`PY_RUNTIME_NON_CONTIGUOUS_VIEW`, `PY_TENSORCORE_MISALIGNED_SHAPE`).
  - **C++ / CUDA / PTX**: Compile-time affine lane/loop stride classifier (`DEFINITE_STRIDED_VAR`, `PARAMETRIC_RUNTIME_STRIDE`, `INDIRECT_RUNTIME_GATHER`, `float4`/`__m256` + symbolic `lda` `alignmentRisk`) + PTX `%tid.x * %param` register-provenance pass (`GPU_RUNTIME_STRIDE_RISK`).
  - **NCU & Zero-Probe `--bin`**: Dtype/excessive-sector-aware NCU coalescing (`>= 6.0` for FP16/BF16/INT8, `>= 8.0` general, `>= 35%` excessive sectors), `ncu --csv --page source` per-line attribution (`--ncu-source-csv`) into `agentPlan.primaryTarget.line`, and zero-probe `--bin` (`mode: 'binary-unprobed'` + optional Linux `--auto-profile` `perf` fusion).
- **Context-Aware C++/CUDA Host-Device Orchestration Scanner**: Separates cold lifecycle code (`init()`, constructors, destructors) from hot loops/step methods to catch synchronous `cudaMemcpy`, hot-path `cudaMalloc`/`cudaFree`, in-loop `cudaStreamSynchronize`/`cudaDeviceSynchronize`, default-stream serialization, ungraphed decode launch fanout, and hot-loop lock/heap churn with zero cold false positives.
- **Multi-File CMake & Pre-Built Binary Fusion (`compile_commands.json` + `--bin`)**: Analyzes full source directories (`project-static`) with automatic `compile_commands.json` + `@response.rsp` flag discovery, or executes pre-built CMake benchmarks (`--bin <exe> --bin-args "..."`) and compiles only matched critical-path TUs for compiler/ASM fusion.
- **Deterministic `agentPlan`, `mousetrap check` Gate & `init-agent`**: Every report emits a single `agentPlan` (`primaryTarget`, `doNotTouch`, `status: ACTION_REQUIRED | TARGET_MET | VERIFY_SCHEMA`, `verificationSteps`). `mousetrap check` gates CI/agent loops with exit codes (`0` clean, `2` `SEMANTIC_DRIFT`/regression, `3` high-severity arch defect), and `mousetrap init-agent` scaffolds `.agents/skills/mousetrap-workflow/SKILL.md` (+ optional `--with-bench` smoke harness).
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
| **Static CUDA / PTX** (`nvcc` or `.ptx`) | Exact `ptxas` registers, spill bytes, static smem, `.reqntid`/`.maxntid`, 4-factor arch occupancy + `limitingFactor`, Tensor Core (`mma`/`wgmma`), `cp.async`/TMA, `dp4a`/`cvt` dequant density, vectorized vs scalar global loads | Dynamic smem size (if not passed via `--dynamic-smem`), actual global coalescing sectors/req, L1/L2 hit rate, smem bank conflicts, warp stalls |
| **Nsight Compute** (`ncu --csv`, `--ncu-csv`) | SM/Tensor/DRAM throughput %, L1/L2 hit %, global load sectors/request, smem bank conflicts, achieved occupancy, top warp stall reason (`long_scoreboard`, `short_scoreboard`, `barrier`, `math_pipe_throttle`) | Host-side launch gaps, cross-stream sync barriers, CUDA Graph re-instantiation, PCIe/NVLink overlap |
| **Nsight Systems** (`nsys stats --format csv`) | Host CUDA API sync/launch breakdown (with cold `cudaMalloc` init separated from steady state), tiny-kernel launch overhead (`GPU_LAUNCH_BOUND`), `cudaStreamSynchronize` stalls (`GPU_SYNC_STALL`), `cudaGraphInstantiate` rebuilds, H2D/D2H/P2P transfer share | Per-kernel microarchitectural stalls (`ncu`) |
| **Python Static & Op-Chain** (`.py --static`, `--lut`) | Library-agnostic Python AST + project declarative JSON LUT (`mousetrap-lut/1`, zero hardcoded library rules in core; see [`docs/LUT_GUIDE.md`](./docs/LUT_GUIDE.md)) + single-function & cross-channel (`channelRole: send/recv`, `inAsyncFunc`/`isAwaited`) Op-Chain Fast-Route & static in-place safety pre-check (`BLOCK_SHARED_BOUNDARY_ESCAPE` / `BLOCK_SIDE_EFFECT` / `BLOCK_LIVE_OUT_ALIAS` / `WARN_PARAM_ALIAS`) | Actual wall-time share (`--profile-cpu`, `--kineto`, `--scalene`, `--pyspy`, `--dynamo-log`, or `mousetrap_probe.py`) + runtime equivalence proof |
| **Python + Profilers** (`--profile-cpu`, `--kineto`, `--dynamo-log`, `--scalene`, `--pyspy`, `--cprofile`) | Works even with zero LUT: multi-thread `--profile-cpu` merge, `with`/`async with` probe scopes, profiler-confirmed hot lines (`>=5%` wall), `<5%` cold suppression (`PY_NON_CRITICAL_COLD`), `corr`-linked CUDA sync/launch/pageable H2D, `torch.compile` graph breaks/recompiles, and `PY_NATIVE_KERNEL_HANDOFF` into C++/CUDA/NCU | Kernel microarchitecture (`ncu` / PTX) once handed off to native |
| **Runtime Equivalence Gate** (`mousetrap_probe.h` / `mousetrap_probe.py` + `diff`) | Input immutability (`INPUT_MUTATION_VIOLATION`), output structure/type/shape/dtype/device contract (`CONTRACT_MISMATCH`), exact/`rtol`+`atol`/`topk` values (`VALUE_DRIFT`), downstream parity (`DOWNSTREAM_DRIFT`), async/unordered & repeat-run race checks (`CONCURRENCY_FLAKE`) -> `SEMANTIC_DRIFT` exit code `2` | Representative service/edge-case test inputs supplied by the caller |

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
- `mousetrap_analyze` — Analyze `.cpp`, `.cu`/`.ptx`, `ncu`/`nsys` `.csv`, `.py` / profiler traces, or multi-file project directories (supports `compileCommandsPath`, `binPath`, `binArgs`, `ncuCsvPath`, `nsysCsvPath`, `kinetoPath`, `dynamoLogPath`, `scalenePath`, `pyspyPath`, `cprofilePath`, `profileCpu`, `lutPaths`) and return compact Markdown diagnosis + `agentPlan`.
- `mousetrap_static_scan` — Compile-only single-file or directory (`project-static`) C++/CUDA/PTX + Host-Device orchestration audit or Python AST + declarative LUT (`lutPaths`) + Op-Chain Fast-Route scan without execution.
- `mousetrap_check` — Run the deterministic Roofline & Host-Device Architecture Gate returning structured JSON `{ pass, exitCode, reasons, agentPlan, markdown }` (`0` clean, `2` `SEMANTIC_DRIFT`/regression, `3` high-severity arch defect exceeded).
- `mousetrap_diff` — Compare two saved IR snapshots for wall-time speedup, bottleneck shifts, vectorization regressions, and `SEMANTIC_DRIFT` equivalence gate failures.

---

## Extensibility & Roadmap

MouseTrap's normalized IR (`mousetrap-ir/0.3`) decouples **language/toolchain/profiler adapters** from **bottleneck diagnosis** so new languages and hardware domains plug into the same Roofline, critical-path, and MCP pipeline:

- **Now (`v0.5.0`)**: Everything in `v0.4.0` plus Zero-Touch Python `--profile-cpu` 1-shot tensor/ndarray layout sniffer (`tensorLayouts`), offline Kineto `Input Strides` + hidden `aten::contiguous` + misaligned FP16/BF16 GEMM correlation (`PY_RUNTIME_NON_CONTIGUOUS_VIEW` / `PY_TENSORCORE_MISALIGNED_SHAPE`), compile-time C++/CUDA affine stride & alignment classifier (`affine-stride.mjs`), PTX `%tid.x * %param` register-provenance verification (`GPU_RUNTIME_STRIDE_RISK`), dtype-aware NCU coalescing + `ncu --csv --page source` line attribution (`--ncu-source-csv`), and Zero-Probe `--bin` (`mode: 'binary-unprobed'` + optional Linux `--auto-profile` `perf` fusion).
- **Planned**:
  - **Rust & Additional Native Toolchains**: Rust (`rustc --emit=asm` / LLVM remarks) and automated host STREAM bandwidth calibration.
  - **Multi-GPU Collective Overlap**: Distributed NCCL trace window correlation across ranks (AllReduce/AllGather compute overlap).

---

## Related Projects

- **[MousePeek](https://github.com/MouseCastle/mousepeek)** — Bounded 3-step code navigation, structural AST search, and symbol-diff CLI + MCP server for AI coding agents.
- **[MousePad](https://github.com/MouseCastle/mousepad)** — SSOT document and diagram toolkit for coding agents.

## License

MIT — see [LICENSE](./LICENSE).
