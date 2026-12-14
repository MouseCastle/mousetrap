# Changelog

## v0.3.0 (2026-12-14)

- **Architecture & Cross-Platform Cleanup (`src/adapters/native/`, `src/adapters/python/`, `src/core/engine.mjs`)**:
  - Split native hardware/compiler adapters (`msvc`, `clang`, `gcc`, `cuda`, `ncu`, `nsys`) from Python adapters, extracted `src/core/engine.mjs`, and upgraded `src/mcp/server.mjs` to auto-detect NDJSON and header-order-independent `Content-Length` framing with Windows UTF-8 BOM stripping and dynamic `package.json` version reporting.
- **Nsight & CUDA Probe Accuracy Fixes**:
  - `nsys.mjs`: Unified steady-state verdict classification with cold-init (`cudaMalloc`/context init) separation so steady-state sync/launch bottlenecks are never masked by one-time startup cost.
  - `ncu.mjs`: Separated raw `launch__occupancy_limit_warps` from `sm__maximum_warps_per_active_cycle_pct` and normalized `Kbyte`/`byte` shared memory units across long and wide CSV formats.
  - `include/mousetrap_probe.h`: Added pooled, non-serializing `cuda_async_scope()` + `reserve_cuda_events()` + `flush_cuda_events()` for multi-stream overlap measurement without per-iteration `cudaEventSynchronize` stalls.
- **Library-Agnostic Python Analysis & Declarative Project LUT (`mousetrap-lut/1`)**:
  - Built zero-dependency Python 3 AST scanner (`src/adapters/python/py_ast_scan.py` + `ast-scan.mjs` Windows/Linux/macOS resolver skipping Windows Store stubs + pure-JS fallback) with zero hardcoded third-party library names in core.
  - Built declarative JSON LUT engine (`src/adapters/python/lut.mjs`) supporting `--lut <file.json>`, automatic `.mousetrap.lut.json` / `mousetrap.lut.json` project discovery, `cli.mjs init-lut`, starter templates (`templates/lut/{minimal,pytorch,data-etl}.lut.json`), and authoring spec (`docs/LUT_GUIDE.md`).
- **Profiler-First Python Adapters & Zero-Dep CPU Profiling**:
  - Added `torch.profiler` Kineto Chrome Trace (`kineto.mjs`), `torch._dynamo.explain()` / `TORCH_LOGS` (`dynamo.mjs`), `scalene --json` & `py-spy` Speedscope JSON (`cpu-prof.mjs`), built-in stdlib `cProfile` (`--profile-cpu` / `--cprofile`), and `include/mousetrap_probe.py` stage probe fusion with `<5%` cold suppression (`PY_NON_CRITICAL_COLD`) and `PY_NATIVE_KERNEL_HANDOFF`.
- **Service Op-Chain Fast-Route, Async/Multi-Thread Pipelines & Runtime Semantic Equivalence Gate (C++17 & Python)**:
  - Added library-agnostic Def-Use Op-Chain Fast-Route analyzer (`src/analyzer/python-chain.mjs`: `CHAIN_DOMAIN_PINGPONG`, `CHAIN_REDUNDANT_COPY`, `CHAIN_MULTI_HOP_ROUTE`, plus cross-channel `CHAIN_CROSS_BOUNDARY_PINGPONG` / `CHAIN_CROSS_BOUNDARY_COPY` via `channelRole: "send" | "recv"` and `inAsyncFunc`/`isAwaited` event-loop blocking) with static in-place safety pre-checks (`BLOCK_SHARED_BOUNDARY_ESCAPE`, `BLOCK_SIDE_EFFECT`, `BLOCK_LIVE_OUT_ALIAS`, `WARN_PARAM_ALIAS`, `PASS_LOCAL_ONLY`).
  - Added lock-free `std::atomic` shared `StageMeter` accumulation in C++17 (`include/mousetrap_probe.h`), thread-safe dual `with` / `async with` stage scopes in Python (`include/mousetrap_probe.py`), and multi-thread `cProfile` merging (`include_threads=True`, capturing `threading.Thread` / `ThreadPoolExecutor` workers in `--profile-cpu`).
  - Added header-only C++17 (`include/mousetrap_probe.h`) and Python (`include/mousetrap_probe.py`) `verify_equivalence()` / `verify_equivalence_async()` / `attach_equivalence()` gates verifying input immutability (`INPUT_MUTATION_VIOLATION`), structural/type contract (`CONTRACT_MISMATCH`), exact/`rtol`+`atol`/`topk` values (`VALUE_DRIFT`), downstream parity (`DOWNSTREAM_DRIFT`), unordered completion (`unordered=True`), and multi-run race checks (`repeat_runs` -> `CONCURRENCY_FLAKE`), integrated into `mousetrap diff` (`SEMANTIC_DRIFT`, exit code `2`).

## v0.2.0 (2026-12-14)

- Upgraded normalized IR schema to **`mousetrap-ir/0.3`**.
- **Inference-Grade CUDA / PTX Static Analyzer (`src/adapters/cuda.mjs`)**:
  - Replaced single-regex `shl.b32` coalescing guess with factual PTX instruction mix: Tensor Core (`mma.sync`/`wmma`/`wgmma.mma_async`/`tcgen05`), FP16/BF16/FP32 FMA, `dp4a`/`cvt` dequantization density, SFU ops, vectorized vs scalar global loads (`.v2`/`.v4`), `cp.async`/TMA/`ldmatrix`, `bar.sync`/`mbarrier`/`shfl.sync`.
  - Replaced fixed Ampere register-only occupancy formula with an **arch-aware 4-factor SM occupancy model** (`sm_70` through `sm_100`) evaluating registers, static + dynamic shared memory, `blockDim` (`.reqntid`/`.maxntid`/explicit `--block-dim`), and `maxBlocks/SM`, reporting exact `limitingFactor` and honest `uncertainty`.
  - Brace-matched PTX entry scanner supporting bare `.entry`, `.weak .entry`, and nested inline-asm `{}` blocks (validated on real `llama.cpp` `ggml-cuda` `norm.cu`, `mmq`, and `fattn-mma-f16` kernels); `ptxas` spill report treated as ground truth over pre-SROA PTX `.local` ops.
  - Added direct standalone `.ptx` analysis (zero `nvcc` required, for Triton/CUTLASS/FlashAttention dumps) plus `-std=c++17`, `--extended-lambda`, `--expt-relaxed-constexpr`, `-D`/`--define`, and short demangled kernel summaries.
- **Host-GPU, NVLink Overlap & Dual-Roofline (`src/analyzer/roofline.mjs`, `include/mousetrap_probe.h`)**:
  - Added `GPU_PRESETS` (`l4`, `rtx4090`, `a100`, `h100`, `b200`) and `nvlink` domain ceilings.
  - Added `GPU_SYNC_STALL`, `GPU_LAUNCH_BOUND`, `COMM_EXPOSED_BOUND` (plus overlapped-communication `NON_CRITICAL_IDLE` guardrail), and `TENSOR_COMPUTE_BOUND` vs Decode `MEMORY_BW_BOUND` Dual-Roofline classification.
  - Added optional `#ifdef MOUSETRAP_ENABLE_CUDA` `cuda_scope()` event timing helper in `include/mousetrap_probe.h`.
- **Zero-Dependency Nsight Profiler Adapters (`src/adapters/ncu.mjs`, `src/adapters/nsys.mjs`)**:
  - `ncu --csv` (long & raw wide formats) hardware counter ingestion + PTX+NCU fusion (`--ncu-csv`).
  - `nsys stats --format csv` multi-section Host-GPU timeline ingestion (`cuda_api_sum`, `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, including `CUDA_GRAPH_REINSTANTIATE`).

## v0.1.0 (2026-12-11)

- Initial public release of **MouseTrap** (`mousetrap-ir/0.2`).
- Cross-platform compiler adapters:
  - Windows MSVC (`/O2 /arch:AVX2 /Qvec-report:2 /FAs`) with `vswhere` + direct VS fallback and `INCLUDE`/`LIB` guard.
  - Linux & macOS Clang/Apple Clang (`-Rpass=loop-vectorize`, `-Rpass-analysis`, x86_64 AVX2 & ARM64 NEON).
  - Linux GCC (`-fopt-info-vec-optimized` / `-fopt-info-vec-missed` + `-S -fverbose-asm`).
  - NVIDIA CUDA (`nvcc -cubin -Xptxas -v` + `-ptx -lineinfo`).
- Mechanical `C5002` / `-Rpass-missed` / `gcc-missed` root-cause expression locator.
- Multi-domain Roofline classifier (`host-dram`, `unified`, `numa-remote`, `pcie-bar`/`pcie-dma`, `device-vram`) with concurrent shared-bus DRAM detection.
- Pipeline critical-path & wasted-effort (`NON_CRITICAL_IDLE`) guardrail + A/B diff regression detector.
- Portable single-header C++17 instrumentation (`include/mousetrap_probe.h`).
- Zero-dependency stdio JSON-RPC 2.0 MCP server and static single-file HTML report exporter (`--export-html`).
