# Changelog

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
