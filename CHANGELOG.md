# Changelog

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
