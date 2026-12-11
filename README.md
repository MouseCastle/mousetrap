# MouseTrap

> Zero-dependency, cross-platform **mechanical bottleneck analysis engine** for engineers and AI coding agents (`CLI` + `MCP` + `--export-html`).  
> Currently targets **C/C++ & CUDA** first, designed with a language- and hardware-extensible IR (`mousetrap-ir/0.2`) to expand into **Python (native C/C++ extension & binding chains), Rust, NUMA, and PCIe BAR/DMA**.

**MouseTrap** bridges the gap between raw compiler output and runtime measurements without installing heavyweight external profilers (VTune/Advisor/Tracy). It feeds compact, factual diagnosis directly to humans or coding agents so optimization stops guessing and targets the real bottleneck.

---

## Why MouseTrap?

- **Compiler Fact × Runtime Truth in One Pass**: Combines real compiler vectorization diagnostics (`/Qvec-report:2`, `-Rpass-analysis`, `-fopt-info-vec`), generated assembly (`/FAs`, `-S -fverbose-asm`, `ptxas`), and low-overhead thread timing (`computeUs` + `waitUs` + `wallUs`).
- **Exact Root-Cause Pinpointing**: When auto-vectorization fails (e.g., MSVC `C5002:1105`, Clang FP-reorder, GCC reduction), MouseTrap locates the exact offending source line inside the loop body.
- **Multi-Domain Roofline Classification**: Automatically separates `SIMD_BLOCKED`, `MEMORY_BW_BOUND` (including shared DRAM bus pressure across concurrent threads), `SYNC_LOCK_BOUND`, `NUMA_REMOTE_BOUND`, `PCIE_BAR_BOUND`, and `COMPUTE_BOUND`.
- **Wasted-Effort Guard (`NON_CRITICAL_IDLE`)**: Flags non-critical threads that spend time waiting on another stage so you don't waste hours optimizing a stage that yields `~0%` wall-time gain.
- **Agent-Native MCP Server + Static HTML Export**: Exposes `mousetrap_analyze`, `mousetrap_static_scan`, and `mousetrap_diff` over stdio JSON-RPC 2.0, plus `--export-html` for shareable single-file reports.

---

## Supported Toolchains (Cross-Platform)

| Platform | Compiler | Vectorization Remarks | Assembly / ISA |
|---|---|---|---|
| **Windows** | MSVC (`cl.exe`) | `/Qvec-report:2` (`C5001` / `C5002:*`) | `/FAs` (`x86_64` AVX2) |
| **Linux** | Clang (`clang++`) / GCC (`g++`) | `-Rpass=loop-vectorize`, `-fopt-info-vec-*` | `-S -fverbose-asm` (`x86_64` / `ARM64`) |
| **macOS** | Apple Clang (`clang++`) | `-Rpass=loop-vectorize` / `-Rpass-analysis` | `-S -fverbose-asm` (**Apple Silicon ARM64 NEON** / `x86_64`) |
| **GPU** | NVIDIA CUDA (`nvcc`) | `-Xptxas -v` (registers, spills, smem) | `-ptx -lineinfo` (coalescing, occupancy, branches) |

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

# 4. CUDA kernel analysis (requires nvcc)
node src/cli.mjs analyze examples/kernels_cuda.cu

# 5. Compare two saved IR snapshots (exits with code 2 on vectorization regression)
node src/cli.mjs diff build/base.json build/head.json
```

---

## Minimal-Invasion Probe Header (`include/mousetrap_probe.h`)

Drop `#include "mousetrap_probe.h"` into any C++17 benchmark or unit test (zero locks and zero heap allocations inside hot loops):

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

run.finish(true);
mousetrap::emit_json();
```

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
- `mousetrap_analyze` — Compile, execute, and return compact Markdown bottleneck diagnosis.
- `mousetrap_static_scan` — Compile-only static SIMD/root-cause/lock/struct layout audit.
- `mousetrap_diff` — Compare two IR snapshots for speedup, bottleneck shifts, and vectorization regressions.

---

## Extensibility & Roadmap

MouseTrap's normalized IR (`mousetrap-ir/0.2`) decouples **language/toolchain adapters** from **bottleneck diagnosis** so new languages and hardware domains plug into the same Roofline, critical-path, and MCP pipeline:

- **Now (`v0.1`)**: C/C++ (MSVC, Clang/Apple Clang, GCC) & CUDA (`nvcc`/`ptxas`), multi-domain Roofline schema (`host-dram`, `unified`, `numa-remote`, `pcie-bar`/`pcie-dma`, `device-vram`), CLI + stdio MCP + static HTML export.
- **Planned**:
  - **Python & Native Bindings**: Stitch Python call stages with their underlying compiled C/C++/CUDA extensions (NumPy, PyTorch, pybind11, Cython, ctypes) to expose hidden GIL, copy, and native-kernel bottlenecks.
  - **Additional Native Toolchains**: Rust (`rustc --emit=asm` / LLVM remarks) and automated host STREAM bandwidth calibration.
  - **Hardware Topology Collectors**: Automatic OS-level NUMA node affinity tagging and PCIe BAR/DMA transfer instrumentation.

---

## Related Project

- **MouseLens** — Companion educational/tutorial micro-visualization tool for learning how C++/CUDA loops map to SIMD lanes, cache lines, and warps.

## License

MIT — see [LICENSE](./LICENSE).
