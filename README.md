# MouseTrap

**Pinpoint cross-layer bottlenecks. Block unsafe optimizations. Verify equivalence.**

English | [한국어](./README.ko.md)

Zero-LLM, zero-npm-dependency **deterministic performance safety gate and cross-layer evidence engine** (CLI + MCP) for **C/C++, CUDA/PTX, and Python**. Pinpoints real host↔GPU bottlenecks, blocks unsafe copy-removal or aliasing edits before they corrupt data, gates every patch for numerical equivalence and anti-bypass (`exit 2`), and abstains cleanly when evidence is incomplete.

<p align="center">
  <img src="./assets/mousetrap-cli-live.gif" alt="Live MouseTrap CLI capture on PyTorch Decoder.forward: protects L6 x.clone(), blocks unsafe edit with exit 2, verifies safe branchless fix with exit 0, and re-scans clean in 788ms total" width="100%">
</p>

*PyTorch `Decoder.forward` live CLI capture (`788 ms` total): protects `L6 x.clone()`, blocks an unsafe copy-removal edit (`exit 2`), verifies the safe branchless `L9` fix (`exit 0`), and confirms a clean re-scan.*

<details>
<summary>Architecture overview &amp; MCP closed-loop walkthrough (PyTorch)</summary>

<p align="center">
  <img src="./assets/mousetrap-overview.svg" alt="MouseTrap safety block and bottleneck analysis overview on PyTorch Decoder.forward" width="100%">
</p>
<p align="center">
  <img src="./assets/mousetrap-demo.gif" alt="MouseTrap MCP closed-loop demo on PyTorch Decoder.forward" width="100%">
</p>

</details>

---

## Quick Start

Requires **Node.js 18+** (zero npm dependencies). Uses your installed compiler (`clang++`/`g++`/`cl.exe`/`nvcc`), Python 3, or exported profiler reports (`ncu`/`nsys`/Kineto/`cProfile`).

```bash
git clone https://github.com/MouseCastle/mousetrap.git && cd mousetrap
node src/cli.mjs analyze examples/equivalent_traversal.cpp --out build/ir.json --export-html build/report.html
node src/cli.mjs diff build/base.json build/head.json
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
npm test   # 141 tests (core, evidence pipeline, real-workload regressions, accelerator boundary, system harmony, ledger)
```

For CUDA/PTX, Nsight CSV, Python LUT, and CMake CLI recipes, see [`docs/analysis-reference.md`](./docs/analysis-reference.md).

### MCP Server & Agent Skill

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

- **`mousetrap_analyze`** — Fuse C++, CUDA/PTX, Nsight, or Python profiler evidence into a ranked plan with safety blocks and honest abstention.
- **`mousetrap_static_scan`** — Run a compile-only / static audit surfacing compiler/PTX facts and unsafe-edit blocks without executing code.
- **`mousetrap_diff`** — Compare two IR snapshots for time ratios, bottleneck shifts, semantic drift, and weakened verification contracts.
- **`mousetrap_check`** — Gate a candidate against regressions, safety blocks, drift, and contract weakening (`exit 0/1/2/3`).
- **`mousetrap_ledger_status`** — Read-only inspection of the Time-Axis System Evidence Ledger (active invariants, rejected dead-ends, SHA-256 freshness, comparability).

Scaffold the bundled Agent Skill into any project: `node src/cli.mjs init-agent /path/to/project --domain cpp-cuda --with-bench`.

---

## Verified on 4 Real-World Open-Source Services

Evaluated on unmodified upstream services across **Linux RTX 4070 (`sm_89`)** and **macOS Apple Silicon M4 (`arm64`)**:

<p align="center">
  <img src="./assets/mousetrap-real-oss-benchmarks.svg" alt="Real-world 4-service OSS verification benchmark deltas across openai/whisper, ultralytics YOLO11n, google-deepmind/mujoco, and ggml-org/llama.cpp" width="100%">
</p>

<details>
<summary>6-Axis Verification Scorecard</summary>

<p align="center">
  <img src="./assets/mousetrap-real-oss-scorecard.svg" alt="6-axis verification scorecard across openai/whisper, ultralytics YOLO11n, google-deepmind/mujoco, and ggml-org/llama.cpp" width="100%">
</p>

</details>

| Service | Trace → Plan | Safety / Gate | Measured Result |
| :--- | :--- | :--- | :--- |
| **`openai/whisper`** (RTX 4070) | `264.7 MB → 7.51 KB` | Protected live-out copies; `exit 2` on drift/weakening | `-93.7%` sync, `p50 -2.6% / p99 -2.9%`, `pytest 26/26`, `0%` drift |
| **`ultralytics` YOLO11n** (RTX 4070) | `424.3 MB → 1.69 KB` | Protected archival frame copy (`exit 2` if dropped) | `-35.4%` sync, `+6.1% FPS` (`A-B-B-A`), `0/200` corruption |
| **`google-deepmind/mujoco`** (M4) | Zero-probe PEP 669 (`0` LUTs) | Blocked naive reuse (`exit 1`, prevented `99%` corruption) | `p50 -14.4% / p99 -21.9%` (`A-B-B-A`), `4,000/4,000` frames `0%` drift |
| **`ggml-org/llama.cpp`** (RTX 4070) | `14.89 KB → 0.84 KB` | Honest clean-HEAD abstention (`0` false churn, `exit 2` on drift) | `368.33 tok/s`, `ctest 5/5`, `0` files changed |

Full protocol, exact metrics, and `v0.9.6`–`v0.9.7` field fixes: [**`docs/real-oss-verification.md`**](./docs/real-oss-verification.md).

---

## Where MouseTrap Fits

| Category | Representative Tools | Primary Role | Where MouseTrap Differs |
| :--- | :--- | :--- | :--- |
| **Security / Static Rules** | Semgrep MCP, CodeQL | AppSec & general code rules | Adds profiler fusion, PTX/ASM correlation, and memory-alias performance gating |
| **Profiler Digesters** | PerfDigest-MCP, Tachyon | Summarize hardware profilers | Adds negative safety blocks, runtime alias/clobber checks, and anti-bypass gates |
| **Kernel Synthesizers** | KernelBlaster, KernelAgent | Single-kernel generation & tuning | Lightweight deterministic gate for multi-layer Host↔Device pipelines |
| **MouseTrap** | `mousetrap` (CLI + MCP) | **Performance safety & evidence gate** | Unifies cross-layer diagnosis, unsafe-edit blocking, equivalence gating, and honest abstention |

---

## What Each Layer Proves

| Layer | Finds | Blocks | Still Needs |
| :--- | :--- | :--- | :--- |
| **Static (C++ / CUDA / PTX / Python)** | Vectorization remarks, PTX spills/occupancy/strides, sync/alloc anti-patterns, LUT matches | Defensive copies, live-out aliases, static loop slot clobbers | Runtime wall-time share and hardware counters |
| **Profilers (`ncu` / `nsys` / Kineto / `cProfile`)** | Confirmed hot lines (`>= 5%`), SM/DRAM/bank stalls, launch/sync/copy bottlenecks | Cold-line noise (`< 5%`), startup/graph-replay false positives | Stream timelines for overlap, or `ncu`/PTX for native kernels |
| **Accelerator Boundary (`--accel-trace` / `--accel-ir`)** | GPU/NPU/TPU/LPU Chrome Trace & MLIR/HLO across 8 lanes (matrix, SFU, DMA, fallback, recompile, SRAM spill) | Cold-init dilution (`steadyWallUs`), overlapped drain false sync (`syncIdleUs`), compile-only false starvation | Hardware-specific microarchitectural counters & E2E `A-B-B-A`/VRAM checks |
| **System Harmony & Evidence Ledger (`--system-trace` / `ledger`)** | Multi-thread/IPC tail amplification, cross-lane contention, ordering margins, teardown near-misses, SHA-256 freshness | Declared `sloContract` & `orderingContracts` violations, contract weakening (`exit 2`), repeated dead-end edits | Low-overhead external trace collector (eBPF/ftrace/ring) & TSan/Jitter for near-misses |
| **Zero-Probe Runtime Sniffer (PEP 669)** | Non-contiguous views and live pointer/buffer reuse without user-code edits | Runtime pointer instability and loop-slot clobbering (`exit 1`) | Native kernel microarchitecture (`ncu`/PTX) |
| **Equivalence Gate (`diff` / `check`)** | Input mutation, numerical/schema drift, race nondeterminism, time/vector regressions | Semantic drift and weakened test contracts (`exit 2`) | Caller-supplied contract and representative test inputs |

Whenever evidence is missing or ambiguous, MouseTrap abstains explicitly with `VERIFY_CAUSE` or `VERIFY_SCHEMA` instead of guessing.

---

## Further Reading & Related Projects

- **Docs**: [`docs/system-harmony.md`](./docs/system-harmony.md) · [`docs/accelerator-boundary.md`](./docs/accelerator-boundary.md) · [`docs/real-oss-verification.md`](./docs/real-oss-verification.md) · [`docs/equivalent-workload.md`](./docs/equivalent-workload.md) · [`docs/analysis-reference.md`](./docs/analysis-reference.md) · [`docs/LUT_GUIDE.md`](./docs/LUT_GUIDE.md) · [`CHANGELOG.md`](./CHANGELOG.md)
- [**MouseLens**](https://github.com/MouseCastle/mouselens) — Inline CPU/GPU performance visualization (SIMD, cache, warps, profiler overlays) in VS Code / Cursor & CLI.
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Tree-sitter AST code intelligence and bounded navigation (CLI + MCP).
- [**MousePad**](https://github.com/MouseCastle/mousepad) — General-purpose knowledge authoring, SVG diagrams, and offline interactive HTML simulations.

MIT License — see [LICENSE](./LICENSE).
