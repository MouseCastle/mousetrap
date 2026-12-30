# MouseTrap

**Pinpoint cross-layer bottlenecks. Block unsafe optimizations. Verify equivalence.**

English | [한국어](./README.ko.md)

MouseTrap is a zero-LLM, zero-npm-dependency **deterministic performance safety gate and cross-layer evidence engine** (CLI + MCP) for coding agents and systems engineers working across **C/C++, CUDA/PTX, and Python**.

It fuses compiler diagnostics, assembly/PTX, Nsight (`ncu`/`nsys`), and Python profiler evidence to locate real host↔GPU bottlenecks, **blocks unsafe agent optimizations** (negative `safetyBlocks` and zero-probe runtime `data_ptr` alias/slot-clobber checks), and **mechanically gates edits against `SEMANTIC_DRIFT` and `CONTRACT_WEAKENED` (`exit 2`)** — abstaining (`VERIFY_CAUSE` / `VERIFY_SCHEMA`) whenever evidence is incomplete.

<p align="center">
  <img src="./assets/mousetrap-overview.svg" alt="MouseTrap safety block and bottleneck analysis on PyTorch Decoder.forward: protects L6 x.clone() (BLOCK_DEFENSIVE_COPY), targets L9 .item() GPU-CPU sync (PY_IMPLICIT_GPU_SYNC), and verifies edits through mousetrap_check" width="100%">
</p>

---

## Agent Closed-Loop Demo (MCP · PyTorch)

On a PyTorch `Decoder.forward` loop, MouseTrap separates the defensive copy that **must not be removed** (`L6 x.clone()` — `BLOCK_DEFENSIVE_COPY`, protecting caller input `x` from in-place `mul_()`) from the real GPU stall (`L9 .item()` — `PY_IMPLICIT_GPU_SYNC` & `PY_GRAPH_BREAK`). If an agent drops `x.clone()`, `mousetrap_check` blocks the edit with `SEMANTIC_DRIFT (exit 2)`; keeping `L6` and replacing `L9` with branchless `torch.where` passes with `maxAbsDiff = 0` and `inputImmutability = OK (exit 0)`.

<p align="center">
  <img src="./assets/mousetrap-demo.gif" alt="MouseTrap MCP closed-loop demo on PyTorch Decoder.forward: protects L6 BLOCK_DEFENSIVE_COPY, blocks unsafe edit with INPUT_MUTATION_VIOLATION / SEMANTIC_DRIFT (exit 2), and verifies branchless L9 PY_IMPLICIT_GPU_SYNC fix with exit 0" width="100%">
</p>

### Real CLI Execution &amp; Measured Latency (`788 ms` total)

Side-by-side live code edits and verbatim CLI / `mousetrap_probe.verify_equivalence()` output captured on Linux (Node.js 22, Python 3.12, zero npm dependencies): baseline static scan (`262 ms`), unsafe-edit block (`134 ms`, `exit 2`), safe-fix equivalence pass (`139 ms`, `exit 0`), and post-fix `STATIC_CLEAN` re-scan (`252 ms`).

<p align="center">
  <img src="./assets/mousetrap-cli-live.gif" alt="Split-pane live code edits and real MouseTrap CLI capture on Linux: 262ms analyze, 134ms INPUT_MUTATION_VIOLATION block (exit 2), 139ms equivalence pass (exit 0), 252ms STATIC_CLEAN re-scan (788ms total)" width="100%">
</p>

---

## Verified on 4 Real-World Open-Source Services

Evaluated across 4 unmodified upstream services on **Linux RTX 4070 (`sm_89`)** and **macOS Apple Silicon M4 (`arm64`)** under a 3-layer protocol (evidence compression, safety & anti-bypass gates, and minimal-patch integrity verification):

<p align="center">
  <img src="./assets/mousetrap-real-oss-benchmarks.svg" alt="Real-world 4-service OSS verification benchmark deltas across openai/whisper, ultralytics YOLO11n, google-deepmind/mujoco, and ggml-org/llama.cpp" width="100%">
</p>

<p align="center">
  <img src="./assets/mousetrap-real-oss-scorecard.svg" alt="6-axis verification scorecard across openai/whisper, ultralytics YOLO11n, google-deepmind/mujoco, and ggml-org/llama.cpp covering compression, safety blocks, latency delta, drift, VRAM delta, and gate exits" width="100%">
</p>

- **`openai/whisper`** (`base` FP16 CUDA, RTX 4070) — Compressed `264.7 MB` traces → `7.51 KB` `agentPlan` (~35,200×); a `+6/-5` line fix cut `totalSyncUs` by **`-93.7%`** (`124.27 → 7.83 ms`) and warmed E2E `p50`/`p99` by **`-2.6%`/`-2.9%`** (`pytest 26/26`, `0%` drift, `0.0 MB` VRAM Δ; weight cast at `whisper/model.py:45` intentionally kept).
- **`ultralytics` YOLO11n + OpenCV** (200-frame stream, RTX 4070) — Compressed `424.3 MB` → `1.69 KB` (~251,000×); a `+3/-7` line fix cut `totalSyncUs` by **`-35.4%`** and improved thermal-controlled `A-B-B-A` throughput **`265.53 → 281.62 FPS` (`+6.1%`)** while preserving archival `snap = work_buf.copy()` (`0/200` corruption, `exit 2` if removed).
- **`google-deepmind/mujoco`** (`mujoco==4.2.0`, Apple Silicon M4) — Zero-probe PEP 669 sniffer (`0` LUTs) blocked naive buffer reuse via `RUNTIME_LOOP_SLOT_CLOBBER` (`exit 1`, preventing `99.0%` silent frame corruption); a safe 200-slot pool (`+4/-3` lines) cut 20-trial `A-B-B-A` `p50`/`p99` by **`-14.4%` (`1.17×`) / `-21.9%` (`1.28×`)** with `4,000/4,000` frames at `0.0%` SHA-256 drift.
- **`ggml-org/llama.cpp`** (`b13805` unmodified `llama-server`, RTX 4070) — Honest clean HEAD calibration (`14.89 KB` `nsys` → `0.84 KB` `agentPlan`, `678` CUDA Graphs + `3`-pair pinned pool at `368.33 tok/s`, `0` false `PINNED_HOST_ALLOC_CHURN`, `0` files changed; `ctest 5/5`, `0%` token drift, `exit 2` on injected drift/weakening).

Full methodology, exact metrics, honest scope notes, and field bugs fixed in `v0.9.6`–`v0.9.7`: [**`docs/real-oss-verification.md`**](./docs/real-oss-verification.md).

---

## A Real Diagnosis in One Run

The two runs in [this example](./examples/pipeline_bench.cpp) perform different work. The first includes a running sum and a separate pass over an array of structures. The second runs only a scale-and-bias loop.

In the recorded Clang 18 run on x86-64, the first workload took 457.06 µs per iteration. Its two stages accounted for roughly half the time each.

The second workload took 62.83 µs. The 7.27× time ratio includes both a change in computation and the removal of a stage. It cannot isolate the effect of vectorization.

The report also flags `CACHE_RESIDENT_WORKING_SET` because the 1.5 MB working set fits inside a 16 MB L2/LLC cache—so any conclusion about memory bandwidth still requires re-checking at production input sizes.

<details>
<summary>Selected results from Clang 18 on x86-64 (examples/pipeline_bench.cpp)</summary>

```text
## Run: `Blind_Before_ReductionAndAoS`
- Wall: 457.06 us/iter (~2,188 iter/s) | Critical: T1 (456.75 us)

| Stage                                | Compute         | SIMD / Remark                        | Eff. BW    | Verdict         |
| Stage1 · Reduce (gamma_reduce_slow)  | 233.7 us (51%)  | scalar 1/8 (Rpass-missed:fp-reduction)| 6.73 GB/s | SIMD_BLOCKED    |
| Stage2 · AoSWalk (delta_aos_walk)    | 223.05 us (49%) | AVX2 8/8 (Rpass:vec(w8))             | 21.15 GB/s| MEMORY_BW_BOUND |

Action Priority:
1. [SIMD_BLOCKED] gamma_reduce_slow — scalar 1/8 @ L29: `total_energy += v;`
2. [MEMORY_BW_BOUND] delta_aos_walk — 13% cache-line utilization (stride 32B via HeavyVoxel)

## A/B Diff -> `Blind_After_Vectorized`
- Wall: 457.06 us -> 62.83 us (-394.23 us, 7.27x)
- Bottleneck Shift: SIMD_BLOCKED -> COMPUTE_BOUND

### Agent Next-Step Plan
- Status: NO_ACTIONABLE_FINDINGS — check your own latency/throughput/cost objective before stopping.
- Scale Warning: CACHE_RESIDENT_WORKING_SET (1.5 MB fits inside 16 MB L2/LLC; re-verify at production dimensions).
```

</details>

### Comparing two implementations of the same work

For an A/B comparison where both implementations compute the exact same result (`dst[i] = src[i] * gain[i] + 0.5f` on a row-major 2D array), see [`examples/equivalent_traversal.cpp`](./examples/equivalent_traversal.cpp) and [`docs/equivalent-workload.md`](./docs/equivalent-workload.md).

Across 10 alternating trials (`ab` / `ba`) on Clang 18 (x86-64 Xeon, L3 45 MiB), `verify_equivalence` passed with `maxAbsDiff = 0` (`rtol = 0, atol = 0`, input immutability checked; single-element drift injection exited `2` with `SEMANTIC_DRIFT`). Column-major vs. row-major median per-run wall time was `420.33 µs` vs. `72.06 µs` (`5.81×` median ratio at `1.53 MiB`, cache-resident) and `388.92 ms` vs. `8.89 ms` (`44.28×` median ratio at `96.16 MiB`). Generated assembly showed Clang emitted a `cols == 1` runtime guard on the column-major path, so both memory locality and active SIMD execution changed together and cannot be reduced to a single cause without hardware counters.

---

## Where MouseTrap Fits

MouseTrap is built to complement—not replace—security scanners, hardware profiler summarizers, and kernel synthesizers. It acts as the deterministic **safety and evidence gate** inside multi-layer Host (`Python` / `C++`) ↔ Device (`CUDA` / `PTX`) optimization loops.

| Category | Representative Tools | Primary Role | Where MouseTrap Differs |
| :--- | :--- | :--- | :--- |
| **Security / General Static Guardrails** | Semgrep MCP, CodeQL | AppSec, vulnerability patterns, and general code rules | No profiler fusion, PTX/assembly correlation, or memory-alias performance gating |
| **Profiler-to-MCP Digesters** | PerfDigest-MCP, Tachyon | Hardware profiler summarization (e.g., multi-vendor or SASS-level) focused on *what to speed up* | Typically no negative `safetyBlocks`, zero-probe runtime `data_ptr` clobber checks, or anti-bypass contract gates |
| **Autonomous Kernel Synthesizers** | KernelBlaster, KernelAgent | Isolated single-kernel generation and autotuning | Heavyweight search for individual kernels rather than a lightweight deterministic gate for multi-layer application pipelines |
| **MouseTrap** | `mousetrap` (CLI + MCP) | **Deterministic performance safety gate & cross-layer evidence engine** | Combines cross-layer diagnosis with negative `safetyBlocks`, zero-probe pointer-stability checks, `SEMANTIC_DRIFT`/`CONTRACT_WEAKENED` gating (`exit 2`), and honest abstention (`VERIFY_CAUSE`/`VERIFY_SCHEMA`) |

---

## Quick Start

Requires **Node.js 18+** with zero npm dependencies. Live C++/CUDA compilation uses an installed compiler (`clang++`, `g++`, `cl.exe`, or `nvcc`); external profiler analysis uses exported reports (`ncu`, `nsys`, Kineto, Scalene, `py-spy`) or Python 3 `cProfile`.

### 1. Run your first analysis

```bash
git clone https://github.com/MouseCastle/mousetrap.git
cd mousetrap

# Compare two diagnostic workloads and export an HTML report
node src/cli.mjs analyze examples/pipeline_bench.cpp \
  --out build/ir.json \
  --export-html build/report.html

# Compare two equivalent 2D traversal implementations with verify_equivalence()
node src/cli.mjs analyze examples/equivalent_traversal.cpp

# Compile-only static audit (no execution required; reports STATIC_CLEAN until profiled)
node src/cli.mjs analyze examples/pipeline_bench.cpp --static
```

### 2. Inspect CUDA / PTX, Nsight, Python, or CMake builds

```bash
# CUDA kernel or standalone PTX (requires nvcc for .cu, or a .ptx file)
node src/cli.mjs analyze examples/kernels_cuda.cu --arch sm_86 --block-dim 256

# Nsight Compute / Systems CSV fusion (requires exported CSV files)
node src/cli.mjs analyze ncu_export.csv --ncu-source-csv ncu_source.csv --export-html build/ncu.html
node src/cli.mjs analyze nsys_stats.csv --export-html build/nsys.html

# Python: static AST + LUT scan (Python 3 only), or --profile-cpu (requires script's own deps, e.g. numpy)
node src/cli.mjs analyze examples/python_pipeline_bench.py --static --lut templates/lut/pytorch.lut.json
node src/cli.mjs analyze examples/python_pipeline_bench.py --profile-cpu --lut templates/lut/pytorch.lut.json

# Gate an optimization candidate against a saved baseline (exit 2 on regression, SEMANTIC_DRIFT, or CONTRACT_WEAKENED)
node src/cli.mjs diff build/base.json build/head.json
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
```

### 3. Run the verification suite (for contributors)

```bash
npm test
```

Runs 123 tests across core engine, evidence pipeline, real-workload regression, and accelerator-boundary suites (`52 + 8 + 54 + 9`).

---

## Evidence Boundaries: What Each Layer Can Prove

MouseTrap separates **static facts**, **runtime measurements**, **inferred candidates**, and **unverified hypotheses** instead of claiming guaranteed bottleneck identification from a single layer.

- **Static C++ / CUDA / PTX (`--static`, `nvcc`, `.ptx`)**  
  *What it establishes:* Compiler vectorization remarks and blocking lines, `ptxas` registers/spills/static smem, 4-factor arch occupancy, conservative PTX stride provenance, and host-device sync/allocation anti-patterns.  
  *Additional evidence needed:* Actual wall-time share, dynamic smem size (unless passed), real coalescing sectors/request, L1/L2 hit rates, and warp stalls.

- **Nsight Compute (`ncu`)**  
  *What it establishes:* SM/Tensor/DRAM throughput %, L1/L2 hit %, global load sectors/request, shared-memory bank conflicts, achieved occupancy, top warp stall reasons, and `--page source` line attribution.  
  *Additional evidence needed:* Host launch gaps, cross-stream sync barriers, CUDA Graph rebuilds, and PCIe/NVLink overlap.

- **Nsight Systems (`nsys`)**  
  *What it establishes:* Host CUDA API launch, sync, allocation, and transfer breakdown (cold `cudaMalloc` and lazy-load spikes separated; CUDA Graph replay guarded; surfaces `PINNED_HOST_ALLOC_CHURN` / `GPU_ALLOC_CHURN` and `GPU_VERIFY_OVERLAP` with `causeConfirmed: false` / `VERIFY_CAUSE` on summary-only CSVs instead of assuming recurring churn or sync stalls without timestamps).  
  *Additional evidence needed:* Stream timeline intervals (`cuda_api_trace` + `cuda_gpu_trace`) to confirm steady-state recurring churn or compute-transfer overlap, and per-kernel microarchitectural stalls (`ncu`).

- **Accelerator Boundary (`--accel-trace`, `--accel-profile`, `--accel-ir`)**  
  *What it establishes:* Vendor-agnostic GPU/NPU/TPU/LPU/FPGA Chrome Trace & MLIR/HLO analysis via `mousetrap-accel/1` profiles (8 execution lanes: matrix, SFU, DMA overlap, CPU fallback splits, steady-state recompiles, SRAM working-set spills; `steadyWallUs` & `syncIdleUs` separation; honest `VERIFY_SCHEMA`/`VERIFY_CAUSE` abstention).  
  *Additional evidence needed:* Hardware-specific microarchitectural counters and end-to-end `A-B-B-A` latency/VRAM validation.

- **Python Static & LUT (`.py --static`, `--lut`)**  
  *What it establishes:* Library-agnostic AST findings, strictly validated declarative JSON LUT matches (`mousetrap-lut/1`), and static in-place safety blocks (`BLOCK_DEFENSIVE_COPY`, `BLOCK_LIVE_OUT_ALIAS`, `BLOCK_LOOP_SLOT_CLOBBER`). Static-only hits always keep `causeConfirmed: false` (`VERIFY_CAUSE`).  
  *Additional evidence needed:* Actual wall-time share (`--profile-cpu`, `--kineto`, `--scalene`, `--pyspy`, `--dynamo-log`, or `mousetrap_probe.py`).

- **Python + Profilers**  
  *What it establishes:* Profiler-confirmed hot lines (`>= 5%` wall), `< 5%` cold suppression, PEP 669 native attribution, import-bootstrap dilution exclusion, zero-touch tensor stride and runtime pointer/slot-clobber sniffing (`RUNTIME_PTR_STABILITY_VIOLATION`, `RUNTIME_LOOP_SLOT_CLOBBER`), and Kineto sync/copy correlation.  
  *Additional evidence needed:* Native kernel microarchitecture (`ncu` / PTX) after handoff.

- **Runtime Equivalence Gate (`mousetrap_probe.h` / `.py` + `diff` / `check`)**  
  *What it establishes:* Input immutability, output schema/shape/dtype/device contract, `rtol`/`atol`/`topk` numerical parity, downstream parity, repeat-run race checks (`SEMANTIC_DRIFT` → exit `2`), and anti-bypass contract checks (`CONTRACT_WEAKENED` → exit `2` when an edit relaxes `rtol`/`atol`, shrinks `casesTested`, disables `inputImmutabilityChecked`, weakens `repeatRuns`/`unordered`, or drops `verify_equivalence()`).  
  *Additional evidence needed:* Guarantees apply **only** to the declared contract and the test inputs supplied by the caller.

MouseTrap also distinguishes **latency vs. throughput**, **async launch submission vs. proven compute-transfer overlap**, and **memory allocation vs. data copy** (including protecting intentional frame-retention snapshots from false redundant-copy warnings). Whether a workload meets your latency, throughput, or cost target is always decided by the caller.

---

## MCP Server & Agent Skill Integration

Start the zero-dependency stdio MCP server:

```bash
node src/cli.mjs mcp
```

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

- **`mousetrap_analyze`** — Fuse C++, CUDA/PTX, Nsight CSV, Python/profiler traces, or multi-file projects into Markdown and `agentPlan` v2 with `safetyBlocks` and honest abstention (`VERIFY_CAUSE` / `VERIFY_SCHEMA`).
- **`mousetrap_static_scan`** — Run a compile-only or static C++/CUDA/PTX/Python audit surfacing compiler/PTX facts and negative `safetyBlocks` without executing the workload.
- **`mousetrap_diff`** — Compare two IR snapshots for time ratios, bottleneck shifts, vectorization/fusion regressions, `SEMANTIC_DRIFT`, and `CONTRACT_WEAKENED`.
- **`mousetrap_check`** — Gate a candidate against Roofline, host-device defects, `safetyBlocks`, regressions, `SEMANTIC_DRIFT`, and `CONTRACT_WEAKENED` (`exit 0/1/2/3`).

To scaffold the bundled Agent Skill (`.agents/skills/mousetrap-workflow/SKILL.md`) into a target project:

```bash
node src/cli.mjs init-agent /path/to/project --domain cpp-cuda --with-bench
```

---

## Further Reading

- [**Accelerator-Agnostic Performance Boundary (`docs/accelerator-boundary.md`)**](./docs/accelerator-boundary.md) — `mousetrap-accel/1` 8-lane profiles, MLIR/HLO text IR adapters, 2-machine live hardware verification (RTX 4070 & Apple M4), and sequential vs. system-level scope boundary.
- [**Real-World 4-Service OSS Verification (`docs/real-oss-verification.md`)**](./docs/real-oss-verification.md) — 3-layer verification protocol, 6-axis scorecard across `openai/whisper`, `ultralytics` YOLO11n, `google-deepmind/mujoco`, and `ggml-org/llama.cpp`, honest scope notes, and `v0.9.6`–`v0.9.7` field fixes.
- [**Equivalent-Workload Case Study (`docs/equivalent-workload.md`)**](./docs/equivalent-workload.md) — Exact comparison contract, Clang 18 assembly analysis, negative drift control, and 20 alternating trial measurements.
- [**Analysis Reference, Toolchains & Probe Guide (`docs/analysis-reference.md`)**](./docs/analysis-reference.md) — Full cross-platform toolchain matrix, Nsight/PTX/Python hardening details, `agentPlan` v2 status taxonomy, `mousetrap_probe.h` instrumentation snippet, extended CLI recipes, and planned roadmap.
- [**Declarative Python LUT Guide (`docs/LUT_GUIDE.md`)**](./docs/LUT_GUIDE.md) — Writing and validating project-local `.mousetrap.lut.json` files (`mousetrap-lut/1`).
- [**Changelog (`CHANGELOG.md`)**](./CHANGELOG.md) — Detailed release notes (`v0.10.0` and earlier).

---

## Related Projects

- [**MouseLens**](https://github.com/MouseCastle/mouselens) — Inline CPU and GPU performance visualization (VS Code / Cursor + CLI) showing how C/C++, CUDA, and Python code maps to SIMD lanes, cache access, GPU warps, and profiler overlays.
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Lightweight code intelligence and Tree-sitter AST navigation (CLI + MCP) for exploring codebases, retrieving symbols, and verifying changes.
- [**MousePad**](https://github.com/MouseCastle/mousepad) — General-purpose knowledge authoring and interactive visualization toolkit for creating connected explanations, learning materials, SVG diagrams, and offline HTML simulations.

## License

MIT — see [LICENSE](./LICENSE).
