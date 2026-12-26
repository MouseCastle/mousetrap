# MouseTrap

**Find the bottleneck. Verify the improvement.**

MouseTrap helps engineers and AI agents investigate CPU and GPU bottlenecks in C/C++, CUDA, and Python.

It brings compiler diagnostics, generated code, and runtime measurements into one report. Use the CLI or MCP to inspect the evidence, then verify a proposed change against your workload’s correctness and performance requirements.

---

## A Real Diagnosis in One Run

What changes in the diagnosis when a workload drops a stage?

[This example](./examples/pipeline_bench.cpp) runs two different workloads. The first computes a running sum that affects the output, then reads one field from each structure in a second pass. The second runs only a scale-and-bias loop.

The timings below illustrate how the diagnosis changes with the workload. The two runs compute different results, so their time ratio cannot tell us how much vectorization alone helped.

Selected results from Clang 18 on x86-64:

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

The first run spent about half its time in each stage. The compiler also reported a vectorization limitation in the running sum.

The second run took 62.83 µs per iteration, compared with 457.06 µs for the first. The 7.27× ratio includes both the change in computation and the removal of an entire stage.

To measure the effect of vectorization, compare implementations that perform the same work, verify their outputs against the same contract, and time them under matching conditions. Repeat at production input sizes before drawing conclusions about memory bandwidth.

---

## Quick Start

Requires **Node.js 18+** (zero npm dependencies). Live C++/CUDA compilation uses whatever supported compiler is installed (`clang++`, `g++`, `cl.exe`, or `nvcc`).

### 1. Run your first analysis

```bash
git clone https://github.com/MouseCastle/mousetrap.git
cd mousetrap

# Compare two diagnostic workloads and export an HTML report
node src/cli.mjs analyze examples/pipeline_bench.cpp \
  --out build/ir.json \
  --export-html build/report.html

# Compile-only static audit (no execution required; reports STATIC_CLEAN until profiled)
node src/cli.mjs analyze examples/pipeline_bench.cpp --static
```

### 2. Inspect CUDA / PTX, Nsight, Python, or CMake builds

```bash
# CUDA kernel or standalone PTX
node src/cli.mjs analyze examples/kernels_cuda.cu --arch sm_86 --block-dim 256

# Nsight Compute / Systems CSV fusion
node src/cli.mjs analyze ncu_export.csv --ncu-source-csv ncu_source.csv --export-html build/ncu.html
node src/cli.mjs analyze nsys_stats.csv --export-html build/nsys.html

# Python with zero-dependency cProfile + optional project LUT (see docs/LUT_GUIDE.md)
node src/cli.mjs analyze examples/python_pipeline_bench.py --profile-cpu --lut templates/lut/pytorch.lut.json

# Gate an optimization candidate against a saved baseline (exit 2 on regression or SEMANTIC_DRIFT)
node src/cli.mjs diff build/base.json build/head.json
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
```

### 3. Run the verification suite (for contributors)

```bash
npm test
```

Runs all 96 tests across core engine, evidence pipeline, and real-workload regression suites (`52 + 8 + 36`).

---

## Evidence Boundaries: What Each Layer Can Prove

MouseTrap separates **static facts**, **runtime measurements**, **inferred candidates**, and **unverified hypotheses** instead of claiming guaranteed bottleneck identification from a single layer:

| Layer | What It Establishes | What Still Requires Another Layer |
| :--- | :--- | :--- |
| **Static C++ / CUDA / PTX** (`--static`, `nvcc`, `.ptx`) | Compiler vectorization remarks and blocking lines, `ptxas` registers/spills/static smem, 4-factor arch occupancy, conservative PTX stride provenance, host-device sync/allocation anti-patterns | Actual wall-time share, dynamic smem size (unless passed), real coalescing sectors/req, L1/L2 hit rates, warp stalls |
| **Nsight Compute (`ncu`)** | SM/Tensor/DRAM throughput %, L1/L2 hit %, global load sectors/req, shared-memory bank conflicts, achieved occupancy, warp stall reasons, `--page source` line attribution | Host launch gaps, cross-stream sync barriers, CUDA Graph rebuilds, PCIe/NVLink overlap |
| **Nsight Systems (`nsys`)** | Host CUDA API launch/sync/transfer breakdown (cold `cudaMalloc` and lazy-load spikes separated; CUDA Graph replay guarded; `GPU_VERIFY_OVERLAP` emitted instead of assuming sync stalls when overlap is unverified) | Stream timeline intervals (`cuda_gpu_trace`) to prove actual compute-transfer overlap; per-kernel microarchitectural stalls (`ncu`) |
| **Python Static & LUT** (`.py --static`, `--lut`) | Library-agnostic AST + strictly validated declarative JSON LUT (`mousetrap-lut/1`) + static in-place safety blocks (`BLOCK_DEFENSIVE_COPY`, `BLOCK_LIVE_OUT_ALIAS`). Static-only hits always keep `causeConfirmed: false` (`VERIFY_CAUSE`) | Actual wall-time share (`--profile-cpu`, `--kineto`, `--scalene`, `--pyspy`, `--dynamo-log`, or `mousetrap_probe.py`) |
| **Python + Profilers** | Profiler-confirmed hot lines (`>= 5%` wall), `< 5%` cold suppression, PEP 669 native attribution, import-bootstrap dilution exclusion, zero-touch tensor stride sniffing, Kineto sync/copy correlation | Native kernel microarchitecture (`ncu` / PTX) after handoff |
| **Runtime Equivalence Gate** (`mousetrap_probe.h` / `.py` + `diff`) | Input immutability, output schema/shape/dtype/device contract, `rtol`/`atol`/`topk` numerical parity, downstream parity, repeat-run race checks (`SEMANTIC_DRIFT` → exit `2`) | Guarantees apply **only** to the declared contract and the test inputs supplied by the caller |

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

| Tool | Purpose |
| :--- | :--- |
| `mousetrap_analyze` | Diagnose CPU/GPU bottlenecks from C++, CUDA/PTX, Nsight CSV, Python/profiler traces, or multi-file projects; returns Markdown + `agentPlan` v2 |
| `mousetrap_static_scan` | Compile-only or static C++/CUDA/PTX/Python audit without executing the workload |
| `mousetrap_diff` | Compare two IR snapshots for speedup, bottleneck shifts, vectorization/fusion regressions, and `SEMANTIC_DRIFT` |
| `mousetrap_check` | Gate a candidate against Roofline, host-device defects, regressions, and equivalence contracts (`exit 0/1/2/3`) |

To scaffold the bundled Agent Skill (`.agents/skills/mousetrap-workflow/SKILL.md`) into a target project:

```bash
node src/cli.mjs init-agent /path/to/project --domain cpp-cuda --with-bench
```

---

## Further Reading

- [**Analysis Reference, Toolchains & Probe Guide (`docs/analysis-reference.md`)**](./docs/analysis-reference.md) — Full cross-platform toolchain matrix, Nsight/PTX/Python hardening details, `agentPlan` v2 status taxonomy, `mousetrap_probe.h` instrumentation snippet, extended CLI recipes, and planned roadmap.
- [**Declarative Python LUT Guide (`docs/LUT_GUIDE.md`)**](./docs/LUT_GUIDE.md) — Writing and validating project-local `.mousetrap.lut.json` files (`mousetrap-lut/1`).
- [**Changelog (`CHANGELOG.md`)**](./CHANGELOG.md) — Detailed release notes (`v0.9.3` and earlier).

---

## Related Projects

- [**MouseLens**](https://github.com/MouseCastle/mouselens) — Inline CPU and GPU performance visualization (VS Code / Cursor + CLI) showing how C/C++, CUDA, and Python code maps to SIMD lanes, cache access, GPU warps, and profiler overlays.
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Lightweight code intelligence and Tree-sitter AST navigation (CLI + MCP) for exploring codebases, retrieving symbols, and verifying changes.
- [**MousePad**](https://github.com/MouseCastle/mousepad) — General-purpose knowledge authoring and interactive visualization toolkit for creating connected explanations, learning materials, SVG diagrams, and offline HTML simulations.

## License

MIT — see [LICENSE](./LICENSE).
