---
name: mousetrap-workflow
description: >-
  Diagnose CPU and GPU performance bottlenecks and validate optimizations in C/C++, CUDA, and Python workloads. Use when investigating slow execution, high latency, low throughput, memory bandwidth limitations, inefficient kernels, unexpected data transfers, synchronization overhead, or performance regressions. Correlate compiler output, assembly, PTX, Roofline analysis, Nsight, and Python profiling evidence. Verify runtime improvements and semantic equivalence against caller-defined requirements.
---

# MouseTrap Roofline-Gated Optimization Workflow

{{DOMAIN_FOCUS}}

Use MouseTrap via CLI (`mousetrap check` / `mousetrap analyze` / `mousetrap diff`) or MCP (`mousetrap_check`, `mousetrap_analyze`, `mousetrap_static_scan`, `mousetrap_diff`).

## Phase 1 — Architecture Skeleton First (Zero High-Severity Defects)
1. Design memory & transport ownership before tuning inner math:
   - C++/CUDA: pre-allocate Device Arenas / Ring Buffers and pinned host buffers (`cudaHostAlloc`) during `init()`; use explicit `cudaStreamNonBlocking` streams and `cudaMemcpyAsync`.
   - Python: configure project-local `.mousetrap.lut.json` (`mousetrap init-lut`) for domain libraries and avoid blocking syncs inside hot loops or `async def`.
2. Run the static architectural gate across your source directory:
   ```bash
   mousetrap check <src_or_dir> --static
   ```
   - `exit 3`: Fix all high-severity `hostFindings` (`PAGEABLE_SYNC_TRANSFER`, `HOT_DEVICE_ALLOC_SYNC`, `HOST_SYNC_BARRIER_IN_LOOP`) or `GPU_REG_SPILL` before proceeding.
   - Ignore cold lifecycle code (`init()`, constructors, destructors, one-time config loading).

## Phase 2 — Equivalence Oracle & Baseline Capture
1. **Reference First & Freeze**:
   - When authoring new code to optimize, write and verify a simple, obviously-correct reference implementation first (no SIMD, in-place tricks, branch removal, or fusion) and freeze it as `baseline_fn`; when optimizing existing code, keep the original untouched as `baseline_fn`.
   - Attach `verify_equivalence(baseline_fn, baseline_fn, cases, ...)` (self-check) when capturing `.mousetrap/baseline.json` so the contract (`casesTested`, `rtol`, `atol`, `inputImmutabilityChecked`, `repeatRuns`, `unordered`) is pinned into `baseline.json`.
2. **Edge-Case Test Inputs**:
   - Include boundary cases alongside typical inputs in `verify_equivalence()` (or `verify_equivalence_async` for async/concurrent code): non-power-of-two lengths (tail loops), zero/negative/threshold values (branches/early exits), non-contiguous strides, `check_input_immutability=True`, and `repeat_runs` for concurrency flakes.
3. **No Oracle / Contract Tampering**:
   - On `SEMANTIC_DRIFT` or `CONTRACT_WEAKENED (exit 2)`, **NEVER** relax `rtol`/`atol`, shrink test cases, disable `check_input_immutability`, lower `repeat_runs`, flip `unordered`, or edit `baseline_fn` to pass the gate. If you suspect a bug in the reference formula itself, stop and confirm with the user rather than silently altering the oracle.
4. Capture your baseline IR JSON (using `--bin <exe>` for multi-file CMake builds):
   ```bash
   mousetrap analyze <src_or_dir> --bin <built_smoke_exe> --out .mousetrap/baseline.json
   ```
   *(For Python: `mousetrap analyze <script.py> --profile-cpu --out .mousetrap/baseline.json` or attach `--kineto` / `--scalene` / `--dynamo-log`.)*

## Phase 3 — Single-Target Loop & Objective-Aware Verification
Interpret `agentPlan.status` mechanically and evaluate stop conditions against your own latency/throughput/cost objective:

1. **Read `agentPlan` (`schemaVersion: 2`)**:
   - `CONTRACT_FAILED`: semantic equivalence failed (`SEMANTIC_DRIFT`) or the equivalence contract was weakened (`CONTRACT_WEAKENED`); **revert immediately** and restore the baseline contract before further edits.
   - `VERIFY_SCHEMA` / `NO_USABLE_EVIDENCE`: missing/malformed profiler columns, counter permission errors (`ERR_NVGPUCTRPERM`), standalone invalid `--ncu-source-csv`, or empty evidence; inspect `agentPlan.notes` / `schemaHealth.warnings` and re-capture (`ncu --csv --page raw`, `ncu --csv --page source --print-source cuda,sass`, `with_stack=True`, `--profile-cpu`) before making edits.
   - `VERIFY_CAUSE`: hot location or topology/coalescing is unresolved; run the single clarifying probe in `verificationSteps` before editing code.
   - `STATIC_CLEAN`: static scan found zero defects, but runtime profiling is still required before claiming a workload meets your objective.
   - `NO_ACTIONABLE_FINDINGS`: verified runtime evidence shows no remaining ranked mechanical bottlenecks within MouseTrap heuristics; check whether your own performance objective is met before stopping.
   - `ACTION_REQUIRED`: confirmed bottleneck with a single `primaryTarget`.
2. **One-Change-At-A-Time Rule**:
   - Edit **ONLY** `agentPlan.primaryTarget`.
   - **NEVER violate** `agentPlan.safetyBlocks` (`BLOCK_LIVE_OUT_ALIAS`, `BLOCK_SHARED_BOUNDARY_ESCAPE`, `BLOCK_LOOP_SLOT_CLOBBER`, `BLOCK_DEFENSIVE_COPY`, `RUNTIME_LOOP_SLOT_CLOBBER`, `RUNTIME_PTR_STABILITY_VIOLATION`), and avoid wasting effort on `agentPlan.lowRoiWarnings` (`<5%` cold stages, `NON_CRITICAL_IDLE`, `PY_NON_CRITICAL_COLD`).
   - Satisfy every item in `primaryTarget.requiredContractChecks`.
3. **Gate Every Edit**:
   ```bash
   mousetrap check <src_or_dir> --bin <built_smoke_exe> --baseline .mousetrap/baseline.json --out .mousetrap/candidate.json
   ```
   - `exit 1`: schema incomplete, incompatible measurements, or runtime safety block.
   - `exit 2` (`SEMANTIC_DRIFT`, `CONTRACT_WEAKENED`, or wall/vectorization regression): **revert immediately** and diagnose (never relax the contract to pass).
   - `exit 3` (high-severity arch defect introduced): fix architectural defect before continuing.
   - `exit 0` with measurable improvement: promote `.mousetrap/candidate.json` to `.mousetrap/baseline.json` and re-read `agentPlan`.
