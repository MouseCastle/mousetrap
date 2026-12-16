---
name: mousetrap-workflow
description: 3-Phase Roofline-Gated TDD optimization workflow using MouseTrap (CLI or MCP) for C++, CUDA, and Python performance engineering with semantic equivalence gating and deterministic stop conditions.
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
1. Wire a fast smoke benchmark using `mousetrap_probe.h` (C++17) or `mousetrap_probe.py` (Python):
   - Always attach `verify_equivalence(...)` (or `verify_equivalence_async` for async/concurrent code) covering output schema/shape, numerical `rtol`/`atol`, input immutability, and `repeat_runs` for concurrency flakes.
2. Capture your baseline IR JSON (using `--bin <exe>` for multi-file CMake builds):
   ```bash
   mousetrap analyze <src_or_dir> --bin <built_smoke_exe> --out .mousetrap/baseline.json
   ```
   *(For Python: `mousetrap analyze <script.py> --profile-cpu --out .mousetrap/baseline.json` or attach `--kineto` / `--scalene` / `--dynamo-log`.)*

## Phase 3 — Single-Target Loop & Deterministic Stop Condition
Repeat until `agentPlan.status === "TARGET_MET"`:

1. **Read `agentPlan`**:
   - If `status === "VERIFY_SCHEMA"`: re-capture profiler output with required columns/stacks (`ncu --csv --page raw`, `with_stack=True`) before making code edits.
   - If `status === "TARGET_MET"`: **STOP immediately** (do not introduce premature complexity).
2. **One-Change-At-A-Time Rule**:
   - Edit **ONLY** `agentPlan.primaryTarget`.
   - **NEVER touch** any item listed in `agentPlan.doNotTouch` (`<5%` cold stages, non-critical waiting threads, or `BLOCK_LIVE_OUT_ALIAS` / `BLOCK_SHARED_BOUNDARY_ESCAPE` op-chains).
   - Satisfy every item in `primaryTarget.requiredContractChecks`.
3. **Gate Every Edit**:
   ```bash
   mousetrap check <src_or_dir> --bin <built_smoke_exe> --baseline .mousetrap/baseline.json --out .mousetrap/candidate.json
   ```
   - `exit 2` (`SEMANTIC_DRIFT` or wall/vectorization regression): **revert immediately** and diagnose before retrying.
   - `exit 3` (high-severity arch defect introduced): fix architectural defect before continuing.
   - `exit 0` with measurable improvement: promote `.mousetrap/candidate.json` to `.mousetrap/baseline.json` and re-read `agentPlan`.
