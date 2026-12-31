# Changelog

## [0.11.1] (2026-12-30)

- **System Harmony & Evidence Ledger Hardening (2-Machine Live Hardware Verification Fixes)**:
  - **Inline `@mousetrap:order(...)` Shorthand & Parse Warnings (`src/adapters/system/order-markers.mjs`, `src/analyzer/agent-plan.mjs`)**: Added colon/arrow shorthand support (`happens_before: A -> B`, `mutual_exclusion: A <-> B`, `monotonic_seq: A`, and `key: value` pairs) alongside existing `key=value` syntax, and surfaced `parseWarning` on unrecognized markers in `agentPlan.safetyBlocks[]`.
  - **Sub-Microsecond Quantization Floor (`src/adapters/system/harmony-trace.mjs`)**: Guarded `crossLaneContention` and per-non-critical-stage contention attribution with a `>= 10 us` median and `>= 5 us` delta floor so sub-microsecond timer quantization (e.g., `0.02 us vs 0.01 us`) abstains (`slowdownRatio: null` + `uncertainty[]`) instead of emitting spurious slowdown warnings.
  - **Fused Profile Freshness Tracking (`src/core/engine.mjs`)**: Propagated `systemProfilePath` and `accelProfilePath` in `emitOutputs()` so fused `<source> --static --system-trace --system-profile --record-ledger` runs hash both the source file and `.system.json` profile in the ledger.
  - **Graceful `.cu`/`.cuh` `--static` Fallback Without `nvcc` (`src/core/engine.mjs`, `src/adapters/index.mjs`)**: When `--static` is combined with pre-captured `--system-trace`, `--system-metrics`, or `--accel-trace` and `nvcc` is unavailable on host `PATH`, falls back cleanly to static text/marker scanning + trace analysis with a non-fatal warning while preserving strict `nvcc` errors for standalone `.cu` compilation.
  - **IPC-Only Stage Telemetry Fallback (`src/adapters/system/harmony-trace.mjs`)**: Populates `count`, `p50Us`, `p99Us`, and `p99Reliable` from `ipc_serialize`/`ipc_transfer` call durations when a stage has zero `service` events.
- **Verification**: Full `npm test` suite runs **146/146** passing offline tests (`52 + 8 + 54 + 9 + 15 + 8`).

## [0.11.0] (2026-12-30)

- **System Harmony Evidence Oracle (`src/adapters/system/*`, `src/analyzer/system-harmony.mjs`, `templates/system/*`)**:
  - Added strict declarative system topology & optional SLO/ordering profile schema (`mousetrap-system/1`, `validateSystemProfile()`, `loadSystemProfile()`) with DAG cycle detection, unique stage IDs, channel transport metadata, and 3 starter templates (`realtime-vision-pipeline`, `multiprocess-ipc-serving`, `multithreaded-worker-pool`) with **zero hardcoded middleware/vendor/framework strings** in core.
  - Added multi-PID/TID Chrome Trace & `mousetrap-system-metrics/1` parser (`harmony-trace.mjs`) computing union-merged stage utilization/headroom, `seq_id`/`frame_id`/`request_id`-correlated E2E percentiles (with `isProxySum: true` + `uncertainty[]` fallback), critical sink-stage `throughputOpsPerSec`, sweep-line `peakConcurrentCpuThreads`, per-non-critical-stage `contentionSlowdownRatio` (`>= 5` samples/bucket), and honest `observerBiasRisk` / `p99Reliable` flags.
  - Implemented objective-agnostic `analyzeSystemHarmony()` and `diffSystemHarmony()` (`tradeoffLedger`, `marginalElasticity`, `decisionPoints[]`): hard-gating (`exit 2`) ONLY on declared `sloContract` / `orderingContracts` violations, `CONTRACT_WEAKENED`, or pure dominated regressions (`SYS_DOMINATED_REGRESSION`), while keeping undeclared tradeoffs non-gating (`exit 0`, `DECISION_REQUIRED`).
- **Ordering Contracts, Inline Static Markers & Teardown Near-Miss**:
  - Added trace-verified `orderingContracts[]` (`happens_before`, `monotonic_seq`, `mutual_exclusion` with honest `unverified` handling on empty intervals) emitting `ORDERING_CONTRACT_VIOLATED` (`exit 2`) and non-gating `ORDERING_TIMING_FRAGILE` (`exit 0` with neutral synchronization options).
  - Added static inline `@mousetrap:order(...)` scanner (`order-markers.mjs`) for C/C++/CUDA/Python surfacing `ORDERING_CONTRACT_MARKER` in `agentPlan.safetyBlocks[]`.
  - Added `lifecycle_teardown` boundary In-Flight Near-Miss detection (`TEARDOWN_INFLIGHT_NEAR_MISS`, `exit 0` with TSan/Deterministic Jitter Injection verification advice).
- **Time-Axis System Evidence Ledger (`mousetrap-ledger/1`, `src/core/evidence-ledger.mjs`)**:
  - Added opt-in, append-only 6-block NDJSON ledger (`--record-ledger`, `--decision-note`, `--decided-by`, `--outcome`, `--workload-id`) with automatic `parentEntryId` chaining, SHA-256 `freshness` (`current`/`historical`/`untracked`), `workloadFingerprint` comparability, and `rejectedPaths[]` Negative Evidence.
  - Added `mousetrap ledger [path] [--json] [--export-html <out.html>]` CLI subcommand and read-only `mousetrap_ledger_status` MCP tool; fixed `analyze --record-ledger` to record `gateExitCode: 2` (`rejected_by_gate`) on contract violations and fixed `Queue%`/`Lock%` column field names in Markdown/HTML reporters.
- **Documentation & Verification (`docs/system-harmony.md`, `README.md`, `README.ko.md`)**:
  - Added [`docs/system-harmony.md`](./docs/system-harmony.md). Full `npm test` suite runs **141/141** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 54 + `accel-boundary.test.mjs` 9 + `system-harmony.test.mjs` 12 + `evidence-ledger.test.mjs` 6).

## v0.10.0 (2026-12-30)

- **Accelerator-Agnostic Performance Boundary (`src/adapters/accel/*`, `src/analyzer/accel-verdict.mjs`, `templates/accel/*`)**:
  - Added strict declarative accelerator profile schema (`mousetrap-accel/1`, `validateAccelProfile()`, `loadAccelProfile()`) supporting 8 neutral execution lanes (`matrix_compute`, `special_fn`, `dma_dram_sram`, `dma_h2d`, `dma_d2h`, `host_fallback`, `compile_or_capture`, `sync_wait`), positive & negative (`exclude*Regex`) matchers, and hardware target specs (`sramBytes`, `dramBandwidthGBs`, `tileAlignDims`, AXI4 `dmaAlignBytes`/`dmaBoundaryBytes`) with **zero hardcoded vendor/chip/runtime/SDK strings** in core.
  - Added 4 external starter profiles in `templates/accel/` (`generic-transformer-gpu`, `generic-systolic-npu`, `generic-static-lpu`, `generic-ort-ep`), calibrated on live Linux RTX 4070 (`sm_89`) and macOS Apple M4 (`arm64`) traces.
  - Added $O(N \log N)$ sweep-line Chrome Trace / Execution-Provider interval adapter (`src/adapters/accel/chrome-trace.mjs`) supporting `{ traceEvents }` and top-level `[...]` arrays, `X` + `B/E` pairs, `steadyWallUs` cold-init denominator separation, `syncIdleUs` active compute+DMA overlap subtraction, and sequence pattern counters (`fallbackSplits`, `unfusedDramRoundtrips`).
  - Added deterministic 9-tier verdict engine & `diffAccelReports()` (`steadyWallRatio`, `ACCEL_REGRESSION`) with honest abstention (`VERIFY_SCHEMA` on compile-only/unmatched traces, `ACCEL_VERIFY_OVERLAP` / `VERIFY_CAUSE` when compute lanes are missing).
  - Added pluggable neutral IR fact contract (`mousetrap-accel-ir/1`, `src/adapters/accel/ir-contract.mjs`) and built-in **MLIR** (`.mlir`) & **HLO** (`.hlo`) text IR adapters (`src/adapters/accel/text-ir.mjs`), wired into CLI (`--accel-trace`, `--accel-profile`, `--accel-ir`), MCP (`accelTracePath`, `accelProfilePath`, `accelIrPath`), `agentPlan` v2, Markdown, and HTML export.
- **Documentation (`docs/accelerator-boundary.md`, `README.md`, `README.ko.md`)**:
  - Documented the 2-machine live hardware verification (RTX 4070 `4.48×` diff / `p50 4.26×` / `-552.0 MB` VRAM; Apple M4 `8.5×` steady diff / `p50 6.03×` / `maxAbsDiff = 0.0`) and the sequential bottleneck model vs. system-level harmony scope boundary.
- **Verification**: Full `npm test` suite runs **123/123** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 54 + `accel-boundary.test.mjs` 9).

## v0.9.7 (2026-12-29)

- **Placeholder Address Handling in `ncu --page source --print-source cuda,sass` (`src/adapters/native/ncu.mjs`)**:
  - Updated `parseNcuSourceCsv()` so literal placeholder values (`"-"`, `"--"`, `"n/a"`, `"none"`) in the `"Address"` column on CUDA summary rows are NOT treated as SASS child-row addresses, preventing 2x double-counting on live `ncu 2024.3.2` exports.
- **`RuntimeError`-Safe Discovery & Root `.cuda` Resolution in `kineto_capture()` (`include/mousetrap_probe.py`)**:
  - Wrapped `sys.modules` attribute lookups and signature inspection in `try / except Exception` so proxy namespace objects whose `__getattr__` raises `RuntimeError` never abort auto-discovery.
  - When `profiler_mod` is passed directly as a submodule (e.g., `foo.profiler`), safely resolves the top-level package from `prof_api.__name__` in `sys.modules` to check `.cuda.is_available()` and include `ProfilerActivity.CUDA` (zero hardcoded framework names).
- **Verification**: Full `npm test` suite runs **114/114** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 54).

## v0.9.6 (2026-12-29)

- **Order-Independent `ncu --page source --print-source cuda,sass` Line Aggregation (`src/adapters/native/ncu.mjs`)**:
  - Tracked direct CUDA summary rows (`!hasAddress`) separately from SASS child rows (`hasAddress`) per `(kernelName, file, line)` in `parseNcuSourceCsv()`, preferring direct CUDA summary metrics when non-zero and falling back to SASS totals otherwise. Eliminates 2x double-counting when live `ncu 2024.3.2` repeats `"Line No"` on SASS child rows while preserving SASS-only fallback attribution.
- **Graceful `mousetrap diff` & `check --baseline` on Python Profiler IR JSONs (`src/core/engine.mjs`, `src/analyzer/critical-path.mjs`, `src/report/markdown.mjs`)**:
  - Defensively normalized `stages[]` in `diffRuns()` and added `extractComparableRun()` in `engine.mjs` so `mode: "python"` profiler IR JSONs without `runs[]` diff cleanly without crashing.
  - Synthesizes normalized `cuda_sync`, `aten_copy`, and `gpu_kernels` stages (plus `pythonMetricDiff` for `totalSyncUs`, `syncCalls`, `totalAtenCopyUs`, `kernelInstances`, `verdictShift`, and `agentPlanStatusShift`), preserves `SILENT_FUSION_REGRESSION` and `SEMANTIC_DRIFT`/`CONTRACT_WEAKENED` (`exit 2`) enforcement, and formats static-only (`wallUs === 0`) diffs without `"nullx"`.
- **Signature-Verified Library-Agnostic `kineto_capture()` Discovery (`include/mousetrap_probe.py`)**:
  - Added `inspect.signature()` verification in `kineto_capture()` to require an explicit `activities` parameter (or `**kwargs` fallback) and rank top-level modules ahead of nested submodules (e.g., legacy `*.autograd.profiler`), while supporting both framework-root and direct `.profiler` `profiler_mod` arguments with zero hardcoded framework names.
- **Verification**: Full `npm test` suite runs **112/112** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 52).

## v0.9.5 (2026-12-28)

- **Mechanical Equivalence Contract-Weakening Gate (`CONTRACT_WEAKENED`) (`src/analyzer/critical-path.mjs`, `src/analyzer/agent-plan.mjs`, `src/report/markdown.mjs`)**:
  - Added 6 deterministic weakening checks in `diffRuns()` whenever `baseRun.equivalence` is present (preserving 100% backward compatibility when `baseRun.equivalence` is absent): removing `verify_equivalence()`, reducing `casesTested`, relaxing or setting non-finite `rtol` / `atol`, disabling `inputImmutabilityChecked`, lowering `repeatRuns`, or weakening `unordered: false -> true`.
  - Emits `contractWeakened: true`, `contractWeakeningReasons`, and `CONTRACT_WEAKENED: ...` in `regressions` (failing `mousetrap diff` and `mousetrap check --baseline` with existing exit code `2` and `agentPlan.status = "CONTRACT_FAILED"`), suppresses contradictory `Equivalence gate PASSED` entries in `improvements[]`, and renders `FAIL (CONTRACT_WEAKENED)` in `formatDiffMarkdown()` even when `headRun.equivalence` was removed.
  - Fixed `evaluateCheckGate()` to recompute `agentPlan` as `CONTRACT_FAILED` when `diff` detects `CONTRACT_WEAKENED` / `SEMANTIC_DRIFT` on pre-built `report.agentPlan` (`runCheck --baseline`), and removed redundant `REGRESSION:` double-prefixes on `CONTRACT_WEAKENED:` / `SEMANTIC_DRIFT:` reasons.
- **Reference Discipline in Agent Skill (`templates/agent/SKILL.md`)**:
  - Added concise Phase 2/3 guidance covering Reference-First & Freeze (pinning the baseline contract via self-check), edge-case test inputs (tail lengths, zero/negative/thresholds, non-contiguous strides), and strict no-tampering rules on `SEMANTIC_DRIFT` / `CONTRACT_WEAKENED (exit 2)`.
- **Verification**: Full `npm test` suite runs **109/109** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 49).

## v0.9.4 (2026-12-28)

- **NSYS Steady-State Pinned-Host & Sync Device Allocation Churn Detection (`src/adapters/native/nsys.mjs`)**:
  - Tracked paired CUDA Runtime & Driver allocation/free families (with optional `(?:_v\d+)?` suffixes): pinned-host (`cudaMallocHost`/`cudaHostAlloc`/`cuMemAllocHost`/`cuMemHostAlloc`/`cudaHostRegister`/`cuMemHostRegister` + free/unregister) and synchronous device (`cudaMalloc*`/`cuMemAlloc*` + `cudaFree*`/`cuMemFree`), explicitly excluding stream-ordered `*Async` allocations (`cudaMallocAsync`/`cudaFreeAsync`).
  - Separated recurring paired churn (`pairs >= 3`) from one-time setup/teardown pools (`pairs <= 2`, e.g., 2-stream double-buffered pools) and cold dynamic growth (`pairs === 0`), preserving zero false positives.
  - Added 2-tier epistemic verdict gates: **`PINNED_HOST_ALLOC_CHURN`** and **`GPU_ALLOC_CHURN`** emit `causeConfirmed: true` (`ACTION_REQUIRED`) when `pairs >= 9 && hasGpuWorkSection` (and `>= 5 ms` with `>= 15%` API share or `>= 5%` GPU work sum), or `causeConfirmed: false` (`VERIFY_CAUSE`) for moderate `3 <= pairs <= 8` / API-only traces with explicit `uncertainty[]` notes.
  - Exposed additive, backward-compatible `apiSummary` fields (`pinnedHostAlloc*`, `deviceSyncAlloc*`).
- **`agentPlan` Contract Checks & HTML Badges (`src/analyzer/agent-plan.mjs`, `src/report/export-html.mjs`)**:
  - Tailored `agentPlan.primaryTarget.requiredContractChecks` for confirmed (buffer pooling + `verify_equivalence()` isolation/non-aliasing check + `nsys` re-capture) vs unconfirmed (`cuda_api_trace` + `cuda_gpu_trace` timeline verification) allocation churn, and added `b-high` HTML badge styling for `PINNED_HOST_ALLOC_CHURN` and `GPU_ALLOC_CHURN`.
- **Verification**: Full `npm test` suite runs **100/100** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 40).

## v0.9.3 (2026-12-26)

- **NSYS Cold Lazy-Load Launch Skew Separation & CUDA Graph Replay Guard (`src/adapters/native/nsys.mjs`)**:
  - Parsed optional `Med (...)` and `Max (...)` columns in `parseTableSection()` and separated eager kernel launches (`cudaLaunchKernel*` / `cuLaunchKernel*`) from steady-state CUDA Graph replays (`cudaGraphLaunch*` / `cuGraphLaunch*`).
  - Detected extreme cold lazy-load launch skew (`Avg >= 10x Med` with multi-ms `Max`), accounting the excess cold tail (`coldLaunchInitUs`) separately from steady-state launch cost (`steadyLaunchApiUs`) and suppressing false `GPU_LAUNCH_BOUND` on workloads already dominated by steady-state CUDA Graph replay while preserving `GPU_LAUNCH_BOUND` on eager tiny-kernel traces.
  - Guarded `ratioSyncSignal` under `!graphReplayDominates` so captured CUDA Graph traces (where `cuda_gpu_kern_sum` omits graph-replayed kernels without `--cuda-graph-trace=node`) do not falsely emit `GPU_SYNC_STALL` against warmup-only `gpuTotalUs`, while genuine `>= 35%` steady-state sync shares still flag sync stalls.
- **Deterministic Unprofiled Python Static Candidate Ordering (`src/analyzer/python-verdict.mjs`)**:
  - Sorted unprofiled `--static` Python findings by `(severity desc, hotContext desc, loopDepth desc, line asc)` so `loopDepth >= 1` high-severity candidates surface ahead of `loopDepth = 0` medium decoys while retaining `confidence: "static-heuristic"`, `causeConfirmed: false`, and `agentPlan.status = "VERIFY_CAUSE"`.
- **Verification**: Full `npm test` suite now runs **96/96** passing offline tests (`mousetrap.test.mjs` 52 + `evidence-pipeline.test.mjs` 8 + `real-workload-regressions.test.mjs` 36).

## v0.9.2 (2026-12-26)

- **Live `ncu 2024.3.2` `--page source --print-source cuda,sass` Support (`src/adapters/native/ncu.mjs`)**:
  - Recognized `"File Path"` and `"Function Name"` metadata preamble rows ahead of source-page tables, disambiguated duplicate `"Source"` columns (preferring the CUDA `"Source"` column adjacent to `"Line No"` over SASS `"Source"`), excluded `"L2 Theoretical Sectors Global Ideal"` from total-sector summing, and handled both CUDA-aggregated and SASS-subrow metric layouts cleanly without double-counting.
  - Preserved strict schema classification: SASS-only `"Address","Source"` (no `"Line No"`) stays `"invalid"`, and metric-less `"Line No","Source"` stays `"partial"`.
- **Standalone Invalid `--ncu-source-csv` Status Escalation (`src/analyzer/agent-plan.mjs`)**:
  - Escalated `agentPlan.status` to `VERIFY_SCHEMA` (and `mousetrap check` to exit code `1`) when `--ncu-source-csv` is explicitly provided without a valid `--ncu-csv` and reports `sourceSchemaHealth === "invalid"`, preventing invalid profiler inputs from masquerading as `STATIC_CLEAN`.

## v0.9.1 (2026-12-26)

- **Strict LUT `match` Key Validation (`src/adapters/python/lut.mjs`)**:
  - Defined exact supported `match` keys (`VALID_MATCH_KEYS`, plus nested `hotContext`, `wildcardCalleeIn`, and `arg0OrKwargValueIn` schemas) matching `evaluateMatchSpec()`, and validated all rules recursively in `validateLutDocument()`. Unknown keys, empty `match: {}`, or ineffective match specs (e.g. `anyOf: []`) now throw clear validation errors instead of acting as silent wildcards.
- **Structured Malformed/Error NCU CSV & `--ncu-source-csv` Handling (`src/adapters/native/ncu.mjs`, `src/core/engine.mjs`, `src/analyzer/agent-plan.mjs`, `src/report/markdown.mjs`)**:
  - Detected Nsight Compute profiler error preambles (e.g. `==ERROR== ERR_NVGPUCTRPERM`) and unrecognized headers in both `parseNcuCsvDetailed` (`--ncu-csv`) and `parseNcuSourceCsv` (`--ncu-source-csv`).
  - Direct and attached `--ncu-csv` runs now emit structured JSON IR with `schemaHealth.status = "invalid"` and `agentPlan.status = "VERIFY_SCHEMA"` (never 0-byte stdout), while `--ncu-source-csv` never silently swallows error/malformed files — attaching `sourceSchemaHealth = "invalid"`, `warnings`, `uncertainty`, and `agentPlan.notes`.
- **PTX `mul.wide.s32` Stride Propagation & `rem.s32` Conservative Boundary (`src/adapters/native/cuda.mjs`)**:
  - Propagated provable strided/axis dependencies across `mul.wide.s32`/`mul.wide.u32` (when multiplied by a constant/uniform operand, marking `overflowStatus: "unproven_32bit_wrap"`) and `cvta.to.global.u64`, while conservatively invalidating stride and `%tid` provenance across `rem.s32`/`rem.u32` and non-uniform multiplications.

## v0.9.0 (2026-12-26)

- **Unified IR `mousetrap-ir/0.4` & Objective-Agnostic `agentPlan` v2 (`schemaVersion: 2`)**:
  - Upgraded IR schema from `mousetrap-ir/0.3` to **`mousetrap-ir/0.4`** across CLI, MCP, Markdown, and HTML outputs.
  - Replaced premature `TARGET_MET` defaults with honest, objective-agnostic statuses: `CONTRACT_FAILED` (highest precedence on `SEMANTIC_DRIFT`), `VERIFY_SCHEMA`, `NO_USABLE_EVIDENCE` (now failing `mousetrap check` with exit code `1`), `VERIFY_CAUSE`, `STATIC_CLEAN`, `NO_ACTIONABLE_FINDINGS`, and `ACTION_REQUIRED`.
  - Separated `agentPlan.safetyBlocks` from `agentPlan.lowRoiWarnings` (while retaining `doNotTouch` with `kind: "safety_block" | "low_roi"` for backward compatibility), rendered `agentPlan` consistently in `export-html.mjs` and `markdown.mjs`, and updated `templates/agent/SKILL.md` to guide status interpretation without hardcoding consumer stop policies.
- **Real Nsight Compute 2025.2 & Nsight Systems 2025.1 Parser / Join Fixes (`src/adapters/native/ncu.mjs`, `nsys.mjs`, `src/core/engine.mjs`)**:
  - `ncu.mjs`: Normalized SI unit prefixes (`K/M/G`, including `"Mbyte"`/`"Kbyte"` on sector counts), derived `globalLd/StSectorsPerReq` from `.sum` sectors/requests when `.ratio` is absent, rejected non-`%` units (`Gbyte/s`) on `*Pct` metrics so `Memory Throughput` never overwrites `DRAM Throughput [%]`, aggregated Tensor Core sub-pipes via `Math.max`, supported NCU 2025.2 two-row `--page source` headers (`"File Name"` + `"Line No","Source"`), deduplicated shared-memory bank conflicts (`.sum` vs `_op_ld`/`_op_st`), lowered L2 excessive-sector uncoalesced cutoff to `25%`, and strictly enforced PTX↔NCU architecture compatibility (`arch_mismatch` abstention regardless of candidate count; `--gpu-preset` no longer overwrites `.ptx` `.target` headers).
  - `nsys.mjs`: Added `(?:_v\d+)?` suffix matching across CUDA runtime/driver APIs (`cudaGraphLaunch_v10000`, `cudaGraphInstantiateWithFlags_v11040`), gated `CUDA_GRAPH_REINSTANTIATE` on `count >= 2` + steady API share, gated launch-bound ratio triggers on `totalKernelInstances >= 32 && avgKernelUs < 30`, compared host sync wait against combined `totalGpuKernelUs + totalTransferUs` without arbitrary `syncCallCount <= 4` caps (`<= 1.15x` summary waits emit `GPU_VERIFY_OVERLAP` / `VERIFY_CAUSE`), and gated tiny cross-bus setup/teardown transfers (`< 500 us`) on graph-launched workloads so build-once graphs resolve to `GPU_COMPUTE_ACTIVE`.
- **Python PEP 669 Native Attribution, Defensive Copy Safety & Import-Dilution Guard (`include/mousetrap_probe.py`, `src/adapters/python/cpu-prof.mjs`, `lut.mjs`, `src/analyzer/python-verdict.mjs`, `python-chain.mjs`)**:
  - Tracked non-builtin C callables (e.g. array dispatchers/ufuncs, `functools.partial`) in Python 3.12+ PEP 669 `on_call` so native C time is attributed to native rather than Python `selfUs`, while preserving high-fanout Python pixel-loop detection (`maxMicroDispatchCalls >= 1000` with `< 20 us/call`).
  - Gated `PY_IMPLICIT_GPU_SYNC` strictly to observed GPU execution (`gpuBusyUs > 0` / `syncCalls > 0` / GPU tensor layouts), prevented no-op `.contiguous()` and low-share helpers (`< 0.5x` of top unresolved hotspot) from false promotion or rank reversal, enforced full LUT context predicates (`minLoopDepth`, `inMethodNames`, `inBranch`, `hotContext`) in `tagCallWithRules`, and routed static-only Python LUT candidates (`confidence === 'static-heuristic'`) to `causeConfirmed: false` / `VERIFY_CAUSE`.
  - Protected defensive, live-out snapshot (incl. loop back-edge & `AugAssign`), and escaping parameter `.clone()`/`.copy()` sites as `DEFENSIVE_COPY_PROTECTED` (`BLOCK_DEFENSIVE_COPY` in `safetyBlocks`, with full `steps`/`domains`/`safetyReasons`), bounded `cProfile` `HIDDEN_COPY_LAYOUT` shares by matching native copy frames, and tagged explicit `--lut` findings with `provenance: "local-pinned"` across static, cProfile, and Kineto modes.
  - Detected `importlib` + transitive import-time helper dilution (`inspect`, `typing`, `_add_newdoc`, `cumUs >= 50%`), clamped normalized frame shares to `<= 100%`, and aligned `<import-bootstrap>` fallback percentages with inclusive bootstrap share.
- **Conservative PTX Scanner & CPU Domain Hardening (`src/adapters/native/cuda.mjs`, `src/analyzer/affine-stride.mjs`, `roofline.mjs`, `critical-path.mjs`)**:
  - Hardened `analyzePtxRuntimeStride` with backward-branch loop-header invalidation, `selp`/predication invalidation of both stride and lane-uniformity, and separated partial unknowns (`overflowStatus: "unproven_32bit_wrap"`, `warpContiguity: "unknown_block_dim_or_pitch"`).
  - Separated CPU vs GPU `domain` in `affine-stride.mjs` (never emitting CUDA `ncu`/shared-memory advice or `kind="kernel"` `ACTION_REQUIRED` on pure CPU `.cpp`), reported `"external call (SIMD unknown)"` for C++ TUs with zero local loop remarks, and set `fpsCeiling: null` + `VERIFY_CAUSE` when multi-thread `topologyStatus === 'uncertain'`.
- **Verification**: Added `test/real-workload-regressions.test.mjs` (28 offline CPU-only regression tests; total **88/88** tests passing in `npm test`).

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
