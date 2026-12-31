# System Harmony Evidence Oracle & Time-Axis Ledger (`v0.11.0`)

MouseTrap extends its deterministic safety & evidence gate above single kernels to **multithreaded and multiprocess IPC pipelines**—preserving **zero npm dependencies**, **zero hardcoded middleware/vendor/framework strings** in core (`src/adapters/system/*`, `src/analyzer/system-harmony.mjs`, `src/core/evidence-ledger.mjs`), and **zero runtime intrusion**.

---

## 1. Objective-Agnostic Evidence Oracle

- **No hidden prescriptive policies**: MouseTrap never hard-fails a workload merely because utilization exceeds an arbitrary percentage or `p99` rises alongside a throughput gain.
- **Hard gate (`exit 2`) ONLY on objective contract failures**:
  - Declared `sloContract` violations (`SLO_MAX_P99_EXCEEDED`, `SLO_DROP_POLICY_VIOLATED`, `SLO_MIN_HEADROOM_VIOLATED`)
  - Declared `orderingContracts[]` violations (`ORDERING_CONTRACT_VIOLATED`)
  - Anti-bypass contract weakening (`CONTRACT_WEAKENED`: removing `orderingContracts`, relaxing `sloContract.maxP99Us`/`minHeadroomPct`/`dropPolicy`, or relaxing `verify_equivalence()`)
  - Pure dominated regression (`SYS_DOMINATED_REGRESSION`: primary metrics all worse with zero gains)
- **Tradeoffs without a declared SLO violation (`exit 0`)**: Surfaces `DECISION_REQUIRED`, a two-sided `tradeoffLedger` (`gains` vs. `costs`), `marginalElasticity`, and neutral `decisionPoints[]` so engineers or orchestrating agents make the objective call.

---

## 2. Declarative System Topology & Metrics (`mousetrap-system/1`)

- **Profile Schema (`--system-profile`, `src/adapters/system/profile.mjs`)**: Strictly validates DAG acyclicity, unique `stage.id`, `dependsOn`, `outputCritical`, `channelOut` (`transport`, `zeroCopy`, `queueCapacity`), optional `sloContract`, optional `orderingContracts[]`, and `traceMapping[]` (`service`, `queue_wait`, `lock_wait`, `ipc_serialize`, `ipc_transfer`, `noise_worker`, `lifecycle_teardown`).
  - Starter templates (`templates/system/`): `realtime-vision-pipeline.system.json`, `multiprocess-ipc-serving.system.json`, `multithreaded-worker-pool.system.json`.
- **Trace & Metrics Inputs (`--system-trace` / `--system-metrics`)**:
  - Parses multi-PID/TID Chrome Trace JSON (`X`, `B`/`E`) or pre-aggregated `mousetrap-system-metrics/1` JSON.
  - Computes union-merged stage utilization/headroom, `seq_id`/`frame_id`/`request_id`-correlated E2E percentiles (falling back to conservative sum proxy with `isProxySum: true` + `uncertainty[]`), critical sink-stage `throughputOpsPerSec`, sweep-line `peakConcurrentCpuThreads`, and per-non-critical-stage `contentionSlowdownRatio` (`>= 5` samples per bucket required).
  - **Observer bias & low-sample honesty**: Flags `observerBiasRisk: 'elevated'` on `userspace_probe` or `> 500 events/ms/thread`, and `p99Reliable: false` when `< 10` samples are observed.

---

## 3. Ordering Contracts, Inline Markers & Teardown Near-Misses

1. **`orderingContracts[]` (`src/adapters/system/harmony-trace.mjs`, `src/analyzer/system-harmony.mjs`)**:
   - `happens_before`: Verifies `beforeStage.end <= afterStage.start` per `seqId` (`ORDERING_CONTRACT_VIOLATED` → `exit 2`). When no inversion occurred but `minMarginUs < fragileMarginUs` (default `200 us`) with `mechanism: "none"`, emits non-gating `ORDERING_TIMING_FRAGILE` (`exit 0`) with neutral synchronization options (`mutex`, `condition_variable`, `atomic`, `SPSC ring`, `reorder buffer`).
   - `monotonic_seq`: Verifies numeric `seqId` monotonicity in stage completion order (`exit 2` on inversion).
   - `mutual_exclusion`: Verifies zero interval overlap between `stageA` and `stageB` (`exit 2` on overlap; `status: 'unverified'` + `uncertainty[]` if either side has 0 observed intervals).
2. **Static Inline Markers (`@mousetrap:order(...)`, `src/adapters/system/order-markers.mjs`)**:
   - Automatically scans `// @mousetrap:order(...)` (C/C++/CUDA) and `# @mousetrap:order(...)` (Python) in both `key=value` and colon/arrow shorthand (e.g., `happens_before: preproc -> infer, mechanism: spsc_ring` or `mutual_exclusion: worker <-> close, mechanism: mutex`), exposing them in `agentPlan.safetyBlocks[]` (`rule: 'ORDERING_CONTRACT_MARKER'`, with `parseWarning` on unrecognized syntax).
3. **Teardown Boundary Near-Miss (`TEARDOWN_INFLIGHT_NEAR_MISS`)**:
   - Detects active stage calls overlapping or within `±500 us` of `lifecycle_teardown` (`subRole` or `args.lifecycle: "teardown"|"close"|"destroy"`). Emits non-gating `TEARDOWN_INFLIGHT_NEAR_MISS` (`exit 0`) recommending **ThreadSanitizer (TSan)** or **Deterministic Jitter Injection** verification (or `ORDERING_CONTRACT_VIOLATED` `exit 2` if a `mutual_exclusion` contract covers the pair).

---

## 4. Time-Axis System Evidence Ledger (`mousetrap-ledger/1`)

- **Opt-in, append-only NDJSON** (`--record-ledger [path]`, default `.mousetrap/evidence-ledger.jsonl`): Default `analyze`/`check`/`diff` runs never touch repository files. Each line stores a compact 6-block record (`provenance`, `envelope`, `metricsDelta`, `receipts`, `outcome`, `judgment` — ~1.5–3 KB, zero raw trace bloat) auto-chained via `parentEntryId`.
- **Evidence Rot & Anti-Amnesia (`inspectLedger` / `mousetrap ledger` / MCP `mousetrap_ledger_status`)**:
  - **Freshness**: Compares `provenance.targetFiles[]` against current disk SHA-256 (`current` | `historical` | `untracked`).
  - **Comparability**: Compares `workloadFingerprint` against parent (`comparableWithPrev: true|false`).
  - **Negative Evidence (`rejectedPaths[]`)**: Preserves both gate-rejected (`rejected_by_gate`) and human/agent tradeoff-rejected (`rejected_by_tradeoff` + `--decision-note`) attempts so future agents do not repeat dead-end optimizations.

```bash
# Record a gated system check into the opt-in ledger
node src/cli.mjs check --system-trace trace.json \
  --system-profile templates/system/realtime-vision-pipeline.system.json \
  --record-ledger .mousetrap/evidence-ledger.jsonl \
  --decision-note "Keep batch=1 for 30fps p99 headroom" --decided-by human

# Inspect active invariants, rejected dead-ends, freshness & export standalone HTML
node src/cli.mjs ledger .mousetrap/evidence-ledger.jsonl --export-html build/ledger.html
```
