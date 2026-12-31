/**
 * mousetrap · Deterministic Agent Action Plan & Check Gate (v0.4)
 *
 * Produces a single, mechanical `agentPlan` object on every MouseTrap report so AI coding
 * agents follow the One-Change-At-A-Time Rule, respect `safetyBlocks`/`lowRoiWarnings`, verify
 * semantic contracts, and interpret objective-agnostic statuses cleanly (`ACTION_REQUIRED`,
 * `VERIFY_CAUSE`, `VERIFY_SCHEMA`, `NO_USABLE_EVIDENCE`, `CONTRACT_FAILED`, `STATIC_CLEAN`,
 * `NO_ACTIONABLE_FINDINGS`).
 *
 * Also implements `evaluateCheckGate` for deterministic CI / agent-shell exit codes:
 *   - exit 0: Clean (equivalence passed, <= maxArchDefects high-severity arch defects, zero regressions)
 *   - exit 2: SEMANTIC_DRIFT (equivalence failed) or wall-time / vectorization regression vs baseline
 *   - exit 3: High-severity architectural defect budget exceeded (or critical GPU_REG_SPILL)
 */

const CLEAN_VERDICTS = new Set([
  'BALANCED_OK',
  'NCU_BALANCED_OK',
  'GPU_STATIC_OK',
  'GPU_COMPUTE_ACTIVE',
  'PY_STATIC_CLEAN',
  'PY_NON_CRITICAL_COLD',
  'ACCEL_BALANCED_OK',
  'HARMONY_OBSERVED_CLEAN',
  'MINOR_STAGE',
  'NON_CRITICAL_IDLE'
]);

const HIGH_ARCH_VERDICTS = new Set([
  'PAGEABLE_SYNC_TRANSFER',
  'HOT_DEVICE_ALLOC_SYNC',
  'HOST_SYNC_BARRIER_IN_LOOP'
]);

const CRITICAL_KERNEL_VERDICTS = new Set([
  'GPU_REG_SPILL'
]);

const PYTHON_SAFETY_BLOCK_VERDICTS = new Set([
  'RUNTIME_LOOP_SLOT_CLOBBER',
  'RUNTIME_PTR_STABILITY_VIOLATION',
  'BLOCK_LOOP_SLOT_CLOBBER'
]);

const AGENT_PLAN_SCHEMA_VERSION = 2;

const SAFETY_BLOCK_OPCHAIN_STATES = new Set([
  'BLOCK_LIVE_OUT_ALIAS',
  'BLOCK_SHARED_BOUNDARY_ESCAPE',
  'BLOCK_LOOP_SLOT_CLOBBER',
  'BLOCK_DEFENSIVE_COPY'
]);

function dedupDoNotTouch(items) {
  const byKey = new Map();
  for (const item of items) {
    if (!item?.target) continue;
    const key = String(item.target).trim();
    const kind = item.kind === 'safety_block' ? 'safety_block' : 'low_roi';
    const existing = byKey.get(key);
    if (!existing || (existing.kind !== 'safety_block' && kind === 'safety_block')) {
      byKey.set(key, {
        target: key,
        kind,
        ...(item.rule ? { rule: item.rule } : {}),
        ...(item.parseWarning ? { parseWarning: item.parseWarning } : {}),
        reason: item.reason
      });
    }
  }
  return [...byKey.values()];
}

function collectDoNotTouch(report) {
  const raw = [];

  // Runtime runs: wastedEffortWarnings + cold (<5% compute) stages -> low_roi
  // Suppress low_roi doNotTouch when measurements are incompatible or multi-thread topology is unverified
  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;
  const runTopologyTrusted = !activeRun || (
    activeRun.measurementValid !== false &&
    activeRun.topologyStatus !== 'uncertain' &&
    activeRun.topologyStatus !== 'incompatible'
  );
  if (activeRun && runTopologyTrusted) {
    for (const w of (activeRun.wastedEffortWarnings || [])) {
      raw.push({
        target: w.target,
        kind: 'low_roi',
        reason: w.reason || 'Off critical path / waiting thread (0% wall-time ROI if optimized first).'
      });
    }
    for (const st of (activeRun.stages || [])) {
      if (Number(st.pctOfCompute || 0) < 5.0 || st.diagnosis?.verdict === 'MINOR_STAGE') {
        raw.push({
          target: `${st.role} (${st.id})`,
          kind: 'low_roi',
          reason: `Cold stage (${st.pctOfCompute ?? 0}% of compute, <5% threshold) — low optimization ROI.`
        });
      }
    }
  }

  // Python wasted-effort warnings -> low_roi
  const pyWasted = [
    ...(report?.wastedEffortWarnings || []),
    ...(report?.pythonAnalysis?.wastedEffortWarnings || [])
  ];
  for (const w of pyWasted) {
    raw.push({
      target: w.target,
      kind: 'low_roi',
      reason: w.reason || 'Below 5% critical-path wall threshold (PY_NON_CRITICAL_COLD).'
    });
  }

  // Unsafe op-chains & protected defensive/snapshot copies -> safety_block
  const chains = [
    ...(report?.opChains || []),
    ...(report?.pythonAnalysis?.opChains || [])
  ];
  for (const ch of chains) {
    if (SAFETY_BLOCK_OPCHAIN_STATES.has(ch.staticSafety)) {
      raw.push({
        target: ch.target,
        kind: 'safety_block',
        reason: `${ch.staticSafety}: ${(ch.safetyReasons || []).join(' ') || 'In-place mutation or copy removal is unsafe due to alias/clobber/defensive-copy/shared-boundary semantics.'}`
      });
    }
  }

  // Runtime Python safety blocks (`RUNTIME_LOOP_SLOT_CLOBBER`, `RUNTIME_PTR_STABILITY_VIOLATION`) -> safety_block
  const pyPrios = [
    ...(report?.priorities || []),
    ...(report?.pythonAnalysis?.priorities || [])
  ];
  for (const p of pyPrios) {
    if (PYTHON_SAFETY_BLOCK_VERDICTS.has(p.verdict)) {
      raw.push({
        target: p.target || `${p.file || report?.sourceFile || 'source.py'}:${p.line || 0} (${p.func || '<unknown>'})`,
        kind: 'safety_block',
        reason: `${p.verdict}: ${p.evidence || 'Runtime memory safety block (slot clobber or pointer-stability violation).'}`
      });
    }
  }

  // Static inline `@mousetrap:order(...)` markers -> safety_block (ORDERING_CONTRACT_MARKER)
  const orderMarkers = Array.isArray(report?.orderingMarkers) ? report.orderingMarkers : [];
  for (const om of orderMarkers) {
    const loc = `${om.basename || om.file}:L${om.line}`;
    const detailParts = [`kind=${om.kind}`];
    if (om.before || om.after) detailParts.push(`${om.before || '?'} -> ${om.after || '?'}`);
    if (om.stage) detailParts.push(`stage=${om.stage}`);
    if (om.a || om.b) detailParts.push(`${om.a || '?'} <-> ${om.b || '?'}`);
    if (om.mechanism) detailParts.push(`mechanism=${om.mechanism}`);
    if (om.note) detailParts.push(om.note);
    raw.push({
      target: `${loc} (${om.kind})`,
      kind: 'safety_block',
      rule: 'ORDERING_CONTRACT_MARKER',
      ...(om.parseWarning ? { parseWarning: om.parseWarning } : {}),
      reason: `Inline @mousetrap:order contract [${detailParts.join(', ')}] — preserve ordering invariant when refactoring.` +
        (om.parseWarning ? ` [Warning: ${om.parseWarning}]` : '')
    });
  }

  const doNotTouch = dedupDoNotTouch(raw);
  const safetyBlocks = doNotTouch.filter(d => d.kind === 'safety_block');
  const lowRoiWarnings = doNotTouch.filter(d => d.kind === 'low_roi');
  return { doNotTouch, safetyBlocks, lowRoiWarnings };
}

function hasUsableEvidence(report) {
  if (!report || typeof report !== 'object') return false;
  if (Array.isArray(report.runs) && report.runs.length > 0) return true;
  if (Array.isArray(report.kernels) && report.kernels.length > 0) return true;
  if (Array.isArray(report.ncu?.kernels) && report.ncu.kernels.length > 0) return true;
  if (Array.isArray(report.functions) && report.functions.length > 0) return true;
  if (Array.isArray(report.hostFindings) && report.hostFindings.length > 0) return true;
  if (Array.isArray(report.affineStrideFindings) && report.affineStrideFindings.length > 0) return true;
  if (Array.isArray(report.perfHotspots) && report.perfHotspots.length > 0) return true;
  if ((report.filesScanned?.total || 0) > 0) return true;

  const nsysObj = report.nsys || (report.mode === 'nsys' ? report : null);
  if (nsysObj && (
    (nsysObj.apiSummary?.totalApiUs || 0) > 0 ||
    (nsysObj.kernelSummary?.totalGpuKernelUs || 0) > 0 ||
    (Array.isArray(nsysObj.findings) && nsysObj.findings.length > 0) ||
    Boolean(nsysObj.verdict)
  )) {
    return true;
  }

  const pyObj = report.mode === 'python' ? report : report.pythonAnalysis;
  if (pyObj && (
    (Array.isArray(pyObj.priorities) && pyObj.priorities.length > 0) ||
    (Array.isArray(pyObj.wastedEffortWarnings) && pyObj.wastedEffortWarnings.length > 0) ||
    (Array.isArray(pyObj.opChains) && pyObj.opChains.length > 0) ||
    Boolean(pyObj.verdict)
  )) {
    return true;
  }

  const accelObj = report.accelAnalysis || null;
  if (accelObj && (
    Boolean(accelObj.verdict) ||
    (accelObj.schemaHealth?.matchedEvents || 0) > 0 ||
    (accelObj.irFactCount || 0) > 0
  )) {
    return true;
  }

  const sysObj = report.systemHarmony || null;
  if (sysObj && (
    Boolean(sysObj.status) ||
    (sysObj.schemaHealth?.matchedEvents || 0) > 0 ||
    (sysObj.evidence?.stageBreakdown?.length || 0) > 0
  )) {
    return true;
  }

  return false;
}

function isStaticOnlyReport(report) {
  if (!report) return false;
  if (report.mode === 'static' || report.mode === 'project-static') return true;
  if (report.mode === 'python' && report.confidence === 'static-heuristic') return true;
  if (report.mode === 'cuda' && !report.ncu && !report.nsys) return true;
  return false;
}

function isStageWithinRooflineCeiling(stage) {
  if (!stage) return true;
  const v = stage.diagnosis?.verdict;
  if (!v || CLEAN_VERDICTS.has(v)) return true;
  // Already-vectorized compute-bound stage with low severity is within roofline ceiling
  if (v === 'COMPUTE_BOUND' && (stage.facts?.vectorized || !stage.facts?.found)) {
    return true;
  }
  // Low-impact stage (<10% of compute) with no critical blocker
  if (Number(stage.pctOfCompute || 0) < 10.0 && stage.diagnosis?.severity !== 'critical') {
    return true;
  }
  return false;
}

function selectPrimaryTarget(report) {
  const rawHostFindings = Array.isArray(report?.hostFindings) ? report.hostFindings : [];
  const hostFindings = rawHostFindings.filter(f => f.pathRole !== 'observability-guarded');
  const highArch = hostFindings.filter(f =>
    (f.severity === 'high' || HIGH_ARCH_VERDICTS.has(f.verdict)) &&
    f.pathRole !== 'state-retention' &&
    f.pathRole !== 'observability-unguarded'
  );

  // 1. High-severity host-device / pipeline architectural defect (fix architecture before micro-optimizing kernels)
  if (highArch.length > 0) {
    const f = highArch[0];
    return {
      kind: 'architecture',
      target: `${f.basename || f.file}:L${f.line} (${f.func})`,
      file: f.file || f.basename || null,
      line: f.line || null,
      verdict: f.verdict,
      expectedMaxWallGainPct: null,
      action: f.action,
      requiredContractChecks: [
        ...(f.contractCheck ? [f.contractCheck] : []),
        'Verify numerical/behavioral equivalence with verify_equivalence() after refactoring.'
      ]
    };
  }

  // 2. Runtime critical-path stage bottleneck
  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;
  if (activeRun && activeRun.measurementValid !== false && report.language !== 'python') {
    const stageById = new Map((activeRun.stages || []).map(s => [s.id, s]));
    for (const p of (activeRun.priorities || [])) {
      if (CLEAN_VERDICTS.has(p.verdict)) continue;
      // Match stage if this priority corresponds to a stage (not global SYNC_OVERHEAD)
      const matchedStage = (activeRun.stages || []).find(s => `${s.role} (${s.id})` === p.target) || stageById.get(p.target);
      if (matchedStage && isStageWithinRooflineCeiling(matchedStage)) continue;
      const rc = matchedStage?.facts?.rootCause;
      const topologyUncertain = activeRun.topologyStatus === 'uncertain';
      return {
        kind: 'runtime-stage',
        target: p.target,
        file: matchedStage?.facts?.sourceFile || report.sourceFile || null,
        line: rc?.line || matchedStage?.facts?.lines?.[0] || null,
        verdict: p.verdict,
        causeConfirmed: !topologyUncertain,
        expectedMaxWallGainPct: topologyUncertain ? null : (p.maxWallSavingIfHalvedPct ?? null),
        action: p.action,
        requiredContractChecks: [
          'Preserve bit/tolerance equivalence via mousetrap::verify_equivalence() and keep inputs immutable.',
          'Check mousetrap diff baseline.json candidate.json exits 0 with zero C5001 -> C5002 regressions.'
        ]
      };
    }
  }

  // 3. CUDA / PTX / NCU / NSYS kernel & timeline bottlenecks
  const ncuKernels = report?.ncu?.kernels || (report?.mode === 'ncu' ? report.kernels : []) || [];
  const actionableNcu = ncuKernels.find(k => k.verdict && !CLEAN_VERDICTS.has(k.verdict) && k.verdict !== 'NCU_SCHEMA_INCOMPLETE');
  if (actionableNcu) {
    const topLine = actionableNcu.uncoalescedLines?.[0] || report?.ncu?.uncoalescedLines?.[0] || report?.uncoalescedLines?.[0] || null;
    const kLabel = actionableNcu.shortName || actionableNcu.kernelName;
    return {
      kind: 'kernel',
      target: topLine ? `${topLine.basename}:L${topLine.line} (${kLabel})` : kLabel,
      file: topLine?.file || report.sourceFile || null,
      line: topLine?.line || null,
      verdict: actionableNcu.verdict,
      expectedMaxWallGainPct: null,
      action: actionableNcu.action,
      requiredContractChecks: [
        'Re-verify kernel outputs against reference tensor with verify_equivalence() (rtol/atol).',
        'Re-profile with ncu --csv --page raw to confirm stall/bandwidth shift.'
      ]
    };
  }

  const ptxKernels = report?.mode === 'cuda' || report?.mode === 'project-static' ? (report.kernels || []) : [];
  const actionablePtx = ptxKernels.find(k => k.verdict && !CLEAN_VERDICTS.has(k.verdict));
  if (actionablePtx) {
    return {
      kind: 'kernel',
      target: actionablePtx.shortName || actionablePtx.kernelName,
      file: actionablePtx.sourceFile || report.sourceFile || null,
      line: null,
      verdict: actionablePtx.verdict,
      expectedMaxWallGainPct: null,
      action: (actionablePtx.findings && actionablePtx.findings[0]) || 'Reduce register spills / improve occupancy or vectorized global loads.',
      requiredContractChecks: [
        'Validate numerical equivalence and thread-block boundary guards after tuning __launch_bounds__ or tile sizes.'
      ]
    };
  }

  const nsysObj = report?.nsys || (report?.mode === 'nsys' ? report : null);
  if (nsysObj && nsysObj.verdict && !CLEAN_VERDICTS.has(nsysObj.verdict)) {
    const unresolvedNsys = nsysObj.verdict === 'GPU_VERIFY_OVERLAP' || nsysObj.causeConfirmed === false;
    const isAllocChurn = nsysObj.verdict === 'PINNED_HOST_ALLOC_CHURN' || nsysObj.verdict === 'GPU_ALLOC_CHURN';
    const requiredContractChecks = isAllocChurn
      ? (unresolvedNsys
          ? [
              'Capture `nsys stats --report cuda_api_trace` + `cuda_gpu_trace` (or steady-state `--capture-range`) to confirm whether alloc/free pairs occur repeatedly in steady state vs one-time startup/teardown pool init.',
              'If steady-state recurring churn is confirmed, hoist/pool persistent buffers across request boundaries and validate buffer isolation (no cross-request aliasing) via `verify_equivalence()`.'
            ]
          : [
              'Hoist/pool persistent buffers across request boundaries, validate buffer isolation (no cross-request aliasing) via `verify_equivalence()`, and re-capture `nsys` to confirm steady-state alloc/free count dropped.'
            ])
      : (unresolvedNsys
          ? ['Capture stream-level timeline events (`nsys stats --report cuda_gpu_trace`) to verify overlap before rewriting synchronization.']
          : ['Verify async stream ordering via cudaStreamWaitEvent and re-capture nsys timeline.']);
    return {
      kind: 'kernel',
      target: report.sourceFile || 'nsys-timeline',
      file: report.sourceFile || null,
      line: null,
      verdict: nsysObj.verdict,
      causeConfirmed: !unresolvedNsys,
      expectedMaxWallGainPct: null,
      action: nsysObj.action,
      requiredContractChecks
    };
  }

  // 4. Medium-severity host-device / pipeline architecture defects (prioritize compute-spine over sinks/retention)
  const medArch = hostFindings
    .filter(f => !highArch.includes(f))
    .sort((a, b) => {
      const rank = { 'compute-spine': 0, 'observability-unguarded': 1, 'state-retention': 2 };
      return (rank[a.pathRole] ?? 0) - (rank[b.pathRole] ?? 0);
    });
  if (medArch.length > 0) {
    const f = medArch[0];
    return {
      kind: 'architecture',
      target: `${f.basename || f.file}:L${f.line} (${f.func})`,
      file: f.file || f.basename || null,
      line: f.line || null,
      verdict: f.verdict,
      pathRole: f.pathRole || 'compute-spine',
      expectedMaxWallGainPct: null,
      action: f.action,
      requiredContractChecks: [
        ...(f.contractCheck ? [f.contractCheck] : []),
        'Verify functional equivalence via verify_equivalence().'
      ]
    };
  }

  // 5. Python hotspots (direct python mode or pythonAnalysis attached to runtime probe)
  const pyObj = report?.mode === 'python' ? report : report?.pythonAnalysis;
  if (pyObj && Array.isArray(pyObj.priorities) && pyObj.priorities.length > 0) {
    const actionablePy = pyObj.priorities.filter(x =>
      x.verdict && !CLEAN_VERDICTS.has(x.verdict) && x.dataflowRole !== 'observability-guarded'
    );
    const computeSpine = actionablePy.filter(x => (x.dataflowRole || 'compute-spine') === 'compute-spine');
    const topCandidate = computeSpine[0] || actionablePy[0] || null;
    // DEF-A2-02: Only prefer a later confirmed item over a dominant unresolved hotspot if its share is >= 0.5x of topShare
    const topShare = Number(topCandidate?.wallSharePct || 0);
    const comparableConfirmed = computeSpine.find(x =>
      x.verdict !== 'PY_HOT_FUNCTION' &&
      x.causeConfirmed !== false &&
      (PYTHON_SAFETY_BLOCK_VERDICTS.has(x.verdict) || topShare <= 0 || Number(x.wallSharePct || 0) >= topShare * 0.5)
    );
    const p = comparableConfirmed || topCandidate;
    if (p) {
      const isStaticHeuristic = p.confidence === 'static-heuristic' && !PYTHON_SAFETY_BLOCK_VERDICTS.has(p.verdict);
      const unresolvedCause = p.verdict === 'PY_HOT_FUNCTION' || p.causeConfirmed === false || isStaticHeuristic;
      return {
        kind: 'python-hotspot',
        target: p.target || `${report.sourceFile}:L${p.line || 0} (${p.func || '<unknown>'})`,
        file: p.file || report.sourceFile || null,
        line: p.line || null,
        verdict: p.verdict,
        causeConfirmed: !unresolvedCause,
        dataflowRole: p.dataflowRole || 'compute-spine',
        ...(p.provenance ? { provenance: p.provenance } : {}),
        expectedMaxWallGainPct: (!unresolvedCause && p.wallSharePct != null) ? +(p.wallSharePct * 0.5).toFixed(1) : null,
        ...(p.nextProbe ? { nextProbe: p.nextProbe } : {}),
        action: p.action,
        requiredContractChecks: unresolvedCause
          ? [isStaticHeuristic
            ? 'Static scan only: run a runtime profiler (`--profile-cpu`, `--kineto`, `--scalene`, or `--pyspy`) to confirm hotness and device before editing.'
            : 'Do NOT edit code yet; run the single clarifying probe first to confirm root cause.']
          : ['Gate rewrite with mousetrap_probe.verify_equivalence() (output contract, numeric rtol/atol, input immutability).']
      };
    }
  }
  // 5b. Compute-spine static opChains when `pyObj.priorities` has no actionable target
  if (pyObj && Array.isArray(pyObj.opChains) && pyObj.opChains.length > 0) {
    const ch = pyObj.opChains.find(c =>
      (c.dataflowRole || 'compute-spine') === 'compute-spine' &&
      c.staticSafety !== 'RETENTION_SNAPSHOT_PROTECTED' &&
      c.staticSafety !== 'BLOCK_SIDE_EFFECT' &&
      !SAFETY_BLOCK_OPCHAIN_STATES.has(c.staticSafety)
    );
    if (ch) {
      return {
        kind: 'python-hotspot',
        target: ch.target || `${report.sourceFile}:L${ch.startLine || 0} (${ch.func || '<unknown>'})`,
        file: report.sourceFile || null,
        line: ch.startLine || null,
        verdict: ch.pattern,
        dataflowRole: ch.dataflowRole || 'compute-spine',
        expectedMaxWallGainPct: null,
        action: ch.action,
        requiredContractChecks: [
          'Gate op-chain rewrite with mousetrap_probe.verify_equivalence() (output contract, numeric rtol/atol, input immutability).'
        ]
      };
    }
  }

  // 6. Static / project-static / binary-unprobed C++ blocked vectorization functions or GPU affine stride risks
  if (report?.mode === 'static' || report?.mode === 'project-static' || report?.mode === 'cuda' || report?.mode === 'binary-unprobed') {
    const isGpuTarget = report.mode === 'cuda' || Boolean(report.gpuPreset) || /\.cu(?:h)?$|\.ptx$/i.test(String(report.sourceFile || ''));
    // DEF-B1-01: Gate GPU/CUDA stride promotion strictly to GPU targets (never promote unprofiled CPU .cpp stride hits to kind="kernel" ACTION_REQUIRED)
    const affineHit = (report.affineStrideFindings || []).find(f =>
      (f.domain === 'gpu' || (f.domain !== 'cpu' && isGpuTarget)) &&
      (f.verdict === 'DEFINITE_NON_COALESCED' || f.verdict === 'RUNTIME_STRIDE_DEPENDENT' || f.verdict === 'RUNTIME_INDIRECT_GATHER')
    );
    if (affineHit) {
      return {
        kind: 'kernel',
        target: `${affineHit.file ? affineHit.file.split(/[\\/]/).pop() : report.sourceFile}:L${affineHit.line} (${affineHit.func})`,
        file: affineHit.file || report.sourceFile || null,
        line: affineHit.line || null,
        verdict: affineHit.verdict,
        expectedMaxWallGainPct: null,
        action: affineHit.action,
        requiredContractChecks: [
          'Verify coalescing/vectorization after stride refactor with `ncu --csv` or `verify_equivalence()`.'
        ]
      };
    }
    const blockedFn = (report.functions || []).find(f => !f.vectorized && f.vecRemark?.code === 'C5002');
    if (blockedFn) {
      return {
        kind: 'runtime-stage',
        target: `${blockedFn.sourceFile || report.sourceFile}:L${blockedFn.rootCause?.line || blockedFn.lines?.[0] || 0} (${blockedFn.fnName})`,
        file: blockedFn.sourceFile || report.sourceFile || null,
        line: blockedFn.rootCause?.line || blockedFn.lines?.[0] || null,
        verdict: 'SIMD_BLOCKED',
        expectedMaxWallGainPct: null,
        action: blockedFn.vecRemark?.explanation
          ? `Resolve ${blockedFn.vecRemark.tag} (${blockedFn.vecRemark.explanation}) inside ${blockedFn.fnName}.`
          : `Refactor inner loop in ${blockedFn.fnName} to enable SIMD auto-vectorization.`,
        requiredContractChecks: [
          'Verify scalar vs vectorized output equivalence with mousetrap::verify_equivalence() (watch FP reduction rounding tolerances).'
        ]
      };
    }
    // DEF-B1-01: Unprofiled CPU stride risks stay VERIFY_CAUSE (kind="runtime-stage", never ACTION_REQUIRED / kind="kernel" / CUDA ncu advice)
    const cpuAffineHit = (report.affineStrideFindings || []).find(f =>
      (f.domain === 'cpu' || !isGpuTarget) &&
      (f.verdict === 'DEFINITE_NON_COALESCED' || f.verdict === 'RUNTIME_STRIDE_DEPENDENT' || f.verdict === 'RUNTIME_INDIRECT_GATHER')
    );
    if (cpuAffineHit) {
      return {
        kind: 'runtime-stage',
        target: `${cpuAffineHit.file ? cpuAffineHit.file.split(/[\\/]/).pop() : report.sourceFile}:L${cpuAffineHit.line} (${cpuAffineHit.func})`,
        file: cpuAffineHit.file || report.sourceFile || null,
        line: cpuAffineHit.line || null,
        verdict: cpuAffineHit.verdict,
        causeConfirmed: false,
        expectedMaxWallGainPct: null,
        action: cpuAffineHit.action,
        nextProbe: `Profile CPU hot path (perf / mousetrap_probe.h) to confirm ${cpuAffineHit.func} accounts for significant wall time before refactoring CPU stride layout.`,
        requiredContractChecks: [
          'Confirm this CPU loop is hot via runtime profiling, then verify output equivalence via mousetrap::verify_equivalence().'
        ]
      };
    }
  }

  // Accelerator boundary verdict (GPU/NPU/TPU/LPU/FPGA/custom)
  const accelObj = report?.accelAnalysis || null;
  if (accelObj && accelObj.verdict && !CLEAN_VERDICTS.has(accelObj.verdict) && accelObj.verdict !== 'VERIFY_SCHEMA') {
    const unresolvedAccel = accelObj.causeConfirmed === false || accelObj.verdict === 'ACCEL_VERIFY_OVERLAP';
    return {
      kind: 'accelerator',
      target: `${accelObj.target?.name || accelObj.profileName || 'accelerator'} (${accelObj.target?.kind || 'custom'})`,
      file: report.sourceFile || null,
      line: null,
      verdict: accelObj.verdict,
      causeConfirmed: !unresolvedAccel,
      expectedMaxWallGainPct: null,
      action: accelObj.action,
      requiredContractChecks: unresolvedAccel
        ? ['Capture full device compute and DMA lanes before acting on accelerator overlap verdicts.']
        : ['Verify output numerical equivalence via verify_equivalence() and re-capture accelerator trace to confirm improvement.']
    };
  }

  return null;
}

function fmtBytes(bytes) {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

function computeCacheResidentScaleWarning(report) {
  let maxWorkingSetBytes = 0;
  let isGpu = Boolean(report?.gpuPreset?.l2CacheMB);

  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;
  if (activeRun && Array.isArray(activeRun.stages)) {
    for (const st of activeRun.stages) {
      const b = Number(st.bytesPerIter || 0);
      if (b > maxWorkingSetBytes) maxWorkingSetBytes = b;
      if (st.memoryDomain === 'device-vram' || st.diagnosis?.memoryDomain === 'device-vram') {
        isGpu = true;
      }
    }
  }

  const layouts = [
    ...(Array.isArray(report?.tensorLayouts) ? report.tensorLayouts : []),
    ...(Array.isArray(report?.pythonAnalysis?.tensorLayouts) ? report.pythonAnalysis.tensorLayouts : [])
  ];
  if (layouts.length > 0) {
    let totalTensorBytes = 0;
    for (const tl of layouts) {
      if (!Array.isArray(tl.shape) || tl.shape.length === 0) continue;
      const elems = tl.shape.reduce((a, d) => a * (Number(d) || 0), 1);
      const itemsize = Number(tl.itemsize || 4);
      totalTensorBytes += elems * itemsize;
      if (typeof tl.device === 'string' && /cuda|gpu/i.test(tl.device)) isGpu = true;
    }
    if (totalTensorBytes > maxWorkingSetBytes) maxWorkingSetBytes = totalTensorBytes;
  }

  if (maxWorkingSetBytes <= 0) return null;

  const cacheMB = (isGpu && report?.gpuPreset?.l2CacheMB) ? report.gpuPreset.l2CacheMB : 16;
  const cacheBytes = cacheMB * 1024 * 1024;
  if (maxWorkingSetBytes < 0.5 * cacheBytes) {
    return `CACHE_RESIDENT_WORKING_SET: Measured working set (${fmtBytes(maxWorkingSetBytes)}) fits inside L2/LLC cache (${cacheMB} MB); re-verify at production batch/sequence dimensions where DRAM/HBM traffic dominates.`;
  }
  return null;
}

/**
 * Compute deterministic, objective-agnostic `agentPlan` (schemaVersion 2) for any MouseTrap IR report.
 * Status values:
 *   - CONTRACT_FAILED        : Equivalence contract failed (SEMANTIC_DRIFT) — revert before further edits
 *   - VERIFY_SCHEMA          : Missing/unrecognized profiler metrics
 *   - NO_USABLE_EVIDENCE     : Empty or unpopulated report with zero analyzed workload evidence
 *   - VERIFY_CAUSE           : Hot location / uncertainty / topology unresolved (do NOT auto-edit)
 *   - ACTION_REQUIRED        : Confirmed bottleneck or hard safety block with actionable target
 *   - STATIC_CLEAN           : Static-only scan found zero defects (runtime profiling still needed)
 *   - NO_ACTIONABLE_FINDINGS : Verified runtime evidence shows no remaining ranked mechanical bottlenecks
 */
export function buildAgentPlan(report) {
  const { doNotTouch, safetyBlocks, lowRoiWarnings } = collectDoNotTouch(report);
  const planNotes = [];
  const srcHealth = report?.sourceSchemaHealth || report?.ncu?.sourceSchemaHealth || null;
  if (srcHealth === 'invalid') {
    const srcWarns = [
      ...(Array.isArray(report?.warnings) ? report.warnings : []),
      ...(Array.isArray(report?.ncu?.warnings) ? report.ncu.warnings : []),
      ...(Array.isArray(report?.uncertainty) ? report.uncertainty : []),
      ...(Array.isArray(report?.ncu?.uncertainty) ? report.ncu.uncertainty : [])
    ].filter(w => /ncu-source|--ncu-source-csv|page source|ERR_NVGPU/i.test(String(w)));
    if (srcWarns.length > 0) {
      for (const w of new Set(srcWarns)) planNotes.push(w);
    } else {
      planNotes.push('NCU --ncu-source-csv was invalid or contained profiler errors (sourceSchemaHealth="invalid"); per-line attribution is unavailable.');
    }
  }
  if (Array.isArray(report?.systemHarmony?.uncertainty) && report.systemHarmony.uncertainty.length > 0) {
    for (const u of report.systemHarmony.uncertainty) {
      if (u && !planNotes.includes(u)) planNotes.push(u);
    }
  }
  const baseFields = {
    schemaVersion: AGENT_PLAN_SCHEMA_VERSION,
    safetyBlocks,
    lowRoiWarnings,
    doNotTouch,
    ...(planNotes.length > 0 ? { notes: planNotes } : {})
  };

  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;

  // 1. Contract failure (SEMANTIC_DRIFT / CONTRACT_WEAKENED / explicit SYS_SLO_CONTRACT_VIOLATION) ALWAYS takes precedence
  const failedEqRun = runs.find(r => r?.equivalence?.pass === false);
  const diffDrift = report?.diff?.equivalence?.pass === false || report?.diff?.semanticDrift === true;
  const diffWeakened = report?.diff?.contractWeakened === true;
  if (failedEqRun || diffDrift || diffWeakened) {
    const weakenDetail = (report?.diff?.contractWeakeningReasons || []).join('; ');
    const isWeakenedOnly = diffWeakened && !failedEqRun && !diffDrift;
    const stopReason = isWeakenedOnly
      ? `Equivalence contract was weakened vs baseline (CONTRACT_WEAKENED: ${weakenDetail || 'contract parameters relaxed or check removed'}); restore the baseline contract before accepting candidate changes.`
      : (diffWeakened
          ? `Semantic equivalence contract failed AND was weakened vs baseline (SEMANTIC_DRIFT + CONTRACT_WEAKENED: ${weakenDetail || 'contract relaxed'}); revert candidate change and restore the baseline contract.`
          : `Semantic equivalence contract failed (${failedEqRun ? `run \`${failedEqRun.id}\`` : 'diff equivalence gate'}: SEMANTIC_DRIFT); revert candidate change before further tuning.`);
    const verificationSteps = isWeakenedOnly
      ? [
          'Restore the baseline `verify_equivalence()` parameters (`casesTested`, `rtol`, `atol`, `check_input_immutability`, `repeat_runs`, `unordered`) without relaxing the oracle.',
          'If an intentional contract change (e.g., fp32 -> fp16) was explicitly authorized by the user, re-capture a fresh `baseline.json` under the new contract first.'
        ]
      : [
          'Revert the last candidate edit and inspect numerical/contract/input-immutability drift in `verify_equivalence()` output.',
          ...(diffWeakened ? ['Restore the baseline `verify_equivalence()` contract parameters before re-testing.'] : [])
        ];
    return {
      ...baseFields,
      status: 'CONTRACT_FAILED',
      stopReason,
      primaryTarget: null,
      verificationSteps
    };
  }

  if (report?.systemHarmony?.status === 'SLO_CONTRACT_VIOLATED' || report?.systemHarmony?.status === 'ORDERING_CONTRACT_VIOLATED') {
    const sysViolations = report.systemHarmony.contractViolations || [];
    const isOrdering = report.systemHarmony.status === 'ORDERING_CONTRACT_VIOLATED';
    return {
      ...baseFields,
      status: 'CONTRACT_FAILED',
      stopReason: `Declared system ${isOrdering ? 'ordering' : 'SLO'} contract violated (${sysViolations.map(v => v.code).join(', ')}): ${sysViolations.map(v => v.detail).join(' | ')}`,
      primaryTarget: null,
      verificationSteps: isOrdering
        ? [
            'Enforce the declared ordering invariant with explicit synchronization (mutex, condition_variable, atomic acquire-release, SPSC ring, or reorder buffer) and re-run `mousetrap check`.',
            'Or verify the `orderingContracts[]` specification in your `mousetrap-system/1` profile.'
          ]
        : [
            'Adjust concurrency, queue capacity, or stage placement to satisfy the declared `sloContract` in your `mousetrap-system/1` profile, then re-run `mousetrap check`.',
            'Or explicitly update `sloContract` if the target SLO has changed.'
          ]
    };
  }

  // 2. Profiler schema mismatch / partial capture
  if (report?.schemaHealth && report.schemaHealth.status !== 'ok') {
    return {
      ...baseFields,
      status: 'VERIFY_SCHEMA',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        ...(report.schemaHealth.warnings || []),
        'Re-capture profiler output with full required columns/stack frames before trusting optimization verdicts.'
      ]
    };
  }

  // 2a. Accelerator trace schema invalid / zero matched events
  if (report?.accelAnalysis && (report.accelAnalysis.verdict === 'VERIFY_SCHEMA' || report.accelAnalysis.schemaHealth?.status === 'invalid')) {
    return {
      ...baseFields,
      status: 'VERIFY_SCHEMA',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        ...(report.accelAnalysis.schemaHealth?.warnings || report.accelAnalysis.findings || []),
        report.accelAnalysis.action || 'Verify accelerator trace JSON format and traceMapping regexes in the accelerator profile.'
      ]
    };
  }

  // 2a-sys. System Harmony trace/metrics schema invalid
  if (report?.systemHarmony && (report.systemHarmony.status === 'VERIFY_SCHEMA' || report.systemHarmony.schemaHealth?.status === 'invalid')) {
    return {
      ...baseFields,
      status: 'VERIFY_SCHEMA',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        ...(report.systemHarmony.schemaHealth?.warnings || []),
        'Verify system trace JSON (`traceEvents` with `X` or `B/E` timestamps) or `mousetrap-system-metrics/1` JSON and `traceMapping` regexes in your system profile.'
      ]
    };
  }

  // 2b. Standalone invalid --ncu-source-csv (no valid --ncu-csv override) must never masquerade as STATIC_CLEAN
  const hasValidNcuSummary =
    (report?.mode === 'ncu' && report?.schemaHealth?.status === 'ok') ||
    (report?.ncu?.schemaHealth?.status === 'ok');
  if (srcHealth === 'invalid' && !hasValidNcuSummary) {
    return {
      ...baseFields,
      status: 'VERIFY_SCHEMA',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        ...planNotes,
        'Re-capture Nsight Compute source metrics (`ncu --csv --page source --print-source cuda,sass`) before trusting static or per-line coalescing results.'
      ]
    };
  }

  // 3. Empty or unpopulated report with zero usable evidence
  if (!hasUsableEvidence(report)) {
    return {
      ...baseFields,
      status: 'NO_USABLE_EVIDENCE',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        'Run MouseTrap on a valid source file, runtime probe output, or profiler export (NCU/NSYS/Kineto/Scalene/py-spy/cProfile) to gather usable evidence.'
      ]
    };
  }

  // 4. Incompatible nested/overlapping runtime timers
  if (activeRun && activeRun.measurementValid === false) {
    return {
      ...baseFields,
      status: 'VERIFY_CAUSE',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        ...(activeRun.measurementWarnings || []),
        'Fix incompatible nested/overlapping stage timers or stage dependsOn contract before acting on critical-path estimates.'
      ]
    };
  }

  // 5. DEF-A1-01: Uncertain multi-thread legacy topology -> VERIFY_CAUSE (never fall through to static HOST_LOCK_OR_HEAP_CHURN)
  if (activeRun && activeRun.topologyStatus === 'uncertain') {
    return {
      ...baseFields,
      status: 'VERIFY_CAUSE',
      stopReason: null,
      primaryTarget: null,
      verificationSteps: [
        'Declare explicit run topology (`run.set_topology("serial" | "pipelined")` or `stage.depends_on(...)`) so critical-path ownership and overlap can be established.'
      ]
    };
  }

  const primaryTarget = selectPrimaryTarget(report);
  if (primaryTarget && (primaryTarget.verdict === 'PY_HOT_FUNCTION' || primaryTarget.verdict === 'GPU_VERIFY_OVERLAP' || primaryTarget.causeConfirmed === false)) {
    const singleProbe = primaryTarget.nextProbe || primaryTarget.action;
    return {
      ...baseFields,
      status: 'VERIFY_CAUSE',
      stopReason: null,
      primaryTarget: {
        ...primaryTarget,
        expectedMaxWallGainPct: null
      },
      verificationSteps: [singleProbe]
    };
  }

  if (!primaryTarget) {
    // System Harmony: tradeoffs / observations with no explicit SLO violation -> surface decisionPoints cleanly (never hard-fail)
    if (report?.systemHarmony?.status === 'DECISION_REQUIRED') {
      const decisionPoints = report.systemHarmony.decisionPoints || [];
      return {
        ...baseFields,
        status: 'VERIFY_CAUSE',
        stopReason: 'System harmony observations surfaced without violating a declared sloContract; review decisionPoints against your latency/throughput objective.',
        primaryTarget: null,
        decisionPoints,
        verificationSteps: [
          ...decisionPoints,
          'Declare explicit `sloContract` bounds in your `mousetrap-system/1` profile for automated hard gating (`exit 2`), or use `mousetrap diff` to evaluate candidate tradeoffs.'
        ]
      };
    }

    // Do NOT emit NO_ACTIONABLE_FINDINGS when coalescing width remains unverified
    const ncuKernels = report?.ncu?.kernels || (report?.mode === 'ncu' ? report.kernels : []) || [];
    const verifyCoalescingKernel = ncuKernels.find(k => k.coalescing?.status === 'verify-coalescing');
    if (verifyCoalescingKernel) {
      return {
        ...baseFields,
        status: 'VERIFY_CAUSE',
        stopReason: null,
        primaryTarget: {
          kind: 'kernel',
          target: verifyCoalescingKernel.shortName || verifyCoalescingKernel.kernelName,
          file: report.sourceFile || null,
          line: null,
          verdict: 'NCU_VERIFY_COALESCING',
          causeConfirmed: false,
          expectedMaxWallGainPct: null,
          action: 'Collect `derived__memory_l2_theoretical_sectors_global_excessive` (or attach PTX / `ncu --page source`) to verify whether L1 sectors/request reflect wide 64b/128b accesses or uncoalesced traffic.',
          requiredContractChecks: ['Do NOT rewrite kernel memory layout until measured L2 excessive sectors confirm uncoalesced traffic.']
        },
        verificationSteps: [
          'Re-capture with `ncu --csv --metrics derived__memory_l2_theoretical_sectors_global_excessive,memory_l2_theoretical_sectors_global` (or `--page source`) to resolve coalescing efficiency.'
        ]
      };
    }

    if (isStaticOnlyReport(report)) {
      return {
        ...baseFields,
        status: 'STATIC_CLEAN',
        stopReason: 'Static scan found zero actionable mechanical defects; runtime profiling is still required to evaluate live hot paths against your performance objective.',
        primaryTarget: null,
        verificationSteps: [
          'Capture a runtime profile (`mousetrap_probe`, `--profile-cpu`, `--kineto`, `ncu`, or `nsys`) to verify actual execution bottlenecks before treating the workload as optimized.'
        ]
      };
    }

    const scaleWarning = computeCacheResidentScaleWarning(report);
    return {
      ...baseFields,
      status: 'NO_ACTIONABLE_FINDINGS',
      stopReason: 'Verified runtime evidence shows no remaining ranked mechanical bottlenecks within MouseTrap heuristics; check your own latency/throughput/cost objective before stopping.',
      primaryTarget: null,
      ...(scaleWarning ? { scaleWarning } : {}),
      verificationSteps: [
        'Archive current IR JSON as baseline and guard future edits via `mousetrap check <src> --baseline baseline.json`.'
      ]
    };
  }

  const verificationSteps = [
    `Apply ONE atomic edit targeting only \`${primaryTarget.target}\` (do not touch items in safetyBlocks / doNotTouch).`,
    'Re-run benchmark with verify_equivalence() enabled.',
    'Run `mousetrap diff baseline.json candidate.json` (must exit 0 with zero SEMANTIC_DRIFT or regressions).'
  ];

  return {
    ...baseFields,
    status: 'ACTION_REQUIRED',
    stopReason: null,
    primaryTarget,
    verificationSteps
  };
}

/**
 * Evaluate deterministic `mousetrap check` exit codes:
 *   0 = clean pass
 *   1 = Python memory/pointer safety block, missing/invalid profiler schema, or incompatible measurements
 *   2 = SEMANTIC_DRIFT or baseline regression (wall-time / vectorization)
 *   3 = High-severity architectural defect budget exceeded (or critical GPU_REG_SPILL)
 */
export function evaluateCheckGate({ report, diff = null, maxArchDefects = 0, allowSafetyBlocks = false }) {
  let agentPlan = report?.agentPlan || buildAgentPlan(report);
  if (
    (diff?.contractWeakened === true || diff?.semanticDrift === true || diff?.equivalence?.pass === false) &&
    agentPlan.status !== 'CONTRACT_FAILED'
  ) {
    agentPlan = buildAgentPlan({ ...report, diff });
  }
  if (diff?.systemHarmonyDiff?.tradeoffDetected && diff.systemHarmonyDiff.decisionPoints?.length > 0) {
    const existingDp = Array.isArray(agentPlan.decisionPoints) ? agentPlan.decisionPoints : [];
    const mergedDp = [...new Set([...existingDp, ...diff.systemHarmonyDiff.decisionPoints])];
    agentPlan = { ...agentPlan, decisionPoints: mergedDp };
  }
  const reasons = [];

  // Check 1: SEMANTIC_DRIFT / CONTRACT_WEAKENED / explicit SYS_SLO_CONTRACT_VIOLATION or baseline regressions -> exit 2
  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const failedEqRun = runs.find(r => r?.equivalence?.pass === false);
  if (failedEqRun) {
    reasons.push(`SEMANTIC_DRIFT: run \`${failedEqRun.id}\` failed verify_equivalence().`);
  }
  if (diff?.equivalence?.pass === false) {
    reasons.push('SEMANTIC_DRIFT: candidate failed equivalence gate vs baseline.');
  }
  if (Array.isArray(diff?.regressions) && diff.regressions.length > 0) {
    for (const reg of diff.regressions) {
      reasons.push(
        reg.startsWith('CONTRACT_WEAKENED:') ||
        reg.startsWith('SEMANTIC_DRIFT:') ||
        reg.startsWith('SYS_SLO_CONTRACT_VIOLATION:') ||
        reg.startsWith('ORDERING_CONTRACT_VIOLATED:') ||
        reg.startsWith('SYS_DOMINATED_REGRESSION:')
          ? reg
          : `REGRESSION: ${reg}`
      );
    }
  }
  if (report?.systemHarmony?.status === 'SLO_CONTRACT_VIOLATED' || report?.systemHarmony?.status === 'ORDERING_CONTRACT_VIOLATED') {
    for (const v of (report.systemHarmony.contractViolations || [])) {
      const prefix = v.code === 'ORDERING_CONTRACT_VIOLATED' ? 'ORDERING_CONTRACT_VIOLATED' : 'SYS_SLO_CONTRACT_VIOLATION';
      const msg = `${prefix}: ${v.detail}`;
      if (!reasons.includes(msg)) reasons.push(msg);
    }
  }
  // Ignore observability-guarded findings in gate checks even when --include-sinks is passed
  const activeHostFindings = (report?.hostFindings || []).filter(f => f.pathRole !== 'observability-guarded');
  if (reasons.length > 0) {
    return {
      pass: false,
      exitCode: 2,
      reasons,
      highArchDefectCount: activeHostFindings.filter(f => f.severity === 'high' || HIGH_ARCH_VERDICTS.has(f.verdict)).length,
      criticalKernelDefectCount: (report?.kernels || []).filter(k => CRITICAL_KERNEL_VERDICTS.has(k.verdict)).length,
      agentPlan
    };
  }

  // Check 1A: Missing/invalid profiler schema, incompatible measurements, or empty/unusable evidence -> exit 1
  const incompatibleRun = runs.find(r => r?.measurementValid === false);
  const noUsableEvidence = agentPlan.status === 'NO_USABLE_EVIDENCE';
  const invalidStandaloneSourceSchema = agentPlan.status === 'VERIFY_SCHEMA' &&
    (report?.sourceSchemaHealth === 'invalid' || report?.ncu?.sourceSchemaHealth === 'invalid');
  if ((report?.schemaHealth && report.schemaHealth.status !== 'ok') || invalidStandaloneSourceSchema || incompatibleRun || noUsableEvidence) {
    if (report?.schemaHealth && report.schemaHealth.status !== 'ok') {
      reasons.push(
        `INCOMPLETE_EVIDENCE: profiler \`${report.schemaHealth.profiler || 'unknown'}\` reported schemaHealth=${report.schemaHealth.status} (missing: ${(report.schemaHealth.missingCoreFields || []).join(', ') || 'core metrics'}).`
      );
    }
    if (invalidStandaloneSourceSchema && !(report?.schemaHealth && report.schemaHealth.status !== 'ok')) {
      reasons.push(
        'INCOMPLETE_EVIDENCE: profiler `ncu-source` reported sourceSchemaHealth=invalid (standalone --ncu-source-csv failed schema validation).'
      );
    }
    if (incompatibleRun) {
      reasons.push(
        `INCOMPATIBLE_MEASUREMENT: run \`${incompatibleRun.id}\` failed timer/dependency consistency check.`
      );
    }
    if (noUsableEvidence) {
      reasons.push(
        'NO_USABLE_EVIDENCE: report contains no analyzed workload runs, kernels, profiler entries, or source findings.'
      );
    }
    return {
      pass: false,
      exitCode: 1,
      reasons,
      highArchDefectCount: activeHostFindings.filter(f => f.severity === 'high' || HIGH_ARCH_VERDICTS.has(f.verdict)).length,
      criticalKernelDefectCount: (report?.kernels || []).filter(k => CRITICAL_KERNEL_VERDICTS.has(k.verdict)).length,
      agentPlan
    };
  }

  // Check 1B: Python memory / pointer safety blocks -> exit 1 (unless explicit opt-out `allowSafetyBlocks`)
  if (!allowSafetyBlocks) {
    const pyPrios = [
      ...(report?.priorities || []),
      ...(report?.pythonAnalysis?.priorities || []),
      ...((report?.pythonSummaries || []).flatMap(ps => ps.priorities || []))
    ];
    const pyChains = [
      ...(report?.opChains || []),
      ...(report?.pythonAnalysis?.opChains || [])
    ];
    const safetyHits = [];
    for (const p of pyPrios) {
      if (PYTHON_SAFETY_BLOCK_VERDICTS.has(p.verdict)) {
        safetyHits.push(`${p.verdict}@${p.target || `${p.func || '<unknown>'}:L${p.line || 0}`}`);
      }
    }
    for (const ch of pyChains) {
      if (
        PYTHON_SAFETY_BLOCK_VERDICTS.has(ch.staticSafety) ||
        PYTHON_SAFETY_BLOCK_VERDICTS.has(ch.pattern)
      ) {
        const tag = PYTHON_SAFETY_BLOCK_VERDICTS.has(ch.pattern) ? ch.pattern : ch.staticSafety;
        safetyHits.push(`${tag}@${ch.target || ch.func}`);
      }
    }
    if (safetyHits.length > 0) {
      const uniqueHits = [...new Set(safetyHits)];
      reasons.push(
        `Python memory/pointer safety block (${uniqueHits.length}): ${uniqueHits.slice(0, 4).join(', ')}`
      );
      return {
        pass: false,
        exitCode: 1,
        reasons,
        safetyBlockCount: uniqueHits.length,
        highArchDefectCount: activeHostFindings.filter(f => f.severity === 'high' || HIGH_ARCH_VERDICTS.has(f.verdict)).length,
        criticalKernelDefectCount: (report?.kernels || []).filter(k => CRITICAL_KERNEL_VERDICTS.has(k.verdict)).length,
        agentPlan
      };
    }
  }

  // Check 2: High-severity host-device architecture defects or critical kernel register spill -> exit 3
  const highArchDefects = activeHostFindings.filter(
    f => f.severity === 'high' || HIGH_ARCH_VERDICTS.has(f.verdict)
  );
  const criticalKernels = (report?.kernels || []).filter(
    k => CRITICAL_KERNEL_VERDICTS.has(k.verdict)
  );
  const totalCriticalArch = highArchDefects.length + criticalKernels.length;
  const limit = Number.isFinite(Number(maxArchDefects)) ? Math.max(0, Number(maxArchDefects)) : 0;

  if (totalCriticalArch > limit) {
    if (highArchDefects.length > 0) {
      reasons.push(
        `High-severity architecture defects (${highArchDefects.length}) exceeded --max-arch-defects (${limit}): ` +
        highArchDefects.slice(0, 4).map(d => `${d.verdict}@${d.basename || d.file}:L${d.line}`).join(', ')
      );
    }
    if (criticalKernels.length > 0) {
      reasons.push(
        `Critical GPU kernel defects (${criticalKernels.length}): ` +
        criticalKernels.slice(0, 4).map(k => `${k.verdict}@${k.shortName || k.kernelName}`).join(', ')
      );
    }
    return {
      pass: false,
      exitCode: 3,
      reasons,
      highArchDefectCount: highArchDefects.length,
      criticalKernelDefectCount: criticalKernels.length,
      agentPlan
    };
  }

  return {
    pass: true,
    exitCode: 0,
    reasons: [],
    highArchDefectCount: highArchDefects.length,
    criticalKernelDefectCount: criticalKernels.length,
    agentPlan
  };
}
