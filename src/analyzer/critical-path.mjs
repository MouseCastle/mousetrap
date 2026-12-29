/**
 * mousetrap · Pipeline Critical-Path, Sync Overhead & Amdahl Priority Engine
 * Combines per-thread computeUs, waitUs, and overall wallUs to separate:
 *   - True critical-path stages (high Wall ROI)
 *   - Inter-thread queue/mutex handoff overhead (Wall - maxThreadCompute)
 *   - Idle/waiting threads (0% Wall ROI if optimized first -> wasted-effort guard)
 */
import { classifyStage, DEFAULT_PEAK_BW_GBS, DEFAULT_CEILINGS } from './roofline.mjs';

function normalizeTopology(raw) {
  const s = String(raw || '').trim().toLowerCase();
  if (!s || s === 'auto' || s === 'unknown') return null;
  if (s === 'serial' || s === 'serial-chain' || s === 'sequential') return 'serial-chain';
  if (s === 'parallel' || s === 'pipelined' || s === 'parallel-pipeline' || s === 'overlapped') return 'parallel-pipeline';
  if (s === 'dag' || s === 'dependency-dag') return 'dag';
  return null;
}

function normalizeDependsOn(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) return raw.map(x => String(x || '').trim()).filter(Boolean);
  const s = String(raw).trim();
  return s ? [s] : [];
}

/**
 * Compute exact longest-path critical path and per-stage slack over a stage dependency DAG.
 * Returns { valid, error, criticalPathUs, stageInfo: Map<id, { ef, lf, slackUs, isCritical, altMarginUs }> }.
 */
function solveStageDag(stages, explicitSerialChain = false) {
  const byId = new Map();
  const order = [];
  for (let i = 0; i < stages.length; i++) {
    const st = stages[i];
    const id = st.id || `stage_${i}`;
    if (byId.has(id)) {
      return { valid: false, error: `Duplicate stage id \`${id}\` in dependency graph.` };
    }
    const deps = explicitSerialChain
      ? (i > 0 ? [stages[i - 1].id || `stage_${i - 1}`] : [])
      : normalizeDependsOn(st.dependsOn);
    byId.set(id, { id, us: Math.max(0, Number(st.us || 0)), deps, succs: [] });
    order.push(id);
  }

  for (const node of byId.values()) {
    for (const d of node.deps) {
      if (!byId.has(d)) {
        return { valid: false, error: `Stage \`${node.id}\` dependsOn unknown stage \`${d}\`.` };
      }
      byId.get(d).succs.push(node.id);
    }
  }

  // Kahn topological sort (detects cycles)
  const indeg = new Map();
  for (const node of byId.values()) indeg.set(node.id, node.deps.length);
  const queue = order.filter(id => indeg.get(id) === 0);
  const topo = [];
  while (queue.length > 0) {
    const u = queue.shift();
    topo.push(u);
    for (const v of byId.get(u).succs) {
      const next = indeg.get(v) - 1;
      indeg.set(v, next);
      if (next === 0) queue.push(v);
    }
  }
  if (topo.length !== byId.size) {
    return { valid: false, error: 'Cycle detected in stage dependsOn graph.' };
  }

  // Forward pass: earliest start (es) / earliest finish (ef)
  const es = new Map();
  const ef = new Map();
  let criticalPathUs = 0;
  for (const id of topo) {
    const node = byId.get(id);
    let maxPredEf = 0;
    for (const d of node.deps) {
      if (ef.get(d) > maxPredEf) maxPredEf = ef.get(d);
    }
    es.set(id, maxPredEf);
    const fin = maxPredEf + node.us;
    ef.set(id, fin);
    if (fin > criticalPathUs) criticalPathUs = fin;
  }

  // Backward pass: latest finish (lf) / latest start (ls)
  const lf = new Map();
  const ls = new Map();
  for (let i = topo.length - 1; i >= 0; i--) {
    const id = topo[i];
    const node = byId.get(id);
    let minSuccLs = criticalPathUs;
    if (node.succs.length > 0) {
      minSuccLs = Infinity;
      for (const s of node.succs) {
        if (ls.get(s) < minSuccLs) minSuccLs = ls.get(s);
      }
    }
    lf.set(id, minSuccLs);
    ls.set(id, minSuccLs - node.us);
  }

  // Compute exact conditional wall-latency saving if a single stage is halved by re-running longest-path
  const stageInfo = new Map();
  for (const id of topo) {
    const node = byId.get(id);
    const slackUs = Math.max(0, lf.get(id) - ef.get(id));
    const isCritical = slackUs <= 1e-6 && node.us > 0;
    let halvedCriticalPathUs = criticalPathUs;
    if (isCritical) {
      const efAlt = new Map();
      let maxAlt = 0;
      for (const cid of topo) {
        const cn = byId.get(cid);
        let mp = 0;
        for (const d of cn.deps) {
          if (efAlt.get(d) > mp) mp = efAlt.get(d);
        }
        const dur = cid === id ? cn.us * 0.5 : cn.us;
        const fin = mp + dur;
        efAlt.set(cid, fin);
        if (fin > maxAlt) maxAlt = fin;
      }
      halvedCriticalPathUs = maxAlt;
    }
    const effectiveCutUs = Math.max(0, criticalPathUs - halvedCriticalPathUs);
    stageInfo.set(id, {
      es: es.get(id),
      ef: ef.get(id),
      ls: ls.get(id),
      lf: lf.get(id),
      slackUs: +slackUs.toFixed(2),
      isCritical,
      effectiveCutUs: +effectiveCutUs.toFixed(3)
    });
  }

  return { valid: true, criticalPathUs: +criticalPathUs.toFixed(2), stageInfo };
}

export function analyzeRun({
  run, fnFactsMap, structsMap,
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  domainCeilings = DEFAULT_CEILINGS,
  gpuPreset = null
}) {
  const stages = run.stages || [];
  const wallUs = Number(run.wallUs ?? run.totalUs ?? 0);

  // 1. Aggregate computeUs and waitUs per thread
  const threadMap = new Map();
  for (const st of stages) {
    const tName = st.thread || 'T1';
    if (!threadMap.has(tName)) {
      threadMap.set(tName, { thread: tName, computeUs: 0, waitUs: 0, hasWait: false, stageIds: [] });
    }
    const t = threadMap.get(tName);
    t.computeUs += Number(st.us || 0);
    if (st.waitUs != null) {
      t.waitUs += Number(st.waitUs);
      t.hasWait = true;
    }
    t.stageIds.push(st.id);
  }

  const threads = [...threadMap.values()].map(t => {
    const activeTotal = t.hasWait ? (t.computeUs + t.waitUs) : Math.max(wallUs, t.computeUs);
    const utilizationPct = activeTotal > 0 ? +((t.computeUs / activeTotal) * 100).toFixed(1) : 100;
    return {
      ...t,
      computeUs: +t.computeUs.toFixed(2),
      waitUs: t.hasWait ? +t.waitUs.toFixed(2) : null,
      utilizationPct
    };
  }).sort((a, b) => b.computeUs - a.computeUs);

  const critical = threads[0] || { thread: 'T1', computeUs: wallUs, waitUs: 0 };
  const second = threads[1] || null;
  const isMultiThread = threads.length > 1;
  const totalComputeUs = +stages.reduce((acc, s) => acc + Number(s.us || 0), 0).toFixed(2);
  const totalPipelineBytes = stages.reduce((acc, s) => acc + Number(s.bytesPerIter || 0), 0);

  const explicitTopology = normalizeTopology(run.topology || run.executionModel);
  const hasExplicitDeps = stages.some(s => normalizeDependsOn(s.dependsOn).length > 0);
  const measurementWarnings = [];
  const uncertainty = [];

  // Reject incompatible nested/overlapping single-thread measurements (single thread compute > wallUs)
  let measurementValid = true;
  if (wallUs > 0) {
    for (const t of threads) {
      if (t.computeUs > wallUs * 1.05) {
        measurementValid = false;
        const w = `Incompatible measurement on thread \`${t.thread}\`: summed stage compute (${t.computeUs} us) exceeds iteration wallUs (${wallUs} us) — check for nested/overlapping work_scope timers or mismatched measure_iters.`;
        measurementWarnings.push(w);
        uncertainty.push(w);
      }
    }
  }

  // Determine execution topology model honestly:
  //   - 'serial-chain': explicit serial-chain contract
  //   - 'dag': explicit stage dependsOn graph (supports fan-in and serial chains)
  //   - 'parallel-pipeline': explicit parallel/pipelined contract OR legacy multi-thread where sum(compute) > wallUs proves overlap
  //   - 'single-thread': 1 thread
  //   - 'uncertain-legacy': multi-thread with NO topology/dependsOn and sum(compute) <= wallUs (cannot prove overlap vs serial!)
  //   - 'incompatible': measurement or dependency graph contradiction
  let topology = 'single-thread';
  let topologyStatus = 'confirmed';
  let dagResult = null;

  if (explicitTopology === 'serial-chain' || hasExplicitDeps) {
    dagResult = solveStageDag(stages, explicitTopology === 'serial-chain' && !hasExplicitDeps);
    if (!dagResult.valid) {
      measurementValid = false;
      topology = 'incompatible';
      topologyStatus = 'incompatible';
      measurementWarnings.push(dagResult.error);
      uncertainty.push(dagResult.error);
    } else if (wallUs > 0 && dagResult.criticalPathUs > wallUs * 1.05) {
      measurementValid = false;
      topology = 'incompatible';
      topologyStatus = 'incompatible';
      const w = `Incompatible serial/DAG measurement: mandatory critical-path stages sum to ${dagResult.criticalPathUs} us > wallUs (${wallUs} us) — stages overlapped or scopes were nested.`;
      measurementWarnings.push(w);
      uncertainty.push(w);
    } else {
      topology = hasExplicitDeps ? 'dag' : 'serial-chain';
    }
  } else if (!isMultiThread) {
    topology = 'single-thread';
  } else if (explicitTopology === 'parallel-pipeline') {
    topology = 'parallel-pipeline';
  } else if (wallUs > 0 && totalComputeUs > wallUs * 1.05) {
    // Physically impossible for stages to be purely serial because sum(computeUs) > wallUs -> overlap proven!
    topology = 'parallel-pipeline';
    topologyStatus = 'inferred-overlap';
  } else {
    topology = 'uncertain-legacy';
    topologyStatus = 'uncertain';
    uncertainty.push(
      `Multi-thread run (${threads.length} threads, total compute ${totalComputeUs} us <= wall ${wallUs} us) has no explicit topology/dependsOn metadata; thread totals alone cannot distinguish a serial handoff from an overlapped pipeline. Suppressed NON_CRITICAL_IDLE / doNotTouch and lock-free SYNC_OVERHEAD claims — declare run.set_topology("serial" | "pipelined") or stage.depends_on(...) to resolve.`
    );
  }

  if (!measurementValid) {
    topologyStatus = 'incompatible';
  }

  const isOverlapConfirmed = measurementValid && topology === 'parallel-pipeline';
  const isDagOrSerial = measurementValid && (topology === 'serial-chain' || topology === 'dag');

  const aggregateBwGBs = (isOverlapConfirmed && totalPipelineBytes > 0 && wallUs > 0)
    ? +(totalPipelineBytes / (wallUs * 1000)).toFixed(2)
    : null;

  // Separate proven pipeline sync overhead from unattributed latency time!
  const syncOverheadUs = isOverlapConfirmed ? +Math.max(0, wallUs - critical.computeUs).toFixed(2) : 0;
  const syncOverheadPct = (isOverlapConfirmed && wallUs > 0) ? +((syncOverheadUs / wallUs) * 100).toFixed(1) : 0;

  let unattributedOverheadUs = 0;
  let unattributedOverheadPct = 0;
  let legacySyncEstimateUs = null;
  if (isDagOrSerial) {
    unattributedOverheadUs = +Math.max(0, wallUs - dagResult.criticalPathUs).toFixed(2);
    unattributedOverheadPct = wallUs > 0 ? +((unattributedOverheadUs / wallUs) * 100).toFixed(1) : 0;
  } else if (topology === 'uncertain-legacy') {
    unattributedOverheadUs = +Math.max(0, wallUs - totalComputeUs).toFixed(2);
    unattributedOverheadPct = wallUs > 0 ? +((unattributedOverheadUs / wallUs) * 100).toFixed(1) : 0;
    legacySyncEstimateUs = +Math.max(0, wallUs - critical.computeUs).toFixed(2);
  }

  // Channel diagnostics (mutex / false-sharing from included structs)
  const uniqueChannels = [...new Set(run.channels || [])];
  const channelFacts = uniqueChannels.map(chName => {
    const st = structsMap.get(chName);
    if (!st) return { id: chName, found: false };
    return {
      id: chName,
      found: true,
      sourceFile: st.sourceFile,
      lines: st.lines,
      totalSize: st.totalSize,
      hasMutex: st.hasMutex,
      hasCv: st.hasCv,
      sameCacheLineAtomics: st.sameCacheLineAtomics,
      atomicGap: st.atomicGap,
      kind: st.hasMutex ? 'mutex-cv-queue' : (st.sameCacheLineAtomics ? 'false-sharing-ring' : 'lockfree-aligned-ring')
    };
  });

  // 2. Classify each stage + compute Amdahl ceiling
  const enrichedStages = stages.map(st => {
    const tInfo = threadMap.get(st.thread || 'T1');
    const dagNode = isDagOrSerial ? dagResult.stageInfo.get(st.id) : null;

    let isCrit;
    let allowNonCriticalIdle;
    let stageSlackUs = null;

    if (!measurementValid || topology === 'uncertain-legacy') {
      // Never mark stages as NON_CRITICAL_IDLE / doNotTouch when topology or measurements are unresolved
      isCrit = true;
      allowNonCriticalIdle = false;
    } else if (isDagOrSerial && dagNode) {
      isCrit = dagNode.isCritical;
      stageSlackUs = dagNode.slackUs;
      allowNonCriticalIdle = !dagNode.isCritical && dagNode.slackUs > 0.15 * dagResult.criticalPathUs;
    } else {
      isCrit = (st.thread || 'T1') === critical.thread;
      allowNonCriticalIdle = isOverlapConfirmed;
    }

    const facts = fnFactsMap.get(st.id) || { fnName: st.id, found: false };
    const diag = classifyStage({
      stage: st,
      facts,
      isCriticalThread: isCrit,
      allowNonCriticalIdle,
      threadComputeUs: isDagOrSerial && dagNode && !dagNode.isCritical ? Number(st.us || 0) : tInfo.computeUs,
      threadWaitUs: tInfo.hasWait ? tInfo.waitUs : null,
      criticalThreadComputeUs: isDagOrSerial ? dagResult.criticalPathUs : critical.computeUs,
      criticalThreadName: isDagOrSerial ? 'critical-path' : critical.thread,
      aggregateBwGBs,
      totalPipelineBytes,
      peakBwGBs,
      domainCeilings,
      gpuPreset,
      runWorkItems: run.workItems ?? null
    });

    // Conditional wall-saving estimate if this stage's compute were cut by 50%:
    let maxWallSavingIfHalvedPct = 0;
    let nextBottleneckIfHalved = null;
    if (measurementValid && wallUs > 0) {
      if (isDagOrSerial && dagNode) {
        if (dagNode.isCritical) {
          maxWallSavingIfHalvedPct = +((dagNode.effectiveCutUs / wallUs) * 100).toFixed(1);
          const rawCut = Number(st.us || 0) * 0.5;
          if (dagNode.effectiveCutUs + 0.01 < rawCut) {
            nextBottleneckIfHalved = 'parallel DAG branch';
          }
        }
      } else if (topology === 'uncertain-legacy') {
        // Conditional serial upper bound when topology is unverified; do not assert 0% saving for secondary threads
        maxWallSavingIfHalvedPct = +(((Number(st.us || 0) * 0.5) / wallUs) * 100).toFixed(1);
        nextBottleneckIfHalved = 'uncertain topology (verify overlap)';
      } else if (isCrit) {
        const rawCut = Number(st.us || 0) * 0.5;
        const gapToSecond = (isOverlapConfirmed && second) ? Math.max(0, critical.computeUs - second.computeUs) : rawCut;
        const effectiveCut = Math.min(rawCut, gapToSecond);
        maxWallSavingIfHalvedPct = +((effectiveCut / wallUs) * 100).toFixed(1);
        if (isOverlapConfirmed && second && rawCut >= gapToSecond) {
          nextBottleneckIfHalved = `${second.thread} (${second.computeUs.toFixed(1)} us)`;
        }
      }
    }

    return {
      id: st.id,
      role: st.role || st.id,
      thread: st.thread || 'T1',
      us: +Number(st.us || 0).toFixed(2),
      pctOfCompute: totalComputeUs > 0 ? +((Number(st.us || 0) / totalComputeUs) * 100).toFixed(1) : 0,
      waitUs: st.waitUs != null ? +Number(st.waitUs).toFixed(2) : null,
      bytesPerIter: st.bytesPerIter != null ? Number(st.bytesPerIter) : null,
      ...(st.gpuLaunches != null ? { gpuLaunches: Number(st.gpuLaunches) } : {}),
      ...(st.launchCount != null ? { launchCount: Number(st.launchCount) } : {}),
      ...(normalizeDependsOn(st.dependsOn).length > 0 ? { dependsOn: normalizeDependsOn(st.dependsOn) } : {}),
      ...(stageSlackUs != null ? { slackUs: stageSlackUs } : {}),
      channelOut: st.channelOut || null,
      isCriticalThread: isCrit,
      facts,
      diagnosis: {
        ...diag,
        maxWallSavingIfHalvedPct,
        nextBottleneckIfHalved
      }
    };
  });

  // 3. Build ranked priority recommendations
  const priorities = [];
  if (measurementValid) {
    for (const st of enrichedStages) {
      if (!st.diagnosis.wastedEffort && st.diagnosis.verdict !== 'MINOR_STAGE') {
        priorities.push({
          target: `${st.role} (${st.id})`,
          thread: st.thread,
          verdict: st.diagnosis.verdict,
          severity: st.diagnosis.severity,
          costUs: st.us,
          maxWallSavingIfHalvedPct: st.diagnosis.maxWallSavingIfHalvedPct,
          nextBottleneckIfHalved: st.diagnosis.nextBottleneckIfHalved,
          evidence: st.diagnosis.summary,
          action: st.diagnosis.action
        });
      }
    }
    if (isOverlapConfirmed && isMultiThread && syncOverheadPct >= 15.0) {
      const mutexCh = channelFacts.find(c => c.hasMutex);
      priorities.push({
        target: `Pipeline Sync / Queue Handoff (${uniqueChannels.join(', ') || 'threads'})`,
        thread: 'ALL',
        verdict: 'SYNC_OVERHEAD',
        severity: syncOverheadPct >= 30 ? 'high' : 'medium',
        costUs: syncOverheadUs,
        maxWallSavingIfHalvedPct: +((syncOverheadUs * 0.5 / wallUs) * 100).toFixed(1),
        nextBottleneckIfHalved: null,
        evidence: `Wall (${wallUs.toFixed(2)} us) - ${critical.thread} compute (${critical.computeUs.toFixed(2)} us) = ${syncOverheadUs.toFixed(2)} us (${syncOverheadPct}% of wall)${mutexCh ? ` across ${mutexCh.id} (std::mutex + cv)` : ''}`,
        action: `Batch multiple frames/lines per queue push or replace mutex+cv queue with lock-free SPSC ring.`
      });
    }
  }

  priorities.sort((a, b) => b.maxWallSavingIfHalvedPct - a.maxWallSavingIfHalvedPct || b.costUs - a.costUs);

  const wastedEffortWarnings = enrichedStages
    .filter(st => st.diagnosis.wastedEffort)
    .map(st => ({
      target: `${st.role} (${st.id})`,
      thread: st.thread,
      computeUs: st.us,
      waitUs: st.waitUs,
      reason: st.diagnosis.action
    }));

  const isLatencyOnly = topology === 'serial-chain' || topology === 'dag';

  return {
    id: run.id,
    pass: run.pass !== false,
    warmupIters: run.warmupIters ?? null,
    measureIters: run.measureIters ?? null,
    ...(run.gpuLaunches != null ? { gpuLaunches: Number(run.gpuLaunches) } : {}),
    ...(run.launchCount != null ? { launchCount: Number(run.launchCount) } : {}),
    topology,
    topologyStatus,
    measurementValid,
    wallUs: +wallUs.toFixed(2),
    // Do not silently convert serial-chain, uncertain-legacy, or incompatible latency into pipelined throughput
    fpsCeiling: (!isLatencyOnly && topologyStatus !== 'uncertain' && measurementValid && wallUs > 0) ? Math.round(1e6 / wallUs) : null,
    totalComputeUs,
    criticalThread: isDagOrSerial ? 'serial-chain' : critical.thread,
    criticalThreadComputeUs: isDagOrSerial ? dagResult.criticalPathUs : critical.computeUs,
    syncOverheadUs,
    syncOverheadPct,
    unattributedOverheadUs,
    unattributedOverheadPct,
    ...(legacySyncEstimateUs != null ? { legacySyncEstimateUs } : {}),
    ...(measurementWarnings.length > 0 ? { measurementWarnings } : {}),
    ...(uncertainty.length > 0 ? { uncertainty } : {}),
    threads,
    channels: channelFacts,
    stages: enrichedStages,
    priorities,
    wastedEffortWarnings,
    ...(run.equivalence ? { equivalence: run.equivalence } : {})
  };
}

/**
 * Mechanical A/B Diff between two analyzed runs (base vs head).
 * Detects wall speedup, verdict shift (e.g. SIMD_BLOCKED -> MEMORY_BW_BOUND),
 * and compiler vectorization regressions (C5001 -> C5002)!
 */
export function diffRuns(baseRun, headRun) {
  const baseWallUs = Number(baseRun?.wallUs || 0);
  const headWallUs = Number(headRun?.wallUs || 0);
  const wallDeltaUs = +(headWallUs - baseWallUs).toFixed(2);
  const speedup = headWallUs > 0 && baseWallUs > 0 ? +(baseWallUs / headWallUs).toFixed(2) : null;

  const baseStages = Array.isArray(baseRun?.stages) ? baseRun.stages : [];
  const headStages = Array.isArray(headRun?.stages) ? headRun.stages : [];
  const baseByRole = new Map(baseStages.map(s => [s.role, s]));
  const baseById = new Map(baseStages.map(s => [s.id, s]));
  const regressions = [];
  const improvements = [];
  const stageDiffs = [];

  const baseWi = Number(baseRun?.workItems || 0);
  const headWi = Number(headRun?.workItems || 0);
  const comparableWorkItems = (baseWi === 0 && headWi === 0) ||
    (baseWi > 0 && headWi > 0 && Math.abs(headWi - baseWi) / Math.max(baseWi, headWi) <= 0.05);
  let stageFlaggedFusionRegression = false;

  for (let i = 0; i < headStages.length; i++) {
    const hs = headStages[i];
    const bs = baseById.get(hs.id) || baseByRole.get(hs.role) || baseStages[i];
    if (!bs) continue;

    const deltaUs = +(Number(hs.us || 0) - Number(bs.us || 0)).toFixed(2);
    const ratio = Number(hs.us || 0) > 0 && Number(bs.us || 0) > 0 ? +(Number(bs.us) / Number(hs.us)).toFixed(2) : null;
    const vecShift = `${bs.facts?.vecRemark?.tag || (bs.facts?.vectorized ? 'AVX2' : 'scalar')} -> ${hs.facts?.vecRemark?.tag || (hs.facts?.vectorized ? 'AVX2' : 'scalar')}`;
    const verdictShift = `${bs.diagnosis?.verdict || '-'} -> ${hs.diagnosis?.verdict || '-'}`;

    if (bs.facts?.vectorized && !hs.facts?.vectorized) {
      regressions.push(`Vectorization regression in ${hs.id}: ${vecShift}`);
    } else if (!bs.facts?.vectorized && hs.facts?.vectorized) {
      improvements.push(`Vectorization unlocked in ${hs.id}: ${vecShift} (${bs.us} -> ${hs.us} us, ${ratio}x)`);
    }

    if (comparableWorkItems) {
      const baseLaunches = Number(bs.gpuLaunches ?? bs.launchCount ?? 0);
      const headLaunches = Number(hs.gpuLaunches ?? hs.launchCount ?? 0);
      if (
        baseLaunches > 0 &&
        headLaunches >= baseLaunches * 1.5 &&
        (headLaunches - baseLaunches) >= 10 &&
        Number(hs.us || 0) > Number(bs.us || 0) * 1.03
      ) {
        const pct = Math.round(((headLaunches - baseLaunches) / baseLaunches) * 100);
        regressions.push(
          `SILENT_FUSION_REGRESSION in ${hs.id}: GPU kernel launches increased ${baseLaunches} -> ${headLaunches} (+${pct}%) with ${bs.us} -> ${hs.us} us — check for allocator/view byte-range overlap or fusion-guard bailout.`
        );
        stageFlaggedFusionRegression = true;
      }
    }

    stageDiffs.push({
      role: hs.role,
      baseId: bs.id,
      headId: hs.id,
      baseUs: bs.us,
      headUs: hs.us,
      deltaUs,
      ratio,
      baseWaitUs: bs.waitUs,
      headWaitUs: hs.waitUs,
      vecShift,
      verdictShift
    });
  }

  if (comparableWorkItems && !stageFlaggedFusionRegression) {
    const baseRunLaunches = Number(baseRun?.gpuLaunches ?? baseRun?.launchCount ?? 0);
    const headRunLaunches = Number(headRun?.gpuLaunches ?? headRun?.launchCount ?? 0);
    if (
      baseRunLaunches > 0 &&
      headRunLaunches >= baseRunLaunches * 1.5 &&
      (headRunLaunches - baseRunLaunches) >= 10 &&
      headWallUs > baseWallUs * 1.03
    ) {
      const pct = Math.round(((headRunLaunches - baseRunLaunches) / baseRunLaunches) * 100);
      regressions.push(
        `SILENT_FUSION_REGRESSION in ${headRun?.id || 'run'}: GPU kernel launches increased ${baseRunLaunches} -> ${headRunLaunches} (+${pct}%) with ${baseWallUs} -> ${headWallUs} us — check for allocator/view byte-range overlap or fusion-guard bailout.`
      );
    }
  }

  const baseTop = (baseRun?.priorities || [])[0];
  const headTop = (headRun?.priorities || [])[0];

  let pythonMetricDiff = null;
  if (baseRun?.pythonMetrics || headRun?.pythonMetrics) {
    const bm = baseRun?.pythonMetrics || {};
    const hm = headRun?.pythonMetrics || {};
    const mkPair = (b, h) => (b != null || h != null)
      ? { base: b ?? null, head: h ?? null, delta: (b != null && h != null) ? +(h - b).toFixed(2) : null }
      : null;
    pythonMetricDiff = {
      ...(mkPair(bm.totalSyncUs, hm.totalSyncUs) ? { totalSyncUs: mkPair(bm.totalSyncUs, hm.totalSyncUs) } : {}),
      ...(mkPair(bm.syncCalls, hm.syncCalls) ? { syncCalls: mkPair(bm.syncCalls, hm.syncCalls) } : {}),
      ...(mkPair(bm.totalAtenCopyUs, hm.totalAtenCopyUs) ? { totalAtenCopyUs: mkPair(bm.totalAtenCopyUs, hm.totalAtenCopyUs) } : {}),
      ...(mkPair(bm.kernelInstances, hm.kernelInstances) ? { kernelInstances: mkPair(bm.kernelInstances, hm.kernelInstances) } : {}),
      ...(mkPair(bm.gpuBusyUs, hm.gpuBusyUs) ? { gpuBusyUs: mkPair(bm.gpuBusyUs, hm.gpuBusyUs) } : {}),
      verdictShift: `${bm.verdict || baseTop?.verdict || '-'} -> ${hm.verdict || headTop?.verdict || '-'}`,
      agentPlanStatusShift: `${bm.agentPlanStatus || '-'} -> ${hm.agentPlanStatus || '-'}`
    };
  }

  let semanticDrift = false;
  let contractWeakened = false;
  const contractWeakeningReasons = [];
  const baseEq = baseRun?.equivalence || null;
  const eq = headRun?.equivalence || null;

  if (baseEq) {
    if (!eq) {
      contractWeakened = true;
      contractWeakeningReasons.push(
        `equivalence check removed (base had casesTested=${baseEq.casesTested ?? '?'})`
      );
    } else {
      if (typeof baseEq.casesTested === 'number' && typeof eq.casesTested === 'number' && eq.casesTested < baseEq.casesTested) {
        contractWeakened = true;
        contractWeakeningReasons.push(`casesTested ${baseEq.casesTested} -> ${eq.casesTested}`);
      }
      if (
        typeof baseEq.rtol === 'number' && Number.isFinite(baseEq.rtol) &&
        eq.rtol != null &&
        (typeof eq.rtol !== 'number' || !Number.isFinite(eq.rtol) || eq.rtol > baseEq.rtol)
      ) {
        contractWeakened = true;
        contractWeakeningReasons.push(`rtol ${baseEq.rtol} -> ${eq.rtol}`);
      }
      if (
        typeof baseEq.atol === 'number' && Number.isFinite(baseEq.atol) &&
        eq.atol != null &&
        (typeof eq.atol !== 'number' || !Number.isFinite(eq.atol) || eq.atol > baseEq.atol)
      ) {
        contractWeakened = true;
        contractWeakeningReasons.push(`atol ${baseEq.atol} -> ${eq.atol}`);
      }
      if (baseEq.inputImmutabilityChecked === true && eq.inputImmutabilityChecked === false) {
        contractWeakened = true;
        contractWeakeningReasons.push('inputImmutabilityChecked true -> false');
      }
      if (typeof baseEq.repeatRuns === 'number' && typeof eq.repeatRuns === 'number' && eq.repeatRuns < baseEq.repeatRuns) {
        contractWeakened = true;
        contractWeakeningReasons.push(`repeatRuns ${baseEq.repeatRuns} -> ${eq.repeatRuns}`);
      }
      if (baseEq.unordered === false && eq.unordered === true) {
        contractWeakened = true;
        contractWeakeningReasons.push('unordered false -> true');
      }
    }
  }

  if (contractWeakened) {
    regressions.push(`CONTRACT_WEAKENED: Equivalence contract weakened vs baseline (${contractWeakeningReasons.join('; ')})`);
  }

  if (eq && eq.pass === false) {
    semanticDrift = true;
    const summary = (eq.violations || []).slice(0, 3)
      .map(v => `${v.code}@case#${v.caseIndex}: ${v.detail}`)
      .join(' | ');
    regressions.push(`SEMANTIC_DRIFT: Equivalence gate FAILED (${eq.casesPassed}/${eq.casesTested} cases) — ${summary}`);
  } else if (headRun?.pass === false) {
    semanticDrift = true;
    regressions.push(`SEMANTIC_DRIFT: Candidate run "${headRun?.id || 'head'}" failed functional/equivalence check (pass=false).`);
  } else if (eq && eq.pass === true && !contractWeakened) {
    improvements.push(
      `Equivalence gate PASSED (${eq.casesPassed}/${eq.casesTested} cases, maxAbsDiff=${eq.maxAbsDiff}, inputImmutability=${eq.inputImmutabilityChecked ? 'OK' : 'skipped'})`
    );
  }

  const baseVerdict = baseTop?.verdict || baseRun?.verdict || '-';
  const headVerdict = headTop?.verdict || headRun?.verdict || '-';

  return {
    baseId: baseRun?.id || baseRun?.name || 'baseline',
    headId: headRun?.id || headRun?.name || 'candidate',
    baseWallUs,
    headWallUs,
    wallDeltaUs,
    speedup,
    semanticDrift,
    contractWeakened,
    ...(contractWeakeningReasons.length > 0 ? { contractWeakeningReasons } : {}),
    ...(eq ? { equivalence: eq } : {}),
    ...(pythonMetricDiff ? { pythonMetricDiff } : {}),
    bottleneckShift: `${baseTop?.target || 'none'} [${baseVerdict}] -> ${headTop?.target || 'none'} [${headVerdict}]`,
    regressions,
    improvements,
    stageDiffs
  };
}
