/**
 * mousetrap · Pipeline Critical-Path, Sync Overhead & Amdahl Priority Engine
 * Combines per-thread computeUs, waitUs, and overall wallUs to separate:
 *   - True critical-path stages (high Wall ROI)
 *   - Inter-thread queue/mutex handoff overhead (Wall - maxThreadCompute)
 *   - Idle/waiting threads (0% Wall ROI if optimized first -> wasted-effort guard)
 */
import { classifyStage, DEFAULT_PEAK_BW_GBS, DEFAULT_CEILINGS } from './roofline.mjs';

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
  // Sync / Queue handoff overhead = wallUs - critical.computeUs (only meaningful for multi-thread pipelines)
  const isMultiThread = threads.length > 1;
  const totalComputeUs = +stages.reduce((acc, s) => acc + Number(s.us || 0), 0).toFixed(2);
  const totalPipelineBytes = stages.reduce((acc, s) => acc + Number(s.bytesPerIter || 0), 0);
  const aggregateBwGBs = (isMultiThread && totalPipelineBytes > 0 && wallUs > 0)
    ? +(totalPipelineBytes / (wallUs * 1000)).toFixed(2)
    : null;
  const syncOverheadUs = isMultiThread ? +Math.max(0, wallUs - critical.computeUs).toFixed(2) : 0;
  const syncOverheadPct = (isMultiThread && wallUs > 0) ? +((syncOverheadUs / wallUs) * 100).toFixed(1) : 0;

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
    const isCrit = (st.thread || 'T1') === critical.thread;
    const facts = fnFactsMap.get(st.id) || { fnName: st.id, found: false };
    const diag = classifyStage({
      stage: st,
      facts,
      isCriticalThread: isCrit,
      threadComputeUs: tInfo.computeUs,
      threadWaitUs: tInfo.hasWait ? tInfo.waitUs : null,
      criticalThreadComputeUs: critical.computeUs,
      criticalThreadName: critical.thread,
      aggregateBwGBs,
      totalPipelineBytes,
      peakBwGBs,
      domainCeilings,
      gpuPreset,
      runWorkItems: run.workItems ?? null
    });

    // Amdahl wall-saving estimate if this stage's compute were cut by 50%:
    // Capped by gap to 2nd thread (after which 2nd thread becomes the new bottleneck!)
    let maxWallSavingIfHalvedPct = 0;
    let nextBottleneckIfHalved = null;
    if (isCrit && wallUs > 0) {
      const rawCut = Number(st.us || 0) * 0.5;
      const gapToSecond = second ? Math.max(0, critical.computeUs - second.computeUs) : rawCut;
      const effectiveCut = Math.min(rawCut, gapToSecond);
      maxWallSavingIfHalvedPct = +((effectiveCut / wallUs) * 100).toFixed(1);
      if (second && rawCut >= gapToSecond) {
        nextBottleneckIfHalved = `${second.thread} (${second.computeUs.toFixed(1)} us)`;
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

  // 3. Build ranked priority recommendations (critical stages + sync overhead if >= 18% of wall)
  const priorities = [];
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
  if (isMultiThread && syncOverheadPct >= 15.0) {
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

  return {
    id: run.id,
    pass: run.pass !== false,
    warmupIters: run.warmupIters ?? null,
    measureIters: run.measureIters ?? null,
    ...(run.gpuLaunches != null ? { gpuLaunches: Number(run.gpuLaunches) } : {}),
    ...(run.launchCount != null ? { launchCount: Number(run.launchCount) } : {}),
    wallUs: +wallUs.toFixed(2),
    fpsCeiling: wallUs > 0 ? Math.round(1e6 / wallUs) : null,
    totalComputeUs,
    criticalThread: critical.thread,
    criticalThreadComputeUs: critical.computeUs,
    syncOverheadUs,
    syncOverheadPct,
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
  const wallDeltaUs = +(headRun.wallUs - baseRun.wallUs).toFixed(2);
  const speedup = headRun.wallUs > 0 ? +(baseRun.wallUs / headRun.wallUs).toFixed(2) : null;

  const baseByRole = new Map(baseRun.stages.map(s => [s.role, s]));
  const baseById = new Map(baseRun.stages.map(s => [s.id, s]));
  const regressions = [];
  const improvements = [];
  const stageDiffs = [];

  const baseWi = Number(baseRun.workItems || 0);
  const headWi = Number(headRun.workItems || 0);
  const comparableWorkItems = (baseWi === 0 && headWi === 0) ||
    (baseWi > 0 && headWi > 0 && Math.abs(headWi - baseWi) / Math.max(baseWi, headWi) <= 0.05);
  let stageFlaggedFusionRegression = false;

  for (let i = 0; i < headRun.stages.length; i++) {
    const hs = headRun.stages[i];
    const bs = baseById.get(hs.id) || baseByRole.get(hs.role) || baseRun.stages[i];
    if (!bs) continue;

    const deltaUs = +(hs.us - bs.us).toFixed(2);
    const ratio = hs.us > 0 ? +(bs.us / hs.us).toFixed(2) : null;
    const vecShift = `${bs.facts?.vecRemark?.tag || (bs.facts?.vectorized ? 'AVX2' : 'scalar')} -> ${hs.facts?.vecRemark?.tag || (hs.facts?.vectorized ? 'AVX2' : 'scalar')}`;
    const verdictShift = `${bs.diagnosis.verdict} -> ${hs.diagnosis.verdict}`;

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
    const baseRunLaunches = Number(baseRun.gpuLaunches ?? baseRun.launchCount ?? 0);
    const headRunLaunches = Number(headRun.gpuLaunches ?? headRun.launchCount ?? 0);
    if (
      baseRunLaunches > 0 &&
      headRunLaunches >= baseRunLaunches * 1.5 &&
      (headRunLaunches - baseRunLaunches) >= 10 &&
      Number(headRun.wallUs || 0) > Number(baseRun.wallUs || 0) * 1.03
    ) {
      const pct = Math.round(((headRunLaunches - baseRunLaunches) / baseRunLaunches) * 100);
      regressions.push(
        `SILENT_FUSION_REGRESSION in ${headRun.id || 'run'}: GPU kernel launches increased ${baseRunLaunches} -> ${headRunLaunches} (+${pct}%) with ${baseRun.wallUs} -> ${headRun.wallUs} us — check for allocator/view byte-range overlap or fusion-guard bailout.`
      );
    }
  }

  const baseTop = (baseRun.priorities || [])[0];
  const headTop = (headRun.priorities || [])[0];

  let semanticDrift = false;
  const eq = headRun.equivalence || null;
  if (eq && eq.pass === false) {
    semanticDrift = true;
    const summary = (eq.violations || []).slice(0, 3)
      .map(v => `${v.code}@case#${v.caseIndex}: ${v.detail}`)
      .join(' | ');
    regressions.push(`SEMANTIC_DRIFT: Equivalence gate FAILED (${eq.casesPassed}/${eq.casesTested} cases) — ${summary}`);
  } else if (headRun.pass === false) {
    semanticDrift = true;
    regressions.push(`SEMANTIC_DRIFT: Candidate run "${headRun.id}" failed functional/equivalence check (pass=false).`);
  } else if (eq && eq.pass === true) {
    improvements.push(
      `Equivalence gate PASSED (${eq.casesPassed}/${eq.casesTested} cases, maxAbsDiff=${eq.maxAbsDiff}, inputImmutability=${eq.inputImmutabilityChecked ? 'OK' : 'skipped'})`
    );
  }

  return {
    baseId: baseRun.id,
    headId: headRun.id,
    baseWallUs: baseRun.wallUs,
    headWallUs: headRun.wallUs,
    wallDeltaUs,
    speedup,
    semanticDrift,
    ...(eq ? { equivalence: eq } : {}),
    bottleneckShift: `${baseTop?.target || 'none'} [${baseTop?.verdict || '-'}] -> ${headTop?.target || 'none'} [${headTop?.verdict || '-'}]`,
    regressions,
    improvements,
    stageDiffs
  };
}
