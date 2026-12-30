/**
 * mousetrap · Objective-Agnostic System Harmony Evidence Oracle & Tradeoff Diff Engine
 *
 * Strictly non-prescriptive:
 *   - Hard gates (`SLO_CONTRACT_VIOLATED` / exit 2) fire ONLY when an explicitly declared
 *     `profile.sloContract` clause is violated or on pure dominated regression.
 *   - Without an explicit SLO contract, neutral mechanical `observations[]`, `tradeoffLedger`
 *     (`gains` vs `costs`), `marginalElasticity`, and `decisionPoints[]` are presented with
 *     `exit 0` so the human engineer or orchestrating agent makes the tradeoff call.
 *
 * Strictly zero hardcoded middleware, vendor, or framework names.
 */

function computeE2eProxy(normalized) {
  if (normalized?.e2eSummary?.count > 0) {
    return { ...normalized.e2eSummary, isProxySum: Boolean(normalized.e2eSummary.isProxySum) };
  }
  const critical = (normalized?.stages || []).filter(s => s.outputCritical !== false && s.p50Us != null);
  if (critical.length === 0) return { count: 0, p50Us: null, p95Us: null, p99Us: null, p99Reliable: false, isProxySum: false };
  const p50Sum = +critical.reduce((a, s) => a + (s.p50Us || 0), 0).toFixed(2);
  const p95Sum = +critical.reduce((a, s) => a + (s.p95Us || 0), 0).toFixed(2);
  const p99Sum = +critical.reduce((a, s) => a + (s.p99Us || 0), 0).toFixed(2);
  const allReliable = critical.every(s => s.p99Reliable);
  const minCount = Math.min(...critical.map(s => s.count || 0));
  return { count: minCount, p50Us: p50Sum, p95Us: p95Sum, p99Us: p99Sum, p99Reliable: allReliable, isProxySum: true };
}

/**
 * Analyze a normalized `SystemHarmonyInput` against an optional `mousetrap-system/1` profile.
 */
export function analyzeSystemHarmony({ normalized, profile = null }) {
  const stages = Array.isArray(normalized?.stages) ? normalized.stages : [];
  const wallUs = Number(normalized?.wallUs || 0);
  const sh = normalized?.schemaHealth || { status: 'invalid', warnings: ['Missing normalized system harmony input.'] };
  const uncertainty = [...(normalized?.uncertainty || [])];

  // 1. Schema Check
  if (!normalized || sh.status === 'invalid' || stages.length === 0 || wallUs <= 0) {
    const reason = (sh.warnings || []).join(' ') || 'System harmony input has zero valid stages or non-positive wallUs.';
    if (!uncertainty.includes(reason)) uncertainty.push(reason);
    return {
      ok: false,
      profileName: profile?.name || normalized?.profileName || null,
      schemaHealth: { ...sh, status: 'invalid' },
      status: 'VERIFY_SCHEMA',
      causeConfirmed: false,
      wallUs,
      throughputOpsPerSec: normalized?.throughputOpsPerSec ?? null,
      sloContract: profile?.sloContract || null,
      orderingContracts: profile?.orderingContracts || [],
      evidence: null,
      observations: [],
      contractViolations: [],
      decisionPoints: [],
      uncertainty
    };
  }

  // Flag unreliable p99 samples honestly
  const lowSampleStages = stages.filter(s => s.count > 0 && !s.p99Reliable);
  if (lowSampleStages.length > 0) {
    uncertainty.push(
      `Tail p99 has fewer than 10 samples (p99Reliable=false) on stage(s): ${lowSampleStages.map(s => `${s.id}(n=${s.count})`).join(', ')}.`
    );
  }

  // 2. Objective Evidence Breakdown
  const stageBreakdown = stages.map(s => ({
    id: s.id,
    kind: s.kind,
    outputCritical: s.outputCritical !== false,
    utilPct: s.utilPct,
    headroomPct: s.headroomPct,
    count: s.count,
    p50Us: s.p50Us,
    p95Us: s.p95Us,
    p99Us: s.p99Us,
    jitterRatio: s.jitterRatio,
    p99Reliable: s.p99Reliable,
    serviceSharePct: s.serviceSharePct,
    queueWaitSharePct: s.queueWaitSharePct,
    lockWaitSharePct: s.lockWaitSharePct,
    ipcSharePct: s.ipcSharePct,
    queueDepthMax: s.queueDepthMax,
    queueCapacity: s.queueCapacity,
    droppedItems: s.droppedItems || 0,
    memBytes: s.memBytes
  }));
  const stageById = new Map(stageBreakdown.map(s => [s.id, s]));

  const criticalStages = stages.filter(s => s.outputCritical !== false);
  const rankPool = criticalStages.length > 0 ? criticalStages : stages;
  const sortedByUtil = [...rankPool].sort((a, b) => (b.utilPct - a.utilPct) || (b.serviceUs - a.serviceUs));
  const topStage = sortedByUtil[0] || null;
  const bottleneckStage = topStage
    ? {
        id: topStage.id,
        kind: topStage.kind,
        utilPct: topStage.utilPct,
        headroomPct: topStage.headroomPct,
        p50Us: topStage.p50Us,
        p99Us: topStage.p99Us,
        jitterRatio: topStage.jitterRatio,
        p99Reliable: topStage.p99Reliable
      }
    : null;

  const physicalCores = Number(profile?.host?.physicalCores || 0) || null;
  const peakConcurrentCpuThreads = Number(normalized.peakConcurrentCpuThreads || 0);
  const coreHeadroom = physicalCores != null ? physicalCores - peakConcurrentCpuThreads : null;

  // Per-non-critical-stage footprint (individual slowdown attribution; never smear global max across stages)
  const crossLane = Array.isArray(normalized.crossLaneContention) ? normalized.crossLaneContention : [];
  const nonCriticalFootprint = stages
    .filter(s => s.outputCritical === false)
    .map(s => ({
      id: s.id,
      utilPct: s.utilPct,
      memBytes: s.memBytes,
      contentionSlowdownRatio: s.contentionSlowdownRatio ?? null
    }));

  const e2eSummary = computeE2eProxy(normalized);
  if (e2eSummary.isProxySum) {
    const proxyNote = 'E2E latency is a conservative sum proxy across critical stages (no direct e2eSamplesUs or seqId correlation).';
    if (!uncertainty.includes(proxyNote)) uncertainty.push(proxyNote);
  }
  if (e2eSummary.count > 0 && e2eSummary.p99Reliable === false && !uncertainty.some(u => /<\s*10|p99Reliable/i.test(u))) {
    uncertainty.push(`E2E sample count is ${e2eSummary.count} (< 10 minimum); p99Reliable=false.`);
  }

  // Neutral mechanical observations (zero prescriptive policy judgments)
  const observations = [];
  for (const s of stages) {
    if (s.utilPct >= 85 && s.p99Reliable && s.jitterRatio != null && s.jitterRatio >= 2.5) {
      observations.push({
        code: 'HIGH_UTIL_TAIL_AMPLIFICATION',
        stageId: s.id,
        detail: `Stage "${s.id}" observed at util=${s.utilPct}% (headroom=${s.headroomPct}%) with p99/p50=${s.jitterRatio}x (p50=${s.p50Us} us, p99=${s.p99Us} us).`
      });
    }
    const unboundedQueue = s.queueCapacity === null && s.queueWaitSharePct >= 20;
    const saturatedQueue = s.queueCapacity != null && s.queueCapacity > 0 && s.queueDepthMax != null && (s.queueDepthMax / s.queueCapacity) >= 0.9;
    if (unboundedQueue || saturatedQueue) {
      observations.push({
        code: 'UNBOUNDED_OR_SATURATED_QUEUE',
        stageId: s.id,
        detail: saturatedQueue
          ? `Stage "${s.id}" queue depth reached ${s.queueDepthMax}/${s.queueCapacity} (>=90% capacity).`
          : `Stage "${s.id}" has unbounded queue capacity with queueWaitShare=${s.queueWaitSharePct}% (>=20%).`
      });
    }
    if (s.channelOut?.zeroCopy !== true && s.ipcSharePct >= 20) {
      observations.push({
        code: 'COPY_BASED_IPC_OVERHEAD',
        stageId: s.id,
        detail: `Stage "${s.id}" spent ${s.ipcSharePct}% on non-zero-copy IPC serialize/transfer${s.ipcCopyBytes ? ` (${s.ipcCopyBytes} bytes copied)` : ''}.`
      });
    }
    if (s.lockWaitSharePct >= 15) {
      observations.push({
        code: 'LOCK_WAIT_ELEVATED',
        stageId: s.id,
        detail: `Stage "${s.id}" observed lockWaitShare=${s.lockWaitSharePct}% (>=15%).`
      });
    }
  }

  if (physicalCores != null && peakConcurrentCpuThreads > physicalCores) {
    observations.push({
      code: 'THREAD_OVERSUBSCRIPTION_OBSERVED',
      stageId: null,
      detail: `Peak concurrent CPU threads (${peakConcurrentCpuThreads}) exceeded host physicalCores (${physicalCores}, coreHeadroom=${coreHeadroom}).`
    });
  }

  for (const c of crossLane) {
    if (c.slowdownRatio != null && c.slowdownRatio >= 1.5 && c.contendedCount >= 5 && c.quietCount >= 5) {
      observations.push({
        code: 'CROSS_LANE_SLOWDOWN_OBSERVED',
        stageId: c.stageId,
        detail: `Critical stage "${c.stageId}" median latency was ${c.slowdownRatio}x slower when overlapping non-critical/noise activity (${c.contendedMedianUs} vs ${c.quietMedianUs} us across n=${c.contendedCount}/${c.quietCount}).`
      });
    }
  }

  // Explicit SLO Contract Violations — ONLY checked when caller declared profile.sloContract
  const contractViolations = [];
  const slo = profile?.sloContract || null;
  if (slo) {
    if (slo.maxP99Us != null) {
      const observedP99 = e2eSummary.p99Us ?? bottleneckStage?.p99Us ?? null;
      if (observedP99 != null && observedP99 > slo.maxP99Us) {
        contractViolations.push({
          code: 'SLO_MAX_P99_EXCEEDED',
          declared: slo.maxP99Us,
          observed: observedP99,
          detail: `Observed p99 (${observedP99} us) exceeded declared sloContract.maxP99Us (${slo.maxP99Us} us).`
        });
      }
    }
    if (slo.dropPolicy === 'none') {
      const totalDrops = stages.reduce((acc, s) => acc + Number(s.droppedItems || 0), 0);
      if (totalDrops > 0) {
        contractViolations.push({
          code: 'SLO_DROP_POLICY_VIOLATED',
          declared: 'none',
          observed: totalDrops,
          detail: `Observed ${totalDrops} dropped item(s) under declared sloContract.dropPolicy="none".`
        });
      }
    }
    if (slo.minHeadroomPct != null && bottleneckStage != null) {
      if (bottleneckStage.headroomPct < slo.minHeadroomPct) {
        contractViolations.push({
          code: 'SLO_MIN_HEADROOM_VIOLATED',
          declared: slo.minHeadroomPct,
          observed: bottleneckStage.headroomPct,
          detail: `Bottleneck stage "${bottleneckStage.id}" headroom (${bottleneckStage.headroomPct}%) fell below declared sloContract.minHeadroomPct (${slo.minHeadroomPct}%).`
        });
      }
    }
  }

  // Ordering Contract evaluations (happens_before / monotonic_seq / mutual_exclusion)
  const orderingEvaluations = Array.isArray(normalized.orderingEvaluations) ? normalized.orderingEvaluations : [];
  const violatedMutexPairs = new Set();
  for (const ev of orderingEvaluations) {
    if (ev.status === 'violated') {
      if (ev.kind === 'happens_before') {
        contractViolations.push({
          code: 'ORDERING_CONTRACT_VIOLATED',
          contractId: ev.id,
          kind: ev.kind,
          violationCount: ev.violationCount,
          worstInversionUs: ev.worstInversionUs,
          sampleSeqIds: ev.sampleViolationSeqIds,
          detail: `Ordering contract "${ev.id}" (happens_before ${ev.beforeStage} -> ${ev.afterStage}) violated ${ev.violationCount}/${ev.matchedPairs} time(s); worst inversion=${ev.worstInversionUs} us (seqId: ${(ev.sampleViolationSeqIds || []).join(', ')}).`
        });
      } else if (ev.kind === 'monotonic_seq') {
        const ex = (ev.sampleInversions || []).map(x => `${x.prevSeqId}->${x.currSeqId}`).join(', ');
        contractViolations.push({
          code: 'ORDERING_CONTRACT_VIOLATED',
          contractId: ev.id,
          kind: ev.kind,
          violationCount: ev.violationCount,
          sampleInversions: ev.sampleInversions,
          detail: `Ordering contract "${ev.id}" (monotonic_seq on "${ev.stage}") violated ${ev.violationCount} time(s) across ${ev.checkedCount} completions (inversions: ${ex}).`
        });
      } else if (ev.kind === 'mutual_exclusion') {
        violatedMutexPairs.add(`${ev.stageA}::${ev.stageB}`);
        violatedMutexPairs.add(`${ev.stageB}::${ev.stageA}`);
        contractViolations.push({
          code: 'ORDERING_CONTRACT_VIOLATED',
          contractId: ev.id,
          kind: ev.kind,
          overlapCount: ev.overlapCount,
          maxOverlapUs: ev.maxOverlapUs,
          detail: `Ordering contract "${ev.id}" (mutual_exclusion ${ev.stageA} <-> ${ev.stageB}) violated: ${ev.overlapCount} concurrent overlap(s), maxOverlap=${ev.maxOverlapUs} us.`
        });
      }
    } else if (ev.status === 'fragile') {
      observations.push({
        code: 'ORDERING_TIMING_FRAGILE',
        contractId: ev.id,
        stageId: ev.afterStage,
        minMarginUs: ev.minMarginUs,
        fragileMarginUs: ev.fragileMarginUs,
        detail: `Ordering contract "${ev.id}" (${ev.beforeStage} -> ${ev.afterStage}) had narrowest margin ${ev.minMarginUs} us (< ${ev.fragileMarginUs} us) with mechanism="none" (accidental timing order).`
      });
    }
  }

  // Lifecycle / Teardown boundary In-Flight Near-Miss (non-gating observation unless covered by violated mutual_exclusion)
  const teardownNearMisses = Array.isArray(normalized.teardownNearMisses) ? normalized.teardownNearMisses : [];
  for (const nm of teardownNearMisses) {
    const pairKey = `${nm.teardownStageId}::${nm.stageId}`;
    if (nm.overlapCount > 0 && violatedMutexPairs.has(pairKey)) continue;
    const timingDesc = nm.overlapCount > 0
      ? `${nm.overlapCount} active overlap(s) (maxOverlap=${nm.maxOverlapUs} us)`
      : `closest margin ${nm.minGapUs} us within +/-${nm.nearMissWindowUs} us window (${nm.nearMissCount} call(s))`;
    observations.push({
      code: 'TEARDOWN_INFLIGHT_NEAR_MISS',
      stageId: nm.stageId,
      teardownStageId: nm.teardownStageId,
      minGapUs: nm.minGapUs,
      overlapCount: nm.overlapCount,
      detail: `Stage "${nm.stageId}" was active near teardown boundary "${nm.teardownStageId}": ${timingDesc}.`
    });
  }

  // Decision points (surface tradeoffs for human/agent judgment when no explicit contract failed)
  const decisionPoints = [];
  if (contractViolations.length === 0 && observations.length > 0) {
    for (const obs of observations) {
      if (obs.code === 'HIGH_UTIL_TAIL_AMPLIFICATION') {
        const st = stageById.get(obs.stageId) || bottleneckStage;
        decisionPoints.push(
          `Stage "${obs.stageId}" is at util=${st?.utilPct ?? '?'}% with p99/p50=${st?.jitterRatio ?? '?'}x and no sloContract.maxP99Us is declared: decide whether batch throughput or real-time p99 headroom is your priority.`
        );
      } else if (obs.code === 'ORDERING_TIMING_FRAGILE') {
        decisionPoints.push(
          `${obs.detail} Consider enforcing explicit synchronization (mutex, condition_variable, atomic acquire-release, SPSC ring, or reorder buffer) rather than relying on incidental timing.`
        );
      } else if (obs.code === 'TEARDOWN_INFLIGHT_NEAR_MISS') {
        decisionPoints.push(
          `${obs.detail} Verify this teardown boundary with ThreadSanitizer (TSan) or Deterministic Jitter Injection, and consider declaring a mutual_exclusion orderingContract if concurrent teardown is unsafe.`
        );
      } else if (obs.code === 'CROSS_LANE_SLOWDOWN_OBSERVED') {
        decisionPoints.push(
          `${obs.detail} Decide whether to isolate, rate-limit, or defer non-critical stages (${nonCriticalFootprint.map(n => n.id).join(', ') || 'noise_worker'}) during critical bursts.`
        );
      } else if (obs.code === 'THREAD_OVERSUBSCRIPTION_OBSERVED') {
        decisionPoints.push(
          `${obs.detail} Decide whether to cap worker concurrency closer to ${physicalCores} physical cores to reduce context-switch tail latency vs keeping higher thread count for I/O hiding.`
        );
      } else {
        decisionPoints.push(
          `${obs.detail} No explicit contract violation was triggered; evaluate against your workload latency/throughput objective.`
        );
      }
    }
  }

  let status = 'HARMONY_OBSERVED_CLEAN';
  if (contractViolations.length > 0) {
    const hasSloViolation = contractViolations.some(v => v.code.startsWith('SLO_'));
    status = hasSloViolation ? 'SLO_CONTRACT_VIOLATED' : 'ORDERING_CONTRACT_VIOLATED';
  } else if (observations.length > 0) {
    status = 'DECISION_REQUIRED';
  }

  return {
    ok: true,
    profileName: profile?.name || normalized.profileName || null,
    schemaHealth: sh,
    status,
    causeConfirmed: true,
    wallUs,
    throughputOpsPerSec: normalized.throughputOpsPerSec ?? null,
    sloContract: slo,
    orderingContracts: profile?.orderingContracts || [],
    evidence: {
      stageBreakdown,
      bottleneckStage,
      e2eSummary,
      contentionAndHeadroom: {
        physicalCores,
        peakConcurrentCpuThreads,
        coreHeadroom,
        nonCriticalFootprint,
        crossLaneContention: crossLane
      },
      orderingSummary: orderingEvaluations,
      teardownNearMisses,
      observerBias: normalized.observerBias
    },
    observations,
    contractViolations,
    decisionPoints,
    uncertainty
  };
}

/**
 * Compare two `systemHarmony` reports (base vs head) with a neutral two-sided `tradeoffLedger`
 * and marginal elasticity — hard-failing (`regressions[]`) ONLY on explicit SLO contract violation
 * or pure dominated regression.
 */
export function diffSystemHarmony(baseSys, headSys, profile = null) {
  const bEv = baseSys?.evidence || {};
  const hEv = headSys?.evidence || {};
  const bE2e = bEv.e2eSummary || {};
  const hE2e = hEv.e2eSummary || {};
  const bBn = bEv.bottleneckStage || {};
  const hBn = hEv.bottleneckStage || {};
  const bCh = bEv.contentionAndHeadroom || {};
  const hCh = hEv.contentionAndHeadroom || {};

  const ratio = (base, head) => (base != null && base > 0 && head != null && head > 0) ? +(base / head).toFixed(2) : null;
  const pctDelta = (base, head) => (base != null && base > 0 && head != null) ? +(((head - base) / base) * 100).toFixed(1) : null;
  const diffNum = (base, head) => (base != null && head != null) ? +(head - base).toFixed(1) : null;

  const baseP50 = bE2e.p50Us ?? bBn.p50Us ?? null;
  const headP50 = hE2e.p50Us ?? hBn.p50Us ?? null;
  const baseP99 = bE2e.p99Us ?? bBn.p99Us ?? null;
  const headP99 = hE2e.p99Us ?? hBn.p99Us ?? null;

  const e2eP50Ratio = ratio(baseP50, headP50);
  const e2eP99Ratio = ratio(baseP99, headP99);
  const wallRatio = ratio(baseSys?.wallUs, headSys?.wallUs);
  const throughputRatio = (baseSys?.throughputOpsPerSec > 0 && headSys?.throughputOpsPerSec > 0)
    ? +(headSys.throughputOpsPerSec / baseSys.throughputOpsPerSec).toFixed(2)
    : null;

  const bottleneckUtilDeltaPct = diffNum(bBn.utilPct, hBn.utilPct);
  const headroomDeltaPct = diffNum(bBn.headroomPct, hBn.headroomPct);
  const peakConcurrencyDelta = diffNum(bCh.peakConcurrentCpuThreads, hCh.peakConcurrentCpuThreads);

  const sumField = (sys, key) => (sys?.evidence?.stageBreakdown || []).reduce((acc, s) => acc + Number(s[key] || 0), 0);
  const ipcShareDeltaPct = +(sumField(headSys, 'ipcSharePct') - sumField(baseSys, 'ipcSharePct')).toFixed(1);
  const lockShareDeltaPct = +(sumField(headSys, 'lockSharePct') - sumField(baseSys, 'lockSharePct')).toFixed(1);
  const droppedItemsDelta = sumField(headSys, 'droppedItems') - sumField(baseSys, 'droppedItems');

  const p50DeltaPct = pctDelta(baseP50, headP50);
  const p99DeltaPct = pctDelta(baseP99, headP99);
  const wallDeltaPct = pctDelta(baseSys?.wallUs, headSys?.wallUs);
  const throughputDeltaPct = pctDelta(baseSys?.throughputOpsPerSec, headSys?.throughputOpsPerSec);
  const concurrencyDeltaPct = pctDelta(bCh.peakConcurrentCpuThreads, hCh.peakConcurrentCpuThreads);

  // Marginal elasticity (Case B headroom recovery material)
  let marginalElasticity = null;
  const resourceDeltaPct = (concurrencyDeltaPct != null && Math.abs(concurrencyDeltaPct) >= 5)
    ? concurrencyDeltaPct
    : ((bottleneckUtilDeltaPct != null && Math.abs(bottleneckUtilDeltaPct) >= 5) ? bottleneckUtilDeltaPct : null);
  const resourceLabel = (concurrencyDeltaPct != null && Math.abs(concurrencyDeltaPct) >= 5) ? 'concurrency' : 'bottleneckUtil';
  if (resourceDeltaPct != null && (throughputDeltaPct != null || p99DeltaPct != null)) {
    const tpPerResource = throughputDeltaPct != null ? +(throughputDeltaPct / resourceDeltaPct).toFixed(2) : null;
    const p99PerResource = p99DeltaPct != null ? +(p99DeltaPct / resourceDeltaPct).toFixed(2) : null;
    marginalElasticity = {
      resourceMetric: resourceLabel,
      resourceDeltaPct,
      throughputDeltaPct,
      p99DeltaPct,
      throughputPerResourceDelta: tpPerResource,
      p99PerResourceDelta: p99PerResource,
      summary: `${resourceLabel} ${resourceDeltaPct >= 0 ? '+' : ''}${resourceDeltaPct}% -> throughput ${throughputDeltaPct != null ? `${throughputDeltaPct >= 0 ? '+' : ''}${throughputDeltaPct}%` : 'n/a'}, p99 ${p99DeltaPct != null ? `${p99DeltaPct >= 0 ? '+' : ''}${p99DeltaPct}%` : 'n/a'}`
    };
  }

  // Build neutral two-sided tradeoffLedger
  const gains = [];
  const costs = [];

  if (p50DeltaPct != null) {
    if (p50DeltaPct <= -3) gains.push(`p50 latency improved ${baseP50} -> ${headP50} us (${p50DeltaPct}%, ${e2eP50Ratio}x)`);
    else if (p50DeltaPct >= 5) costs.push(`p50 latency increased ${baseP50} -> ${headP50} us (+${p50DeltaPct}%)`);
  }
  if (p99DeltaPct != null) {
    if (p99DeltaPct <= -3) gains.push(`p99 tail latency improved ${baseP99} -> ${headP99} us (${p99DeltaPct}%, ${e2eP99Ratio}x)`);
    else if (p99DeltaPct >= 5) costs.push(`p99 tail latency increased ${baseP99} -> ${headP99} us (+${p99DeltaPct}%)`);
  }
  if (throughputDeltaPct != null) {
    if (throughputDeltaPct >= 3) gains.push(`throughput increased ${baseSys.throughputOpsPerSec} -> ${headSys.throughputOpsPerSec} ops/s (+${throughputDeltaPct}%)`);
    else if (throughputDeltaPct <= -5) costs.push(`throughput decreased ${baseSys.throughputOpsPerSec} -> ${headSys.throughputOpsPerSec} ops/s (${throughputDeltaPct}%)`);
  } else if (wallDeltaPct != null) {
    if (wallDeltaPct <= -3) gains.push(`wall time improved ${baseSys.wallUs} -> ${headSys.wallUs} us (${wallDeltaPct}%, ${wallRatio}x)`);
    else if (wallDeltaPct >= 5) costs.push(`wall time increased ${baseSys.wallUs} -> ${headSys.wallUs} us (+${wallDeltaPct}%)`);
  }
  if (headroomDeltaPct != null) {
    if (headroomDeltaPct >= 5) gains.push(`bottleneck headroom gained +${headroomDeltaPct}%`);
    else if (headroomDeltaPct <= -5) costs.push(`bottleneck headroom decreased ${headroomDeltaPct}%`);
  }
  if (droppedItemsDelta > 0) {
    costs.push(`dropped items increased by +${droppedItemsDelta}`);
  } else if (droppedItemsDelta < 0) {
    gains.push(`dropped items reduced by ${droppedItemsDelta}`);
  }

  // Detect CONTRACT_WEAKENED (removing orderingContracts or relaxing declared sloContract vs baseline)
  let contractWeakened = false;
  const contractWeakeningReasons = [];
  const baseOrd = Array.isArray(baseSys?.orderingContracts) ? baseSys.orderingContracts : [];
  const headOrd = Array.isArray(profile?.orderingContracts)
    ? profile.orderingContracts
    : (Array.isArray(headSys?.orderingContracts) ? headSys.orderingContracts : []);
  if (baseOrd.length > 0) {
    const headOrdIds = new Set(headOrd.map(c => c.id));
    for (const bc of baseOrd) {
      if (!headOrdIds.has(bc.id)) {
        contractWeakened = true;
        contractWeakeningReasons.push(`orderingContract "${bc.id}" (${bc.kind}) removed`);
      }
    }
  }
  const baseSlo = baseSys?.sloContract || null;
  const headSlo = profile?.sloContract || headSys?.sloContract || null;
  if (baseSlo) {
    if (baseSlo.maxP99Us != null) {
      if (headSlo?.maxP99Us == null || headSlo.maxP99Us > baseSlo.maxP99Us) {
        contractWeakened = true;
        contractWeakeningReasons.push(`sloContract.maxP99Us ${baseSlo.maxP99Us} -> ${headSlo?.maxP99Us ?? 'removed'}`);
      }
    }
    if (baseSlo.minHeadroomPct != null) {
      if (headSlo?.minHeadroomPct == null || headSlo.minHeadroomPct < baseSlo.minHeadroomPct) {
        contractWeakened = true;
        contractWeakeningReasons.push(`sloContract.minHeadroomPct ${baseSlo.minHeadroomPct} -> ${headSlo?.minHeadroomPct ?? 'removed'}`);
      }
    }
    if (baseSlo.dropPolicy === 'none' && headSlo?.dropPolicy !== 'none') {
      contractWeakened = true;
      contractWeakeningReasons.push(`sloContract.dropPolicy none -> ${headSlo?.dropPolicy ?? 'removed'}`);
    }
  }

  // Re-evaluate explicit SLO contract on head if profile supplied
  const slo = headSlo;
  const headViolations = Array.isArray(headSys?.contractViolations) ? [...headSys.contractViolations] : [];
  if (slo && !headViolations.some(v => v.code.startsWith('SLO_'))) {
    if (slo.maxP99Us != null && headP99 != null && headP99 > slo.maxP99Us) {
      headViolations.push({
        code: 'SLO_MAX_P99_EXCEEDED',
        detail: `Candidate p99 (${headP99} us) exceeded declared sloContract.maxP99Us (${slo.maxP99Us} us).`
      });
    }
    if (slo.dropPolicy === 'none' && sumField(headSys, 'droppedItems') > 0) {
      headViolations.push({
        code: 'SLO_DROP_POLICY_VIOLATED',
        detail: `Candidate dropped ${sumField(headSys, 'droppedItems')} item(s) under sloContract.dropPolicy="none".`
      });
    }
    if (slo.minHeadroomPct != null && hBn.headroomPct != null && hBn.headroomPct < slo.minHeadroomPct) {
      headViolations.push({
        code: 'SLO_MIN_HEADROOM_VIOLATED',
        detail: `Candidate headroom (${hBn.headroomPct}%) fell below sloContract.minHeadroomPct (${slo.minHeadroomPct}%).`
      });
    }
  }

  const regressions = [];
  const decisionPoints = [];
  let tradeoffDetected = false;

  // Hard gate 0: Contract weakening
  if (contractWeakened) {
    regressions.push(`CONTRACT_WEAKENED: System contract weakened vs baseline (${contractWeakeningReasons.join('; ')}).`);
  }

  // Hard gate 1: Explicit SLO / Ordering contract violations ONLY
  for (const v of headViolations) {
    const prefix = v.code === 'ORDERING_CONTRACT_VIOLATED' ? 'ORDERING_CONTRACT_VIOLATED' : 'SYS_SLO_CONTRACT_VIOLATION';
    regressions.push(`${prefix}: ${v.detail}`);
  }

  // Hard gate 2: Pure dominated regression (all primary axes worse with zero gains)
  const p50Worse = p50DeltaPct != null && p50DeltaPct >= 5;
  const p99Worse = p99DeltaPct != null && p99DeltaPct >= 5;
  const wallOrTpWorse = (throughputDeltaPct != null && throughputDeltaPct <= -5) || (wallDeltaPct != null && wallDeltaPct >= 5);
  const isPureDominatedRegression = gains.length === 0 && ((p50Worse && p99Worse) || (wallOrTpWorse && p99Worse) || (p50Worse && wallOrTpWorse));

  if (isPureDominatedRegression && regressions.length === 0) {
    regressions.push(`SYS_DOMINATED_REGRESSION: Candidate regressed across primary metrics with zero gains (${costs.join('; ')}).`);
  } else if (gains.length > 0 && costs.length > 0 && regressions.length === 0) {
    tradeoffDetected = true;
    decisionPoints.push(
      `Tradeoff observed (no declared SLO violation): GAINS [${gains.join('; ')}] vs COSTS [${costs.join('; ')}]` +
      (marginalElasticity ? ` (${marginalElasticity.summary})` : '') +
      ' — accept or reject based on your workload objective.'
    );
  }

  return {
    e2eP50Ratio,
    e2eP99Ratio,
    wallRatio,
    throughputRatio,
    bottleneckUtilDeltaPct,
    headroomDeltaPct,
    ipcShareDeltaPct,
    lockShareDeltaPct,
    peakConcurrencyDelta,
    droppedItemsDelta,
    marginalElasticity,
    tradeoffLedger: { gains, costs },
    tradeoffDetected,
    contractWeakened,
    ...(contractWeakeningReasons.length > 0 ? { contractWeakeningReasons } : {}),
    decisionPoints,
    regressions,
    statusShift: `${baseSys?.status || '-'} -> ${headSys?.status || '-'}`
  };
}
