/**
 * mousetrap · Deterministic Accelerator Verdict & Diff Engine
 *
 * Evaluates normalized Chrome Trace timeline metrics and optional low-level IR facts
 * against a `mousetrap-accel/1` hardware profile with honest abstention and zero
 * hardcoded vendor/chip/runtime/SDK names.
 */
import { normalizeAccelIrFacts } from '../adapters/accel/ir-contract.mjs';

/**
 * Produce a deterministic `accelAnalysis` verdict from `{ timeline, irFacts, profile }`.
 */
export function diagnoseAccelerator({ timeline = null, irFacts = [], profile = null }) {
  const normalizedFacts = normalizeAccelIrFacts(irFacts);
  const target = profile?.target || timeline?.target || { kind: 'custom', name: 'Accelerator' };
  const profileName = profile?.name || timeline?.profileName || target.name || 'accel-profile';
  const sh = timeline?.schemaHealth || {
    status: normalizedFacts.length > 0 ? 'ok' : 'invalid',
    totalEvents: 0,
    timedEvents: 0,
    matchedEvents: 0,
    lanesPresent: [],
    warnings: []
  };

  const s = timeline?.summary || {
    traceWallUs: 0,
    steadyWallUs: 0,
    deviceComputeBusyUs: 0,
    deviceUtilPct: 0,
    matrixBusyUs: 0,
    matrixUtilPct: 0,
    sfuBusyUs: 0,
    sfuSharePct: 0,
    dmaDramSramBusyUs: 0,
    dmaH2dBusyUs: 0,
    dmaD2hBusyUs: 0,
    dmaTotalBusyUs: 0,
    dmaSharePct: 0,
    hostFallbackBusyUs: 0,
    hostFallbackSharePct: 0,
    compileBusyUs: 0,
    compileSharePct: 0,
    coldInitCompileCount: 0,
    coldInitCompileUs: 0,
    coldInitSharePct: 0,
    steadyStateCompileCount: 0,
    steadyStateCompileUs: 0,
    steadyStateCompileSharePct: 0,
    syncWaitBusyUs: 0,
    syncWaitSharePct: 0,
    syncOverlapComputeUs: 0,
    syncIdleUs: 0,
    syncIdleSharePct: 0,
    dmaComputeOverlapUs: 0,
    dmaComputeOverlapPct: 0,
    sfuMatrixOverlapUs: 0,
    sfuMatrixOverlapPct: 0,
    fallbackSplits: 0,
    unfusedDramRoundtrips: 0,
    maxWorkingSetBytes: null,
    explicitSpillEvents: 0,
    totalObservedBytes: null,
    laneCounts: {},
    executionLaneEventCount: 0
  };

  // Build IR summary when low-level IR facts are provided
  let irSummary = null;
  if (normalizedFacts.length > 0) {
    let matrixOps = 0;
    let specialFnOps = 0;
    let dmaOps = 0;
    let spillOps = 0;
    let maxIrWs = null;
    for (const f of normalizedFacts) {
      if (f.opKind === 'matrix') matrixOps++;
      else if (f.opKind === 'special_fn') specialFnOps++;
      else if (f.opKind === 'dma') dmaOps++;
      else if (f.opKind === 'spill') spillOps++;
      if (f.workingSetBytes != null) {
        maxIrWs = maxIrWs == null ? f.workingSetBytes : Math.max(maxIrWs, f.workingSetBytes);
      }
    }
    irSummary = {
      irFormat: (irFacts && !Array.isArray(irFacts) && irFacts.format) ? irFacts.format : 'mousetrap-accel-ir/1',
      totalFacts: normalizedFacts.length,
      matrixOps,
      specialFnOps,
      dmaOps,
      spillOps,
      maxIrWorkingSetBytes: maxIrWs
    };
  }

  const findings = [];
  const uncertainty = [];

  // 1. VERIFY_SCHEMA — invalid trace or zero matched events and zero IR facts
  if (sh.status === 'invalid' || (sh.matchedEvents === 0 && normalizedFacts.length === 0)) {
    const reason = (sh.warnings || []).join(' ') ||
      'Accelerator trace had zero matched events and no low-level IR facts were supplied.';
    uncertainty.push(reason);
    return {
      ok: false,
      profileName,
      target,
      schemaHealth: { ...sh, status: 'invalid' },
      summary: s,
      irFactCount: normalizedFacts.length,
      ...(irSummary ? { irSummary } : {}),
      verdict: 'VERIFY_SCHEMA',
      causeConfirmed: false,
      findings: [reason],
      action: 'Verify trace JSON format ({ traceEvents: [...] } or top-level array) and check traceMapping regexes in the accelerator profile.',
      uncertainty,
      topEventsByLane: timeline?.topEventsByLane || {}
    };
  }

  // 1b. Compile-only trace abstention: compile_or_capture matched, but ZERO execution lane events matched and no IR facts
  const execLaneCount = s.executionLaneEventCount != null
    ? s.executionLaneEventCount
    : (
      Number(s.laneCounts?.matrix_compute || 0) +
      Number(s.laneCounts?.special_fn || 0) +
      Number(s.laneCounts?.dma_dram_sram || 0) +
      Number(s.laneCounts?.dma_h2d || 0) +
      Number(s.laneCounts?.dma_d2h || 0) +
      Number(s.laneCounts?.host_fallback || 0) +
      Number(s.laneCounts?.sync_wait || 0)
    );
  if (execLaneCount === 0 && normalizedFacts.length === 0) {
    const msg = 'Only compile/init events matched; zero execution lane events matched the profile.';
    uncertainty.push(msg);
    return {
      ok: false,
      profileName,
      target,
      schemaHealth: { ...sh, status: 'partial', warnings: [...(sh.warnings || []), msg] },
      summary: s,
      irFactCount: 0,
      verdict: 'VERIFY_SCHEMA',
      causeConfirmed: false,
      findings: [msg],
      action: 'Verify traceMapping regexes for matrix_compute/special_fn/dma/host_fallback or capture a steady-state execution window beyond initialization.',
      uncertainty,
      topEventsByLane: timeline?.topEventsByLane || {}
    };
  }

  // Collect IR spill & working-set facts
  const irSpillFacts = normalizedFacts.filter(f => f.opKind === 'spill');
  const maxIrWorkingSetBytes = irSummary?.maxIrWorkingSetBytes ?? null;
  const observedMaxWsBytes = (s.maxWorkingSetBytes != null && maxIrWorkingSetBytes != null)
    ? Math.max(s.maxWorkingSetBytes, maxIrWorkingSetBytes)
    : (s.maxWorkingSetBytes ?? maxIrWorkingSetBytes);

  const sramBytes = Number(target.sramBytes || 0);
  const wsExceedsSram = sramBytes > 0 && observedMaxWsBytes != null && observedMaxWsBytes > sramBytes;
  const hasExplicitSpill = irSpillFacts.length > 0 || (s.explicitSpillEvents || 0) > 0;

  const steadyWall = Number(s.steadyWallUs || s.traceWallUs || 0);
  const ratio = (us) => (steadyWall > 0 ? us / steadyWall : 0);
  const syncIdleUs = s.syncIdleUs != null ? Number(s.syncIdleUs) : Number(s.syncWaitBusyUs || 0);

  let verdict = 'ACCEL_BALANCED_OK';
  let causeConfirmed = true;
  let action = 'Accelerator execution lanes are balanced with no dominant serialization, fallback, recompile, or SRAM spill bottleneck detected.';

  // Informative cold-init note when 1-shot initial compile occurred without steady-state storms
  if (s.coldInitCompileCount > 0 && s.steadyStateCompileCount === 0) {
    findings.push(
      `Separated ${s.coldInitCompileCount} initial cold-init compile/capture event(s) (${s.coldInitCompileUs} us, ${s.coldInitSharePct ?? 0}% of total trace) prior to first execution; steady-state window is ${steadyWall} us with zero steady-state recompiles.`
    );
  }

  // 2. ACCEL_SRAM_WORKING_SET_SPILL (requires explicit spill fact OR measured workingSetBytes > target.sramBytes)
  if (hasExplicitSpill || wsExceedsSram) {
    verdict = 'ACCEL_SRAM_WORKING_SET_SPILL';
    causeConfirmed = true;
    if (hasExplicitSpill) {
      findings.push(
        `Explicit on-chip SRAM spill observed (${s.explicitSpillEvents || 0} trace spill event(s), ${irSpillFacts.length} IR spill fact(s)).`
      );
    }
    if (wsExceedsSram) {
      findings.push(
        `Observed working set (${observedMaxWsBytes} bytes) exceeds target on-chip SRAM capacity (${sramBytes} bytes).`
      );
    }
    action = 'Reduce tile working set to fit inside on-chip SRAM capacity, fuse intermediate tensors, or stream weights/KV tiles without spilling to off-chip DRAM/HBM.';
  }
  // 3. ACCEL_RECOMPILE_STORM (only steady-state compiles AFTER first compute)
  else if (s.steadyStateCompileCount >= 2 && ratio(s.steadyStateCompileUs) >= 0.05) {
    verdict = 'ACCEL_RECOMPILE_STORM';
    causeConfirmed = true;
    findings.push(
      `Steady-state recompile/recapture storm: ${s.steadyStateCompileCount} compile events after first compute consumed ${s.steadyStateCompileUs} us (${s.steadyStateCompileSharePct}% of steady-state wall).`
    );
    action = 'Stabilize dynamic shapes/bucketed sequence lengths, cache compiled graphs/executables, and avoid per-step graph recapture.';
  }
  // 4. ACCEL_CPU_FALLBACK_SPLIT
  else if (s.fallbackSplits >= 2 && ratio(s.hostFallbackBusyUs + s.dmaH2dBusyUs + s.dmaD2hBusyUs) >= 0.08) {
    verdict = 'ACCEL_CPU_FALLBACK_SPLIT';
    causeConfirmed = true;
    const totalPct = +(ratio(s.hostFallbackBusyUs + s.dmaH2dBusyUs + s.dmaD2hBusyUs) * 100).toFixed(1);
    findings.push(
      `Host CPU fallback graph fragmentation: ${s.fallbackSplits} device->host->device split(s); host fallback (${s.hostFallbackBusyUs} us) + H2D/D2H transfers (${+(s.dmaH2dBusyUs + s.dmaD2hBusyUs).toFixed(2)} us) consumed ${totalPct}% of steady-state wall.`
    );
    action = 'Replace unsupported fallback ops with device-native equivalents or restructure subgraph boundaries to eliminate host-device roundtrips.';
  }
  // 5. ACCEL_UNFUSED_DRAM_ROUNDTRIP
  else if (s.unfusedDramRoundtrips >= 2 && ratio(s.dmaDramSramBusyUs + s.sfuBusyUs) >= 0.10) {
    verdict = 'ACCEL_UNFUSED_DRAM_ROUNDTRIP';
    causeConfirmed = true;
    const totalPct = +(ratio(s.dmaDramSramBusyUs + s.sfuBusyUs) * 100).toFixed(1);
    findings.push(
      `Unfused DRAM/SRAM roundtrips: ${s.unfusedDramRoundtrips} matrix->DRAM->special_fn->DRAM->matrix cycle(s); DRAM/SRAM DMA (${s.dmaDramSramBusyUs} us) + special_fn (${s.sfuBusyUs} us) took ${totalPct}% of steady-state wall.`
    );
    action = 'Fuse matrix and special-function epilogue/normalization stages in on-chip SRAM (tiled/online fusion) to avoid materializing intermediates to off-chip DRAM/HBM.';
  }
  // 6. ACCEL_SFU_DOMINATED
  else if (ratio(s.sfuBusyUs) >= 0.15 && s.matrixBusyUs > 0 && s.sfuBusyUs >= 0.4 * s.matrixBusyUs && s.sfuMatrixOverlapPct < 35) {
    verdict = 'ACCEL_SFU_DOMINATED';
    causeConfirmed = true;
    findings.push(
      `Special-function/vector unit bottleneck: special_fn (${s.sfuBusyUs} us, ${s.sfuSharePct}% steady wall) is >=40% of matrix_compute (${s.matrixBusyUs} us) with only ${s.sfuMatrixOverlapPct}% overlap.`
    );
    action = 'Overlap vector/SFU stages with matrix tiles, approximate/fuse transcendental ops, or lower SFU precision where equivalence allows.';
  }
  // 7. ACCEL_DMA_SERIALIZED (with honest abstention when compute lanes are absent)
  else if (ratio(s.dmaTotalBusyUs) >= 0.15 && (s.matrixBusyUs + s.sfuBusyUs) > 0 && s.dmaComputeOverlapPct < 25) {
    verdict = 'ACCEL_DMA_SERIALIZED';
    causeConfirmed = true;
    findings.push(
      `Serialized DMA transfer bottleneck: DMA consumed ${s.dmaTotalBusyUs} us (${s.dmaSharePct}% steady wall) with only ${s.dmaComputeOverlapPct}% overlap against device compute (${s.deviceComputeBusyUs} us).`
    );
    action = 'Enable asynchronous double-buffered DMA prefetching/pipelining so off-chip transfers overlap with device compute tiles.';
  } else if (s.dmaTotalBusyUs > 0 && (s.matrixBusyUs + s.sfuBusyUs) === 0) {
    verdict = 'ACCEL_VERIFY_OVERLAP';
    causeConfirmed = false;
    const msg = `Observed ${s.dmaTotalBusyUs} us of DMA activity (${s.dmaSharePct}% steady wall), but zero matrix_compute or special_fn events were present in the trace — cannot confirm DMA serialization without compute lane telemetry.`;
    findings.push(msg);
    uncertainty.push(msg);
    action = 'Capture a trace with device compute lanes enabled (or verify matrix_compute / special_fn regexes in the accelerator profile) to measure true DMA-compute overlap.';
  }
  // 8. ACCEL_SYNC_STALL (only exposed syncIdleUs not overlapped with device compute) / ACCEL_HOST_STARVATION
  else if (steadyWall > 0 && s.deviceUtilPct < 45 && ratio(syncIdleUs) >= 0.20) {
    verdict = 'ACCEL_SYNC_STALL';
    causeConfirmed = true;
    const idleSyncPct = +(ratio(syncIdleUs) * 100).toFixed(1);
    findings.push(
      `Host sync stall: device compute utilization is ${s.deviceUtilPct}% (<45%) while exposed syncIdleUs was ${syncIdleUs} us (${idleSyncPct}% of steady-state wall; raw syncWait ${s.syncWaitBusyUs} us).`
    );
    action = 'Remove synchronous host barriers/fences inside the steady-state loop and pipeline asynchronous submission.';
  } else if (steadyWall > 0 && s.deviceUtilPct < 45 && (100 - s.deviceUtilPct) >= 40) {
    verdict = 'ACCEL_HOST_STARVATION';
    causeConfirmed = true;
    const idlePct = +(100 - s.deviceUtilPct).toFixed(1);
    findings.push(
      `Host starvation: device compute utilization is ${s.deviceUtilPct}% (<45%), leaving ${idlePct}% host/idle gap across ${steadyWall} us steady-state wall.`
    );
    action = 'Reduce host dispatch/preprocessing overhead or batch/capture command submission to keep accelerator queues saturated.';
  }
  // 9. ACCEL_BALANCED_OK
  else {
    findings.push(
      `Accelerator lanes balanced: device compute ${s.deviceUtilPct}% (matrix ${s.matrixUtilPct}%, special_fn ${s.sfuSharePct}%), DMA overlap ${s.dmaComputeOverlapPct}%, syncIdle ${syncIdleUs} us, fallback splits ${s.fallbackSplits}, steady-state compiles ${s.steadyStateCompileCount}.`
    );
  }

  return {
    ok: true,
    profileName,
    target,
    schemaHealth: sh,
    summary: {
      ...s,
      maxWorkingSetBytes: observedMaxWsBytes
    },
    irFactCount: normalizedFacts.length,
    ...(irSummary ? { irSummary } : {}),
    verdict,
    causeConfirmed,
    findings,
    action,
    uncertainty,
    topEventsByLane: timeline?.topEventsByLane || {}
  };
}

/**
 * Compare two `accelAnalysis` objects (base vs head) for `mousetrap diff` and `check --baseline`.
 */
export function diffAccelReports(baseAccel, headAccel) {
  const bs = baseAccel?.summary || {};
  const hs = headAccel?.summary || {};
  const baseWall = Number(bs.traceWallUs || 0);
  const headWall = Number(hs.traceWallUs || 0);
  const baseSteadyWall = Number(bs.steadyWallUs || baseWall || 0);
  const headSteadyWall = Number(hs.steadyWallUs || headWall || 0);
  const traceWallRatio = (baseWall > 0 && headWall > 0) ? +(baseWall / headWall).toFixed(2) : null;
  const steadyWallRatio = (baseSteadyWall > 0 && headSteadyWall > 0) ? +(baseSteadyWall / headSteadyWall).toFixed(2) : null;

  const delta = (a, b) => +(Number(b || 0) - Number(a || 0)).toFixed(1);
  const intDelta = (a, b) => Number(b || 0) - Number(a || 0);

  const deviceUtilDeltaPct = delta(bs.deviceUtilPct, hs.deviceUtilPct);
  const matrixUtilDeltaPct = delta(bs.matrixUtilPct, hs.matrixUtilPct);
  const sfuShareDeltaPct = delta(bs.sfuSharePct, hs.sfuSharePct);
  const dmaOverlapDeltaPct = delta(bs.dmaComputeOverlapPct, hs.dmaComputeOverlapPct);
  const fallbackSplitsDelta = intDelta(bs.fallbackSplits, hs.fallbackSplits);
  const steadyStateCompileDelta = intDelta(bs.steadyStateCompileCount, hs.steadyStateCompileCount);
  const unfusedRoundtripsDelta = intDelta(bs.unfusedDramRoundtrips, hs.unfusedDramRoundtrips);
  const verdictShift = `${baseAccel?.verdict || '-'} -> ${headAccel?.verdict || '-'}`;

  const regressions = [];
  const improvements = [];

  if (baseSteadyWall > 0 && headSteadyWall > baseSteadyWall * 1.05) {
    const pct = +(((headSteadyWall - baseSteadyWall) / baseSteadyWall) * 100).toFixed(1);
    regressions.push(`ACCEL_REGRESSION: steadyWallUs regressed ${baseSteadyWall} -> ${headSteadyWall} us (+${pct}%).`);
  } else if (baseSteadyWall > 0 && headSteadyWall > 0 && headSteadyWall < baseSteadyWall * 0.95) {
    improvements.push(`Accelerator steady-state wall improved ${baseSteadyWall} -> ${headSteadyWall} us (${steadyWallRatio}x).`);
  }

  if (fallbackSplitsDelta > 0) {
    regressions.push(`ACCEL_REGRESSION: host fallback splits increased ${bs.fallbackSplits || 0} -> ${hs.fallbackSplits || 0} (+${fallbackSplitsDelta}).`);
  } else if (fallbackSplitsDelta < 0) {
    improvements.push(`Host fallback splits reduced ${bs.fallbackSplits || 0} -> ${hs.fallbackSplits || 0}.`);
  }

  if (steadyStateCompileDelta > 0) {
    regressions.push(`ACCEL_REGRESSION: steady-state recompiles increased ${bs.steadyStateCompileCount || 0} -> ${hs.steadyStateCompileCount || 0} (+${steadyStateCompileDelta}).`);
  } else if (steadyStateCompileDelta < 0) {
    improvements.push(`Steady-state recompiles reduced ${bs.steadyStateCompileCount || 0} -> ${hs.steadyStateCompileCount || 0}.`);
  }

  if (headAccel?.verdict === 'ACCEL_SRAM_WORKING_SET_SPILL' && baseAccel?.verdict !== 'ACCEL_SRAM_WORKING_SET_SPILL') {
    regressions.push('ACCEL_REGRESSION: new on-chip SRAM working-set spill detected.');
  }

  if (unfusedRoundtripsDelta < 0) {
    improvements.push(`Unfused DRAM roundtrips reduced ${bs.unfusedDramRoundtrips || 0} -> ${hs.unfusedDramRoundtrips || 0}.`);
  }

  return {
    baseWallUs: baseWall,
    headWallUs: headWall,
    traceWallRatio,
    baseSteadyWallUs: baseSteadyWall,
    headSteadyWallUs: headSteadyWall,
    steadyWallRatio,
    deviceUtilDeltaPct,
    matrixUtilDeltaPct,
    sfuShareDeltaPct,
    dmaOverlapDeltaPct,
    fallbackSplitsDelta,
    steadyStateCompileDelta,
    unfusedRoundtripsDelta,
    verdictShift,
    regressions,
    improvements
  };
}
