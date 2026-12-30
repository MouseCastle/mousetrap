/**
 * mousetrap · Compact Markdown & Agent-Friendly Diagnostic Reporter
 * Designed for low token footprint when ingested by AI coding agents,
 * while staying immediately readable in terminals and GitHub PRs.
 */

function formatSchemaWarningCallout(schemaHealth) {
  if (!schemaHealth || schemaHealth.status === 'ok') return [];
  const statusTag = String(schemaHealth.status || 'partial').toUpperCase();
  const missingNote = schemaHealth.missingCoreFields?.length
    ? ` Missing core fields: ${schemaHealth.missingCoreFields.join(', ')}.`
    : '';
  const lines = [
    `> [SCHEMA WARNING] Profiler \`${schemaHealth.profiler || 'unknown'}\` reported \`${statusTag}\` schema health.${missingNote}`
  ];
  for (const w of (schemaHealth.warnings || [])) {
    lines.push(`> - ${w}`);
  }
  lines.push('');
  return lines;
}

export function formatHostFindingsMarkdown(hostFindings = []) {
  if (!Array.isArray(hostFindings) || hostFindings.length === 0) return [];
  const out = [];
  out.push('### Host-Device & Pipeline Architecture Findings');
  out.push('| Location | Severity | Verdict | Rule | Action |');
  out.push('|---|---|---|---|---|');
  for (const f of hostFindings.slice(0, 20)) {
    const loc = `${f.basename || f.file}:L${f.line} (${f.func})`;
    const sev = String(f.severity || 'medium').toUpperCase();
    out.push(`| \`${loc}\` | **${sev}** | **${f.verdict}** | \`${f.ruleId}\` | ${f.action} |`);
  }
  out.push('');
  for (let i = 0; i < Math.min(hostFindings.length, 8); i++) {
    const f = hostFindings[i];
    out.push(`${i + 1}. **[${f.verdict}] \`${f.basename || f.file}:L${f.line}\` (${f.func})**`);
    if (f.code) out.push(`   - **Code**: \`${f.code}\``);
    out.push(`   - **Evidence**: ${f.evidence}`);
    out.push(`   - **Action**: ${f.action}`);
    if (f.contractCheck) out.push(`   - **Contract Check**: ${f.contractCheck}`);
  }
  out.push('');
  return out;
}

export function formatAffineStrideMarkdown(affineFindings = []) {
  if (!Array.isArray(affineFindings) || affineFindings.length === 0) return [];
  const out = [];
  out.push('### Affine Stride & Alignment Analysis');
  out.push('| Location | Classification | Verdict | Subscript | Detail |');
  out.push('|---|---|---|---|---|');
  for (const f of affineFindings.slice(0, 16)) {
    const loc = `${f.file ? f.file.split('/').pop() : '-'}:L${f.line} (${f.func})`;
    const v = f.verdict || (f.alignmentRisk ? `ALIGN_${f.alignmentRisk.reqBytes}B_RISK` : f.classification);
    out.push(`| \`${loc}\` | \`${f.classification}\` | **${v}** | \`[${f.expr}]\` | ${f.evidence || f.action || '-'} |`);
  }
  out.push('');
  return out;
}

function formatLineagePathsMarkdown(lineagePaths = []) {
  if (!Array.isArray(lineagePaths) || lineagePaths.length === 0) return [];
  const out = [];
  out.push('### End-to-End Typed Memory Lineage (5-Hop)');
  out.push('| Path | Typed Hop Chain | Avoidable Copies | Zero-Copy Hops | Protected Sinks |');
  out.push('|---|---|---:|---:|---:|');
  for (const lp of lineagePaths.slice(0, 12)) {
    const label = lp.pathLabel ? `${lp.target} (${lp.pathLabel})` : lp.target;
    const avoid = lp.avoidableCopies?.length || 0;
    const zc = lp.zeroCopyHops?.length || 0;
    const prot = lp.protectedSinks?.length || 0;
    out.push(`| \`${label}\` | \`${lp.summaryLine}\` | ${avoid > 0 ? `**${avoid}**` : '0'} | ${zc} | ${prot} |`);
  }
  out.push('');
  return out;
}

export function formatRunMarkdown(run, opts = {}) {
  const isPython = Boolean(opts.isPython);
  const out = [];
  out.push(`## Run: \`${run.id}\``);
  const overheadLabel = run.topology === 'serial-chain' || run.topology === 'dag'
    ? ` | **Unattributed**: ${run.unattributedOverheadUs ?? 0} us (${run.unattributedOverheadPct ?? 0}%)`
    : (run.topology === 'uncertain-legacy'
      ? ` | **Topology**: uncertain (unattributed ${run.unattributedOverheadUs ?? 0} us)`
      : (run.threads.length > 1 ? ` | **Sync Overhead**: ${run.syncOverheadUs} us (${run.syncOverheadPct}%)` : ''));
  out.push(
    `- **Wall**: **${run.wallUs} us/iter**` +
    (run.fpsCeiling ? ` (~${run.fpsCeiling.toLocaleString()} iter/s)` : '') +
    (run.topology && run.topology !== 'single-thread' ? ` | **Topology**: \`${run.topology}\`` : '') +
    ` | **Critical**: \`${run.criticalThread}\` (${run.criticalThreadComputeUs} us)` +
    overheadLabel +
    ` | **Status**: ${run.pass ? 'PASS' : 'FAIL'}`
  );
  if (Array.isArray(run.uncertainty) && run.uncertainty.length > 0) {
    for (const u of run.uncertainty) out.push(`- **Uncertainty**: ${u}`);
  }
  out.push('');

  if (isPython) {
    out.push('| Stage | Thread | Compute | Wait | Eff. BW | Criticality |');
    out.push('|---|---|---:|---:|---:|---|');
    for (const st of run.stages) {
      const bwStr = st.diagnosis.effectiveGBs != null ? `${st.diagnosis.effectiveGBs} GB/s` : '-';
      const waitStr = st.waitUs != null ? `${st.waitUs} us` : '-';
      const crit = !st.isCriticalThread ? 'NON_CRITICAL_IDLE' : (st.pctOfCompute < 5 ? 'COLD (<5%)' : 'HOT_CRITICAL');
      out.push(
        `| ${st.role} (\`${st.id}\`) | ${st.thread}${st.isCriticalThread ? ' *' : ''} | **${st.us} us** (${st.pctOfCompute}%) | ${waitStr} | ${bwStr} | **${crit}** |`
      );
    }
    out.push('');
    return out.join('\n');
  }

  // Stage table (C++ / CUDA roofline)
  out.push('| Stage | Thread | Compute | Wait | SIMD / Remark | Eff. BW | Verdict |');
  out.push('|---|---|---:|---:|---|---:|---|');
  for (const st of run.stages) {
    const simdName = st.facts?.simdLabel || 'AVX2';
    const maxL = st.facts?.maxLanes || 8;
    const isExtUnknown = Boolean(
      st.diagnosis?.externalCallSimdUnknown ||
      (st.facts?.found && !st.facts.vectorized && !st.facts.vecRemark && Array.isArray(st.facts.allRemarks) && st.facts.allRemarks.length === 0 && (st.facts.asm?.ymms || 0) === 0)
    );
    const vecStr = st.facts?.found
      ? (isExtUnknown
        ? 'external (SIMD unknown)'
        : `${st.facts.vectorized ? `${simdName} ${st.facts.lanes}/${maxL}` : `scalar 1/${maxL}`} (${st.facts.vecRemark?.tag || (st.facts.vectorized ? 'vec' : '-')})`)
      : '-';
    const bwStr = st.diagnosis.effectiveGBs != null ? `${st.diagnosis.effectiveGBs} GB/s` : '-';
    const waitStr = st.waitUs != null ? `${st.waitUs} us` : '-';
    out.push(
      `| ${st.role} (\`${st.id}\`) | ${st.thread}${st.isCriticalThread ? ' *' : ''} | **${st.us} us** (${st.pctOfCompute}%) | ${waitStr} | ${vecStr} | ${bwStr} | **${st.diagnosis.verdict}** |`
    );
  }
  out.push('');

  // Priority actions
  if (run.priorities.length > 0) {
    out.push('### Action Priority (Ranked by Wall-Time Impact)');
    run.priorities.forEach((p, idx) => {
      const nextNote = p.nextBottleneckIfHalved ? ` -> next bottleneck: ${p.nextBottleneckIfHalved}` : '';
      out.push(`${idx + 1}. **[${p.verdict}] ${p.target}** (${p.costUs} us · halving saves up to **${p.maxWallSavingIfHalvedPct}% wall**${nextNote})`);
      out.push(`   - **Evidence**: ${p.evidence}`);
      out.push(`   - **Action**: ${p.action}`);
    });
    out.push('');
  }

  // Wasted-effort guardrails
  if (run.wastedEffortWarnings.length > 0) {
    out.push('### Wasted-Effort Warnings (Do NOT Optimize First)');
    for (const w of run.wastedEffortWarnings) {
      out.push(`- **${w.target}** (${w.computeUs} us compute, ${w.waitUs ?? '?'} us wait): ${w.reason}`);
    }
    out.push('');
  }

  return out.join('\n');
}

export function formatDiffMarkdown(diff) {
  const out = [];
  out.push(`## A/B Diff: \`${diff.baseId}\` -> \`${diff.headId}\``);
  const speedupStr = diff.speedup != null ? `**${diff.speedup}x**` : 'n/a';
  out.push(
    `- **Wall**: ${diff.baseWallUs} us -> **${diff.headWallUs} us** (${diff.wallDeltaUs >= 0 ? '+' : ''}${diff.wallDeltaUs} us, ${speedupStr})`
  );
  out.push(`- **Bottleneck Shift**: ${diff.bottleneckShift}`);
  if (diff.pythonMetricDiff) {
    const pm = diff.pythonMetricDiff;
    const parts = [];
    if (pm.totalSyncUs) parts.push(`sync ${pm.totalSyncUs.base} -> ${pm.totalSyncUs.head} us`);
    if (pm.syncCalls) parts.push(`syncCalls ${pm.syncCalls.base} -> ${pm.syncCalls.head}`);
    if (pm.totalAtenCopyUs) parts.push(`copy ${pm.totalAtenCopyUs.base} -> ${pm.totalAtenCopyUs.head} us`);
    if (pm.kernelInstances) parts.push(`kernels ${pm.kernelInstances.base} -> ${pm.kernelInstances.head}`);
    if (pm.verdictShift) parts.push(`verdict ${pm.verdictShift}`);
    if (pm.agentPlanStatusShift && pm.agentPlanStatusShift !== '- -> -') parts.push(`plan ${pm.agentPlanStatusShift}`);
    if (parts.length > 0) {
      out.push(`- **Python Profiler Deltas**: ${parts.join(' · ')}`);
    }
  }
  if (diff.accelMetricDiff) {
    const am = diff.accelMetricDiff;
    const parts = [];
    if (am.steadyWallRatio != null) parts.push(`steadyWallRatio ${am.steadyWallRatio}x`);
    if (am.traceWallRatio != null && am.traceWallRatio !== am.steadyWallRatio) parts.push(`traceWallRatio ${am.traceWallRatio}x`);
    parts.push(`deviceUtil ${am.deviceUtilDeltaPct >= 0 ? '+' : ''}${am.deviceUtilDeltaPct}%`);
    parts.push(`matrixUtil ${am.matrixUtilDeltaPct >= 0 ? '+' : ''}${am.matrixUtilDeltaPct}%`);
    parts.push(`sfuShare ${am.sfuShareDeltaPct >= 0 ? '+' : ''}${am.sfuShareDeltaPct}%`);
    parts.push(`dmaOverlap ${am.dmaOverlapDeltaPct >= 0 ? '+' : ''}${am.dmaOverlapDeltaPct}%`);
    parts.push(`fallbackSplits ${am.fallbackSplitsDelta >= 0 ? '+' : ''}${am.fallbackSplitsDelta}`);
    parts.push(`steadyCompiles ${am.steadyStateCompileDelta >= 0 ? '+' : ''}${am.steadyStateCompileDelta}`);
    parts.push(`verdict ${am.verdictShift}`);
    out.push(`- **Accelerator Deltas**: ${parts.join(' · ')}`);
  }
  if (diff.systemHarmonyDiff) {
    const sh = diff.systemHarmonyDiff;
    const parts = [];
    if (sh.e2eP50Ratio != null) parts.push(`e2eP50Ratio ${sh.e2eP50Ratio}x`);
    if (sh.e2eP99Ratio != null) parts.push(`e2eP99Ratio ${sh.e2eP99Ratio}x`);
    if (sh.throughputRatio != null) parts.push(`throughputRatio ${sh.throughputRatio}x`);
    if (sh.headroomDeltaPct != null) parts.push(`headroom ${sh.headroomDeltaPct >= 0 ? '+' : ''}${sh.headroomDeltaPct}%`);
    if (sh.peakConcurrencyDelta != null) parts.push(`peakThreads ${sh.peakConcurrencyDelta >= 0 ? '+' : ''}${sh.peakConcurrencyDelta}`);
    if (sh.droppedItemsDelta !== 0) parts.push(`drops ${sh.droppedItemsDelta >= 0 ? '+' : ''}${sh.droppedItemsDelta}`);
    if (parts.length > 0) {
      out.push(`- **System Harmony Deltas**: ${parts.join(' · ')}`);
    }
    if (sh.marginalElasticity?.summary) {
      out.push(`- **Marginal Elasticity**: ${sh.marginalElasticity.summary}`);
    }
    if (sh.tradeoffDetected) {
      out.push(`- **Tradeoff Ledger**: Gains (${sh.tradeoffLedger.gains.length}) vs Costs (${sh.tradeoffLedger.costs.length}) — no explicit SLO violated`);
      for (const c of sh.tradeoffLedger.costs) out.push(`  - **Cost**: ${c}`);
    }
    if (Array.isArray(sh.decisionPoints) && sh.decisionPoints.length > 0) {
      for (const dp of sh.decisionPoints) out.push(`- **Decision Point**: ${dp}`);
    }
  }
  if (diff.equivalence || diff.contractWeakened) {
    const eq = diff.equivalence;
    const weakenDetail = (diff.contractWeakeningReasons || ['equivalence check removed']).join('; ');
    if (!eq && diff.contractWeakened) {
      out.push(`- **Equivalence Gate**: **FAIL (CONTRACT_WEAKENED)** — ${weakenDetail}`);
    } else if (diff.contractWeakened) {
      const label = eq.pass ? 'FAIL (CONTRACT_WEAKENED)' : 'FAIL (SEMANTIC_DRIFT + CONTRACT_WEAKENED)';
      out.push(
        `- **Equivalence Gate**: **${label}**` +
        ` (${eq.casesPassed}/${eq.casesTested} cases, maxAbsDiff=${eq.maxAbsDiff}, inputImmutability=${eq.inputMutationViolations === 0 ? 'OK' : `${eq.inputMutationViolations} violation(s)`}) — ${weakenDetail}`
      );
    } else {
      out.push(
        `- **Equivalence Gate**: **${eq.pass ? 'PASS' : 'FAIL (SEMANTIC_DRIFT)'}**` +
        ` (${eq.casesPassed}/${eq.casesTested} cases, maxAbsDiff=${eq.maxAbsDiff}, inputImmutability=${eq.inputMutationViolations === 0 ? 'OK' : `${eq.inputMutationViolations} violation(s)`})`
      );
    }
  }
  if (diff.improvements.length > 0) {
    for (const imp of diff.improvements) out.push(`- **Improved**: ${imp}`);
  }
  if (diff.regressions.length > 0) {
    for (const reg of diff.regressions) out.push(`- **REGRESSION**: ${reg}`);
  }
  out.push('');
  if (Array.isArray(diff.stageDiffs) && diff.stageDiffs.length > 0) {
    out.push('| Stage | Base | Head | Ratio | Wait (Base -> Head) | Vec Shift | Verdict Shift |');
    out.push('|---|---:|---:|---:|---|---|---|');
    for (const s of diff.stageDiffs) {
      const waitCol = (s.baseWaitUs != null || s.headWaitUs != null)
        ? `${s.baseWaitUs ?? '-'} -> ${s.headWaitUs ?? '-'} us`
        : '-';
      out.push(
        `| ${s.role} | ${s.baseUs} us | ${s.headUs} us | ${s.ratio ? `${s.ratio}x` : '-'} | ${waitCol} | \`${s.vecShift}\` | ${s.verdictShift} |`
      );
    }
    out.push('');
  }
  return out.join('\n');
}

export function formatStaticMarkdown(report) {
  const out = [];
  out.push(`# MouseTrap Static Compiler Analysis: \`${report.sourceFile}\``);
  out.push(`- **Toolchain**: ${report.toolchain.compiler} ${report.toolchain.version} (${report.toolchain.arch})`);
  out.push('');
  out.push('| Function | Lines | SIMD | Remark | Root Cause / Blocker | Mem Util | Locks |');
  out.push('|---|---|---|---|---|---:|---|');
  for (const fn of report.functions) {
    const simd = fn.vectorized ? 'AVX2 8/8' : 'scalar 1/8';
    const rem = fn.vecRemark?.tag || '-';
    const rc = fn.rootCause ? `L${fn.rootCause.line}: \`${fn.rootCause.code}\`` : (fn.vectorized ? 'vectorized' : '-');
    const locks = [
      fn.asm.mtxLocks ? `_Mtx_lock x${fn.asm.mtxLocks}@L${fn.asm.mtxLine}` : '',
      fn.asm.xchgLocks ? `xchg/lock x${fn.asm.xchgLocks}@L${fn.asm.xchgLine}` : ''
    ].filter(Boolean).join(', ') || 'none';
    out.push(`| \`${fn.fnName}\` | L${fn.lines[0]}-L${fn.lines[1]} | ${simd} | ${rem} | ${rc} | ${fn.mem.memUtilPct}% | ${locks} |`);
  }
  out.push('');
  if (report.structs && report.structs.length > 0) {
    const interesting = report.structs.filter(s => s.hasMutex || s.sameCacheLineAtomics || s.atomicFields.length >= 2);
    if (interesting.length > 0) {
      out.push('### Sync / Shared Struct Layouts');
      for (const s of interesting) {
        const note = s.hasMutex
          ? `std::mutex @ +${s.mutexFields[0].offset}B (${s.hasCv ? '+ cv' : ''})`
          : (s.sameCacheLineAtomics ? `FALSE SHARING: atomics gap ${s.atomicGap}B < 64B` : `aligned atomics gap ${s.atomicGap}B >= 64B`);
        out.push(`- \`${s.id}\` (${s.sourceFile}:L${s.lines[0]}, ${s.totalSize}B): **${note}**`);
      }
      out.push('');
    }
  }
  out.push(...formatHostFindingsMarkdown(report.hostFindings));
  out.push(...formatLineagePathsMarkdown(report.lineagePaths));
  out.push(...formatAffineStrideMarkdown(report.affineStrideFindings));
  return out.join('\n');
}

export function formatCudaMarkdown(report) {
  const out = [];
  out.push(`# MouseTrap CUDA Analysis: \`${report.sourceFile}\``);
  out.push(...formatSchemaWarningCallout(report.schemaHealth));
  out.push(`- **Toolchain**: ${report.toolchain.compiler} ${report.toolchain.version} (${report.toolchain.arch})`);
  const verdictRank = {
    GPU_REG_SPILL: 0,
    GPU_RUNTIME_STRIDE_RISK: 1,
    GPU_LOW_OCCUPANCY_REGS: 1,
    GPU_LOW_OCCUPANCY_SMEM: 1,
    GPU_LOW_OCCUPANCY_BLOCK: 1,
    GPU_SCALAR_GLOBAL_LOADS: 2,
    GPU_SYNC_HEAVY: 2,
    GPU_TENSOR_TILE_LOW_OCCUPANCY: 3,
    GPU_STATIC_OK: 4
  };
  const sortedKernels = [...report.kernels].sort((a, b) =>
    (verdictRank[a.verdict] ?? 5) - (verdictRank[b.verdict] ?? 5) ||
    ((b.spillStores || 0) + (b.spillLoads || 0)) - ((a.spillStores || 0) + (a.spillLoads || 0)) ||
    (a.occupancyPct ?? 100) - (b.occupancyPct ?? 100)
  );
  const maxRows = 20;
  const shownKernels = sortedKernels.slice(0, maxRows);
  const hiddenCount = Math.max(0, sortedKernels.length - shownKernels.length);

  out.push(`- **Kernels**: ${report.kernels.length} total${hiddenCount > 0 ? ` (showing top ${shownKernels.length} by risk; ${hiddenCount} omitted)` : ''}`);
  out.push('');
  out.push('| Kernel | Profile | Regs (Spill S/L) | Smem (Static+Dyn) | Occupancy (Limiter) | PTX Mix (TC / Mem / Sync) | Verdict |');
  out.push('|---|---|---|---:|---|---|---|');
  const shortCounts = new Map();
  for (const k of shownKernels) {
    const sn = k.shortName || k.kernelName;
    shortCounts.set(sn, (shortCounts.get(sn) || 0) + 1);
  }
  for (const k of shownKernels) {
    const sn = k.shortName || k.kernelName;
    const needsDisambig = (shortCounts.get(sn) || 0) > 1 && sn !== k.kernelName;
    const label = needsDisambig
      ? `\`${sn}\` (\`${k.kernelName.slice(0, 28)}...\`)`
      : `\`${sn}\``;
    const regsStr = k.registers != null
      ? `${k.registers} (${k.spillStores}B/${k.spillLoads}B)`
      : `n/a (local ${k.memory?.ldLocal || 0}/${k.memory?.stLocal || 0})`;
    const dynTag = k.dynamicSmemBytes > 0 ? `+${k.dynamicSmemBytes}B` : (k.hasDynamicSmem ? '+dyn?' : '');
    const smemStr = `${k.smemBytes}B${dynTag}`;
    const occStr = k.occupancyPct != null
      ? `${k.occupancyPct}% (${k.limitingFactor})`
      : `n/a (${k.limitingFactor})`;
    const c = k.compute || {};
    const m = k.memory || {};
    const s = k.syncControl || {};
    const tcParts = [];
    if (c.tensorCoreWgmma) tcParts.push(`wgmma:${c.tensorCoreWgmma}`);
    if (c.tensorCoreMma) tcParts.push(`mma:${c.tensorCoreMma}`);
    if (c.dp4aInt8) tcParts.push(`dp4a:${c.dp4aInt8}`);
    if (c.fmaF16Bf16) tcParts.push(`f16:${c.fmaF16Bf16}`);
    if (c.fmaF32) tcParts.push(`f32:${c.fmaF32}`);
    if (c.cvtOps) tcParts.push(`cvt:${c.cvtOps}`);
    if (c.sfuDivOps) tcParts.push(`sfu:${c.sfuDivOps}`);
    const memParts = [];
    if (m.tmaAsync) memParts.push(`tma:${m.tmaAsync}`);
    if (m.cpAsync) memParts.push(`cp.async:${m.cpAsync}`);
    if (m.ldMatrix) memParts.push(`ldmat:${m.ldMatrix}`);
    if (m.ldGlobalVec || m.ldGlobalScalar) memParts.push(`gld:${m.ldGlobalVec}v/${m.ldGlobalScalar}s`);
    const syncParts = [];
    if (s.barSync) syncParts.push(`bar:${s.barSync}`);
    if (s.mbarrier) syncParts.push(`mbar:${s.mbarrier}`);
    if (s.warpShuffle) syncParts.push(`shfl:${s.warpShuffle}`);
    if (s.condBranches) syncParts.push(`bra:${s.condBranches}`);
    const mixStr = [tcParts.join(' '), memParts.join(' '), syncParts.join(' ')].filter(Boolean).join(' / ') || '-';
    out.push(
      `| ${label} | ${k.kernelProfile || 'simt-fp32'} | ${regsStr} | ${smemStr} | ${occStr} | ${mixStr} | **${k.verdict}** |`
    );
  }
  out.push('');
  const withFindings = shownKernels.filter(k => (k.findings || []).length > 0);
  if (withFindings.length > 0) {
    out.push('### Mechanical Findings');
    for (const k of withFindings.slice(0, 12)) {
      const fLabel = k.shortName || k.kernelName;
      for (const f of k.findings) out.push(`- \`${fLabel}\`: ${f}`);
    }
    out.push('');
  }
  const uniqueUnc = [...new Set(report.kernels.flatMap(k => k.uncertainty || []))];
  if (uniqueUnc.length > 0) {
    out.push('### Uncertainty / Runtime Profiler Cross-Check');
    for (const u of uniqueUnc) out.push(`- ${u}`);
    out.push('');
  }
  out.push(...formatHostFindingsMarkdown(report.hostFindings));
  out.push(...formatLineagePathsMarkdown(report.lineagePaths));
  out.push(...formatAffineStrideMarkdown(report.affineStrideFindings));
  if (report.ncu) {
    out.push(formatNcuMarkdown({ ...report.ncu, sourceFile: `${report.sourceFile} + ncu` }));
  }
  if (report.nsys) {
    out.push(formatNsysMarkdown({ ...report.nsys, sourceFile: `${report.sourceFile} + nsys` }));
  }
  return out.join('\n');
}

export function formatNcuMarkdown(report) {
  const out = [];
  out.push(`# MouseTrap Nsight Compute (ncu) Analysis: \`${report.sourceFile}\``);
  out.push(...formatSchemaWarningCallout(report.schemaHealth));
  out.push(`- **Kernels**: ${(report.kernels || []).length} | **Total GPU Duration**: ${report.totalDurationUs ?? 0} us`);
  out.push('');
  out.push('| Kernel | Duration | SM % | DRAM % | Tensor % | L1/L2 Hit | Sectors/Req | Ach. Occ | Top Stall | Verdict |');
  out.push('|---|---:|---:|---:|---:|---|---:|---:|---|---|');
  for (const k of (report.kernels || []).slice(0, 20)) {
    const l12 = `${k.l1HitPct != null ? `${k.l1HitPct}%` : '-'} / ${k.l2HitPct != null ? `${k.l2HitPct}%` : '-'}`;
    const stall = k.topStall ? `${k.topStall.reason} (${k.topStall.value})` : '-';
    const ptxTag = k.staticPtx ? ` [${k.staticPtx.kernelProfile}]` : '';
    out.push(
      `| \`${k.shortName || k.kernelName}\`${ptxTag} | ${k.durationUs ?? '-'} us | ${k.smThroughputPct ?? '-'}% | ${k.dramThroughputPct ?? '-'}% | ${k.tensorPipePct ?? '-'}% | ${l12} | ${k.globalLdSectorsPerReq ?? '-'} | ${k.achievedOccupancyPct ?? '-'}% | ${stall} | **${k.verdict}** |`
    );
  }
  out.push('');
  const withFindings = (report.kernels || []).filter(k => (k.findings || []).length > 0);
  if (withFindings.length > 0) {
    out.push('### Hardware Counter Findings');
    for (const k of withFindings.slice(0, 12)) {
      for (const f of k.findings) out.push(`- \`${k.shortName || k.kernelName}\`: ${f}`);
    }
    out.push('');
  }
  const srcLines = report.uncoalescedLines || (report.kernels || []).flatMap(k => k.uncoalescedLines || []);
  if (srcLines.length > 0) {
    out.push('### Source-Line Coalescing Hotspots (`ncu --page source`)');
    out.push('| Source Line | Sectors | Excessive Sectors | Excessive % | Code |');
    out.push('|---|---:|---:|---:|---|');
    for (const sl of srcLines.slice(0, 10)) {
      out.push(`| \`${sl.basename || sl.file}:L${sl.line}\` | ${sl.sectors.toLocaleString()} | ${sl.excessiveSectors.toLocaleString()} | ${sl.excessivePct}% | \`${(sl.code || '-').slice(0, 64)}\` |`);
    }
    out.push('');
  }
  const ncuUnc = [...new Set((report.kernels || []).flatMap(k => k.uncertainty || []))];
  if (ncuUnc.length > 0) {
    out.push('### Uncertainty / Profiler Cross-Check');
    for (const u of ncuUnc) out.push(`- ${u}`);
    out.push('');
  }
  return out.join('\n');
}

export function formatNsysMarkdown(report) {
  const out = [];
  const a = report.apiSummary || {};
  const k = report.kernelSummary || {};
  const m = report.memSummary || {};
  out.push(`# MouseTrap Nsight Systems (nsys) Timeline Analysis: \`${report.sourceFile}\``);
  out.push(...formatSchemaWarningCallout(report.schemaHealth));
  out.push(`- **Verdict**: **${report.verdict}**`);
  out.push(`- **Action**: ${report.action}`);
  out.push(`- **CUDA API**: total ${a.totalApiUs ?? 0} us (sync ${a.syncApiUs ?? 0} us [${a.syncShareOfApiPct ?? 0}%], launch ${a.launchApiUs ?? 0} us [${a.launchShareOfApiPct ?? 0}%], graph rebuild ${a.graphRebuildUs ?? 0} us)`);
  out.push(`- **GPU Kernels**: total ${k.totalGpuKernelUs ?? 0} us across ${k.totalKernelInstances ?? 0} launches (avg ${k.avgKernelUs ?? '-'} us/kernel)`);
  out.push(`- **GPU Transfers**: H2D ${m.h2dUs ?? 0} us, D2H ${m.d2hUs ?? 0} us, P2P ${m.p2pUs ?? 0} us, D2D ${m.d2dUs ?? 0} us (cross-bus ${m.transferShareOfGpuPct ?? 0}% of GPU sum)`);
  out.push('');
  if ((report.findings || []).length > 0) {
    out.push('### Timeline Findings');
    for (const f of report.findings) out.push(`- ${f}`);
    out.push('');
  }
  if ((k.topKernels || []).length > 0) {
    out.push('| Top Kernel | Total Time | Launches | Avg Time |');
    out.push('|---|---:|---:|---:|');
    for (const tk of k.topKernels) {
      out.push(`| \`${tk.shortName || tk.name}\` | ${tk.totalUs} us | ${tk.count} | ${tk.avgUs} us |`);
    }
    out.push('');
  }
  if ((report.uncertainty || []).length > 0) {
    out.push('### Uncertainty / Summary CSV Limits');
    for (const u of report.uncertainty) out.push(`- ${u}`);
    out.push('');
  }
  return out.join('\n');
}

export function formatPythonMarkdown(report) {
  const out = [];
  const s = report.summary || {};
  out.push(`# MouseTrap Python Bottleneck Analysis: \`${report.sourceFile}\``);
  out.push(...formatSchemaWarningCallout(report.schemaHealth));
  out.push(
    `- **Verdict**: **${report.verdict}** (\`${report.confidence}\`)` +
    ` | **Parser**: ${s.parser || '-'}${s.pythonVersion ? ` (${s.pythonVersion})` : ''}` +
    (s.lutRuleCount != null ? ` | **LUT**: ${s.lutRuleCount > 0 ? `${s.lutRuleCount} rules (${(s.lutFiles || []).length} file${(s.lutFiles || []).length === 1 ? '' : 's'})` : 'none (profiler/AST only)'}` : '') +
    (s.traceWallUs != null ? ` | **Trace Wall**: ${s.traceWallUs} us | **GPU Util**: ${s.gpuUtilizationPct ?? 0}% (idle gap ${s.gpuIdleGapUs ?? 0} us)` : '')
  );
  out.push(`- **Action**: ${report.action}`);
  if (s.traceWallUs != null) {
    out.push(
      `- **Kineto Timeline**: GPU kernels ${s.totalGpuKernelUs ?? 0} us (${s.kernelInstances ?? 0} launches, avg ${s.avgKernelUs ?? '-'} us) | ` +
      `CUDA sync ${s.totalSyncUs ?? 0} us | launch API ${s.totalLaunchUs ?? 0} us | ` +
      `memcpy ${s.totalMemcpyUs ?? 0} us (pageable ${s.totalPageableMemcpyUs ?? 0} us)`
    );
  }
  if (s.dynamo) {
    out.push(
      `- **torch._dynamo**: graphs ${s.dynamo.graphCount ?? '-'} | graph breaks **${s.dynamo.graphBreakCount}** | ` +
      `recompiles **${s.dynamo.recompileCount}**${s.dynamo.cacheLimitHit ? ' (cache_size_limit HIT)' : ''}`
    );
  }
  if (s.cpuProf) {
    out.push(
      `- **CPU Profiler**: Python ${s.cpuProf.pythonShareOfCpuPct ?? s.cpuProf.pythonPct ?? 0}% vs Native C/CUDA ${s.cpuProf.nativeShareOfCpuPct ?? s.cpuProf.nativePct ?? 0}%` +
      (s.cpuProf.threadsProfiled > 1 ? ` | threads profiled: ${s.cpuProf.threadsProfiled}` : '') +
      (s.cpuProf.maxCopyMbS ? ` | max copy ${s.cpuProf.maxCopyMbS} MB/s` : '')
    );
  }
  out.push('');

  const prios = report.priorities || [];
  if (prios.length > 0) {
    out.push(report.confidence === 'profiler-confirmed'
      ? '### Confirmed Critical-Path Findings (Ranked by Wall Share)'
      : '### Static AST + Mechanical Trait LUT Candidates (`static-heuristic`)');
    out.push('| Location | Wall Share | Verdict | LUT / Trait | Fix Pattern |');
    out.push('|---|---:|---|---|---|');
    for (const p of prios) {
      const loc = p.target || `${report.sourceFile}:${p.line} (${p.func})`;
      const share = p.wallSharePct != null ? `${p.wallSharePct}%` : 'unmeasured';
      const lutTag = p.ruleId ? `\`${p.ruleId}\` (${p.trait})` : '-';
      out.push(`| \`${loc}\` | ${share} | **${p.verdict}** | ${lutTag} | ${p.action} |`);
    }
    out.push('');
    for (let i = 0; i < Math.min(prios.length, 8); i++) {
      const p = prios[i];
      const loc = p.target || `${report.sourceFile}:${p.line} (${p.func})`;
      out.push(`${i + 1}. **[${p.verdict}] \`${loc}\`** (${p.confidence})`);
      if (p.code) out.push(`   - **Code**: \`${p.code}\``);
      out.push(`   - **Evidence**: ${p.evidence}`);
      out.push(`   - **Action**: ${p.action}`);
    }
    out.push('');
  }

  const chains = report.opChains || [];
  if (chains.length > 0) {
    out.push('### Fast-Route Op-Chain Candidates & Static In-place Safety Pre-Check');
    out.push('| Location | Pattern | Route / Lineage | Static In-place Safety | Runtime Gate |');
    out.push('|---|---|---|---|---|');
    for (const ch of chains) {
      const stepsRoute = (ch.steps || []).map(st => st?.callee || st?.ruleId || '').filter(Boolean).join(' -> ');
      const route = ch.domains?.length ? ch.domains.join(' -> ') : (stepsRoute || ch.ruleId || '-');
      out.push(`| \`${ch.target}\` | **${ch.pattern}** | \`${route}\` | **${ch.staticSafety}** | \`verify_equivalence\` |`);
    }
    out.push('');
    for (let i = 0; i < Math.min(chains.length, 6); i++) {
      const ch = chains[i];
      out.push(`${i + 1}. **[${ch.pattern}] \`${ch.target}\`** (Safety: \`${ch.staticSafety}\`)`);
      out.push(`   - **Chain**: ${ch.explanation}`);
      const reasonsText = Array.isArray(ch.safetyReasons) && ch.safetyReasons.length > 0
        ? ch.safetyReasons.join(' ')
        : (ch.explanation || '-');
      out.push(`   - **Safety Pre-Check**: ${reasonsText}`);
      out.push(`   - **Action**: ${ch.action}`);
    }
    out.push('');
  }

  out.push(...formatLineagePathsMarkdown(report.lineagePaths));

  const warns = report.wastedEffortWarnings || [];
  if (warns.length > 0) {
    out.push('### Wasted-Effort Guard (`PY_NON_CRITICAL_COLD` — Do NOT Optimize First)');
    for (const w of warns) {
      out.push(`- **\`${w.target}\`** (${w.wallSharePct}% wall): ${w.reason}`);
    }
    out.push('');
  }

  const topK = report.topKernels || [];
  if (topK.length > 0) {
    out.push('### Top Correlated GPU Kernels (Handoff Targets)');
    out.push('| Kernel | Total Time | Launches | Avg Time |');
    out.push('|---|---:|---:|---:|');
    for (const k of topK.slice(0, 8)) {
      out.push(`| \`${k.shortName || k.name}\` | ${k.totalUs} us | ${k.count} | ${k.avgUs} us |`);
    }
    out.push('');
  }

  const layouts = report.tensorLayouts || [];
  if (layouts.length > 0) {
    out.push('### Captured Runtime Tensor/Array Layouts (Zero-Touch Sniffer)');
    out.push('| Location | Arg | Shape | Strides (elems) | Contiguous | Device | Dynamic |');
    out.push('|---|---|---|---|---|---|---|');
    for (const tl of layouts.slice(0, 10)) {
      out.push(`| \`${tl.basename || tl.file}:L${tl.line} (${tl.func})\` | \`${tl.argName}\` | \`[${(tl.shape || []).join(', ')}]\` | \`[${(tl.strides || []).join(', ')}]\` | ${tl.isContiguous ? 'yes' : `**NO** (inner=${tl.innerStride})`} | ${tl.device} | ${tl.dynamicShape ? 'yes' : 'no'} |`);
    }
    out.push('');
  }

  const unc = report.uncertainty || [];
  if (unc.length > 0) {
    out.push('### Uncertainty / Profiler Cross-Check');
    for (const u of unc) out.push(`- ${u}`);
    out.push('');
  }

  return out.join('\n');
}

export function formatProjectStaticMarkdown(report) {
  const out = [];
  const fsInfo = report.filesScanned || {};
  out.push(`# MouseTrap Multi-File Project Static Analysis: \`${report.sourceFile}\``);
  out.push(
    `- **Files Scanned**: ${fsInfo.total ?? 0} total (${fsInfo.cpp ?? 0} C++, ${fsInfo.cuda ?? 0} CUDA, ${fsInfo.headers ?? 0} headers, ${fsInfo.python ?? 0} Python; ${fsInfo.compiledTus ?? 0} TUs compiled)` +
    (report.compileCommandsPath ? ` | **compile_commands.json**: \`${report.compileCommandsPath}\`` : '')
  );
  out.push('');

  out.push(...formatHostFindingsMarkdown(report.hostFindings));
  out.push(...formatLineagePathsMarkdown(report.lineagePaths));
  out.push(...formatAffineStrideMarkdown(report.affineStrideFindings));

  if ((report.functions || []).length > 0) {
    out.push('### Compiled C++ Functions (Vectorization & Locks)');
    out.push('| File | Function | Lines | SIMD | Remark | Root Cause / Blocker | Mem Util | Locks |');
    out.push('|---|---|---|---|---|---|---:|---|');
    for (const fn of report.functions.slice(0, 30)) {
      const simdName = fn.simdLabel || 'AVX2';
      const maxL = fn.maxLanes || 8;
      const simd = fn.vectorized ? `${simdName} ${fn.lanes}/${maxL}` : `scalar 1/${maxL}`;
      const rem = fn.vecRemark?.tag || '-';
      const rc = fn.rootCause ? `L${fn.rootCause.line}: \`${fn.rootCause.code}\`` : (fn.vectorized ? 'vectorized' : '-');
      const locks = [
        fn.asm?.mtxLocks ? `_Mtx_lock x${fn.asm.mtxLocks}@L${fn.asm.mtxLine}` : '',
        fn.asm?.xchgLocks ? `xchg/lock x${fn.asm.xchgLocks}@L${fn.asm.xchgLine}` : ''
      ].filter(Boolean).join(', ') || 'none';
      out.push(`| \`${fn.sourceFile || '-'}\` | \`${fn.fnName}\` | L${fn.lines[0]}-L${fn.lines[1]} | ${simd} | ${rem} | ${rc} | ${fn.mem?.memUtilPct ?? 0}% | ${locks} |`);
    }
    out.push('');
  }

  if ((report.structs || []).length > 0) {
    const interesting = report.structs.filter(s => s.hasMutex || s.sameCacheLineAtomics || s.atomicFields.length >= 2);
    if (interesting.length > 0) {
      out.push('### Sync / Shared Struct Layouts');
      for (const s of interesting) {
        const note = s.hasMutex
          ? `std::mutex @ +${s.mutexFields[0].offset}B (${s.hasCv ? '+ cv' : ''})`
          : (s.sameCacheLineAtomics ? `FALSE SHARING: atomics gap ${s.atomicGap}B < 64B` : `aligned atomics gap ${s.atomicGap}B >= 64B`);
        out.push(`- \`${s.id}\` (${s.sourceFile}:L${s.lines[0]}, ${s.totalSize}B): **${note}**`);
      }
      out.push('');
    }
  }

  if ((report.pythonSummaries || []).length > 0) {
    out.push('### Python Static Candidates');
    for (const p of report.pythonSummaries) {
      out.push(`- \`${p.file}\`: **${p.verdict}** (${p.staticCandidateCount} LUT candidates, ${p.opChainCount} op chains)`);
    }
    out.push('');
  }

  return out.join('\n');
}

export function formatAgentPlanMarkdown(agentPlan) {
  if (!agentPlan || typeof agentPlan !== 'object') return '';
  const out = [];
  out.push('### Agent Next-Step Plan');
  out.push(`- **Status**: \`${agentPlan.status}\`` + (agentPlan.stopReason ? ` — ${agentPlan.stopReason}` : ''));
  if (agentPlan.scaleWarning) {
    out.push(`- **Scale Warning**: \`${agentPlan.scaleWarning}\``);
  }
  if (agentPlan.primaryTarget) {
    const pt = agentPlan.primaryTarget;
    const gainNote = pt.expectedMaxWallGainPct != null ? ` (max wall gain ~${pt.expectedMaxWallGainPct}%)` : '';
    out.push(`- **Primary Target** (\`${pt.kind}\`): **[${pt.verdict}] \`${pt.target}\`**${gainNote}`);
    out.push(`  - **Action**: ${pt.action}`);
    if (pt.requiredContractChecks?.length > 0) {
      out.push(`  - **Contract Checks**: ${pt.requiredContractChecks.join(' | ')}`);
    }
  }
  const safetyBlocks = Array.isArray(agentPlan.safetyBlocks) ? agentPlan.safetyBlocks : [];
  const lowRoiWarnings = Array.isArray(agentPlan.lowRoiWarnings) ? agentPlan.lowRoiWarnings : [];
  if (safetyBlocks.length > 0) {
    out.push(`- **Safety Blocks (Do NOT Violate, ${safetyBlocks.length})**:`);
    for (const d of safetyBlocks.slice(0, 6)) {
      out.push(`  - \`${d.target}\`: ${d.reason}`);
    }
  }
  if (lowRoiWarnings.length > 0) {
    out.push(`- **Low-ROI Warnings (${lowRoiWarnings.length})**:`);
    for (const d of lowRoiWarnings.slice(0, 6)) {
      out.push(`  - \`${d.target}\`: ${d.reason}`);
    }
  } else if (safetyBlocks.length === 0 && agentPlan.doNotTouch?.length > 0) {
    out.push(`- **Do NOT Touch (${agentPlan.doNotTouch.length})**:`);
    for (const d of agentPlan.doNotTouch.slice(0, 6)) {
      out.push(`  - \`${d.target}\`: ${d.reason}`);
    }
  }
  if (agentPlan.notes?.length > 0) {
    out.push(`- **Notes**: ${agentPlan.notes.join(' | ')}`);
  }
  if (agentPlan.verificationSteps?.length > 0) {
    out.push(`- **Verification**: ${agentPlan.verificationSteps.join(' -> ')}`);
  }
  out.push('');
  return out.join('\n');
}

export function formatBinaryUnprobedMarkdown(report) {
  const out = [];
  out.push(`# MouseTrap Zero-Probe Binary Analysis: \`${report.sourceFile}\``);
  out.push(...formatSchemaWarningCallout(report.schemaHealth));
  out.push(
    `- **Binary**: \`${report.binPath}\` (exit ${report.binaryExitCode ?? 0}, zero \`mousetrap_probe.h\` instrumentation)` +
    (report.compileCommandsPath ? ` | **compile_commands.json**: \`${report.compileCommandsPath}\`` : '')
  );
  if ((report.notes || []).length > 0) {
    for (const n of report.notes) out.push(`- **Note**: ${n}`);
  }
  out.push('');
  if ((report.perfHotspots || []).length > 0) {
    out.push('### Linux `perf` Hotspots (`srcline`, `symbol`)');
    out.push('| Overhead | Source Line | Symbol |');
    out.push('|---:|---|---|');
    for (const h of report.perfHotspots.slice(0, 12)) {
      out.push(`| ${h.overheadPct}% | \`${h.srcline}\` | \`${h.symbol}\` |`);
    }
    out.push('');
  }
  out.push(...formatHostFindingsMarkdown(report.hostFindings));
  out.push(...formatLineagePathsMarkdown(report.lineagePaths));
  out.push(...formatAffineStrideMarkdown(report.affineStrideFindings));
  if ((report.functions || []).length > 0) {
    out.push('### Compiled C++ Functions (Vectorization & Locks)');
    out.push('| File | Function | Lines | SIMD | Remark | Root Cause / Blocker |');
    out.push('|---|---|---|---|---|---|');
    for (const fn of report.functions.slice(0, 20)) {
      const simdName = fn.simdLabel || 'AVX2';
      const maxL = fn.maxLanes || 8;
      const simd = fn.vectorized ? `${simdName} ${fn.lanes}/${maxL}` : `scalar 1/${maxL}`;
      const rc = fn.rootCause ? `L${fn.rootCause.line}: \`${fn.rootCause.code}\`` : (fn.vectorized ? 'vectorized' : '-');
      out.push(`| \`${fn.sourceFile || '-'}\` | \`${fn.fnName}\` | L${fn.lines[0]}-L${fn.lines[1]} | ${simd} | ${fn.vecRemark?.tag || '-'} | ${rc} |`);
    }
    out.push('');
  }
  if (report.ncu) out.push(formatNcuMarkdown({ ...report.ncu, sourceFile: `${report.sourceFile} + ncu` }));
  if (report.nsys) out.push(formatNsysMarkdown({ ...report.nsys, sourceFile: `${report.sourceFile} + nsys` }));
  return out.join('\n');
}

export function formatAccelMarkdown(accel, title = null) {
  if (!accel || typeof accel !== 'object') return '';
  const s = accel.summary || {};
  const t = accel.target || {};
  const out = [];
  out.push(title ? `# ${title}` : `## Accelerator Analysis: \`${t.name || accel.profileName || t.kind || 'custom'}\``);
  out.push(...formatSchemaWarningCallout(accel.schemaHealth));
  out.push(
    `- **Target**: ${t.name || accel.profileName || 'custom'} (\`${t.kind || 'custom'}\`)` +
    (t.sramBytes ? ` | **On-chip SRAM**: ${t.sramBytes} B` : '') +
    (t.dramBandwidthGBs ? ` | **DRAM BW**: ${t.dramBandwidthGBs} GB/s` : '') +
    ` | **Verdict**: \`${accel.verdict}\``
  );
  out.push(
    `- **Steady Wall**: ${s.steadyWallUs ?? s.traceWallUs ?? 0} us (total trace ${s.traceWallUs ?? 0} us${s.coldInitCompileUs ? `, coldInit ${s.coldInitCompileUs} us / ${s.coldInitSharePct ?? 0}%` : ''})` +
    ` | **Device Compute**: ${s.deviceUtilPct ?? 0}% (Matrix ${s.matrixUtilPct ?? 0}%, SFU ${s.sfuSharePct ?? 0}%)` +
    ` | **DMA Overlap**: ${s.dmaComputeOverlapPct ?? 0}% | **Sync Idle**: ${s.syncIdleUs ?? 0} us`
  );
  if (accel.irSummary) {
    const ir = accel.irSummary;
    out.push(
      `- **IR Summary** (\`${ir.irFormat}\`): matrix=${ir.matrixOps}, special_fn=${ir.specialFnOps}, dma=${ir.dmaOps}, spill=${ir.spillOps}` +
      (ir.maxIrWorkingSetBytes != null ? `, maxIrWorkingSet=${ir.maxIrWorkingSetBytes} B` : '')
    );
  }
  out.push(
    `- **Patterns**: fallbackSplits=${s.fallbackSplits ?? 0}, steadyCompiles=${s.steadyStateCompileCount ?? 0} (cold=${s.coldInitCompileCount ?? 0}), unfusedRoundtrips=${s.unfusedDramRoundtrips ?? 0}` +
    (s.maxWorkingSetBytes != null ? `, maxWorkingSet=${s.maxWorkingSetBytes} B` : '')
  );
  out.push('');
  out.push('| Execution Lane | Union Busy (us) | Wall Share |');
  out.push('|---|---:|---:|');
  out.push(`| \`matrix_compute\` | ${s.matrixBusyUs ?? 0} | ${s.matrixUtilPct ?? 0}% |`);
  out.push(`| \`special_fn\` | ${s.sfuBusyUs ?? 0} | ${s.sfuSharePct ?? 0}% |`);
  out.push(`| \`dma_dram_sram\` | ${s.dmaDramSramBusyUs ?? 0} | - |`);
  out.push(`| \`dma_h2d\` | ${s.dmaH2dBusyUs ?? 0} | - |`);
  out.push(`| \`dma_d2h\` | ${s.dmaD2hBusyUs ?? 0} | - |`);
  out.push(`| \`host_fallback\` | ${s.hostFallbackBusyUs ?? 0} | ${s.hostFallbackSharePct ?? 0}% |`);
  out.push(`| \`compile_or_capture\` (steady) | ${s.steadyStateCompileUs ?? 0} | ${s.steadyStateCompileSharePct ?? 0}% |`);
  out.push(`| \`sync_wait\` | ${s.syncWaitBusyUs ?? 0} | ${s.syncWaitSharePct ?? 0}% |`);
  out.push('');
  if ((accel.findings || []).length > 0) {
    out.push('### Findings');
    for (const f of accel.findings) out.push(`- ${f}`);
    out.push('');
  }
  if (accel.action) {
    out.push(`- **Action**: ${accel.action}`);
    out.push('');
  }
  if ((accel.uncertainty || []).length > 0) {
    out.push('### Uncertainty');
    for (const u of accel.uncertainty) out.push(`- ${u}`);
    out.push('');
  }
  return out.join('\n');
}

export function formatSystemHarmonyMarkdown(sys, title = null) {
  if (!sys || typeof sys !== 'object') return '';
  const ev = sys.evidence || {};
  const e2e = ev.e2eSummary || {};
  const ch = ev.contentionAndHeadroom || {};
  const ob = ev.observerBias || {};
  const out = [];
  out.push(title ? `# ${title}` : `## System Harmony Evidence: \`${sys.profileName || 'system'}\``);
  out.push(...formatSchemaWarningCallout(sys.schemaHealth));
  out.push(
    `- **Status**: \`${sys.status}\`` +
    (sys.wallUs != null ? ` | **Wall**: ${sys.wallUs} us` : '') +
    (sys.throughputOpsPerSec != null ? ` | **Throughput**: ${sys.throughputOpsPerSec} ops/s` : '') +
    (e2e.p50Us != null ? ` | **E2E p50/p99**: ${e2e.p50Us} / ${e2e.p99Us ?? '-'} us${e2e.p99Reliable === false ? ' *(p99 low-n)*' : ''}` : '')
  );
  out.push(
    `- **Concurrency & Headroom**: peakCpuThreads=${ch.peakConcurrentCpuThreads ?? 0}` +
    (ch.physicalCores != null ? ` / ${ch.physicalCores} cores (headroom=${ch.coreHeadroom ?? 0})` : '') +
    ` | **Observer Bias**: ${ob.observerBiasRisk || 'low'} (\`${ob.collectionMethod || 'unknown'}\`, ${ob.eventsPerMsPerThread ?? 0} ev/ms/thr)`
  );
  out.push('');
  const stages = Array.isArray(ev.stageBreakdown) ? ev.stageBreakdown : [];
  if (stages.length > 0) {
    out.push('| Stage | Kind | Critical | Util | Headroom | p50 (us) | p99 (us) | Queue% | Lock% | IPC% | Drops |');
    out.push('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const st of stages) {
      out.push(
        `| \`${st.id}\` | ${st.kind} | ${st.outputCritical ? 'yes' : 'no'} | ${st.utilPct}% | ${st.headroomPct}% | ${st.p50Us ?? '-'} | ${st.p99Us ?? '-'} | ${st.queueWaitSharePct ?? st.queueSharePct ?? 0}% | ${st.lockWaitSharePct ?? st.lockSharePct ?? 0}% | ${st.ipcSharePct ?? 0}% | ${st.droppedItems ?? 0} |`
      );
    }
    out.push('');
  }
  if ((sys.contractViolations || []).length > 0) {
    out.push('### Declared Contract Violations');
    for (const v of sys.contractViolations) out.push(`- **[${v.code}]** ${v.detail}`);
    out.push('');
  }
  const orderingSummary = Array.isArray(ev.orderingSummary) ? ev.orderingSummary : [];
  if (orderingSummary.length > 0) {
    out.push('### Ordering Contracts');
    out.push('| Contract | Kind | Mechanism | Status | Detail |');
    out.push('|---|---|---|---|---|');
    for (const o of orderingSummary) {
      let detail = '-';
      if (o.kind === 'happens_before') {
        detail = `${o.beforeStage} -> ${o.afterStage} (pairs=${o.matchedPairs}, violations=${o.violationCount}, minMargin=${o.minMarginUs ?? '-'} us)`;
      } else if (o.kind === 'monotonic_seq') {
        detail = `stage=${o.stage} (checked=${o.checkedCount}, violations=${o.violationCount})`;
      } else if (o.kind === 'mutual_exclusion') {
        detail = `${o.stageA} <-> ${o.stageB} (overlaps=${o.overlapCount}, maxOverlap=${o.maxOverlapUs ?? 0} us)`;
      }
      out.push(`| \`${o.id}\` | \`${o.kind}\` | \`${o.mechanism}\` | \`${o.status}\` | ${detail} |`);
    }
    out.push('');
  }
  const teardownNearMisses = Array.isArray(ev.teardownNearMisses) ? ev.teardownNearMisses : [];
  if (teardownNearMisses.length > 0) {
    out.push('### Teardown Boundary Near-Misses (`TEARDOWN_INFLIGHT_NEAR_MISS`)');
    for (const nm of teardownNearMisses) {
      out.push(
        `- \`${nm.stageId}\` near \`${nm.teardownStageId}\`: nearMissCount=${nm.nearMissCount}, overlapCount=${nm.overlapCount}, minGap=${nm.minGapUs} us (window +/-${nm.nearMissWindowUs} us)`
      );
    }
    out.push('');
  }
  if ((sys.observations || []).length > 0) {
    out.push('### Neutral Observations');
    for (const o of sys.observations) out.push(`- **[${o.code}]** ${o.detail}`);
    out.push('');
  }
  if ((sys.decisionPoints || []).length > 0) {
    out.push('### Decision Points');
    for (const dp of sys.decisionPoints) out.push(`- ${dp}`);
    out.push('');
  }
  if ((sys.uncertainty || []).length > 0) {
    out.push('### Uncertainty & Observer Bias');
    for (const u of sys.uncertainty) out.push(`- ${u}`);
    out.push('');
  }
  return out.join('\n');
}

export function formatFullReportMarkdown(report) {
  const appendPlan = (md) => {
    let outMd = md;
    if (report?.mode !== 'accel' && report?.accelAnalysis) {
      outMd = `${outMd}\n${formatAccelMarkdown(report.accelAnalysis)}`;
    }
    if (report?.mode !== 'system-harmony' && report?.systemHarmony) {
      outMd = `${outMd}\n${formatSystemHarmonyMarkdown(report.systemHarmony)}`;
    }
    if (Array.isArray(report?.hwWarnings) && report.hwWarnings.length > 0) {
      const hwBlock = [
        '> [HW CALIBRATION]',
        ...report.hwWarnings.map(w => `> - ${w}`),
        ''
      ].join('\n');
      outMd = `${hwBlock}\n${outMd}`;
    }
    if (!report?.agentPlan) return outMd;
    return `${outMd}\n${formatAgentPlanMarkdown(report.agentPlan)}`;
  };
  if (report.mode === 'system-harmony') return appendPlan(formatSystemHarmonyMarkdown(report.systemHarmony, `MouseTrap System Harmony Report: \`${report.sourceFile}\``));
  if (report.mode === 'accel') return appendPlan(formatAccelMarkdown(report.accelAnalysis, `MouseTrap Accelerator Analysis: \`${report.sourceFile}\``));
  if (report.mode === 'binary-unprobed') return appendPlan(formatBinaryUnprobedMarkdown(report));
  if (report.mode === 'project-static') return appendPlan(formatProjectStaticMarkdown(report));
  if (report.mode === 'python') return appendPlan(formatPythonMarkdown(report));
  if (report.mode === 'ncu') return appendPlan(formatNcuMarkdown(report));
  if (report.mode === 'nsys') return appendPlan(formatNsysMarkdown(report));
  if (report.mode === 'cuda') return appendPlan(formatCudaMarkdown(report));
  if (report.mode === 'static') return appendPlan(formatStaticMarkdown(report));
  const out = [];
  out.push(`# MouseTrap Bottleneck Report: \`${report.sourceFile}\``);
  out.push(
    `- **Toolchain**: ${report.toolchain.compiler} ${report.toolchain.version} (${report.toolchain.arch})` +
    ` | **Peak BW Ref**: ${report.peakBwGBs} GB/s` +
    ` | **Runs**: ${report.runs.length}`
  );
  out.push('');
  if (report.diff) {
    out.push(formatDiffMarkdown(report.diff));
  }
  const isPython = report.language === 'python';
  for (const run of report.runs) {
    out.push(formatRunMarkdown(run, { isPython }));
  }
  if (!isPython && report.hostFindings?.length > 0) {
    out.push(...formatHostFindingsMarkdown(report.hostFindings));
  }
  if (isPython && report.pythonAnalysis) {
    out.push(formatPythonMarkdown({ ...report.pythonAnalysis, sourceFile: report.sourceFile }));
  }
  return appendPlan(out.join('\n'));
}
