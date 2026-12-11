/**
 * mousetrap · Compact Markdown & Agent-Friendly Diagnostic Reporter
 * Designed for low token footprint when ingested by AI coding agents,
 * while staying immediately readable in terminals and GitHub PRs.
 */

export function formatRunMarkdown(run) {
  const out = [];
  out.push(`## Run: \`${run.id}\``);
  out.push(
    `- **Wall**: **${run.wallUs} us/iter**` +
    (run.fpsCeiling ? ` (~${run.fpsCeiling.toLocaleString()} iter/s)` : '') +
    ` | **Critical Thread**: \`${run.criticalThread}\` (${run.criticalThreadComputeUs} us)` +
    (run.threads.length > 1 ? ` | **Sync Overhead**: ${run.syncOverheadUs} us (${run.syncOverheadPct}%)` : '') +
    ` | **Status**: ${run.pass ? 'PASS' : 'FAIL'}`
  );
  out.push('');

  // Stage table
  out.push('| Stage | Thread | Compute | Wait | SIMD / Remark | Eff. BW | Verdict |');
  out.push('|---|---|---:|---:|---|---:|---|');
  for (const st of run.stages) {
    const simdName = st.facts?.simdLabel || 'AVX2';
    const maxL = st.facts?.maxLanes || 8;
    const vecStr = st.facts?.found
      ? `${st.facts.vectorized ? `${simdName} ${st.facts.lanes}/${maxL}` : `scalar 1/${maxL}`} (${st.facts.vecRemark?.tag || (st.facts.vectorized ? 'vec' : '-')})`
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
  out.push(
    `- **Wall**: ${diff.baseWallUs} us -> **${diff.headWallUs} us** (${diff.wallDeltaUs >= 0 ? '+' : ''}${diff.wallDeltaUs} us, **${diff.speedup}x**)`
  );
  out.push(`- **Bottleneck Shift**: ${diff.bottleneckShift}`);
  if (diff.improvements.length > 0) {
    for (const imp of diff.improvements) out.push(`- **Improved**: ${imp}`);
  }
  if (diff.regressions.length > 0) {
    for (const reg of diff.regressions) out.push(`- **REGRESSION**: ${reg}`);
  }
  out.push('');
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
  return out.join('\n');
}

export function formatCudaMarkdown(report) {
  const out = [];
  out.push(`# MouseTrap CUDA Analysis: \`${report.sourceFile}\``);
  out.push(`- **Toolchain**: ${report.toolchain.compiler} ${report.toolchain.version} (${report.toolchain.arch})`);
  out.push('');
  out.push('| Kernel | Regs | Spills (S/L) | Smem | Occupancy | Coalescing | Branches | Verdict |');
  out.push('|---|---:|---|---:|---:|---:|---:|---|');
  for (const k of report.kernels) {
    out.push(
      `| \`${k.kernelName}\` | ${k.registers} | ${k.spillStores}B / ${k.spillLoads}B | ${k.smemBytes}B | ${k.occupancyPct}% | ${k.coalescingPct}% (x${k.ptxStrideElems}) | ${k.condBranches} | **${k.verdict}** |`
    );
  }
  out.push('');
  return out.join('\n');
}

export function formatFullReportMarkdown(report) {
  if (report.mode === 'cuda') return formatCudaMarkdown(report);
  if (report.mode === 'static') return formatStaticMarkdown(report);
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
  for (const run of report.runs) {
    out.push(formatRunMarkdown(run));
  }
  return out.join('\n');
}
