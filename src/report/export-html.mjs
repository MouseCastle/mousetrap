/**
 * mousetrap · Lightweight Static Single-File HTML Export Report (`--export-html`)
 * Pure read-only shareable diagnostic report (zero animations, zero heavy canvas maintenance).
 */

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function badgeClass(verdict) {
  switch (verdict) {
    case 'SIMD_BLOCKED':
    case 'SYNC_LOCK_BOUND':
    case 'PY_IMPLICIT_GPU_SYNC':
    case 'PY_GRAPH_BREAK':
    case 'PY_DYNAMIC_RECOMPILE':
    case 'RUNTIME_LOOP_SLOT_CLOBBER':
    case 'RUNTIME_PTR_STABILITY_VIOLATION':
    case 'BLOCK_LOOP_SLOT_CLOBBER':
    case 'ACCEL_SRAM_WORKING_SET_SPILL':
    case 'ACCEL_RECOMPILE_STORM':
    case 'SLO_CONTRACT_VIOLATED':
    case 'ORDERING_CONTRACT_VIOLATED':
    case 'CONTRACT_FAILED': return 'b-crit';
    case 'MEMORY_BW_BOUND':
    case 'PY_LAUNCH_OVERHEAD':
    case 'PY_PAGEABLE_OR_HIDDEN_COPY':
    case 'PY_CPU_STARVATION':
    case 'PY_INTERPRETER_LOOP_BOUND':
    case 'WARN_ATTR_PTR_REBIND':
    case 'PINNED_HOST_ALLOC_CHURN':
    case 'GPU_ALLOC_CHURN':
    case 'ACCEL_CPU_FALLBACK_SPLIT':
    case 'ACCEL_UNFUSED_DRAM_ROUNDTRIP':
    case 'ACCEL_SFU_DOMINATED':
    case 'ACCEL_DMA_SERIALIZED':
    case 'ACCEL_SYNC_STALL':
    case 'ACCEL_HOST_STARVATION':
    case 'ACTION_REQUIRED': return 'b-high';
    case 'SYNC_OVERHEAD':
    case 'COMPUTE_BOUND':
    case 'PY_HOT_FUNCTION':
    case 'GPU_VERIFY_OVERLAP':
    case 'NCU_VERIFY_COALESCING':
    case 'ACCEL_VERIFY_OVERLAP':
    case 'DECISION_REQUIRED':
    case 'VERIFY_CAUSE':
    case 'VERIFY_SCHEMA':
    case 'NO_USABLE_EVIDENCE':
    case 'PY_NATIVE_KERNEL_HANDOFF':
    case 'PY_STATIC_CANDIDATES': return 'b-med';
    case 'NON_CRITICAL_IDLE':
    case 'PY_NON_CRITICAL_COLD':
    case 'STATIC_CLEAN': return 'b-idle';
    default: return 'b-low';
  }
}

function renderRunSection(run) {
  const maxUs = Math.max(run.wallUs, ...run.stages.map(s => s.us), 1);
  const rows = run.stages.map(st => {
    const barW = Math.max(2, Math.round((st.us / maxUs) * 100));
    const waitW = st.waitUs != null ? Math.min(100 - barW, Math.round((st.waitUs / maxUs) * 100)) : 0;
    const isExtUnknown = Boolean(
      st.diagnosis?.externalCallSimdUnknown ||
      (st.facts?.found && !st.facts.vectorized && !st.facts.vecRemark && Array.isArray(st.facts.allRemarks) && st.facts.allRemarks.length === 0 && (st.facts.asm?.ymms || 0) === 0)
    );
    const vecTag = st.facts?.found
      ? (isExtUnknown ? 'external (SIMD unknown)' : `${st.facts.vectorized ? 'AVX2 8/8' : 'scalar 1/8'} · ${st.facts.vecRemark?.tag || '-'}`)
      : '-';
    const rcHtml = st.facts?.rootCause
      ? `<div class="rc">Root cause L${st.facts.rootCause.line}: <code>${esc(st.facts.rootCause.code)}</code></div>`
      : '';
    const asmHtml = (st.facts?.asm?.snippet?.length)
      ? `<details class="asm"><summary>ASM (${st.facts.asm.ymms} ymm, ${st.facts.asm.mtxLocks} _Mtx_lock)</summary><pre>${esc(st.facts.asm.snippet.join('\n'))}</pre></details>`
      : '';
    return `
      <tr>
        <td>
          <strong>${esc(st.role)}</strong> <span class="mono muted">${esc(st.id)}</span>
          ${rcHtml}
          ${asmHtml}
        </td>
        <td class="mono">${esc(st.thread)}${st.isCriticalThread ? ' <span class="crit-star" title="Critical Thread">★</span>' : ''}</td>
        <td class="num">
          <strong>${st.us} μs</strong> <span class="muted">(${st.pctOfCompute}%)</span>
          <div class="bar-track" title="Compute ${st.us}us / Wait ${st.waitUs ?? 0}us">
            <div class="bar-compute ${badgeClass(st.diagnosis.verdict)}" style="width:${barW}%"></div>
            ${waitW > 0 ? `<div class="bar-wait" style="width:${waitW}%"></div>` : ''}
          </div>
        </td>
        <td class="num">${st.waitUs != null ? `${st.waitUs} μs` : '<span class="muted">-</span>'}</td>
        <td class="mono">${esc(vecTag)}</td>
        <td class="num">${st.diagnosis.effectiveGBs != null ? `${st.diagnosis.effectiveGBs} GB/s` : '<span class="muted">-</span>'}</td>
        <td><span class="badge ${badgeClass(st.diagnosis.verdict)}">${esc(st.diagnosis.verdict)}</span></td>
      </tr>`;
  }).join('\n');

  const prioItems = run.priorities.map((p, i) => `
    <li class="prio-card">
      <div class="prio-head">
        <span class="prio-num">#${i + 1}</span>
        <span class="badge ${badgeClass(p.verdict)}">${esc(p.verdict)}</span>
        <strong>${esc(p.target)}</strong>
        <span class="muted">${p.costUs} μs · halving saves up to <strong>${p.maxWallSavingIfHalvedPct}% wall</strong>${p.nextBottleneckIfHalved ? ` → next: ${esc(p.nextBottleneckIfHalved)}` : ''}</span>
      </div>
      <div class="prio-body"><strong>Evidence:</strong> ${esc(p.evidence)}</div>
      <div class="prio-body"><strong>Action:</strong> ${esc(p.action)}</div>
    </li>`).join('\n');

  const warnItems = run.wastedEffortWarnings.map(w => `
    <li><strong>${esc(w.target)}</strong> (${w.computeUs} μs work, ${w.waitUs ?? '?'} μs wait): ${esc(w.reason)}</li>`).join('\n');

  const uncItems = (run.uncertainty || []).map(u => `<li>${esc(u)}</li>`).join('\n');
  const overheadKpi = (run.topology === 'serial-chain' || run.topology === 'dag')
    ? `<div class="kpi"><span class="kl">Unattributed</span><span class="kv">${run.unattributedOverheadUs ?? 0} μs (${run.unattributedOverheadPct ?? 0}%)</span></div>`
    : (run.topology === 'uncertain-legacy'
      ? `<div class="kpi"><span class="kl">Topology</span><span class="kv">uncertain</span></div>`
      : (run.threads.length > 1 ? `<div class="kpi"><span class="kl">Sync Overhead</span><span class="kv">${run.syncOverheadUs} μs (${run.syncOverheadPct}%)</span></div>` : ''));

  return `
    <section class="card">
      <div class="run-hdr">
        <h2>${esc(run.id)}</h2>
        <div class="kpis">
          <div class="kpi"><span class="kl">Wall</span><span class="kv">${run.wallUs} μs/iter</span></div>
          ${run.fpsCeiling ? `<div class="kpi"><span class="kl">Throughput</span><span class="kv">~${run.fpsCeiling.toLocaleString()}/s</span></div>` : ''}
          <div class="kpi"><span class="kl">Critical</span><span class="kv">${esc(run.criticalThread)} (${run.criticalThreadComputeUs} μs)</span></div>
          ${overheadKpi}
        </div>
      </div>
      <table>
        <thead>
          <tr><th>Stage</th><th>Thread</th><th class="num">Compute</th><th class="num">Wait</th><th>SIMD / Remark</th><th class="num">Eff. BW</th><th>Verdict</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      ${prioItems ? `<h3>Action Priority</h3><ol class="prio-list">${prioItems}</ol>` : ''}
      ${warnItems ? `<div class="warn-box"><h3>Wasted-Effort Guard (Do Not Optimize First)</h3><ul>${warnItems}</ul></div>` : ''}
      ${uncItems ? `<div class="warn-box"><h3>Topology & Measurement Uncertainty</h3><ul>${uncItems}</ul></div>` : ''}
    </section>`;
}

function renderDiffSection(diff) {
  if (!diff) return '';
  const rows = diff.stageDiffs.map(s => `
    <tr>
      <td><strong>${esc(s.role)}</strong></td>
      <td class="num">${s.baseUs} μs</td>
      <td class="num">${s.headUs} μs</td>
      <td class="num"><strong>${s.ratio ? `${s.ratio}×` : '-'}</strong></td>
      <td class="num">${s.baseWaitUs ?? '-'} → ${s.headWaitUs ?? '-'} μs</td>
      <td class="mono">${esc(s.vecShift)}</td>
      <td>${esc(s.verdictShift)}</td>
    </tr>`).join('\n');

  return `
    <section class="card diff-card">
      <h2>A/B Comparison: <span class="mono">${esc(diff.baseId)}</span> → <span class="mono">${esc(diff.headId)}</span></h2>
      <div class="kpis">
        <div class="kpi"><span class="kl">Wall Speedup</span><span class="kv good">${diff.speedup}× (${diff.baseWallUs} → ${diff.headWallUs} μs)</span></div>
        <div class="kpi"><span class="kl">Bottleneck Shift</span><span class="kv">${esc(diff.bottleneckShift)}</span></div>
      </div>
      ${diff.regressions.length ? `<div class="reg-box">REGRESSIONS: ${diff.regressions.map(esc).join(' | ')}</div>` : ''}
      <table>
        <thead><tr><th>Stage</th><th class="num">Base</th><th class="num">Head</th><th class="num">Ratio</th><th class="num">Wait</th><th>SIMD Shift</th><th>Verdict Shift</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </section>`;
}

function renderCudaSection(report) {
  const rows = (report.kernels || []).map(k => {
    const regs = k.registers != null ? `${k.registers} (${k.spillStores}B/${k.spillLoads}B)` : 'n/a';
    const occ = k.occupancyPct != null ? `${k.occupancyPct}% (${k.limitingFactor})` : `n/a (${k.limitingFactor})`;
    return `
      <tr>
        <td class="mono"><strong>${esc(k.kernelName)}</strong></td>
        <td class="mono">${esc(k.kernelProfile || 'simt-fp32')}</td>
        <td class="mono">${esc(regs)}</td>
        <td class="num">${k.smemBytes}B${k.dynamicSmemBytes > 0 ? ` + ${k.dynamicSmemBytes}B` : (k.hasDynamicSmem ? ' + dyn?' : '')}</td>
        <td class="mono">${esc(occ)}</td>
        <td><span class="badge ${badgeClass(k.verdict)}">${esc(k.verdict)}</span></td>
      </tr>`;
  }).join('\n');
  const lineageItems = (report.lineagePaths || []).map(lp => `
      <li><code>${esc(lp.target)}</code>: <span class="mono">${esc(lp.summaryLine)}</span> <span class="muted">(avoidable: ${lp.avoidableCopies?.length || 0}, zero-copy: ${lp.zeroCopyHops?.length || 0}, protected: ${lp.protectedSinks?.length || 0})</span></li>`).join('\n');
  return `
    <section class="card">
      <h2>CUDA / PTX Static Analysis (${esc(report.toolchain?.arch || 'sm_86')})</h2>
      <table>
        <thead><tr><th>Kernel</th><th>Profile</th><th>Regs (Spill S/L)</th><th class="num">Smem</th><th>Occupancy</th><th>Verdict</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${lineageItems ? `<h3>End-to-End Typed Memory Lineage (5-Hop)</h3><ul>${lineageItems}</ul>` : ''}
    </section>`;
}

function renderNcuSection(report) {
  const rows = (report.kernels || []).map(k => `
      <tr>
        <td class="mono"><strong>${esc(k.shortName || k.kernelName)}</strong></td>
        <td class="num">${k.durationUs ?? '-'} μs</td>
        <td class="num">${k.smThroughputPct ?? '-'}%</td>
        <td class="num">${k.dramThroughputPct ?? '-'}%</td>
        <td class="num">${k.tensorPipePct ?? '-'}%</td>
        <td class="mono">${esc(k.topStall ? `${k.topStall.reason} (${k.topStall.value})` : '-')}</td>
        <td><span class="badge ${badgeClass(k.verdict)}">${esc(k.verdict)}</span></td>
      </tr>`).join('\n');
  return `
    <section class="card">
      <h2>Nsight Compute (ncu) Hardware Counters (${report.totalDurationUs ?? 0} μs total)</h2>
      <table>
        <thead><tr><th>Kernel</th><th class="num">Duration</th><th class="num">SM %</th><th class="num">DRAM %</th><th class="num">Tensor %</th><th>Top Stall</th><th>Verdict</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </section>`;
}

function renderNsysSection(report) {
  const a = report.apiSummary || {};
  const k = report.kernelSummary || {};
  const m = report.memSummary || {};
  const items = (report.findings || []).map(f => `<li>${esc(f)}</li>`).join('\n');
  return `
    <section class="card">
      <h2>Nsight Systems (nsys) Timeline · <span class="badge ${badgeClass(report.verdict)}">${esc(report.verdict)}</span></h2>
      <div class="kpis">
        <div class="kpi"><span class="kl">CUDA API Sync</span><span class="kv">${a.syncApiUs ?? 0} μs (${a.syncShareOfApiPct ?? 0}%)</span></div>
        <div class="kpi"><span class="kl">Launch API</span><span class="kv">${a.launchApiUs ?? 0} μs (avg kern ${k.avgKernelUs ?? '-'} μs)</span></div>
        <div class="kpi"><span class="kl">Cross-Bus Xfer</span><span class="kv">${m.crossBusTransferUs ?? 0} μs (${m.transferShareOfGpuPct ?? 0}%)</span></div>
      </div>
      <p><strong>Action:</strong> ${esc(report.action)}</p>
      ${items ? `<ul>${items}</ul>` : ''}
    </section>`;
}

function renderPythonSection(report) {
  const s = report.summary || {};
  const rows = (report.priorities || []).map(p => `
      <tr>
        <td class="mono">${esc(p.target || `${report.sourceFile}:${p.line} (${p.func})`)}</td>
        <td class="num">${p.wallSharePct != null ? `${p.wallSharePct}%` : '<span class="muted">static</span>'}</td>
        <td><span class="badge ${badgeClass(p.verdict)}">${esc(p.verdict)}</span></td>
        <td class="mono">${esc(p.ruleId || '-')}</td>
        <td>${esc(p.action)}</td>
      </tr>`).join('\n');
  const lineageItems = (report.lineagePaths || []).map(lp => `
      <li><code>${esc(lp.target)}</code>: <span class="mono">${esc(lp.summaryLine)}</span> <span class="muted">(avoidable: ${lp.avoidableCopies?.length || 0}, zero-copy: ${lp.zeroCopyHops?.length || 0}, protected: ${lp.protectedSinks?.length || 0})</span></li>`).join('\n');
  const warnItems = (report.wastedEffortWarnings || []).map(w => `
      <li><strong>${esc(w.target)}</strong> (${w.wallSharePct}% wall): ${esc(w.reason)}</li>`).join('\n');
  const uncItems = (report.uncertainty || []).map(u => `<li>${esc(u)}</li>`).join('\n');
  return `
    <section class="card">
      <h2>Python Bottleneck Analysis · <span class="badge ${badgeClass(report.verdict)}">${esc(report.verdict)}</span> <span class="muted">(${esc(report.confidence)})</span></h2>
      <div class="kpis">
        <div class="kpi"><span class="kl">Parser</span><span class="kv">${esc(s.parser || '-')}${s.pythonVersion ? ` ${esc(s.pythonVersion)}` : ''}</span></div>
        ${s.traceWallUs != null ? `<div class="kpi"><span class="kl">Trace Wall</span><span class="kv">${s.traceWallUs} μs</span></div>` : ''}
        ${s.gpuUtilizationPct != null ? `<div class="kpi"><span class="kl">GPU Util</span><span class="kv">${s.gpuUtilizationPct}% (idle ${s.gpuIdleGapUs ?? 0} μs)</span></div>` : ''}
        ${s.dynamo ? `<div class="kpi"><span class="kl">Dynamo</span><span class="kv">${s.dynamo.graphBreakCount} breaks / ${s.dynamo.recompileCount} recompiles</span></div>` : ''}
        ${s.cpuProf ? `<div class="kpi"><span class="kl">CPU Split</span><span class="kv">Py ${s.cpuProf.pythonShareOfCpuPct ?? 0}% / Native ${s.cpuProf.nativeShareOfCpuPct ?? 0}%</span></div>` : ''}
        <div class="kpi"><span class="kl">Findings</span><span class="kv">${(report.priorities || []).length} hot / ${(report.wastedEffortWarnings || []).length} cold-guarded</span></div>
      </div>
      <p><strong>Action:</strong> ${esc(report.action)}</p>
      ${rows ? `<table><thead><tr><th>Location</th><th class="num">Wall %</th><th>Verdict</th><th>LUT Rule</th><th>Fix Pattern</th></tr></thead><tbody>${rows}</tbody></table>` : ''}
      ${lineageItems ? `<h3>End-to-End Typed Memory Lineage (5-Hop)</h3><ul>${lineageItems}</ul>` : ''}
      ${warnItems ? `<div class="warn-box"><h3>Wasted-Effort Guard (PY_NON_CRITICAL_COLD)</h3><ul>${warnItems}</ul></div>` : ''}
      ${uncItems ? `<div class="warn-box"><h3>Uncertainty / Profiler Cross-Check</h3><ul>${uncItems}</ul></div>` : ''}
    </section>`;
}

function renderAgentPlanSection(agentPlan) {
  if (!agentPlan || typeof agentPlan !== 'object') return '';
  const pt = agentPlan.primaryTarget;
  const safetyBlocks = Array.isArray(agentPlan.safetyBlocks) ? agentPlan.safetyBlocks : [];
  const lowRoiWarnings = Array.isArray(agentPlan.lowRoiWarnings) ? agentPlan.lowRoiWarnings : [];
  const safetyItems = safetyBlocks.map(d => `<li><code>${esc(d.target)}</code>: ${esc(d.reason)}</li>`).join('\n');
  const lowRoiItems = lowRoiWarnings.map(d => `<li><code>${esc(d.target)}</code>: ${esc(d.reason)}</li>`).join('\n');
  const verifyItems = (agentPlan.verificationSteps || []).map(v => `<li>${esc(v)}</li>`).join('\n');
  const noteItems = (agentPlan.notes || []).map(n => `<li>${esc(n)}</li>`).join('\n');
  return `
    <section class="card">
      <h2>Agent Next-Step Plan · <span class="badge ${badgeClass(agentPlan.status)}">${esc(agentPlan.status)}</span></h2>
      ${agentPlan.stopReason ? `<p>${esc(agentPlan.stopReason)}</p>` : ''}
      ${agentPlan.scaleWarning ? `<div class="warn-box"><strong>Scale Warning:</strong> ${esc(agentPlan.scaleWarning)}</div>` : ''}
      ${pt ? `<div class="prio-card"><div class="prio-head"><span class="badge ${badgeClass(pt.verdict)}">${esc(pt.verdict)}</span><strong>${esc(pt.target)}</strong><span class="muted">(${esc(pt.kind)}${pt.expectedMaxWallGainPct != null ? ` · max wall gain ~${pt.expectedMaxWallGainPct}%` : ''})</span></div><div class="prio-body"><strong>Action:</strong> ${esc(pt.action)}</div></div>` : ''}
      ${safetyItems ? `<div class="warn-box"><h3>Safety Blocks (Do NOT Violate)</h3><ul>${safetyItems}</ul></div>` : ''}
      ${lowRoiItems ? `<div class="warn-box"><h3>Low-ROI Warnings</h3><ul>${lowRoiItems}</ul></div>` : ''}
      ${noteItems ? `<div class="warn-box"><h3>Diagnostics / Notes</h3><ul>${noteItems}</ul></div>` : ''}
      ${verifyItems ? `<h3>Verification Steps</h3><ul>${verifyItems}</ul>` : ''}
    </section>`;
}

function renderAccelSection(accel) {
  if (!accel || typeof accel !== 'object') return '';
  const s = accel.summary || {};
  const t = accel.target || {};
  const findingsHtml = (accel.findings || []).map(f => `<li>${esc(f)}</li>`).join('\n');
  const laneRows = [
    ['matrix_compute', s.matrixBusyUs ?? 0, `${s.matrixUtilPct ?? 0}%`],
    ['special_fn', s.sfuBusyUs ?? 0, `${s.sfuSharePct ?? 0}%`],
    ['dma_dram_sram', s.dmaDramSramBusyUs ?? 0, '-'],
    ['dma_h2d', s.dmaH2dBusyUs ?? 0, '-'],
    ['dma_d2h', s.dmaD2hBusyUs ?? 0, '-'],
    ['host_fallback', s.hostFallbackBusyUs ?? 0, `${s.hostFallbackSharePct ?? 0}%`],
    ['compile_or_capture (steady)', s.steadyStateCompileUs ?? 0, `${s.steadyStateCompileSharePct ?? 0}%`],
    ['sync_wait', s.syncWaitBusyUs ?? 0, `${s.syncWaitSharePct ?? 0}%`]
  ].map(([lane, us, share]) => `<tr><td class="mono">${esc(lane)}</td><td class="num">${esc(us)} us</td><td class="num">${esc(share)}</td></tr>`).join('\n');

  const ir = accel.irSummary;
  const irHtml = ir
    ? `<div class="warn-box"><strong>IR Summary (${esc(ir.irFormat)}):</strong> matrix=${esc(ir.matrixOps)}, special_fn=${esc(ir.specialFnOps)}, dma=${esc(ir.dmaOps)}, spill=${esc(ir.spillOps)}${ir.maxIrWorkingSetBytes != null ? `, maxWorkingSet=${esc(ir.maxIrWorkingSetBytes)} B` : ''}</div>`
    : '';

  return `
    <section class="card">
      <h2>Accelerator Analysis · <span class="badge ${badgeClass(accel.verdict)}">${esc(accel.verdict)}</span></h2>
      <div class="kpis">
        <div class="kpi"><span class="kl">Target</span><span class="kv">${esc(t.name || accel.profileName || t.kind || 'custom')} (${esc(t.kind || 'custom')})</span></div>
        <div class="kpi"><span class="kl">Steady Wall</span><span class="kv">${esc(s.steadyWallUs ?? s.traceWallUs ?? 0)} us</span></div>
        <div class="kpi"><span class="kl">Device Compute</span><span class="kv">${esc(s.deviceUtilPct ?? 0)}%</span></div>
        <div class="kpi"><span class="kl">DMA Overlap</span><span class="kv">${esc(s.dmaComputeOverlapPct ?? 0)}%</span></div>
        <div class="kpi"><span class="kl">Sync Idle</span><span class="kv">${esc(s.syncIdleUs ?? 0)} us</span></div>
      </div>
      ${irHtml}
      <table><thead><tr><th>Lane</th><th class="num">Union Busy</th><th class="num">Wall Share</th></tr></thead><tbody>${laneRows}</tbody></table>
      ${findingsHtml ? `<h3>Findings</h3><ul>${findingsHtml}</ul>` : ''}
      ${accel.action ? `<p><strong>Action:</strong> ${esc(accel.action)}</p>` : ''}
    </section>`;
}

function renderSystemHarmonySection(sys) {
  if (!sys || typeof sys !== 'object') return '';
  const ev = sys.evidence || {};
  const e2e = ev.e2eSummary || {};
  const ch = ev.contentionAndHeadroom || {};
  const ob = ev.observerBias || {};
  const stageRows = (ev.stageBreakdown || []).map(st =>
    `<tr><td class="mono">${esc(st.id)}</td><td>${esc(st.kind)}</td><td>${st.outputCritical ? 'yes' : 'no'}</td><td class="num">${esc(st.utilPct)}%</td><td class="num">${esc(st.headroomPct)}%</td><td class="num">${esc(st.p50Us ?? '-')}</td><td class="num">${esc(st.p99Us ?? '-')}</td><td class="num">${esc(st.queueWaitSharePct ?? st.queueSharePct ?? 0)}%</td><td class="num">${esc(st.lockWaitSharePct ?? st.lockSharePct ?? 0)}%</td><td class="num">${esc(st.ipcSharePct ?? 0)}%</td><td class="num">${esc(st.droppedItems ?? 0)}</td></tr>`
  ).join('\n');
  const violHtml = (sys.contractViolations || []).map(v => `<li><strong>[${esc(v.code)}]</strong> ${esc(v.detail)}</li>`).join('\n');
  const orderRows = (ev.orderingSummary || []).map(o =>
    `<tr><td class="mono">${esc(o.id)}</td><td>${esc(o.kind)}</td><td>${esc(o.mechanism)}</td><td><span class="badge ${o.status === 'violated' ? 'b-crit' : (o.status === 'fragile' ? 'b-high' : 'b-low')}">${esc(o.status)}</span></td><td class="num">${esc(o.minMarginUs ?? o.maxOverlapUs ?? o.violationCount ?? '-')}</td></tr>`
  ).join('\n');
  const nmHtml = (ev.teardownNearMisses || []).map(nm =>
    `<li><code>${esc(nm.stageId)}</code> near <code>${esc(nm.teardownStageId)}</code>: nearMiss=${esc(nm.nearMissCount)}, overlap=${esc(nm.overlapCount)}, minGap=${esc(nm.minGapUs)} us</li>`
  ).join('\n');
  const obsHtml = (sys.observations || []).map(o => `<li><strong>[${esc(o.code)}]</strong> ${esc(o.detail)}</li>`).join('\n');
  const dpHtml = (sys.decisionPoints || []).map(d => `<li>${esc(d)}</li>`).join('\n');
  const uncHtml = (sys.uncertainty || []).map(u => `<li>${esc(u)}</li>`).join('\n');
  return `
    <section class="card">
      <h2>System Harmony Evidence · <span class="badge ${badgeClass(sys.status)}">${esc(sys.status)}</span></h2>
      <div class="kpis">
        <div class="kpi"><span class="kl">Wall</span><span class="kv">${esc(sys.wallUs ?? 0)} us</span></div>
        ${sys.throughputOpsPerSec != null ? `<div class="kpi"><span class="kl">Throughput</span><span class="kv">${esc(sys.throughputOpsPerSec)} ops/s</span></div>` : ''}
        <div class="kpi"><span class="kl">E2E p50 / p99</span><span class="kv">${esc(e2e.p50Us ?? '-')} / ${esc(e2e.p99Us ?? '-')} us</span></div>
        <div class="kpi"><span class="kl">Peak CPU Threads</span><span class="kv">${esc(ch.peakConcurrentCpuThreads ?? 0)}${ch.physicalCores != null ? ` / ${esc(ch.physicalCores)}` : ''}</span></div>
        <div class="kpi"><span class="kl">Observer Bias</span><span class="kv">${esc(ob.observerBiasRisk || 'low')}</span></div>
      </div>
      ${stageRows ? `<table><thead><tr><th>Stage</th><th>Kind</th><th>Critical</th><th class="num">Util</th><th class="num">Headroom</th><th class="num">p50</th><th class="num">p99</th><th class="num">Queue</th><th class="num">Lock</th><th class="num">IPC</th><th class="num">Drops</th></tr></thead><tbody>${stageRows}</tbody></table>` : ''}
      ${orderRows ? `<h3>Ordering Contracts</h3><table><thead><tr><th>Contract</th><th>Kind</th><th>Mechanism</th><th>Status</th><th class="num">Margin / Metric</th></tr></thead><tbody>${orderRows}</tbody></table>` : ''}
      ${nmHtml ? `<div class="warn-box"><h3>Teardown Boundary Near-Misses (TEARDOWN_INFLIGHT_NEAR_MISS)</h3><ul>${nmHtml}</ul></div>` : ''}
      ${violHtml ? `<div class="reg-box">Declared Contract Violations<ul>${violHtml}</ul></div>` : ''}
      ${obsHtml ? `<h3>Observations</h3><ul>${obsHtml}</ul>` : ''}
      ${dpHtml ? `<div class="warn-box"><h3>Decision Points</h3><ul>${dpHtml}</ul></div>` : ''}
      ${uncHtml ? `<div class="warn-box"><h3>Uncertainty</h3><ul>${uncHtml}</ul></div>` : ''}
    </section>`;
}

export function renderExportHtml(report) {
  const title = `MouseTrap Report · ${report.sourceFile}`;
  let bodyContent = '';
  const sysHtml = report.systemHarmony ? renderSystemHarmonySection(report.systemHarmony) : '';
  if (report.mode === 'system-harmony') bodyContent = sysHtml;
  else if (report.mode === 'accel') bodyContent = renderAccelSection(report.accelAnalysis) + sysHtml;
  else if (report.mode === 'python') bodyContent = renderPythonSection(report) + (report.accelAnalysis ? renderAccelSection(report.accelAnalysis) : '') + sysHtml;
  else if (report.mode === 'ncu') bodyContent = renderNcuSection(report) + sysHtml;
  else if (report.mode === 'nsys') bodyContent = renderNsysSection(report) + sysHtml;
  else if (report.mode === 'cuda') {
    bodyContent = renderCudaSection(report)
      + (report.ncu ? renderNcuSection(report.ncu) : '')
      + (report.nsys ? renderNsysSection(report.nsys) : '')
      + (report.accelAnalysis ? renderAccelSection(report.accelAnalysis) : '')
      + sysHtml;
  } else if (report.mode === 'static' || report.mode === 'project-static' || report.mode === 'binary-unprobed') {
    bodyContent = `<section class="card"><h2>${report.mode === 'binary-unprobed' ? 'Zero-Probe Binary Analysis' : (report.mode === 'project-static' ? 'Multi-File Project Static Analysis' : 'Static Compiler Analysis')}</h2><pre>${esc(JSON.stringify({ hostFindings: report.hostFindings || [], lineagePaths: report.lineagePaths || [], affineStrideFindings: report.affineStrideFindings || [], functions: report.functions || [], structs: report.structs || [], perfHotspots: report.perfHotspots || [] }, null, 2))}</pre></section>` + (report.accelAnalysis ? renderAccelSection(report.accelAnalysis) : '') + sysHtml;
  } else {
    bodyContent = `${renderDiffSection(report.diff)}\n${(report.runs || []).map(renderRunSection).join('\n')}` + (report.accelAnalysis ? renderAccelSection(report.accelAnalysis) : '') + sysHtml;
  }
  if (report.agentPlan) {
    bodyContent += `\n${renderAgentPlanSection(report.agentPlan)}`;
  }

  return `<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${esc(title)}</title>
<style>
  :root { --bg:#0f1419; --card:#161d26; --border:#273240; --fg:#e6edf3; --muted:#8b9bb0; --accent:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }
  .wrap { max-width:1180px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:baseline; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:20px; }
  header h1 { margin:0; font-size:20px; letter-spacing:-0.01em; }
  .meta { color:var(--muted); font-size:12px; font-family:ui-monospace,Consolas,monospace; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 20px; margin-bottom:18px; }
  .diff-card { border-color:#2e5a88; }
  h2 { margin:0 0 12px; font-size:16px; }
  h3 { margin:16px 0 8px; font-size:13px; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); }
  .run-hdr { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px; }
  .kpis { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:10px; }
  .kpi { background:#10161d; border:1px solid var(--border); border-radius:8px; padding:6px 12px; }
  .kl { display:block; font-size:11px; color:var(--muted); }
  .kv { font-weight:700; font-size:14px; }
  .kv.good { color:#3fb950; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { color:var(--muted); font-weight:600; font-size:12px; }
  .num { text-align:right; white-space:nowrap; }
  .mono { font-family:ui-monospace,Consolas,monospace; font-size:12px; }
  .muted { color:var(--muted); }
  .crit-star { color:#f0883e; }
  .bar-track { display:flex; height:6px; background:#0b1015; border-radius:3px; overflow:hidden; margin-top:4px; min-width:110px; }
  .bar-compute { height:100%; }
  .bar-wait { height:100%; background:#334155; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; font-family:ui-monospace,Consolas,monospace; }
  .b-crit { background:#4c1d1d; color:#ff7b72; }
  .bar-compute.b-crit { background:#f85149; }
  .b-high { background:#452c14; color:#ffa657; }
  .bar-compute.b-high { background:#f0883e; }
  .b-med  { background:#1b3554; color:#79c0ff; }
  .bar-compute.b-med { background:#58a6ff; }
  .b-idle { background:#1e293b; color:#94a3b8; }
  .bar-compute.b-idle { background:#64748b; }
  .b-low  { background:#163022; color:#56d364; }
  .bar-compute.b-low { background:#3fb950; }
  .rc { margin-top:4px; font-size:12px; color:#ffa657; }
  .rc code { background:#0b1015; padding:1px 5px; border-radius:4px; color:#ffd6a5; }
  .asm { margin-top:4px; font-size:11px; color:var(--muted); }
  .asm pre { margin:6px 0 0; padding:8px; background:#0b1015; border-radius:6px; overflow-x:auto; color:#c9d1d9; }
  .prio-list { list-style:none; padding:0; margin:0; display:flex; flex-direction:column; gap:8px; }
  .prio-card { background:#10161d; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .prio-head { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:4px; }
  .prio-num { font-weight:800; color:var(--accent); }
  .prio-body { font-size:12.5px; color:#c9d1d9; margin-top:2px; }
  .warn-box { margin-top:14px; background:#141a22; border:1px dashed #475569; border-radius:8px; padding:10px 14px; }
  .warn-box ul { margin:6px 0 0; padding-left:18px; color:#cbd5e1; font-size:12.5px; }
  .reg-box { margin:8px 0 12px; padding:8px 12px; background:#4c1d1d; color:#ff7b72; border-radius:6px; font-weight:700; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>MouseTrap · Bottleneck Export Report</h1>
    <div class="meta">${esc(report.sourceFile)} · ${esc(report.toolchain ? `${report.toolchain.compiler} ${report.toolchain.version} (${report.toolchain.arch})` : `${report.mode}${report.gpuPreset ? ` / ${report.gpuPreset.name}` : ''}`)} · ${esc(report.generatedAt)}</div>
  </header>
  ${bodyContent}
</div>
</body>
</html>`;
}
