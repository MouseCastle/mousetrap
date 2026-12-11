/**
 * mousetrap · Mechanical Multi-Domain Roofline & Bottleneck Classifier (IR v0.2)
 * Supports x86_64 (AVX2) + ARM64 (Apple Silicon NEON) and multi-domain bandwidth ceilings:
 *   - host-dram   (default 48 GB/s, override --peak-bw)
 *   - numa-remote (default 24 GB/s, override --numa-bw; flags cross-socket NUMA access)
 *   - pcie-bar / pcie-dma (default 12 GB/s PCIe Gen3 x16 / Gen4 x8 practical ceiling, override --bar-bw)
 *   - device-vram (default 400 GB/s, override --vram-bw)
 */

export const DEFAULT_PEAK_BW_GBS = 48.0;
export const DEFAULT_CEILINGS = {
  'host-dram': 48.0,
  'unified': 100.0,      // Apple Silicon unified memory baseline
  'numa-remote': 24.0,
  'pcie-bar': 12.0,
  'pcie-dma': 12.0,
  'device-vram': 400.0
};

export function classifyStage({
  stage,
  facts,
  isCriticalThread,
  threadComputeUs,
  threadWaitUs,
  criticalThreadComputeUs,
  criticalThreadName,
  aggregateBwGBs = null,
  totalPipelineBytes = 0,
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  domainCeilings = DEFAULT_CEILINGS
}) {
  const us = Number(stage.us || 0);
  const waitUs = stage.waitUs != null ? Number(stage.waitUs) : null;
  const bytesPerIter = stage.bytesPerIter != null ? Number(stage.bytesPerIter) : null;
  const barBytesPerIter = stage.barBytesPerIter != null ? Number(stage.barBytesPerIter) : null;
  const memoryDomain = stage.memoryDomain || 'host-dram';
  const numaNode = stage.numaNode ?? -1;
  const dataNumaNode = stage.dataNumaNode ?? -1;
  const isCrossNuma = numaNode >= 0 && dataNumaNode >= 0 && numaNode !== dataNumaNode;

  const simdLabel = facts?.simdLabel || 'AVX2';
  const maxLanes = facts?.maxLanes || 8;
  const lanes = facts?.lanes || 1;

  const domainPeak = memoryDomain === 'host-dram'
    ? peakBwGBs
    : (domainCeilings[memoryDomain] ?? peakBwGBs);

  const effectiveGBs = (bytesPerIter && us > 0)
    ? +(bytesPerIter / (us * 1000)).toFixed(2)
    : null;
  const barEffectiveGBs = (barBytesPerIter && us > 0)
    ? +(barBytesPerIter / (us * 1000)).toFixed(2)
    : null;

  const byteShare = (bytesPerIter && totalPipelineBytes > 0) ? (bytesPerIter / totalPipelineBytes) : 0;
  const busPressureGBs = (memoryDomain === 'host-dram' && effectiveGBs != null && aggregateBwGBs != null && byteShare >= 0.25)
    ? Math.max(effectiveGBs, aggregateBwGBs)
    : effectiveGBs;
  const bwPctOfPeak = busPressureGBs != null
    ? +Math.min(100, (busPressureGBs / domainPeak) * 100).toFixed(1)
    : null;

  const shareOfThreadPct = threadComputeUs > 0 ? +((us / threadComputeUs) * 100).toFixed(1) : 0;
  const asm = facts?.asm || {};
  const mem = facts?.mem || { memUtilPct: 100, strideBytes: 4, strideElems: 1 };
  const vectorized = Boolean(facts?.vectorized);
  const vecTag = facts?.vecRemark?.tag || (vectorized ? simdLabel : 'scalar');

  // 1. NON_CRITICAL_IDLE
  const threadSlackUs = Math.max(0, criticalThreadComputeUs - threadComputeUs);
  const isClearlyNonCritical = !isCriticalThread && (
    (threadWaitUs != null && threadWaitUs > 0.25 * threadComputeUs) ||
    threadSlackUs > 0.15 * criticalThreadComputeUs
  );

  if (isClearlyNonCritical) {
    return {
      verdict: 'NON_CRITICAL_IDLE',
      severity: 'info',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: true,
      summary: `Off critical path (thread ${stage.thread} waits ~${(threadWaitUs ?? threadSlackUs).toFixed(1)} us/iter for ${criticalThreadName})`,
      action: `DO NOT optimize first: speeding up ${stage.id} yields ~0% wall reduction until ${criticalThreadName} drops below ${threadComputeUs.toFixed(1)} us.`
    };
  }

  // 2. MINOR_STAGE
  if (shareOfThreadPct < 10.0 && us < 8.0) {
    return {
      verdict: 'MINOR_STAGE',
      severity: 'low',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: `Minor contributor (${shareOfThreadPct}% of ${stage.thread}, ${us.toFixed(2)} us)`,
      action: `Low leverage (<10% of critical thread); defer until primary bottleneck is resolved.`
    };
  }

  // 3. PCIE_BAR_BOUND (PCIe BAR MMIO / DMA saturation)
  const barCeil = domainCeilings['pcie-bar'] ?? 12.0;
  if ((memoryDomain === 'pcie-bar' || memoryDomain === 'pcie-dma' || barEffectiveGBs != null) &&
      ((barEffectiveGBs ?? effectiveGBs ?? 0) >= barCeil * 0.60)) {
    const rate = barEffectiveGBs ?? effectiveGBs;
    return {
      verdict: 'PCIE_BAR_BOUND',
      severity: 'critical',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak: +Math.min(100, (rate / barCeil) * 100).toFixed(1),
      wastedEffort: false,
      summary: `PCIe ${memoryDomain.toUpperCase()} saturated (${rate} GB/s vs ~${barCeil} GB/s ceiling)`,
      action: `Coalesce MMIO/BAR writes (Write-Combining), switch to pinned async DMA scatter-gather, or compress payload before crossing PCIe.`
    };
  }

  // 4. NUMA_REMOTE_BOUND (Cross-socket NUMA access on critical memory path)
  if (isCrossNuma || memoryDomain === 'numa-remote') {
    return {
      verdict: 'NUMA_REMOTE_BOUND',
      severity: 'high',
      memoryDomain: 'numa-remote',
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: `Cross-NUMA memory access (exec node ${numaNode} -> data node ${dataNumaNode}${effectiveGBs != null ? ` · ${effectiveGBs} GB/s` : ''})`,
      action: `First-touch allocate buffers on node ${numaNode} or pin thread ${stage.thread} to node ${dataNumaNode} to eliminate cross-socket interconnect penalty.`
    };
  }

  // 5. SYNC_LOCK_BOUND
  if ((asm.mtxLocks || 0) > 0) {
    return {
      verdict: 'SYNC_LOCK_BOUND',
      severity: 'critical',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: `Mutex lock inside hot stage (${asm.mtxLocks} call(s) @ L${asm.mtxLine ?? '?'})`,
      action: `Hoist lock outside loop, batch items per lock acquisition, or replace with lock-free SPSC ring.`
    };
  }

  // 6. SIMD_BLOCKED (check stage's own effectiveGBs so scalar C5002 loops are never masked by neighbor threads)
  const ownBwPct = effectiveGBs != null ? (effectiveGBs / domainPeak) * 100 : null;
  if (!vectorized && facts?.vecRemark && !facts.vecRemark.vectorized && (ownBwPct == null || ownBwPct < 80)) {
    const rc = facts.rootCause;
    const locStr = rc ? `L${rc.line}: \`${rc.code}\`` : `L${facts.vecRemark.line}`;
    return {
      verdict: 'SIMD_BLOCKED',
      severity: 'critical',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: `Scalar 1/${maxLanes} (${vecTag}, ${facts.vecRemark.category}) @ ${locStr}${effectiveGBs != null ? ` · ${effectiveGBs} GB/s` : ''}`,
      action: rc ? rc.fixPattern : `Resolve ${vecTag} to unlock ${simdLabel} ${maxLanes}-wide SIMD.`
    };
  }

  // 7. MEMORY_BW_BOUND
  if (mem.memUtilPct < 50 || (vectorized && bwPctOfPeak != null && bwPctOfPeak >= 65)) {
    const isCacheWaste = mem.memUtilPct < 50;
    const sharedBusNote = (!isCacheWaste && aggregateBwGBs != null && aggregateBwGBs > (effectiveGBs || 0) * 1.15)
      ? ` · shared DRAM bus ${aggregateBwGBs} GB/s across concurrent threads`
      : '';
    return {
      verdict: 'MEMORY_BW_BOUND',
      severity: 'high',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: isCacheWaste
        ? `Cache-line waste (${mem.memUtilPct}% util, stride ${mem.strideBytes}B${mem.aosStruct ? ` via ${mem.aosStruct}` : ''})`
        : `Memory BW saturated (${vecTag}, ${simdLabel} ${lanes}/${maxLanes} · ${effectiveGBs} GB/s stage${sharedBusNote}, ~${bwPctOfPeak}% of ${domainPeak} GB/s peak)`,
      action: isCacheWaste
        ? `Convert strided/AoS layout to contiguous SoA so each 64B cache line carries 100% useful data.`
        : `Already ${simdLabel}-vectorized at memory ceiling — arithmetic/division tweaks yield ~0% gain. Reduce bytes moved (fuse passes, narrow dtype, or 1D broadcast constant refs).`
    };
  }

  // 8. COMPUTE_BOUND
  return {
    verdict: 'COMPUTE_BOUND',
    severity: 'medium',
    memoryDomain,
    effectiveGBs,
    barEffectiveGBs,
    bwPctOfPeak,
    wastedEffort: false,
    summary: `Compute/latency bound (${vecTag}, ${simdLabel} ${lanes}/${maxLanes}${asm.divs ? `, ${asm.divs} div ops` : ''}${effectiveGBs != null ? ` · ${effectiveGBs} GB/s` : ''})`,
    action: asm.divs > 0
      ? `Replace repeated divisions with precomputed reciprocal multiplication or approximate rcp.`
      : `Break loop-carried dependency chains via multi-accumulator unrolling or algorithmic reduction.`
  };
}
