/**
 * mousetrap · Mechanical Multi-Domain Roofline & Bottleneck Classifier (IR v0.3)
 * Supports x86_64 (AVX2), ARM64 (Apple Silicon NEON), GPU presets (L4/RTX4090/A100/H100/B200),
 * Host-GPU launch/sync stall detection, PCIe/NVLink overlap analysis, and Dual-Roofline
 * (SIMT FP32 vs Tensor Core FP16/BF16):
 *   - host-dram   (default 48 GB/s, override --peak-bw)
 *   - numa-remote (default 24 GB/s, override --numa-bw; flags cross-socket NUMA access)
 *   - pcie-bar / pcie-dma (default 12 GB/s practical ceiling, override --bar-bw)
 *   - nvlink      (default 300 GB/s unidirectional practical ceiling, override --nvlink-bw or --gpu-preset)
 *   - device-vram (default 400 GB/s, override --vram-bw or --gpu-preset)
 */

export const DEFAULT_PEAK_BW_GBS = 48.0;
export const DEFAULT_CEILINGS = {
  'host-dram': 48.0,
  'unified': 100.0,      // Apple Silicon unified memory baseline
  'numa-remote': 24.0,
  'pcie-bar': 12.0,
  'pcie-dma': 12.0,
  'nvlink': 300.0,
  'device-vram': 400.0
};

export const GPU_PRESETS = {
  l4:       { id: 'l4',       name: 'NVIDIA L4',         arch: 'sm_89',  numSms: 58,  l2CacheMB: 48, vramGBs: 300,  nvlinkGBs: null, pcieGBs: 24, simtFp32Tflops: 30.3, tensorFp16Tflops: 121 },
  rtx4090:  { id: 'rtx4090',  name: 'NVIDIA RTX 4090',   arch: 'sm_89',  numSms: 128, l2CacheMB: 72, vramGBs: 1008, nvlinkGBs: null, pcieGBs: 26, simtFp32Tflops: 82.6, tensorFp16Tflops: 165 },
  a100:     { id: 'a100',     name: 'NVIDIA A100 SXM',   arch: 'sm_80',  numSms: 108, l2CacheMB: 40, vramGBs: 2039, nvlinkGBs: 300,  pcieGBs: 26, simtFp32Tflops: 19.5, tensorFp16Tflops: 312 },
  h100:     { id: 'h100',     name: 'NVIDIA H100 SXM',   arch: 'sm_90',  numSms: 132, l2CacheMB: 50, vramGBs: 3350, nvlinkGBs: 450,  pcieGBs: 52, simtFp32Tflops: 67.0, tensorFp16Tflops: 989 },
  h100pcie: { id: 'h100pcie', name: 'NVIDIA H100 PCIe',  arch: 'sm_90',  numSms: 114, l2CacheMB: 50, vramGBs: 2000, nvlinkGBs: null, pcieGBs: 52, simtFp32Tflops: 51.0, tensorFp16Tflops: 756 },
  b200:     { id: 'b200',     name: 'NVIDIA B200 SXM',   arch: 'sm_100', numSms: 148, l2CacheMB: 96, vramGBs: 8000, nvlinkGBs: 900,  pcieGBs: 52, simtFp32Tflops: 80.0, tensorFp16Tflops: 2250 }
};

export function resolveGpuPreset(presetName) {
  if (!presetName) return null;
  const key = String(presetName).trim().toLowerCase().replace(/[^a-z0-9]/g, '');
  return GPU_PRESETS[key] || null;
}

export function buildDomainCeilings({
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  numaBwGBs = DEFAULT_CEILINGS['numa-remote'],
  barBwGBs = DEFAULT_CEILINGS['pcie-bar'],
  vramBwGBs = null,
  nvlinkBwGBs = null,
  gpuPreset = null
} = {}) {
  const preset = typeof gpuPreset === 'string' ? resolveGpuPreset(gpuPreset) : gpuPreset;
  return {
    ...DEFAULT_CEILINGS,
    'host-dram': peakBwGBs,
    'numa-remote': numaBwGBs,
    'pcie-bar': barBwGBs,
    'pcie-dma': preset?.pcieGBs ?? barBwGBs,
    'nvlink': nvlinkBwGBs ?? preset?.nvlinkGBs ?? DEFAULT_CEILINGS.nvlink,
    'device-vram': vramBwGBs ?? preset?.vramGBs ?? DEFAULT_CEILINGS['device-vram']
  };
}

export function classifyStage({
  stage,
  facts,
  isCriticalThread,
  allowNonCriticalIdle = true,
  threadComputeUs,
  threadWaitUs,
  criticalThreadComputeUs,
  criticalThreadName,
  aggregateBwGBs = null,
  totalPipelineBytes = 0,
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  domainCeilings = DEFAULT_CEILINGS,
  gpuPreset = null,
  runWorkItems = null
}) {
  const us = Number(stage.us || 0);
  const waitUs = stage.waitUs != null ? Number(stage.waitUs) : null;
  const bytesPerIter = stage.bytesPerIter != null ? Number(stage.bytesPerIter) : null;
  const barBytesPerIter = stage.barBytesPerIter != null ? Number(stage.barBytesPerIter) : null;
  const flopsPerIter = stage.flopsPerIter != null ? Number(stage.flopsPerIter) : null;
  const memoryDomain = stage.memoryDomain || 'host-dram';
  const numaNode = stage.numaNode ?? -1;
  const dataNumaNode = stage.dataNumaNode ?? -1;
  const isCrossNuma = numaNode >= 0 && dataNumaNode >= 0 && numaNode !== dataNumaNode;

  // Optional Host-GPU & Communication overlap telemetry (IR v0.3)
  const hostLaunchUs = stage.hostLaunchUs != null ? Number(stage.hostLaunchUs) : null;
  const gpuKernelUs = stage.gpuKernelUs != null ? Number(stage.gpuKernelUs) : null;
  const syncWaitUs = stage.syncWaitUs != null ? Number(stage.syncWaitUs) : null;
  const gpuIdleGapUs = stage.gpuIdleGapUs != null ? Number(stage.gpuIdleGapUs) : null;
  const transferUs = stage.transferUs != null ? Number(stage.transferUs) : null;
  const exposedTransferUs = stage.exposedTransferUs != null ? Number(stage.exposedTransferUs) : null;
  const overlapPct = stage.overlapPct != null ? Number(stage.overlapPct) : null;
  const usesTensorCore = Boolean(stage.usesTensorCore);
  const preset = typeof gpuPreset === 'string' ? resolveGpuPreset(gpuPreset) : gpuPreset;

  const simdLabel = facts?.simdLabel || 'AVX2';
  const maxLanes = facts?.maxLanes || 8;
  const lanes = facts?.lanes || 1;

  const domainPeak = memoryDomain === 'host-dram'
    ? peakBwGBs
    : (domainCeilings[memoryDomain] ?? peakBwGBs);

  const bwTimeUs = (memoryDomain === 'device-vram' && gpuKernelUs != null && gpuKernelUs > 0) ? gpuKernelUs : us;
  const effectiveGBs = (bytesPerIter && bwTimeUs > 0)
    ? +(bytesPerIter / (bwTimeUs * 1000)).toFixed(2)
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

  // 1. NON_CRITICAL_IDLE (only when topology proves parallel overlap and stage is genuinely off critical path)
  const threadSlackUs = Math.max(0, criticalThreadComputeUs - threadComputeUs);
  const isClearlyNonCritical = allowNonCriticalIdle && !isCriticalThread && (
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

  // 2b. GPU_SYNC_STALL (Host blocked on cudaStreamSynchronize / cudaDeviceSynchronize / sync memcpy)
  const syncDenom = Math.max(us, (gpuKernelUs || 0) + (syncWaitUs || 0));
  if (syncWaitUs != null && syncWaitUs > 0 && syncDenom > 0 && (syncWaitUs / syncDenom) >= 0.25) {
    const syncPct = +((syncWaitUs / syncDenom) * 100).toFixed(1);
    return {
      verdict: 'GPU_SYNC_STALL',
      severity: 'critical',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      summary: `Host-GPU sync stall (${syncWaitUs.toFixed(1)} us / ${syncPct}% of stage waiting on stream/device sync)`,
      action: `Remove intermediate cudaStreamSynchronize/cudaDeviceSynchronize calls, switch pageable copies to pinned cudaMemcpyAsync, and pipeline host work ahead of GPU completion.`
    };
  }

  // 2c. GPU_LAUNCH_BOUND (CPU launch overhead / inter-kernel bubbles dominate tiny GPU kernels)
  if (hostLaunchUs != null && gpuKernelUs != null && (hostLaunchUs + gpuKernelUs) > 0) {
    const launchRatio = hostLaunchUs / (hostLaunchUs + gpuKernelUs);
    const bubbleDominated = gpuIdleGapUs != null && gpuIdleGapUs > gpuKernelUs && gpuKernelUs < 25;
    if ((hostLaunchUs > gpuKernelUs && launchRatio >= 0.45) || bubbleDominated) {
      return {
        verdict: 'GPU_LAUNCH_BOUND',
        severity: 'critical',
        memoryDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        wastedEffort: false,
        summary: `Host launch overhead dominates GPU work (host launch ${hostLaunchUs.toFixed(1)} us vs GPU kernel ${gpuKernelUs.toFixed(1)} us${gpuIdleGapUs != null ? `, idle gap ${gpuIdleGapUs.toFixed(1)} us` : ''})`,
        action: `Capture steady-state decode loop in a CUDA Graph (avoiding cudaGraphExecUpdate fallbacks to cudaGraphInstantiate) or fuse adjacent small kernels.`
      };
    }
  }

  // 2d. PCIe / NVLink Communication Overlap vs Exposed Transfer (IR v0.3)
  if (transferUs != null && transferUs > 0) {
    const exposed = exposedTransferUs != null
      ? exposedTransferUs
      : (overlapPct != null ? +(transferUs * (1 - overlapPct / 100)).toFixed(2) : transferUs);
    const effOverlap = overlapPct != null
      ? +overlapPct.toFixed(1)
      : +Math.max(0, Math.min(100, (1 - exposed / transferUs) * 100)).toFixed(1);
    const commDomain = stage.commDomain || (memoryDomain === 'nvlink' ? 'nvlink' : 'pcie-dma');

    if (effOverlap >= 80 && us > 0 && exposed < 0.10 * us) {
      return {
        verdict: 'NON_CRITICAL_IDLE',
        severity: 'info',
        memoryDomain: commDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        wastedEffort: true,
        summary: `Communication overlapped (${effOverlap}% hidden behind compute; only ${exposed.toFixed(1)} us exposed on ${commDomain})`,
        action: `DO NOT optimize transfer first: ${commDomain} copy is already ${effOverlap}% overlapped with compute.`
      };
    }
    if (us > 0 && (exposed / us) >= 0.25) {
      const exposedPct = +((exposed / us) * 100).toFixed(1);
      return {
        verdict: 'COMM_EXPOSED_BOUND',
        severity: 'critical',
        memoryDomain: commDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        wastedEffort: false,
        summary: `Unoverlapped ${commDomain.toUpperCase()} transfer (${exposed.toFixed(1)} us exposed / ${exposedPct}% of stage, overlap ${effOverlap}%)`,
        action: `Overlap ${commDomain} transfer with compute on a dedicated non-blocking stream, remove immediate cudaStreamSynchronize after cudaMemcpyPeerAsync/Async, or quantize/compress transferred activations.`
      };
    }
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
      summary: `Cross-NUMA memory access (exec node ${numaNode} -> data node ${dataNumaNode}${effectiveGBs != null ? ` (${effectiveGBs} GB/s)` : ''})`,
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

  // 5b. GPU Dual-Roofline (device-vram: Decode HBM-BW vs Prefill Tensor Core vs SIMT Compute)
  if (memoryDomain === 'device-vram' && flopsPerIter != null && flopsPerIter > 0 && bytesPerIter != null && bytesPerIter > 0 && bwTimeUs > 0) {
    const ai = +(flopsPerIter / bytesPerIter).toFixed(2);
    const achievedTflops = +(flopsPerIter / (bwTimeUs * 1e6)).toFixed(2);
    const peakTflops = usesTensorCore
      ? (preset?.tensorFp16Tflops ?? 312)
      : (preset?.simtFp32Tflops ?? 30);
    const ridgeAI = +((peakTflops * 1000) / domainPeak).toFixed(1);
    const computePct = +Math.min(100, (achievedTflops / peakTflops) * 100).toFixed(1);

    if (ai < ridgeAI * 0.7 && bwPctOfPeak != null && bwPctOfPeak >= 55) {
      return {
        verdict: 'MEMORY_BW_BOUND',
        severity: 'high',
        memoryDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        arithmeticIntensity: ai,
        ridgeAI,
        achievedTflops,
        wastedEffort: false,
        summary: `GPU HBM BW bound (AI ${ai} FLOP/B < ridge ${ridgeAI}; ${effectiveGBs} GB/s, ${bwPctOfPeak}% of ${domainPeak} GB/s${preset ? ` ${preset.name}` : ''})`,
        action: `Decode-regime memory bound: quantize weights/KV cache (INT4/FP8), increase batch size to raise AI, or fuse memory-bound passes; extra FLOPS tweaks will not improve wall time.`
      };
    }
    if (usesTensorCore && computePct >= 50) {
      return {
        verdict: 'TENSOR_COMPUTE_BOUND',
        severity: 'medium',
        memoryDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        arithmeticIntensity: ai,
        ridgeAI,
        achievedTflops,
        wastedEffort: false,
        summary: `Tensor Core compute bound (${achievedTflops} TFLOPS / ${computePct}% of ${peakTflops} TFLOPS peak, AI ${ai} FLOP/B >= ridge ${ridgeAI})`,
        action: `Prefill-regime Tensor Core saturated: reduce algorithmic FLOPs (sparsity, FP8/FP4 MMA, FlashAttention tiling) or keep MMA pipeline fed via cp.async/TMA.`
      };
    }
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
      summary: `Scalar 1/${maxLanes} (${vecTag}, ${facts.vecRemark.category}) @ ${locStr}${effectiveGBs != null ? ` (${effectiveGBs} GB/s)` : ''}`,
      action: rc ? rc.fixPattern : `Resolve ${vecTag} to unlock ${simdLabel} ${maxLanes}-wide SIMD.`
    };
  }

  // 6b. SIMD_VERSIONED_SCALAR_FALLBACK_RISK (compiler emitted dual vector+scalar loop versioning,
  //     and runtime stage either ran below minTripCount or severely underperformed peak BW/FLOP/s).
  //     Do NOT false-trigger on explicit AoS cache-line waste (memUtilPct < 50 -> MEMORY_BW_BOUND)
  //     or on GCC 13 `-O3` `__restrict` scalar `n % VF` tail-remainder epilogues when not below minTripCount.
  const vecVer = facts?.vecVersioning || asm?.vecVersioning || null;
  if (vectorized && vecVer?.versioned && mem.memUtilPct >= 50) {
    const minTrip = vecVer.minTripCount || (lanes * 2);
    const workItems = stage.workItemsPerCall ?? stage.workItems ?? runWorkItems ?? null;
    const belowMinTrip = workItems != null && workItems > 0 && workItems < minTrip;
    const isRestrictTailOnly = Boolean(facts?.hasRestrict) && !belowMinTrip;
    const lowBw = effectiveGBs != null && effectiveGBs < 0.25 * domainPeak;
    const achievedGflops = (flopsPerIter != null && flopsPerIter > 0 && bwTimeUs > 0)
      ? (flopsPerIter / (bwTimeUs * 1000))
      : null;
    const lowFlops = achievedGflops == null || achievedGflops < 2.0;
    if (belowMinTrip || (!isRestrictTailOnly && lowBw && lowFlops)) {
      return {
        verdict: 'SIMD_VERSIONED_SCALAR_FALLBACK_RISK',
        severity: 'high',
        memoryDomain,
        effectiveGBs,
        barEffectiveGBs,
        bwPctOfPeak,
        wastedEffort: false,
        summary: `Compiler generated an ${simdLabel} loop (${vecTag}) but gated it behind a runtime alias / trip-count (N >= ${minTrip}) scalar fallback${effectiveGBs != null ? ` (${effectiveGBs} GB/s < 25% of ${domainPeak} GB/s)` : ''}${belowMinTrip ? ` (workItems=${workItems} < ${minTrip})` : ''}`,
        action: `Compiler generated an ${simdLabel} loop, but gated it behind a runtime alias / trip-count (N >= ${minTrip}) check; add MT_RESTRICT (__restrict) or verify runtime trip count >= ${minTrip}.`
      };
    }
  }

  // 7. MEMORY_BW_BOUND
  if (mem.memUtilPct < 50 || ((vectorized || memoryDomain === 'device-vram') && bwPctOfPeak != null && bwPctOfPeak >= 65)) {
    const isCacheWaste = mem.memUtilPct < 50;
    const sharedBusNote = (!isCacheWaste && aggregateBwGBs != null && aggregateBwGBs > (effectiveGBs || 0) * 1.15)
      ? ` (shared DRAM bus ${aggregateBwGBs} GB/s across concurrent threads)`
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
        : `Memory BW saturated (${memoryDomain === 'device-vram' ? 'device-vram' : `${vecTag}, ${simdLabel} ${lanes}/${maxLanes}`}, ${effectiveGBs} GB/s stage${sharedBusNote}, ~${bwPctOfPeak}% of ${domainPeak} GB/s peak)`,
      action: isCacheWaste
        ? `Convert strided/AoS layout to contiguous SoA so each 64B cache line carries 100% useful data.`
        : `At memory ceiling — arithmetic/division tweaks yield ~0% gain. Reduce bytes moved (fuse passes, narrow dtype, or 1D broadcast constant refs).`
    };
  }

  // 8. COMPUTE_BOUND (distinguish external library wrapper TUs with zero local loop remarks from scalar local loops)
  const isExternalSimdUnknown = Boolean(
    facts?.found &&
    !vectorized &&
    !facts?.vecRemark &&
    Array.isArray(facts?.allRemarks) &&
    facts.allRemarks.length === 0 &&
    (asm.ymms || 0) === 0
  );
  if (isExternalSimdUnknown) {
    return {
      verdict: 'COMPUTE_BOUND',
      severity: 'medium',
      memoryDomain,
      effectiveGBs,
      barEffectiveGBs,
      bwPctOfPeak,
      wastedEffort: false,
      externalCallSimdUnknown: true,
      summary: `Compute/latency bound (external call (SIMD unknown)${effectiveGBs != null ? `, ${effectiveGBs} GB/s` : ''})`,
      action: 'No local loop vectorization remarks in this translation unit (external library call / SIMD unknown); profile the callee library with `perf` or pass its source / `compile_commands.json`.'
    };
  }

  return {
    verdict: 'COMPUTE_BOUND',
    severity: 'medium',
    memoryDomain,
    effectiveGBs,
    barEffectiveGBs,
    bwPctOfPeak,
    wastedEffort: false,
    summary: `Compute/latency bound (${vecTag}, ${simdLabel} ${lanes}/${maxLanes}${asm.divs ? `, ${asm.divs} div ops` : ''}${effectiveGBs != null ? ` (${effectiveGBs} GB/s)` : ''})`,
    action: asm.divs > 0
      ? `Replace repeated divisions with precomputed reciprocal multiplication or approximate rcp.`
      : `Break loop-carried dependency chains via multi-accumulator unrolling or algorithmic reduction.`
  };
}
