/**
 * mousetrap · Nsight Systems (`nsys stats --format csv`) Zero-Dependency Adapter (IR v0.3)
 * Parses `cuda_api_sum`, `cuda_gpu_kern_sum`, and `cuda_gpu_mem_time_sum` CSV exports
 * (individual or concatenated multi-section CSV) to diagnose Host-GPU launch overhead,
 * sync stalls (`cudaStreamSynchronize`/`cudaDeviceSynchronize`), CUDA Graph re-instantiation,
 * and unoverlapped PCIe/NVLink transfers.
 */
import fs from 'node:fs';
import { parseCsvRows } from './ncu.mjs';
import { demangleCudaSymbolShort } from './cuda.mjs';

function toNum(raw) {
  if (raw == null) return null;
  const s = String(raw).replace(/,/g, '').replace(/%$/, '').trim();
  if (!s || /^n\/?a$/i.test(s) || s === '-') return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function headerUnitToUs(hdrName, val) {
  if (val == null) return 0;
  const h = String(hdrName || '').toLowerCase();
  if (h.includes('(ns)') || h.includes('(nsecond')) return val / 1000;
  if (h.includes('(ms)') || h.includes('(msecond')) return val * 1000;
  if (h.includes('(s)') || h.includes('(second')) return val * 1e6;
  return val; // (us) / (µs) default
}

function splitNsysSections(rows) {
  const sections = [];
  let cur = null;
  for (const r of rows) {
    const isHdr = r.some(c => /^time\s*\(%\)$/i.test(c)) && r.some(c => /^total time/i.test(c));
    if (isHdr) {
      const joined = r.join('|').toLowerCase();
      let kind = 'unknown';
      if (joined.includes('operation')) kind = 'mem';
      else if (joined.includes('instances') && !joined.includes('num calls')) kind = 'kern';
      else if (joined.includes('num calls') || joined.includes('name')) kind = 'api_or_kern';
      cur = { kind, header: r, data: [] };
      sections.push(cur);
    } else if (cur && r.length >= 3) {
      cur.data.push(r);
    }
  }
  // Refine `api_or_kern` by inspecting first few names
  for (const s of sections) {
    if (s.kind !== 'api_or_kern') continue;
    const nameCol = s.header.findIndex(c => /^name$/i.test(c));
    const names = s.data.slice(0, 8).map(r => r[nameCol] || '').join(' ');
    if (/\b(?:cuda(?:Launch|Stream|Device|Memcpy|Memset|Graph|Event|Malloc|Free|Host(?:Alloc|Register|Unregister))|cu(?:LaunchKernel|StreamSynchronize|CtxSynchronize|EventSynchronize|GraphLaunch|GraphInstantiate|Memcpy|Mem(?:Alloc|Free|Host)|CtxCreate|LibraryLoad))\w*/.test(names)) {
      s.kind = 'api';
    } else {
      s.kind = 'kern';
    }
  }
  return sections;
}

function parseTableSection(sec) {
  const hdr = sec.header;
  const idxOf = (re) => hdr.findIndex(c => re.test(c));
  const pctCol = idxOf(/^time\s*\(%\)$/i);
  const totCol = idxOf(/^total time/i);
  const cntCol = idxOf(/^(?:num calls|instances|count)$/i);
  const avgCol = idxOf(/^avg/i);
  const medCol = idxOf(/^med/i);
  const maxCol = idxOf(/^max/i);
  const nameCol = idxOf(/^(?:name|operation)$/i);
  if (totCol < 0 || nameCol < 0) return [];

  const totHdr = hdr[totCol];
  const avgHdr = avgCol >= 0 ? hdr[avgCol] : totHdr;
  const medHdr = medCol >= 0 ? hdr[medCol] : totHdr;
  const maxHdr = maxCol >= 0 ? hdr[maxCol] : totHdr;
  return sec.data.map(r => {
    const name = r[nameCol] || '';
    const totalUs = +headerUnitToUs(totHdr, toNum(r[totCol]) || 0).toFixed(2);
    const count = toNum(cntCol >= 0 ? r[cntCol] : null) || 0;
    const avgUs = avgCol >= 0
      ? +headerUnitToUs(avgHdr, toNum(r[avgCol]) || 0).toFixed(2)
      : (count > 0 ? +(totalUs / count).toFixed(2) : 0);
    const medRaw = medCol >= 0 ? toNum(r[medCol]) : null;
    const maxRaw = maxCol >= 0 ? toNum(r[maxCol]) : null;
    const medUs = medRaw != null ? +headerUnitToUs(medHdr, medRaw).toFixed(2) : null;
    const maxUs = maxRaw != null ? +headerUnitToUs(maxHdr, maxRaw).toFixed(2) : null;
    const timePct = toNum(pctCol >= 0 ? r[pctCol] : null);
    return { name, totalUs, count, avgUs, medUs, maxUs, timePct };
  }).filter(x => x.name);
}

export function parseNsysStatsCsv(csvText) {
  const rows = parseCsvRows(csvText);
  const sections = splitNsysSections(rows);
  if (!sections.length) {
    throw new Error('Unrecognized Nsight Systems CSV format (expected "Time (%)" and "Total Time (...)" headers from `nsys stats --format csv`).');
  }

  let apiRows = [];
  let kernRows = [];
  let memRows = [];
  for (const s of sections) {
    const parsed = parseTableSection(s);
    if (s.kind === 'api') apiRows = apiRows.concat(parsed);
    else if (s.kind === 'kern') kernRows = kernRows.concat(parsed);
    else if (s.kind === 'mem') memRows = memRows.concat(parsed);
  }

  const totalApiUs = +apiRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const syncRows = apiRows.filter(x => /(?:cuda(?:Stream|Device|Event|Ctx)|cu(?:Stream|Ctx|Event))Synchronize(?:_v\d+)?\b/i.test(x.name));
  const syncApiUs = +syncRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const syncCallCount = syncRows.reduce((a, x) => a + x.count, 0);

  const eagerLaunchRows = apiRows.filter(x => /(?:cudaLaunchKernel(?:ExC?)?|cuLaunchKernel(?:Ex)?)(?:_v\d+)?\b/i.test(x.name));
  const graphLaunchRows = apiRows.filter(x => /(?:cudaGraphLaunch|cuGraphLaunch)(?:_v\d+)?\b/i.test(x.name));
  const eagerLaunchUs = +eagerLaunchRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const eagerLaunchCount = eagerLaunchRows.reduce((a, x) => a + x.count, 0);
  const graphLaunchUs = +graphLaunchRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const graphLaunchCount = graphLaunchRows.reduce((a, x) => a + x.count, 0);
  const launchApiUs = +(eagerLaunchUs + graphLaunchUs).toFixed(2);

  // Detect extreme cold lazy-load launch tail (e.g. CUDA 12 lazy module loading on first kernel calls:
  // Avg >= 10x Med with multi-ms Max) and separate excess cold init from steady-state launch cost.
  let coldLaunchInitUs = 0;
  for (const r of eagerLaunchRows) {
    if (r.medUs != null && r.medUs > 0 && r.avgUs >= r.medUs * 10 && (r.maxUs == null || r.maxUs >= 5000)) {
      coldLaunchInitUs += Math.max(0, r.totalUs - r.count * r.medUs * 3);
    }
  }
  coldLaunchInitUs = +coldLaunchInitUs.toFixed(2);
  const steadyLaunchApiUs = +Math.max(0, launchApiUs - coldLaunchInitUs).toFixed(2);

  const graphRebuildRows = apiRows.filter(x => /(?:cudaGraphInstantiate(?:WithFlags|WithParams)?|cudaGraphExecUpdate|cuGraphInstantiate(?:WithFlags|WithParams)?|cuGraphExecUpdate)(?:_v\d+)?\b/i.test(x.name));
  const graphRebuildUs = +graphRebuildRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const graphRebuildCount = graphRebuildRows.reduce((a, x) => a + x.count, 0);

  const syncMemcpyApiUs = +apiRows
    .filter(x => /^cudaMemcpy(?:2D|3D|Peer)?(?:_v\d+)?$/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);

  // Separate one-time setup allocations (low call count / context init / cold lazy-load launch tail)
  // from recurring steady-state alloc/free churn across closed CUDA Runtime & Driver API primitives.
  const ONE_TIME_ALLOC_CALL_LIMIT = 16;
  const PINNED_HOST_ALLOC_RE = /^(?:cudaMallocHost|cudaHostAlloc|cuMemAllocHost|cuMemHostAlloc|cudaHostRegister|cuMemHostRegister)(?:_v\d+)?$/i;
  const PINNED_HOST_FREE_RE = /^(?:cudaFreeHost|cuMemFreeHost|cudaHostUnregister|cuMemHostUnregister)(?:_v\d+)?$/i;
  const DEVICE_SYNC_ALLOC_RE = /^(?:cudaMalloc(?:Pitch|3D|Array|3DArray|Managed)?|cuMemAlloc(?:Pitch|Managed)?)(?:_v\d+)?$/i;
  const DEVICE_SYNC_FREE_RE = /^(?:cudaFree(?:Array)?|cuMemFree)(?:_v\d+)?$/i;
  const CTX_LIB_INIT_RE = /^cu(?:CtxCreate|LibraryLoad)/i;
  const STREAM_ASYNC_ALLOC_RE = /^(?:cudaMallocAsync|cudaFreeAsync|cuMemAllocAsync|cuMemFreeAsync)(?:_v\d+)?$/i;

  const pinnedAllocRows = apiRows.filter(x => PINNED_HOST_ALLOC_RE.test(x.name));
  const pinnedFreeRows = apiRows.filter(x => PINNED_HOST_FREE_RE.test(x.name));
  const pinnedHostAllocCount = pinnedAllocRows.reduce((a, x) => a + x.count, 0);
  const pinnedHostFreeCount = pinnedFreeRows.reduce((a, x) => a + x.count, 0);
  const pinnedHostAllocPairs = Math.min(pinnedHostAllocCount, pinnedHostFreeCount);
  const pinnedHostAllocUs = +(
    pinnedAllocRows.reduce((a, x) => a + x.totalUs, 0) +
    pinnedFreeRows.reduce((a, x) => a + x.totalUs, 0)
  ).toFixed(2);

  const devSyncAllocRows = apiRows.filter(x => DEVICE_SYNC_ALLOC_RE.test(x.name));
  const devSyncFreeRows = apiRows.filter(x => DEVICE_SYNC_FREE_RE.test(x.name));
  const deviceSyncAllocCount = devSyncAllocRows.reduce((a, x) => a + x.count, 0);
  const deviceSyncFreeCount = devSyncFreeRows.reduce((a, x) => a + x.count, 0);
  const deviceSyncAllocPairs = Math.min(deviceSyncAllocCount, deviceSyncFreeCount);
  const deviceSyncAllocUs = +(
    devSyncAllocRows.reduce((a, x) => a + x.totalUs, 0) +
    devSyncFreeRows.reduce((a, x) => a + x.totalUs, 0)
  ).toFixed(2);

  const pinnedFamilyRecurring = pinnedHostAllocPairs >= 3;
  const devSyncFamilyRecurring = deviceSyncAllocPairs >= 3;

  const oneTimeAllocRows = [];
  const recurringAllocRows = [];
  for (const x of apiRows) {
    if (CTX_LIB_INIT_RE.test(x.name)) {
      oneTimeAllocRows.push(x);
    } else if (PINNED_HOST_ALLOC_RE.test(x.name) || PINNED_HOST_FREE_RE.test(x.name)) {
      if (pinnedFamilyRecurring || x.count > ONE_TIME_ALLOC_CALL_LIMIT) recurringAllocRows.push(x);
      else oneTimeAllocRows.push(x);
    } else if (DEVICE_SYNC_ALLOC_RE.test(x.name) || DEVICE_SYNC_FREE_RE.test(x.name)) {
      if (devSyncFamilyRecurring || x.count > ONE_TIME_ALLOC_CALL_LIMIT) recurringAllocRows.push(x);
      else oneTimeAllocRows.push(x);
    } else if (STREAM_ASYNC_ALLOC_RE.test(x.name)) {
      // Stream-ordered async allocations are excluded from sync alloc churn verdicts;
      // keep low-count setup calls in one-time init.
      if (x.count <= ONE_TIME_ALLOC_CALL_LIMIT) oneTimeAllocRows.push(x);
    }
  }
  const rawAllocInitUs = +oneTimeAllocRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const allocInitUs = +(rawAllocInitUs + coldLaunchInitUs).toFixed(2);
  const recurringAllocUs = +recurringAllocRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const recurringAllocCalls = recurringAllocRows.reduce((a, x) => a + x.count, 0);
  const steadyApiUs = +Math.max(0, totalApiUs - allocInitUs).toFixed(2);

  const totalGpuKernelUs = +kernRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const totalKernelInstances = kernRows.reduce((a, x) => a + x.count, 0);
  const avgKernelUs = totalKernelInstances > 0
    ? +(totalGpuKernelUs / totalKernelInstances).toFixed(2)
    : null;

  const h2dUs = +memRows.filter(x => /host[- ]to[- ]device|htod|\bh2d\b/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const d2hUs = +memRows.filter(x => /device[- ]to[- ]host|dtoh|\bd2h\b/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const p2pUs = +memRows.filter(x => /peer|p2p|ptop/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const d2dUs = +memRows.filter(x => /device[- ]to[- ]device|dtod|\bd2d\b/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const pinnedTransferUs = +memRows.filter(x => /\bpinned\b/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const pageableTransferUs = +memRows.filter(x => /\bpageable\b/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const totalTransferUs = +(h2dUs + d2hUs + p2pUs + d2dUs).toFixed(2);
  const hostCrossTransferUs = +(h2dUs + d2hUs).toFixed(2);
  const crossBusTransferUs = +(h2dUs + d2hUs + p2pUs).toFixed(2);
  const gpuTotalUs = +(totalGpuKernelUs + totalTransferUs).toFixed(2);
  const hasGpuWorkSection = kernRows.length > 0 || memRows.length > 0;

  const syncShareOfApiPct = totalApiUs > 0 ? +((syncApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const launchShareOfApiPct = totalApiUs > 0 ? +((launchApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const graphRebuildSharePct = totalApiUs > 0 ? +((graphRebuildUs / totalApiUs) * 100).toFixed(1) : 0;
  const syncMemcpyShareOfApiPct = totalApiUs > 0 ? +((syncMemcpyApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const transferShareOfGpuPct = gpuTotalUs > 0 ? +((crossBusTransferUs / gpuTotalUs) * 100).toFixed(1) : 0;

  const allocInitSharePct = totalApiUs > 0 ? +((allocInitUs / totalApiUs) * 100).toFixed(1) : 0;
  const syncShareOfSteadyApiPct = steadyApiUs > 0 ? +((syncApiUs / steadyApiUs) * 100).toFixed(1) : syncShareOfApiPct;
  const launchShareOfSteadyApiPct = steadyApiUs > 0
    ? +((steadyLaunchApiUs / steadyApiUs) * 100).toFixed(1)
    : (coldLaunchInitUs > 0 ? 0 : launchShareOfApiPct);
  const graphRebuildShareOfSteadyApiPct = steadyApiUs > 0 ? +((graphRebuildUs / steadyApiUs) * 100).toFixed(1) : graphRebuildSharePct;
  const syncMemcpyShareOfSteadyApiPct = steadyApiUs > 0 ? +((syncMemcpyApiUs / steadyApiUs) * 100).toFixed(1) : syncMemcpyShareOfApiPct;

  const pinnedHostAllocShareOfApiPct = totalApiUs > 0 ? +((pinnedHostAllocUs / totalApiUs) * 100).toFixed(1) : 0;
  const pinnedHostAllocShareOfSteadyApiPct = steadyApiUs > 0 ? +((pinnedHostAllocUs / steadyApiUs) * 100).toFixed(1) : pinnedHostAllocShareOfApiPct;
  const pinnedAllocVsGpuPct = gpuTotalUs > 0 ? +((pinnedHostAllocUs / gpuTotalUs) * 100).toFixed(1) : 0;

  const deviceSyncAllocShareOfApiPct = totalApiUs > 0 ? +((deviceSyncAllocUs / totalApiUs) * 100).toFixed(1) : 0;
  const deviceSyncAllocShareOfSteadyApiPct = steadyApiUs > 0 ? +((deviceSyncAllocUs / steadyApiUs) * 100).toFixed(1) : deviceSyncAllocShareOfApiPct;
  const deviceAllocVsGpuPct = gpuTotalUs > 0 ? +((deviceSyncAllocUs / gpuTotalUs) * 100).toFixed(1) : 0;

  // Use steady-state API shares (excluding one-time cudaMalloc/ctx init & cold lazy-load launch tail)
  // in both findings and verdict when steady-state API time is non-trivial relative to GPU kernel time.
  const steadySignificant = steadyApiUs > 0 && (totalGpuKernelUs === 0 || steadyApiUs >= totalGpuKernelUs * 0.05);
  const effSyncSharePct = steadySignificant ? Math.max(syncShareOfApiPct, syncShareOfSteadyApiPct) : syncShareOfApiPct;
  const effLaunchSharePct = coldLaunchInitUs > 0
    ? launchShareOfSteadyApiPct
    : (steadySignificant ? Math.max(launchShareOfApiPct, launchShareOfSteadyApiPct) : launchShareOfApiPct);
  const effGraphRebuildSharePct = steadySignificant ? Math.max(graphRebuildSharePct, graphRebuildShareOfSteadyApiPct) : graphRebuildSharePct;
  const effSyncMemcpySharePct = steadySignificant ? Math.max(syncMemcpyShareOfApiPct, syncMemcpyShareOfSteadyApiPct) : syncMemcpyShareOfApiPct;
  const effPinnedAllocApiSharePct = steadySignificant ? Math.max(pinnedHostAllocShareOfApiPct, pinnedHostAllocShareOfSteadyApiPct) : pinnedHostAllocShareOfApiPct;
  const effDeviceAllocApiSharePct = steadySignificant ? Math.max(deviceSyncAllocShareOfApiPct, deviceSyncAllocShareOfSteadyApiPct) : deviceSyncAllocShareOfApiPct;

  const hasPinnedHostAllocChurn = pinnedHostAllocPairs >= 3 && pinnedHostAllocUs >= 5000 &&
    (effPinnedAllocApiSharePct >= 15 || pinnedAllocVsGpuPct >= 5);
  // Summary-only CSV has no per-event timestamps, so high overhead elevates priority without asserting causeConfirmed=true.
  const highPinnedAllocOverhead = hasPinnedHostAllocChurn &&
    (pinnedHostAllocPairs >= 9 || effPinnedAllocApiSharePct >= 30 || pinnedAllocVsGpuPct >= 15) &&
    hasGpuWorkSection;

  const hasDeviceSyncAllocChurn = deviceSyncAllocPairs >= 3 && deviceSyncAllocUs >= 5000 &&
    (effDeviceAllocApiSharePct >= 15 || deviceAllocVsGpuPct >= 5);
  const highDeviceAllocOverhead = hasDeviceSyncAllocChurn &&
    (deviceSyncAllocPairs >= 9 || effDeviceAllocApiSharePct >= 30 || deviceAllocVsGpuPct >= 15) &&
    hasGpuWorkSection;

  const uncertainty = [
    'Nsight Systems summary CSV reports aggregate API time, GPU kernel sum, and transfer sum without event intervals; summary totals alone cannot prove stream overlap, dependency edges, or recoverable wall time.'
  ];
  if (!hasGpuWorkSection) {
    uncertainty.push('Nsight Systems CSV contained only CUDA API summary rows without GPU kernel/transfer sections; cannot confirm exposed GPU idle bubbles without `cuda_gpu_kern_sum`/`cuda_gpu_mem_time_sum` or timeline intervals.');
  }
  if (pinnedTransferUs === 0 && pageableTransferUs === 0 && hostCrossTransferUs > 0) {
    uncertainty.push('Memory transfer summary rows did not label Pinned vs Pageable memory; verify pinned host allocation separately.');
  }
  if (hasPinnedHostAllocChurn || hasDeviceSyncAllocChurn) {
    uncertainty.push('Allocation overhead was observed from summary-only CSV counters without per-event timestamps; summary totals cannot distinguish one-time startup/teardown pool init from steady-state per-request churn or confirm exact GPU idle-gap overlap.');
  }

  const findings = [];
  if (allocInitSharePct >= 50 && allocInitUs > totalGpuKernelUs * 2) {
    findings.push(`Cold context/allocation init dominates raw API time: one-time cudaMalloc/Free/init took ${allocInitUs} us (${allocInitSharePct}% of API time); steady-state API (excl. one-time init) is ${steadyApiUs} us (sync ${syncShareOfSteadyApiPct}%, launch ${launchShareOfSteadyApiPct}%).`);
  }
  if (coldLaunchInitUs > 0) {
    findings.push(`Separated cold lazy-load cudaLaunchKernel skew (${coldLaunchInitUs} us, Avg >> Med) from steady-state launch/graph replay (${steadyLaunchApiUs} us across ${eagerLaunchCount} eager / ${graphLaunchCount} graph launch calls).`);
  }
  if (hasPinnedHostAllocChurn) {
    const gpuNote = gpuTotalUs > 0 ? `, ${pinnedAllocVsGpuPct}% of GPU work sum` : '';
    findings.push(`High pinned-host alloc/free overhead observed: ${pinnedHostAllocPairs} alloc/free pairs (${pinnedHostAllocCount} allocs / ${pinnedHostFreeCount} frees) took ${pinnedHostAllocUs} us (${pinnedHostAllocShareOfApiPct}% raw API / ${pinnedHostAllocShareOfSteadyApiPct}% steady-state${gpuNote}); summary CSV cannot distinguish startup/teardown pool init from steady-state per-request churn — verify with cuda_api_trace + cuda_gpu_trace.`);
  }
  if (hasDeviceSyncAllocChurn) {
    const gpuNote = gpuTotalUs > 0 ? `, ${deviceAllocVsGpuPct}% of GPU work sum` : '';
    findings.push(`High synchronous device alloc/free overhead observed: ${deviceSyncAllocPairs} alloc/free pairs (${deviceSyncAllocCount} allocs / ${deviceSyncFreeCount} frees) took ${deviceSyncAllocUs} us (${deviceSyncAllocShareOfApiPct}% raw API / ${deviceSyncAllocShareOfSteadyApiPct}% steady-state${gpuNote}); summary CSV cannot distinguish startup/teardown setup from steady-state per-request churn — verify with cuda_api_trace + cuda_gpu_trace.`);
  }
  if (!hasPinnedHostAllocChurn && !hasDeviceSyncAllocChurn && recurringAllocUs > 0 && (recurringAllocCalls > ONE_TIME_ALLOC_CALL_LIMIT)) {
    findings.push(`Recurring device/host allocations detected in steady state: ${recurringAllocCalls} alloc/free calls (${recurringAllocUs} us); hoist allocations or use a memory pool/caching allocator.`);
  }
  // When steady-state CUDA Graph replay already dominates (and graph launch cost is modest relative to cold init
  // or steady API), `cuda_gpu_kern_sum` omits graph-replayed kernels (without --cuda-graph-trace=node), so
  // neither warmup eager launches nor ratios against warmup-only `gpuTotalUs` are valid stall/launch signals.
  const graphReplayDominates = graphLaunchCount >= 16 && graphRebuildCount <= 1 &&
    graphLaunchCount >= eagerLaunchCount * 2 &&
    (launchShareOfSteadyApiPct < 25 || (allocInitUs > 0 && graphLaunchUs < allocInitUs * 0.25));
  // G7b: On summary-only CSV without event intervals, any host synchronize wait that does not exceed
  // combined GPU kernel+transfer work (<= 1.15x) cannot be proven as an exposed stall regardless of call count.
  const hostWaitLikelyCoversGpuWork = gpuTotalUs > 0 && syncCallCount > 0 && syncApiUs <= gpuTotalUs * 1.15;
  // G2: Gate ratio branch with !graphReplayDominates, minimum steady API share (>= 10%), and non-trivial wait (>= 500 us)
  // so CUDA-Graph workloads (where gpu_kern_sum omits graph kernels) do not falsely trigger GPU_SYNC_STALL.
  const ratioSyncSignal = !graphReplayDominates && gpuTotalUs > 0 && effSyncSharePct >= 10 && syncApiUs >= 500 && syncApiUs > gpuTotalUs * 0.5;
  const highSyncSignal = effSyncSharePct >= 30 || ratioSyncSignal;
  if (highSyncSignal) {
    const ratioNote = gpuTotalUs > 0 ? `, ${(syncApiUs / gpuTotalUs).toFixed(1)}x GPU kernel+transfer sum` : '';
    if (hostWaitLikelyCoversGpuWork || !hasGpuWorkSection) {
      findings.push(`Host synchronize wait (${syncApiUs} us across ${syncCallCount} call(s)${ratioNote}) cannot be proven as an exposed stall from summary totals alone; inspect timeline intervals before rewriting sync logic.`);
    } else {
      findings.push(`Host sync bottleneck candidate: cuda*Synchronize spent ${syncApiUs} us across ${syncCallCount} calls (${syncShareOfApiPct}% of raw API${allocInitSharePct >= 50 ? ` / ${syncShareOfSteadyApiPct}% steady-state` : ''}${ratioNote}); confirm exposed GPU idle bubbles on timeline.`);
    }
  }
  const hasRepeatedGraphRebuild = graphRebuildCount >= 2 && graphRebuildUs > 0 &&
    (effGraphRebuildSharePct >= 10 || (graphRebuildUs > steadyLaunchApiUs && effGraphRebuildSharePct >= 5));
  if (hasRepeatedGraphRebuild) {
    findings.push(`CUDA Graph re-instantiation hotspot: cudaGraphInstantiate/Update took ${graphRebuildUs} us (${graphRebuildCount} calls, ${graphRebuildSharePct}% of raw API${allocInitSharePct >= 50 ? ` / ${graphRebuildShareOfSteadyApiPct}% steady-state` : ''}); check dynamic shape/cluster-dim changes invalidating graph cache.`);
  }
  const isTinyKernelLaunchBound = !graphReplayDominates && totalKernelInstances >= 32 && avgKernelUs != null && (
    (effLaunchSharePct >= 25 && avgKernelUs < 20) ||
    (totalGpuKernelUs > 0 && avgKernelUs < 30 && steadyLaunchApiUs > totalGpuKernelUs * 0.45)
  );
  if (isTinyKernelLaunchBound) {
    findings.push(`Tiny-kernel launch bound: ${totalKernelInstances.toLocaleString()} launches averaging ${avgKernelUs ?? '?'} us/kernel (${steadyLaunchApiUs} us in steady cudaLaunchKernel/GraphLaunch, ${launchShareOfApiPct}% raw API${allocInitSharePct >= 50 ? ` / ${launchShareOfSteadyApiPct}% steady-state` : ''}); capture decode step with CUDA Graphs or fuse kernels.`);
  }
  if (syncMemcpyApiUs > 0 && effSyncMemcpySharePct >= 15) {
    findings.push(`Synchronous cudaMemcpy API spent ${syncMemcpyApiUs} us (${syncMemcpyShareOfApiPct}% of raw API${allocInitSharePct >= 50 ? ` / ${syncMemcpyShareOfSteadyApiPct}% steady-state` : ''}); switch to pinned host memory + cudaMemcpyAsync.`);
  }
  const significantCrossTransfer = transferShareOfGpuPct >= 20 && hostCrossTransferUs >= 500 &&
    !(totalGpuKernelUs === 0 && steadyLaunchApiUs > 0 && hostCrossTransferUs < steadyApiUs * 0.1);
  if (significantCrossTransfer) {
    findings.push(`Cross-bus GPU transfer sum is ${transferShareOfGpuPct}% of GPU work sum (H2D ${h2dUs} us / D2H ${d2hUs} us / P2P ${p2pUs} us; on-device D2D ${d2dUs} us); summary CSV cannot prove whether transfers overlapped with compute streams.`);
  }

  let verdict = 'GPU_COMPUTE_ACTIVE';
  let causeConfirmed = hasGpuWorkSection;
  let action = 'GPU summary shows low host launch/graph overhead; drill into top kernels via ncu or inspect stream timeline.';
  if (graphRebuildCount >= 2 && graphRebuildUs > 0 && (effGraphRebuildSharePct >= 15 || (graphRebuildUs > steadyLaunchApiUs * 1.5 && effGraphRebuildSharePct >= 5))) {
    verdict = 'CUDA_GRAPH_REINSTANTIATE';
    causeConfirmed = hasGpuWorkSection;
    action = 'Stabilize graph node parameters/bucketed shapes so cudaGraphExecUpdate succeeds without falling back to cudaGraphInstantiate.';
  } else if (highPinnedAllocOverhead) {
    verdict = 'PINNED_HOST_ALLOC_CHURN';
    causeConfirmed = false;
    action = 'High pinned-host alloc/free overhead observed in summary CSV; verify with `nsys stats --report cuda_api_trace` + `cuda_gpu_trace` (or `--capture-range`) whether pairs occur repeatedly in steady state vs one-time startup/teardown pool init before hoisting/pooling pinned buffers across requests.';
  } else if (highDeviceAllocOverhead) {
    verdict = 'GPU_ALLOC_CHURN';
    causeConfirmed = false;
    action = 'High synchronous device alloc/free overhead observed in summary CSV; verify with `nsys stats --report cuda_api_trace` + `cuda_gpu_trace` (or `--capture-range`) whether pairs occur repeatedly in steady state vs one-time startup/teardown before hoisting into a device pool or switching to cudaMallocAsync/cudaFreeAsync.';
  } else if (isTinyKernelLaunchBound) {
    verdict = 'GPU_LAUNCH_BOUND';
    action = 'Capture steady-state token-decode step in a CUDA Graph or fuse adjacent small kernels (norm/RoPE/elementwise).';
  } else if (effSyncSharePct >= 35 || ratioSyncSignal) {
    if (hostWaitLikelyCoversGpuWork || !hasGpuWorkSection) {
      verdict = 'GPU_VERIFY_OVERLAP';
      causeConfirmed = false;
      action = !hasGpuWorkSection
        ? 'API-only Nsight Systems CSV lacks GPU kernel/transfer sections; capture `cuda_gpu_kern_sum` + `cuda_gpu_trace` before rewriting synchronization.'
        : 'Host synchronize wait does not exceed combined GPU kernel+transfer work; summary CSV cannot prove exposed GPU idle bubbles — capture stream timeline (`nsys stats --report cuda_gpu_trace`) before rewriting sync logic.';
    } else {
      verdict = 'GPU_SYNC_STALL';
      action = 'Remove unnecessary cudaStreamSynchronize/cudaDeviceSynchronize barriers between ops and convert synchronous copies to pinned async streams (verify exposed bubbles on timeline).';
    }
  } else if (syncMemcpyApiUs > 0 && effSyncMemcpySharePct >= 20) {
    verdict = hasGpuWorkSection ? 'COMM_EXPOSED_BOUND' : 'GPU_VERIFY_OVERLAP';
    causeConfirmed = hasGpuWorkSection;
    action = 'Convert synchronous cudaMemcpy to pinned host memory + cudaMemcpyAsync on a dedicated non-blocking stream.';
  } else if (hasPinnedHostAllocChurn) {
    verdict = 'PINNED_HOST_ALLOC_CHURN';
    causeConfirmed = false;
    action = 'Summary CSV shows pinned-host alloc/free overhead without per-event timestamps; verify with `nsys stats --report cuda_api_trace` + `cuda_gpu_trace` (or `--capture-range`) whether pairs occur repeatedly in steady state vs one-time startup/teardown pool init before hoisting/pooling buffers.';
  } else if (hasDeviceSyncAllocChurn) {
    verdict = 'GPU_ALLOC_CHURN';
    causeConfirmed = false;
    action = 'Summary CSV shows synchronous device alloc/free overhead without per-event timestamps; verify with `nsys stats --report cuda_api_trace` + `cuda_gpu_trace` (or `--capture-range`) whether pairs occur repeatedly in steady state vs one-time startup/teardown before pooling or switching to cudaMallocAsync/cudaFreeAsync.';
  } else if (significantCrossTransfer) {
    verdict = 'GPU_VERIFY_OVERLAP';
    causeConfirmed = false;
    action = 'Cross-bus transfer sum is >=20% of GPU work sum, but summary CSV cannot distinguish overlapped async transfers from serialized copies; inspect `nsys stats --report cuda_gpu_trace` to verify overlap before refactoring.';
  }

  const topKernels = [...kernRows]
    .sort((a, b) => b.totalUs - a.totalUs)
    .slice(0, 12)
    .map(k => ({
      ...k,
      shortName: demangleCudaSymbolShort(k.name.split('(')[0].replace(/^void\s+/, '').trim())
    }));

  const matchedFields = [];
  if (apiRows.length > 0) matchedFields.push('apiSummary');
  if (kernRows.length > 0) matchedFields.push('kernelSummary');
  if (memRows.length > 0) matchedFields.push('memSummary');
  const missingCoreFields = [];
  const warnings = [];
  let schemaStatus = 'ok';
  if (totalApiUs === 0 && totalGpuKernelUs === 0) {
    schemaStatus = 'partial';
    missingCoreFields.push('totalApiUs', 'totalGpuKernelUs');
    warnings.push('Nsight Systems CSV sections parsed, but both totalApiUs and totalGpuKernelUs summed to 0; check `nsys stats --format csv` reports and unit columns.');
  }
  const schemaHealth = {
    status: schemaStatus,
    profiler: 'nsys',
    matchedFields,
    missingCoreFields,
    warnings
  };

  return {
    ok: true,
    profiler: 'nsys',
    verdict,
    causeConfirmed,
    summaryOnlyOverlapUnverified: true,
    action,
    findings,
    uncertainty,
    schemaHealth,
    // Keep aggregate totals strictly separate from unobserved interval-union / exposed-wait metrics
    timelineMetrics: {
      aggregateApiUs: totalApiUs,
      gpuWorkSumUs: gpuTotalUs,
      elapsedIntervalUnionUs: null,
      exposedWaitUs: null
    },
    apiSummary: {
      totalApiUs,
      allocInitUs,
      coldLaunchInitUs,
      recurringAllocUs,
      recurringAllocCalls,
      steadyApiUs,
      syncApiUs,
      syncCallCount,
      syncShareOfApiPct,
      syncShareOfSteadyApiPct,
      launchApiUs,
      steadyLaunchApiUs,
      eagerLaunchUs,
      eagerLaunchCount,
      graphLaunchUs,
      graphLaunchCount,
      launchShareOfApiPct,
      launchShareOfSteadyApiPct,
      graphRebuildUs,
      graphRebuildCount,
      graphRebuildSharePct,
      graphRebuildShareOfSteadyApiPct,
      syncMemcpyApiUs,
      syncMemcpyShareOfApiPct,
      syncMemcpyShareOfSteadyApiPct,
      pinnedHostAllocUs,
      pinnedHostAllocCount,
      pinnedHostFreeCount,
      pinnedHostAllocPairs,
      pinnedHostAllocShareOfApiPct,
      pinnedHostAllocShareOfSteadyApiPct,
      deviceSyncAllocUs,
      deviceSyncAllocCount,
      deviceSyncFreeCount,
      deviceSyncAllocPairs,
      deviceSyncAllocShareOfApiPct,
      deviceSyncAllocShareOfSteadyApiPct
    },
    kernelSummary: {
      totalGpuKernelUs,
      totalKernelInstances,
      avgKernelUs,
      topKernels
    },
    memSummary: {
      h2dUs,
      d2hUs,
      p2pUs,
      d2dUs,
      pinnedTransferUs,
      pageableTransferUs,
      hostCrossTransferUs,
      totalTransferUs,
      crossBusTransferUs,
      transferShareOfGpuPct
    }
  };
}

export function analyzeNsysCsvFile({ csvPath }) {
  const csvText = fs.readFileSync(csvPath, 'utf8');
  return parseNsysStatsCsv(csvText);
}
