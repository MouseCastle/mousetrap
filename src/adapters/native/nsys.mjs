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
  if (h.includes('(ns)')) return val / 1000;
  if (h.includes('(ms)')) return val * 1000;
  if (h.includes('(s)')) return val * 1e6;
  return val; // (us) default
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
    if (/\b(?:cuda(?:Launch|Stream|Device|Memcpy|Memset|Graph|Event|Malloc|Free)|cu(?:LaunchKernel|StreamSynchronize|CtxSynchronize|EventSynchronize|GraphLaunch|GraphInstantiate|Memcpy|MemAlloc|CtxCreate|LibraryLoad))\w*/.test(names)) {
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
  const nameCol = idxOf(/^(?:name|operation)$/i);
  if (totCol < 0 || nameCol < 0) return [];

  const totHdr = hdr[totCol];
  const avgHdr = avgCol >= 0 ? hdr[avgCol] : totHdr;
  return sec.data.map(r => {
    const name = r[nameCol] || '';
    const totalUs = +headerUnitToUs(totHdr, toNum(r[totCol]) || 0).toFixed(2);
    const count = toNum(cntCol >= 0 ? r[cntCol] : null) || 0;
    const avgUs = avgCol >= 0
      ? +headerUnitToUs(avgHdr, toNum(r[avgCol]) || 0).toFixed(2)
      : (count > 0 ? +(totalUs / count).toFixed(2) : 0);
    const timePct = toNum(pctCol >= 0 ? r[pctCol] : null);
    return { name, totalUs, count, avgUs, timePct };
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
  const syncApiUs = +apiRows
    .filter(x => /(?:cuda(?:Stream|Device|Event|Ctx)|cu(?:Stream|Ctx|Event))Synchronize\b/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const launchApiUs = +apiRows
    .filter(x => /(?:cudaLaunchKernel(?:ExC?)?|cuLaunchKernel(?:Ex)?|cudaGraphLaunch|cuGraphLaunch)\b/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const graphRebuildUs = +apiRows
    .filter(x => /(?:cudaGraphInstantiate|cudaGraphExecUpdate|cuGraphInstantiate|cuGraphExecUpdate)/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const syncMemcpyApiUs = +apiRows
    .filter(x => /^cudaMemcpy(?:2D|3D|Peer)?(?:_v\d+)?$/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const allocInitUs = +apiRows
    .filter(x => /^cuda(?:Malloc|Free|HostAlloc)|^cuCtxCreate|^cuLibraryLoad/i.test(x.name))
    .reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const steadyApiUs = +Math.max(0, totalApiUs - allocInitUs).toFixed(2);

  const totalGpuKernelUs = +kernRows.reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const totalKernelInstances = kernRows.reduce((a, x) => a + x.count, 0);
  const avgKernelUs = totalKernelInstances > 0
    ? +(totalGpuKernelUs / totalKernelInstances).toFixed(2)
    : null;

  const h2dUs = +memRows.filter(x => /host-to-device|htod/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const d2hUs = +memRows.filter(x => /device-to-host|dtoh/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const p2pUs = +memRows.filter(x => /peer|p2p/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const d2dUs = +memRows.filter(x => /device-to-device|dtod/i.test(x.name)).reduce((a, x) => a + x.totalUs, 0).toFixed(2);
  const totalTransferUs = +(h2dUs + d2hUs + p2pUs + d2dUs).toFixed(2);
  const crossBusTransferUs = +(h2dUs + d2hUs + p2pUs).toFixed(2);
  const gpuTotalUs = +(totalGpuKernelUs + totalTransferUs).toFixed(2);

  const syncShareOfApiPct = totalApiUs > 0 ? +((syncApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const launchShareOfApiPct = totalApiUs > 0 ? +((launchApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const graphRebuildSharePct = totalApiUs > 0 ? +((graphRebuildUs / totalApiUs) * 100).toFixed(1) : 0;
  const syncMemcpyShareOfApiPct = totalApiUs > 0 ? +((syncMemcpyApiUs / totalApiUs) * 100).toFixed(1) : 0;
  const transferShareOfGpuPct = gpuTotalUs > 0 ? +((crossBusTransferUs / gpuTotalUs) * 100).toFixed(1) : 0;

  const allocInitSharePct = totalApiUs > 0 ? +((allocInitUs / totalApiUs) * 100).toFixed(1) : 0;
  const syncShareOfSteadyApiPct = steadyApiUs > 0 ? +((syncApiUs / steadyApiUs) * 100).toFixed(1) : syncShareOfApiPct;
  const launchShareOfSteadyApiPct = steadyApiUs > 0 ? +((launchApiUs / steadyApiUs) * 100).toFixed(1) : launchShareOfApiPct;
  const graphRebuildShareOfSteadyApiPct = steadyApiUs > 0 ? +((graphRebuildUs / steadyApiUs) * 100).toFixed(1) : graphRebuildSharePct;
  const syncMemcpyShareOfSteadyApiPct = steadyApiUs > 0 ? +((syncMemcpyApiUs / steadyApiUs) * 100).toFixed(1) : syncMemcpyShareOfApiPct;

  // Use steady-state API shares (excluding one-time cudaMalloc/ctx init) in both findings and verdict
  // when steady-state API time is non-trivial relative to GPU kernel time (or in API-only traces).
  const steadySignificant = steadyApiUs > 0 && (totalGpuKernelUs === 0 || steadyApiUs >= totalGpuKernelUs * 0.05);
  const effSyncSharePct = steadySignificant ? Math.max(syncShareOfApiPct, syncShareOfSteadyApiPct) : syncShareOfApiPct;
  const effLaunchSharePct = steadySignificant ? Math.max(launchShareOfApiPct, launchShareOfSteadyApiPct) : launchShareOfApiPct;
  const effGraphRebuildSharePct = steadySignificant ? Math.max(graphRebuildSharePct, graphRebuildShareOfSteadyApiPct) : graphRebuildSharePct;
  const effSyncMemcpySharePct = steadySignificant ? Math.max(syncMemcpyShareOfApiPct, syncMemcpyShareOfSteadyApiPct) : syncMemcpyShareOfApiPct;

  const findings = [];
  if (allocInitSharePct >= 50 && allocInitUs > totalGpuKernelUs * 2) {
    findings.push(`Cold context/allocation init dominates raw API time: cudaMalloc/Free/init took ${allocInitUs} us (${allocInitSharePct}% of API time); steady-state API (excl. alloc/init) is ${steadyApiUs} us (sync ${syncShareOfSteadyApiPct}%, launch ${launchShareOfSteadyApiPct}%).`);
  }
  if (effSyncSharePct >= 30 || (totalGpuKernelUs > 0 && syncApiUs > totalGpuKernelUs * 0.5)) {
    const ratioNote = totalGpuKernelUs > 0 ? `, ${(syncApiUs / totalGpuKernelUs).toFixed(1)}x GPU kernel time` : '';
    findings.push(`Host sync bottleneck: cuda*Synchronize spent ${syncApiUs} us (${syncShareOfApiPct}% of raw API${allocInitSharePct >= 50 ? ` / ${syncShareOfSteadyApiPct}% steady-state` : ''}${ratioNote}).`);
  }
  if (graphRebuildUs > 0 && (effGraphRebuildSharePct >= 10 || graphRebuildUs > launchApiUs)) {
    findings.push(`CUDA Graph re-instantiation hotspot: cudaGraphInstantiate/Update took ${graphRebuildUs} us (${graphRebuildSharePct}% of raw API${allocInitSharePct >= 50 ? ` / ${graphRebuildShareOfSteadyApiPct}% steady-state` : ''}); check dynamic shape/cluster-dim changes invalidating graph cache.`);
  }
  if ((effLaunchSharePct >= 25 && avgKernelUs != null && avgKernelUs < 20) || (totalGpuKernelUs > 0 && launchApiUs > totalGpuKernelUs * 0.45)) {
    findings.push(`Tiny-kernel launch bound: ${totalKernelInstances.toLocaleString()} launches averaging ${avgKernelUs ?? '?'} us/kernel (${launchApiUs} us in cudaLaunchKernel, ${launchShareOfApiPct}% raw API${allocInitSharePct >= 50 ? ` / ${launchShareOfSteadyApiPct}% steady-state` : ''}); capture decode step with CUDA Graphs or fuse kernels.`);
  }
  if (syncMemcpyApiUs > 0 && effSyncMemcpySharePct >= 15) {
    findings.push(`Synchronous cudaMemcpy API spent ${syncMemcpyApiUs} us (${syncMemcpyShareOfApiPct}% of raw API${allocInitSharePct >= 50 ? ` / ${syncMemcpyShareOfSteadyApiPct}% steady-state` : ''}); switch to pinned host memory + cudaMemcpyAsync.`);
  }
  if (transferShareOfGpuPct >= 20) {
    findings.push(`Cross-bus GPU transfer overhead: H2D ${h2dUs} us / D2H ${d2hUs} us / P2P ${p2pUs} us (${transferShareOfGpuPct}% of total GPU time); verify overlap with compute streams.`);
  }

  let verdict = 'GPU_COMPUTE_ACTIVE';
  let action = 'GPU timeline is compute-active with low host overhead; drill into top kernels via ncu.';
  if (graphRebuildUs > 0 && (effGraphRebuildSharePct >= 15 || graphRebuildUs > launchApiUs * 1.5)) {
    verdict = 'CUDA_GRAPH_REINSTANTIATE';
    action = 'Stabilize graph node parameters/bucketed shapes so cudaGraphExecUpdate succeeds without falling back to cudaGraphInstantiate.';
  } else if ((effLaunchSharePct >= 25 && avgKernelUs != null && avgKernelUs < 20) || (totalGpuKernelUs > 0 && launchApiUs > totalGpuKernelUs * 0.45)) {
    verdict = 'GPU_LAUNCH_BOUND';
    action = 'Capture steady-state token-decode step in a CUDA Graph or fuse adjacent small kernels (norm/RoPE/elementwise).';
  } else if (effSyncSharePct >= 35 || (totalGpuKernelUs > 0 && syncApiUs > totalGpuKernelUs * 0.5)) {
    verdict = 'GPU_SYNC_STALL';
    action = 'Remove unnecessary cudaStreamSynchronize/cudaDeviceSynchronize barriers between ops and convert synchronous copies to pinned async streams.';
  } else if (transferShareOfGpuPct >= 20 || (syncMemcpyApiUs > 0 && effSyncMemcpySharePct >= 20)) {
    verdict = 'COMM_EXPOSED_BOUND';
    action = 'Overlap H2D/D2H/P2P transfers on dedicated non-blocking streams with pinned memory, or reduce transfer volume.';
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
    action,
    findings,
    schemaHealth,
    apiSummary: {
      totalApiUs,
      allocInitUs,
      steadyApiUs,
      syncApiUs,
      syncShareOfApiPct,
      syncShareOfSteadyApiPct,
      launchApiUs,
      launchShareOfApiPct,
      launchShareOfSteadyApiPct,
      graphRebuildUs,
      graphRebuildSharePct,
      graphRebuildShareOfSteadyApiPct,
      syncMemcpyApiUs,
      syncMemcpyShareOfApiPct,
      syncMemcpyShareOfSteadyApiPct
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
