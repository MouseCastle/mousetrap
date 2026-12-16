/**
 * mousetrap · Nsight Compute (`ncu --csv`) Zero-Dependency Adapter (IR v0.3)
 * Parses both long-format (`ncu --csv`) and raw wide-format (`ncu --csv --page raw`) CSV exports
 * and normalizes hardware counters (SM/Tensor/DRAM throughput, L1/L2 hit, global coalescing
 * sectors/request, smem bank conflicts, achieved occupancy, and warp stall reasons) into
 * mechanical GPU bottleneck verdicts, with optional PTX static-fact fusion.
 */
import fs from 'node:fs';
import { demangleCudaSymbolShort } from './cuda.mjs';

export function parseCsvRows(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  const src = String(text || '').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') { field += '"'; i++; }
        else inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field.trim());
      field = '';
    } else if (ch === '\n') {
      row.push(field.trim());
      if (row.some(c => c !== '')) rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  if (field !== '' || row.length > 0) {
    row.push(field.trim());
    if (row.some(c => c !== '')) rows.push(row);
  }
  return rows;
}

function toNum(raw) {
  if (raw == null) return null;
  const s = String(raw).replace(/,/g, '').replace(/%$/, '').trim();
  if (!s || /^n\/?a$/i.test(s) || s === '-') return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function durationToUs(val, unit = '') {
  if (val == null) return null;
  const u = String(unit || '').toLowerCase();
  if (u === 'ns' || u === 'nsecond' || u === 'nanosecond') return +(val / 1000).toFixed(3);
  if (u === 'ms' || u === 'msecond' || u === 'millisecond') return +(val * 1000).toFixed(3);
  if (u === 's' || u === 'second') return +(val * 1e6).toFixed(3);
  return +val.toFixed(3); // default us / usecond
}

function bytesFromUnit(val, unit = '') {
  if (val == null) return 0;
  const u = String(unit || '').trim().toLowerCase();
  if (/^(?:g|gi)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024 * 1024 * 1024);
  if (/^(?:m|mi)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024 * 1024);
  if (/^(?:k|ki)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024);
  return Math.round(val); // default byte / B / byte/block
}

const METRIC_MAP = [
  { key: 'durationUs',            re: /^(?:gpu__time_duration\.sum|duration)$/i, isDuration: true },
  { key: 'smThroughputPct',       re: /^(?:sm__throughput\.avg\.pct_of_peak_sustained_elapsed|compute \(sm\) throughput)$/i },
  { key: 'dramThroughputPct',     re: /^(?:(?:gpu__)?dram__throughput\.avg\.pct_of_peak_sustained_elapsed|gpu__dram_throughput\.avg\.pct_of_peak_sustained_elapsed|(?:gpu__)?hbm__throughput\.avg\.pct_of_peak_sustained_elapsed|memory throughput|dram throughput|hbm throughput)$/i },
  { key: 'tensorPipePct',         re: /^(?:sm__pipe_tensor_cycles_active\.avg\.pct_of_peak_sustained_active|sm__pipe_tensor_op_(?:hmma|imma|dmma|qmma).*pct_of_peak_sustained_active|sm__inst_executed_pipe_tensor.*|tensor(?: core)? throughput)$/i },
  { key: 'l1HitPct',              re: /^(?:l1tex__t_sector_hit_rate\.pct|l1\/tex hit rate)$/i },
  { key: 'l2HitPct',              re: /^(?:lts__t_sector_hit_rate\.pct|l2 hit rate)$/i },
  { key: 'globalLdSectorsPerReq', re: /^l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld\.ratio$/i },
  { key: 'smemBankConflicts',     re: /^l1tex__data_bank_conflicts_pipe_lsu_mem_shared(?:_op_(?:ld|st))?\.sum$/i },
  { key: 'achievedOccupancyPct',  re: /^(?:sm__warps_active\.avg\.pct_of_peak_sustained_active|achieved occupancy)$/i },
  { key: 'theoreticalOccupancyPct', re: /^(?:sm__maximum_warps_per_active_cycle_pct|theoretical occupancy)$/i },
  { key: 'occupancyLimitWarps',   re: /^launch__occupancy_limit_warps$/i },
  { key: 'registersPerThread',    re: /^(?:launch__registers_per_thread|registers per thread)$/i },
  { key: 'sharedMemBytes',        re: /^(?:dynamic shared memory per block|static shared memory per block|launch__shared_mem_per_block_(?:static|dynamic))$/i, isBytes: true, additive: true },
  { key: 'sharedMemBytes',        re: /^launch__shared_mem_per_block(?:_allocated)?$/i, isBytes: true },
  { key: 'stallLongScoreboard',   re: /^smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active\.ratio$/i },
  { key: 'stallShortScoreboard',  re: /^smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active\.ratio$/i },
  { key: 'stallBarrier',          re: /^smsp__average_warps_issue_stalled_barrier_per_issue_active\.ratio$/i },
  { key: 'stallMathPipe',         re: /^smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active\.ratio$/i },
  { key: 'stallWait',             re: /^smsp__average_warps_issue_stalled_wait_per_issue_active\.ratio$/i },
  { key: 'stallNotSelected',      re: /^smsp__average_warps_issue_stalled_not_selected_per_issue_active\.ratio$/i }
];

const NCU_META_COL_RE = /^(?:id|process id|process name|host name|kernel name|context|stream|block size|grid size|device|cc|section name|rule name|rule type|rule description|estimated speedup type|estimated speedup|metric name|metric unit|metric value)$/i;

function matchMetric(name) {
  const clean = String(name || '').trim();
  for (const m of METRIC_MAP) {
    if (m.re.test(clean)) return m;
  }
  return null;
}

function emptyRec(kernelName, id) {
  return {
    id,
    kernelName,
    shortName: demangleCudaSymbolShort(kernelName.split('(')[0].replace(/^void\s+/, '').trim()),
    blockSize: null,
    gridSize: null,
    durationUs: null,
    smThroughputPct: null,
    dramThroughputPct: null,
    tensorPipePct: null,
    l1HitPct: null,
    l2HitPct: null,
    globalLdSectorsPerReq: null,
    smemBankConflicts: 0,
    achievedOccupancyPct: null,
    theoreticalOccupancyPct: null,
    occupancyLimitWarps: null,
    registersPerThread: null,
    sharedMemBytes: 0,
    stallLongScoreboard: null,
    stallShortScoreboard: null,
    stallBarrier: null,
    stallMathPipe: null,
    stallWait: null,
    stallNotSelected: null
  };
}

export function classifyNcuKernel(rec) {
  const stalls = {
    long_scoreboard: rec.stallLongScoreboard,
    short_scoreboard: rec.stallShortScoreboard,
    barrier: rec.stallBarrier,
    math_pipe_throttle: rec.stallMathPipe,
    wait: rec.stallWait,
    not_selected: rec.stallNotSelected
  };
  const stallEntries = Object.entries(stalls)
    .filter(([, v]) => v != null && v > 0)
    .sort((a, b) => b[1] - a[1]);
  const topStall = stallEntries[0] ? { reason: stallEntries[0][0], value: stallEntries[0][1] } : null;

  const sm = rec.smThroughputPct;
  const dram = rec.dramThroughputPct;
  const tc = rec.tensorPipePct;
  const sec = rec.globalLdSectorsPerReq;
  const banks = rec.smemBankConflicts || 0;
  const occ = rec.achievedOccupancyPct;

  const findings = [];
  if (sec != null && sec >= 12) {
    findings.push(`Severe uncoalesced global loads: ${sec} sectors/request (ideal <= 4 for 128B warp coalescing).`);
  }
  if (banks > 0 && topStall?.reason === 'short_scoreboard') {
    findings.push(`Shared-memory bank conflicts (${banks.toLocaleString()}) paired with short_scoreboard stalls (${topStall.value}); pad shared tile stride or swizzle.`);
  }
  if (dram != null && dram >= 60 && (sm == null || dram >= sm)) {
    findings.push(`DRAM/HBM bandwidth saturated at ${dram}% of sustained peak (SM ${sm ?? '?'}%); reduce bytes moved (quantize, fuse passes, improve L2 reuse).`);
  }
  if (tc != null && tc >= 55) {
    findings.push(`Tensor Core pipe active at ${tc}% of peak sustained active cycles (prefill compute-bound regime).`);
  }
  if (topStall && topStall.reason === 'long_scoreboard' && (dram == null || dram < 55) && (sm == null || sm < 55)) {
    findings.push(`Memory-latency bound: top warp stall is long_scoreboard (${topStall.value}) with low DRAM (${dram ?? '?'}%) and SM (${sm ?? '?'}%) utilization; hide latency via cp.async/TMA prefetch, wider vector loads, or higher occupancy (achieved ${occ ?? '?'}%).`);
  }
  if (topStall && topStall.reason === 'barrier') {
    findings.push(`Warp stall dominated by barrier (${topStall.value}); check thread-block load imbalance or double-buffer with cp.async/mbarrier.`);
  }

  let verdict = 'NCU_BALANCED_OK';
  let action = 'Inspect next hotter kernel on the critical path.';
  if (sec != null && sec >= 12) {
    verdict = 'NCU_UNCOALESCED_GLOBAL';
    action = 'Reorganize global tensor layout/indexing so consecutive warp lanes access contiguous 128B sectors (or use float4/half8 vectorized loads).';
  } else if (banks > 0 && topStall?.reason === 'short_scoreboard') {
    verdict = 'NCU_SMEM_BANK_CONFLICT';
    action = 'Apply XOR shared-memory swizzle or +1/+4 element stride padding on shared tiles to eliminate bank conflicts.';
  } else if (dram != null && dram >= 60 && (sm == null || dram >= sm)) {
    verdict = 'NCU_DRAM_BW_BOUND';
    action = 'HBM memory-bandwidth bound: cut DRAM traffic via kernel fusion, weight/KV quantization, or larger tile reuse in L2/shared memory.';
  } else if ((tc != null && tc >= 55) || (sm != null && sm >= 65 && topStall?.reason === 'math_pipe_throttle')) {
    verdict = 'NCU_TENSOR_COMPUTE_BOUND';
    action = 'Compute/Tensor pipe saturated: move to lower precision (FP8/FP4 MMA), reduce redundant FLOPs, or keep MMA pipeline fed with async copy.';
  } else if (topStall?.reason === 'barrier') {
    verdict = 'NCU_BARRIER_STALL';
    action = 'Reduce __syncthreads() frequency, balance work across warps, or overlap producer/consumer warps with asynchronous barriers.';
  } else if (topStall?.reason === 'long_scoreboard') {
    verdict = 'NCU_LATENCY_LONG_SCOREBOARD';
    action = 'Latency-bound on global/L2 loads: add cp.async/TMA software pipelining, prefetch next K-tile, or raise active warps per SM.';
  } else if (occ != null && occ < 30 && (sm == null || sm < 40) && (dram == null || dram < 40)) {
    verdict = 'NCU_LOW_UTIL_OCCUPANCY';
    action = 'Low SM & DRAM utilization with low achieved occupancy; check grid size (wave quantization), register cap (__launch_bounds__), or dynamic smem footprint.';
  } else if (sm == null && dram == null) {
    verdict = 'NCU_SCHEMA_INCOMPLETE';
    action = 'Core SM/DRAM throughput columns were missing or unrecognized; re-capture with `ncu --csv --page raw` (or `--set full`) so roofline bottlenecks can be classified.';
    findings.push('Core SM/DRAM throughput metrics were missing from NCU CSV; refusing false-positive NCU_BALANCED_OK.');
  }

  return {
    ...rec,
    stalls,
    topStall,
    verdict,
    findings,
    action
  };
}

export function parseNcuCsvDetailed(csvText) {
  const rows = parseCsvRows(csvText);
  // Skip ncu preamble lines (`==PROF== ...`) until header row
  const hdrIdx = rows.findIndex(r =>
    r.some(c => /^kernel name$/i.test(c)) &&
    (
      r.some(c => /^metric name$/i.test(c)) ||
      r.some(c => /gpu__time_duration|sm__throughput|dram(?:__|_)?throughput|hbm__throughput|sm__pipe_tensor|block size|grid size|^id$/i.test(c))
    )
  );
  if (hdrIdx < 0) {
    throw new Error('Unrecognized Nsight Compute CSV format (expected "Kernel Name" + "Metric Name" or raw metric columns).');
  }

  const hdr = rows[hdrIdx];
  const colIdx = (re) => hdr.findIndex(c => re.test(c));
  const kCol = colIdx(/^kernel name$/i);
  const idCol = colIdx(/^id$/i);
  const blkCol = colIdx(/^block size$/i);
  const grdCol = colIdx(/^grid size$/i);
  const mNameCol = colIdx(/^metric name$/i);
  const mUnitCol = colIdx(/^metric unit$/i);
  const mValCol = colIdx(/^metric value$/i);

  const byKey = new Map();
  const smemTrack = new WeakMap(); // { alloc: number|null, parts: number }
  const matchedFieldsSet = new Set();
  const unrecognizedMetricsSet = new Set();

  const applyMetric = (rec, spec, val, unit) => {
    matchedFieldsSet.add(spec.key);
    if (spec.isDuration) {
      rec.durationUs = durationToUs(val, unit);
    } else if (spec.isBytes) {
      const bytes = bytesFromUnit(val, unit);
      let tr = smemTrack.get(rec);
      if (!tr) { tr = { alloc: null, parts: 0 }; smemTrack.set(rec, tr); }
      if (spec.additive) tr.parts += bytes;
      else tr.alloc = bytes;
      rec.sharedMemBytes = tr.alloc != null ? tr.alloc : tr.parts;
    } else if (spec.key === 'smemBankConflicts') {
      rec[spec.key] += val;
    } else {
      rec[spec.key] = val;
    }
  };
  const isLongFormat = mNameCol >= 0 && mValCol >= 0;

  if (isLongFormat) {
    for (let i = hdrIdx + 1; i < rows.length; i++) {
      const r = rows[i];
      const kName = r[kCol];
      if (!kName) continue;
      const id = idCol >= 0 ? r[idCol] : String(i);
      const mapKey = `${id}::${kName}`;
      if (!byKey.has(mapKey)) {
        const rec = emptyRec(kName, id);
        if (blkCol >= 0 && r[blkCol]) rec.blockSize = r[blkCol];
        if (grdCol >= 0 && r[grdCol]) rec.gridSize = r[grdCol];
        byKey.set(mapKey, rec);
      }
      const rec = byKey.get(mapKey);
      const rawMetricName = String(r[mNameCol] || '').trim();
      const spec = matchMetric(rawMetricName);
      if (!spec) {
        if (rawMetricName && !NCU_META_COL_RE.test(rawMetricName)) {
          unrecognizedMetricsSet.add(rawMetricName);
        }
        continue;
      }
      const val = toNum(r[mValCol]);
      if (val == null) continue;
      const unit = mUnitCol >= 0 ? r[mUnitCol] : '';
      applyMetric(rec, spec, val, unit);
    }
  } else {
    // Wide / raw format (optional units row immediately after header)
    let startRow = hdrIdx + 1;
    let unitsRow = [];
    if (startRow < rows.length && rows[startRow][kCol] === '') {
      unitsRow = rows[startRow];
      startRow++;
    }
    const metricCols = [];
    for (let c = 0; c < hdr.length; c++) {
      const colName = String(hdr[c] || '').trim();
      const spec = matchMetric(colName);
      if (spec) metricCols.push({ c, spec, unit: unitsRow[c] || '' });
      else if (colName && !NCU_META_COL_RE.test(colName)) {
        unrecognizedMetricsSet.add(colName);
      }
    }
    for (let i = startRow; i < rows.length; i++) {
      const r = rows[i];
      const kName = r[kCol];
      if (!kName) continue;
      const id = idCol >= 0 ? r[idCol] : String(i - startRow);
      const rec = emptyRec(kName, id);
      if (blkCol >= 0 && r[blkCol]) rec.blockSize = r[blkCol];
      if (grdCol >= 0 && r[grdCol]) rec.gridSize = r[grdCol];
      for (const { c, spec, unit } of metricCols) {
        const val = toNum(r[c]);
        if (val == null) continue;
        applyMetric(rec, spec, val, unit);
      }
      byKey.set(`${id}::${kName}`, rec);
    }
  }

  const kernels = [...byKey.values()]
    .map(classifyNcuKernel)
    .sort((a, b) => (b.durationUs || 0) - (a.durationUs || 0));

  const missingCoreFields = [];
  const warnings = [];
  let status = 'ok';
  const unrecognizedSample = [...unrecognizedMetricsSet].slice(0, 8);

  if (kernels.length === 0) {
    status = 'mismatch';
    missingCoreFields.push('durationUs', 'smThroughputPct', 'dramThroughputPct');
    warnings.push('NCU CSV header matched, but zero kernel rows were parsed; re-capture with `ncu --csv --page raw`.');
  } else {
    const anySm = kernels.some(k => k.smThroughputPct != null);
    const anyDram = kernels.some(k => k.dramThroughputPct != null);
    const anyDur = kernels.some(k => k.durationUs != null);
    if (!anySm && !anyDram) {
      missingCoreFields.push('smThroughputPct', 'dramThroughputPct');
      if (!anyDur) {
        missingCoreFields.push('durationUs');
        status = 'mismatch';
      } else {
        status = 'partial';
      }
      warnings.push('Core NCU throughput metrics (smThroughputPct, dramThroughputPct) were missing across all kernels; re-capture with `ncu --csv --page raw` (verdict set to NCU_SCHEMA_INCOMPLETE instead of NCU_BALANCED_OK).');
      if (unrecognizedSample.length > 0) {
        warnings.push(`Unrecognized NCU metric names (${unrecognizedMetricsSet.size} total): ${unrecognizedSample.join(', ')}`);
      }
    }
  }

  const schemaHealth = {
    status,
    profiler: 'ncu',
    matchedFields: [...matchedFieldsSet],
    missingCoreFields,
    warnings
  };

  return { kernels, schemaHealth };
}

export function parseNcuCsv(csvText) {
  return parseNcuCsvDetailed(csvText).kernels;
}

export function fusePtxAndNcu(ptxKernels = [], ncuKernels = []) {
  const byShort = new Map();
  for (const pk of ptxKernels) {
    const base = (pk.shortName || pk.kernelName || '').replace(/<.*>$/, '');
    if (!byShort.has(base)) byShort.set(base, pk);
    byShort.set(pk.kernelName, pk);
  }
  return ncuKernels.map(nk => {
    const base = (nk.shortName || nk.kernelName || '').replace(/<.*>$/, '');
    const matched = byShort.get(nk.kernelName) || byShort.get(base) || null;
    if (!matched) return nk;
    return {
      ...nk,
      staticPtx: {
        kernelProfile: matched.kernelProfile,
        registers: matched.registers,
        spillStores: matched.spillStores,
        spillLoads: matched.spillLoads,
        limitingFactor: matched.limitingFactor,
        compute: matched.compute,
        memory: matched.memory,
        syncControl: matched.syncControl
      }
    };
  });
}

export function analyzeNcuCsvFile({ csvPath, ptxKernels = [] }) {
  const csvText = fs.readFileSync(csvPath, 'utf8');
  const { kernels: parsed, schemaHealth } = parseNcuCsvDetailed(csvText);
  const kernels = ptxKernels.length > 0 ? fusePtxAndNcu(ptxKernels, parsed) : parsed;
  const totalDurationUs = +kernels.reduce((acc, k) => acc + (k.durationUs || 0), 0).toFixed(2);
  return {
    ok: true,
    profiler: 'ncu',
    totalDurationUs,
    kernels,
    schemaHealth
  };
}
