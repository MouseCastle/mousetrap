/**
 * mousetrap · Nsight Compute (`ncu --csv`) Zero-Dependency Adapter (IR v0.3)
 * Parses both long-format (`ncu --csv`) and raw wide-format (`ncu --csv --page raw`) CSV exports
 * and normalizes hardware counters (SM/Tensor/DRAM throughput, L1/L2 hit, global coalescing
 * sectors/request, smem bank conflicts, achieved occupancy, and warp stall reasons) into
 * mechanical GPU bottleneck verdicts, with optional PTX static-fact fusion.
 */
import fs from 'node:fs';
import { demangleCudaSymbolShort, evaluateLaunchGeometry } from './cuda.mjs';

function parseDim3Total(raw) {
  if (raw == null) return null;
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) return Math.floor(raw);
  const s = String(raw).trim();
  if (!s) return null;
  const nums = (s.match(/\d+/g) || []).map(Number).filter(n => Number.isFinite(n) && n > 0);
  if (nums.length === 0) return null;
  return nums.reduce((a, b) => a * b, 1);
}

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
  if (val == null) return null;
  const u = String(unit || '').trim().toLowerCase();
  if (!u || /^(?:b|byte|bytes)(?:\/.*)?$/.test(u)) return Math.round(val);
  if (/^(?:g|gi)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024 * 1024 * 1024);
  if (/^(?:m|mi)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024 * 1024);
  if (/^(?:k|ki)b(?:yte)?s?(?:\/.*)?$/.test(u)) return Math.round(val * 1024);
  return null; // unrecognized non-byte unit -> do not fabricate byte counts
}

/**
 * Normalize SI-scaled NCU count/sector metrics (e.g. NCU 2025.2 `raw` CSV emits
 * `derived__memory_l2_theoretical_sectors_global_excessive` scaled by 1e-6 with unit `"Mbyte"`
 * while `memory_l2_theoretical_sectors_global` uses `"sectors"`).
 */
function scaleCountFromSiUnit(val, unit = '') {
  if (val == null) return null;
  const u = String(unit || '').trim().toLowerCase();
  if (!u || /^(?:1|sector|sectors|request|requests|inst|insts|cycle|cycles|conflict|conflicts|warp|warps|thread|threads|byte|bytes|b)$/.test(u)) {
    return val;
  }
  if (/^(?:t|tera)(?:byte|bytes|b|sector|sectors|request|requests|inst|insts)?$/.test(u)) return val * 1e12;
  if (/^(?:g|giga)(?:byte|bytes|b|sector|sectors|request|requests|inst|insts)?$/.test(u)) return val * 1e9;
  if (/^(?:m|mega)(?:byte|bytes|b|sector|sectors|request|requests|inst|insts)?$/.test(u)) return val * 1e6;
  if (/^(?:k|kilo)(?:byte|bytes|b|sector|sectors|request|requests|inst|insts)?$/.test(u)) return val * 1e3;
  return val;
}

function isPctUnit(unit = '') {
  const u = String(unit || '').trim().toLowerCase();
  if (!u) return true; // wide/raw format without units row
  return /^(?:%|pct|percent|% of peak.*|percent of peak.*)$/.test(u);
}

const METRIC_MAP = [
  { key: 'durationUs',            re: /^(?:gpu__time_duration\.sum|duration)$/i, isDuration: true },
  { key: 'smThroughputPct',       re: /^(?:sm__throughput\.avg\.pct_of_peak_sustained_elapsed|compute \(sm\) throughput)$/i, isPct: true },
  { key: 'dramThroughputPct',     re: /^(?:(?:gpu__)?dram__throughput\.avg\.pct_of_peak_sustained_elapsed|gpu__dram_throughput\.avg\.pct_of_peak_sustained_elapsed|(?:gpu__)?hbm__throughput\.avg\.pct_of_peak_sustained_elapsed|dram throughput|hbm throughput)$/i, isPct: true, explicitDram: true },
  { key: 'dramThroughputPct',     re: /^memory throughput$/i, isPct: true, genericMemory: true },
  { key: 'tensorPipePct',         re: /^(?:sm__pipe_tensor_cycles_active(?:_v\d+)?\.avg\.pct_of_peak_sustained_active|tensor(?: core)? throughput)$/i, isPct: true, tensorPrimary: true },
  { key: 'tensorPipePct',         re: /^(?:sm__pipe_tensor_op_(?:hmma|imma|dmma|qmma).*pct_of_peak_sustained_active|sm__inst_executed_pipe_tensor.*pct_of_peak.*|sm__inst_executed_pipe_tensor\.avg\.pct_of_peak.*)$/i, isPct: true, tensorSub: true },
  { key: 'l1HitPct',              re: /^(?:l1tex__t_sector_hit_rate\.pct|l1\/tex hit rate)$/i, isPct: true },
  { key: 'l2HitPct',              re: /^(?:lts__t_sector_hit_rate\.pct|l2 hit rate)$/i, isPct: true },
  { key: 'globalLdSectorsPerReq', re: /^l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld\.ratio$/i },
  { key: 'globalStSectorsPerReq', re: /^l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st\.ratio$/i },
  { key: 'globalLdSectorsSum',    re: /^l1tex__t_sectors_pipe_lsu_mem_global_op_ld\.sum$/i, isSiCount: true },
  { key: 'globalLdRequestsSum',   re: /^l1tex__t_requests_pipe_lsu_mem_global_op_ld\.sum$/i, isSiCount: true },
  { key: 'globalStSectorsSum',    re: /^l1tex__t_sectors_pipe_lsu_mem_global_op_st\.sum$/i, isSiCount: true },
  { key: 'globalStRequestsSum',   re: /^l1tex__t_requests_pipe_lsu_mem_global_op_st\.sum$/i, isSiCount: true },
  { key: 'excessiveGlobalSectors', re: /^(?:derived__memory_l2_theoretical_sectors_global_excessive|memory_l2_theoretical_sectors_global_excessive|l2 theoretical sectors global excessive)$/i, isSiCount: true },
  { key: 'idealGlobalSectors',    re: /^(?:derived__memory_l2_theoretical_sectors_global_ideal|memory_l2_theoretical_sectors_global_ideal|l2 theoretical sectors global ideal)$/i, isSiCount: true },
  { key: 'totalGlobalSectors',    re: /^(?:memory_l2_theoretical_sectors_global|derived__memory_l2_theoretical_sectors_global|l2 theoretical sectors global)$/i, isSiCount: true },
  { key: 'l1GlobalLdBytes',       re: /^l1tex__t_bytes_pipe_lsu_mem_global_op_ld\.sum$/i, isBytes: true },
  { key: 'dramBytesRead',         re: /^dram__bytes_read\.sum$/i, isBytes: true },
  { key: 'smemBankConflictsTotal', re: /^l1tex__data_bank_conflicts_pipe_lsu_mem_shared\.sum$/i, isSiCount: true },
  { key: 'smemBankConflictsPart',  re: /^l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_(?:ld|st)\.sum$/i, isSiCount: true },
  { key: 'achievedOccupancyPct',  re: /^(?:sm__warps_active\.avg\.pct_of_peak_sustained_active|achieved occupancy)$/i, isPct: true },
  { key: 'theoreticalOccupancyPct', re: /^(?:sm__maximum_warps_per_active_cycle_pct|theoretical occupancy)$/i, isPct: true },
  { key: 'occupancyLimitWarps',   re: /^launch__occupancy_limit_warps$/i },
  { key: 'registersPerThread',    re: /^(?:launch__registers_per_thread|registers per thread)$/i },
  { key: 'dynamicSmemBytes',      re: /^(?:dynamic shared memory per block|launch__shared_mem_per_block_dynamic)$/i, isBytes: true, additiveSmem: true },
  { key: 'staticSmemBytes',       re: /^(?:static shared memory per block|launch__shared_mem_per_block_static)$/i, isBytes: true, additiveSmem: true },
  { key: 'sharedMemBytes',        re: /^launch__shared_mem_per_block(?:_allocated)?$/i, isBytes: true },
  { key: 'blockSizeMetric',       re: /^launch__block_size$/i },
  { key: 'gridSizeMetric',        re: /^launch__grid_size$/i },
  { key: 'numSms',                re: /^(?:device__attribute_multiprocessor_count|multiprocessor count)$/i },
  { key: 'stallLongScoreboard',   re: /^smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active\.ratio$/i },
  { key: 'stallShortScoreboard',  re: /^smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active\.ratio$/i },
  { key: 'stallBarrier',          re: /^smsp__average_warps_issue_stalled_barrier_per_issue_active\.ratio$/i },
  { key: 'stallMathPipe',         re: /^smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active\.ratio$/i },
  { key: 'stallWait',             re: /^smsp__average_warps_issue_stalled_wait_per_issue_active\.ratio$/i },
  { key: 'stallNotSelected',      re: /^smsp__average_warps_issue_stalled_not_selected_per_issue_active\.ratio$/i },
  { key: 'stallLgThrottle',       re: /^smsp__average_warps_issue_stalled_lg_throttle_per_issue_active\.ratio$/i },
  { key: 'activeThreadsPerWarp',  re: /^(?:smsp__thread_inst_executed_per_inst_executed\.ratio|thread instructions executed per instruction executed)$/i },
  { key: 'atomicSectors',         re: /^(?:lts__t_sectors_op_atom\.sum|l1tex__t_set_conflicts_pipe_lsu_mem_global_op_atom\.sum|atomic sectors)$/i, isSiCount: true }
];

const NCU_META_COL_RE = /^(?:id|process id|process name|host name|kernel name|context|stream|block size|grid size|device|cc|section name|rule name|rule type|rule description|estimated speedup type|estimated speedup|metric name|metric unit|metric value)$/i;

function isNcuSourceFileMetaRow(r) {
  return Array.isArray(r) && r.length >= 2 && /^(?:file name|file path|source file)$/i.test(r[0]) && Boolean(r[1]) &&
    !r.some(c => /^(?:line|line no|source line|line number|#)$/i.test(c));
}

function isNcuSourcePreambleMetaRow(r) {
  return Array.isArray(r) && r.length >= 2 && /^(?:function name|kernel name)$/i.test(r[0]) &&
    !r.some(c => /^metric name$/i.test(c)) && Boolean(r[1]);
}

function isNcuSourceTableHeaderRow(r) {
  return (
    Array.isArray(r) &&
    r.some(c => /^(?:line|line no|source line|line number|#)$/i.test(c)) &&
    (
      r.some(c => /^(?:source file|file name|file path|file)$/i.test(c)) ||
      r.some(c => /^(?:source|code|instruction|address|sass|source line text)$/i.test(c)) ||
      r.some(c => /sector/i.test(c))
    )
  );
}

function isNcuSourceHeaderRow(r) {
  return isNcuSourceFileMetaRow(r) || (
    Array.isArray(r) &&
    r.some(c => /^(?:source file|file name|file path|file)$/i.test(c)) &&
    r.some(c => /^(?:line|line no|source line|line number|#)$/i.test(c))
  );
}

function matchMetric(name) {
  const clean = String(name || '').trim();
  for (const m of METRIC_MAP) {
    if (m.re.test(clean)) return m;
  }
  return null;
}

function extractShortKernelName(kernelName) {
  const raw = String(kernelName || '').trim();
  if (!raw) return '';
  if (/^_Z/.test(raw)) return demangleCudaSymbolShort(raw);
  const beforeArgs = raw.split('(')[0].replace(/^(?:void|__global__\s+void)\s+/, '').trim();
  // Strip template args while preserving namespace leaf if needed
  const noTpl = beforeArgs.replace(/<[^>]*>/g, '').trim();
  const leaf = noTpl.includes('::') ? noTpl.split('::').pop().trim() : noTpl;
  return leaf || beforeArgs;
}

function normalizeKernelSignature(name) {
  let s = String(name || '').trim();
  if (!s) return '';
  s = s.replace(/^(?:__global__\s+)?(?:void|int|float|double|bool)\s+/, '');
  s = s.replace(/\s+/g, ' ');
  s = s.replace(/\s*([<>(),*&:])\s*/g, '$1');
  return s;
}

function normalizeArchCompat(raw) {
  if (!raw) return null;
  const s = String(raw).trim().toLowerCase();
  const mSm = s.match(/(?:sm_|compute_)(\d+)/);
  if (mSm) return `sm_${mSm[1]}`;
  const mCc = s.match(/^(\d+)\.(\d+)$/);
  if (mCc) return `sm_${mCc[1]}${mCc[2]}`;
  return null;
}

function emptyRec(kernelName, id) {
  return {
    id,
    kernelName,
    shortName: extractShortKernelName(kernelName),
    device: null,
    context: null,
    stream: null,
    cc: null,
    blockSize: null,
    gridSize: null,
    durationUs: null,
    smThroughputPct: null,
    dramThroughputPct: null,
    tensorPipePct: null,
    l1HitPct: null,
    l2HitPct: null,
    globalLdSectorsPerReq: null,
    globalStSectorsPerReq: null,
    globalLdSectorsSum: null,
    globalLdRequestsSum: null,
    globalStSectorsSum: null,
    globalStRequestsSum: null,
    excessiveGlobalSectors: null,
    idealGlobalSectors: null,
    totalGlobalSectors: null,
    excessiveSectorsPct: null,
    l1GlobalLdBytes: null,
    dramBytesRead: null,
    smemBankConflicts: 0,
    achievedOccupancyPct: null,
    theoreticalOccupancyPct: null,
    occupancyLimitWarps: null,
    registersPerThread: null,
    staticSmemBytes: 0,
    dynamicSmemBytes: 0,
    sharedMemBytes: 0,
    blockSizeMetric: null,
    gridSizeMetric: null,
    numSms: null,
    stallLongScoreboard: null,
    stallShortScoreboard: null,
    stallBarrier: null,
    stallMathPipe: null,
    stallWait: null,
    stallNotSelected: null,
    stallLgThrottle: null,
    activeThreadsPerWarp: null,
    atomicSectors: 0
  };
}

/**
 * Compute ideal L1 sectors/request ONLY for packed, aligned, disjoint contiguous spans:
 *   ceil(activeLanes * accessBytes / 32)
 * Returns null if width is unknown/mixed or access pattern is not packed contiguous.
 */
export function computeIdealSectorsPerReq({ accessBytes, activeLanes = 32, pattern = 'contiguous' } = {}) {
  if (accessBytes == null || !Number.isFinite(Number(accessBytes)) || Number(accessBytes) <= 0) return null;
  const lanes = Number.isFinite(Number(activeLanes)) && Number(activeLanes) > 0
    ? Math.min(32, Math.max(1, Number(activeLanes)))
    : 32;
  if (pattern === 'broadcast') {
    return Math.max(1, Math.ceil(Number(accessBytes) / 32));
  }
  if (pattern !== 'contiguous') return null;
  return Math.max(1, Math.ceil((lanes * Number(accessBytes)) / 32));
}

function resolveUniformAccessBytes(explicitBytes, ptxWidths) {
  if (explicitBytes != null && Number.isFinite(Number(explicitBytes)) && Number(explicitBytes) > 0) {
    return { widthBytes: Number(explicitBytes), status: 'known-uniform', widths: [Number(explicitBytes)] };
  }
  if (Array.isArray(ptxWidths) && ptxWidths.length === 1) {
    return { widthBytes: ptxWidths[0], status: 'known-uniform', widths: ptxWidths };
  }
  if (Array.isArray(ptxWidths) && ptxWidths.length > 1) {
    return { widthBytes: null, status: 'mixed', widths: ptxWidths };
  }
  return { widthBytes: null, status: 'unknown', widths: [] };
}

export function classifyNcuKernel(rec, opts = {}) {
  const stalls = {
    long_scoreboard: rec.stallLongScoreboard,
    short_scoreboard: rec.stallShortScoreboard,
    barrier: rec.stallBarrier,
    math_pipe_throttle: rec.stallMathPipe,
    wait: rec.stallWait,
    not_selected: rec.stallNotSelected,
    lg_throttle: rec.stallLgThrottle
  };
  const stallEntries = Object.entries(stalls)
    .filter(([, v]) => v != null && v > 0)
    .sort((a, b) => b[1] - a[1]);
  const topStall = stallEntries[0] ? { reason: stallEntries[0][0], value: stallEntries[0][1] } : null;

  const sm = rec.smThroughputPct;
  const dram = rec.dramThroughputPct;
  const tc = rec.tensorPipePct;
  const sec = rec.globalLdSectorsPerReq;
  const stSec = rec.globalStSectorsPerReq;
  const banks = rec.smemBankConflicts || 0;
  const occ = rec.achievedOccupancyPct;

  const uncertainty = Array.isArray(rec.uncertainty) ? [...rec.uncertainty] : [];
  if (rec.durationUs != null) {
    uncertainty.push('NCU durationUs reflects isolated kernel replay under profiler instrumentation; do not use it as the production application wall-time baseline.');
  }

  // Derive L2 excessive sector percentage from measured hardware counters (preferred over L1 sectors/req guesses)
  let totalGlobalSectors = rec.totalGlobalSectors;
  let excessiveGlobalSectors = rec.excessiveGlobalSectors;
  let excessiveSource = null;

  if (totalGlobalSectors != null && totalGlobalSectors > 0) {
    if (excessiveGlobalSectors != null) {
      excessiveSource = 'l2-excessive-counter';
    } else if (rec.idealGlobalSectors != null && rec.idealGlobalSectors >= 0) {
      excessiveGlobalSectors = Math.max(0, totalGlobalSectors - rec.idealGlobalSectors);
      excessiveSource = 'l2-actual-vs-ideal';
    }
  }
  // Fallback to matched `--page source` measured excessive sectors when kernel-level counter is absent
  if (excessiveSource == null && Array.isArray(rec.uncoalescedLines) && rec.uncoalescedLines.length > 0) {
    const srcTot = rec.uncoalescedLines.reduce((a, l) => a + (Number(l.sectors) || 0), 0);
    const srcExc = rec.uncoalescedLines.reduce((a, l) => a + (Number(l.excessiveSectors) || 0), 0);
    if (srcTot > 0 && srcExc > 0) {
      totalGlobalSectors = srcTot;
      excessiveGlobalSectors = srcExc;
      excessiveSource = 'ncu-source-page';
    }
  }

  const excessiveSectorsPct = (
    totalGlobalSectors != null &&
    totalGlobalSectors > 0 &&
    excessiveGlobalSectors != null
  )
    ? +((excessiveGlobalSectors / totalGlobalSectors) * 100).toFixed(1)
    : rec.excessiveSectorsPct ?? null;

  // Physics-based L1 sectors/request evaluation:
  // NEVER infer instruction width from kernel name or tensor dtype.
  const activeLanes = opts.activeLanes ?? rec.activeThreadsPerWarp ?? 32;
  const ldWidthInfo = resolveUniformAccessBytes(
    opts.ldAccessBytes ?? opts.accessBytes ?? null,
    rec.staticPtx?.memory?.ldGlobalAccessBytes
  );
  const stWidthInfo = resolveUniformAccessBytes(
    opts.stAccessBytes ?? opts.accessBytes ?? null,
    rec.staticPtx?.memory?.stGlobalAccessBytes
  );
  const ldIdeal = ldWidthInfo.widthBytes != null
    ? computeIdealSectorsPerReq({ accessBytes: ldWidthInfo.widthBytes, activeLanes, pattern: opts.ldPattern || opts.accessPattern || 'contiguous' })
    : null;
  const stIdeal = stWidthInfo.widthBytes != null
    ? computeIdealSectorsPerReq({ accessBytes: stWidthInfo.widthBytes, activeLanes, pattern: opts.stPattern || opts.accessPattern || 'contiguous' })
    : null;

  const hasMeasuredL2Counter = excessiveSectorsPct != null;
  const uncoalescedByExcessive = hasMeasuredL2Counter && excessiveSectorsPct >= 25;
  const l2CounterConfirmsClean = hasMeasuredL2Counter && excessiveSectorsPct < 20;

  // Evaluate L1 load/store sectors per request honestly:
  //   - If measured L2 counter exists and confirms clean (<20% excessive), do not false-flag L1 sectors/req.
  //   - If uniform instruction width is known: compare against ceil(activeLanes * widthBytes / 32).
  //   - If width is unknown or mixed: > 16 sectors/req exceeds even 128-bit full-warp packed contiguous ideal (16);
  //     values in (4, 16] can be ideal for aligned 64-bit (8) or 128-bit (16) or mixed-width accesses -> emit uncertainty!
  let uncoalescedByLd = false;
  let uncoalescedBySt = false;
  let coalescingEvidence = hasMeasuredL2Counter ? excessiveSource : 'none';
  let coalescingStatus = 'clean';

  if (sec != null && !l2CounterConfirmsClean) {
    if (ldIdeal != null) {
      // Allow small tolerance (e.g. unaligned boundary offset) before flagging severe uncoalescing
      if (sec >= Math.max(ldIdeal * 1.5, ldIdeal + 2)) {
        uncoalescedByLd = true;
        coalescingEvidence = 'l1-uniform-width';
      }
    } else if (sec > 16.0) {
      uncoalescedByLd = true;
      coalescingEvidence = 'l1-exceeds-128b-max';
    } else if (sec > 4.0 && !hasMeasuredL2Counter) {
      coalescingStatus = 'verify-coalescing';
      const widthNote = ldWidthInfo.status === 'mixed'
        ? `mixed PTX global load widths [${ldWidthInfo.widths.join(', ')}B]`
        : 'unknown global load instruction width';
      uncertainty.push(
        `L1 global load is ${sec} sectors/req with ${widthNote} (aligned full-warp 64-bit=8, 128-bit=16 sectors/req); collect \`derived__memory_l2_theoretical_sectors_global_excessive\` (or \`ncu --page source\`) to distinguish wide vectorized traffic from uncoalesced accesses.`
      );
    }
  }

  if (stSec != null && !l2CounterConfirmsClean) {
    if (stIdeal != null) {
      if (stSec >= Math.max(stIdeal * 1.5, stIdeal + 2)) {
        uncoalescedBySt = true;
        coalescingEvidence = 'l1-uniform-width';
      }
    } else if (stSec > 16.0) {
      uncoalescedBySt = true;
      coalescingEvidence = 'l1-exceeds-128b-max';
    } else if (stSec > 4.0 && !hasMeasuredL2Counter) {
      coalescingStatus = 'verify-coalescing';
      const widthNote = stWidthInfo.status === 'mixed'
        ? `mixed PTX global store widths [${stWidthInfo.widths.join(', ')}B]`
        : 'unknown global store instruction width';
      uncertainty.push(
        `L1 global store is ${stSec} sectors/req with ${widthNote} (aligned full-warp 64-bit=8, 128-bit=16 sectors/req); collect \`derived__memory_l2_theoretical_sectors_global_excessive\` to verify store coalescing.`
      );
    }
  }

  const isUncoalesced = uncoalescedByExcessive || uncoalescedByLd || uncoalescedBySt;
  if (isUncoalesced) coalescingStatus = 'uncoalesced';

  const findings = [];
  if (isUncoalesced) {
    const parts = [];
    if (uncoalescedByLd) {
      parts.push(
        ldIdeal != null
          ? `L1 global load ${sec} sectors/req (uniform ${ldWidthInfo.widthBytes}B/lane, activeLanes=${activeLanes} -> contiguous ideal ${ldIdeal} sectors/req)`
          : `L1 global load ${sec} sectors/req (> 16 sectors/req max for packed 128-bit full-warp access)`
      );
    }
    if (uncoalescedBySt) {
      parts.push(
        stIdeal != null
          ? `L1 global store ${stSec} sectors/req (uniform ${stWidthInfo.widthBytes}B/lane, activeLanes=${activeLanes} -> contiguous ideal ${stIdeal} sectors/req)`
          : `L1 global store ${stSec} sectors/req (> 16 sectors/req max for packed 128-bit full-warp access)`
      );
    }
    if (uncoalescedByExcessive) {
      parts.push(`L2 excessive global sectors ${excessiveSectorsPct}% (${excessiveGlobalSectors}/${totalGlobalSectors} via ${excessiveSource})`);
    }
    findings.push(`Uncoalesced global memory traffic: ${parts.join('; ')}.`);
  }
  if (banks > 0 && topStall?.reason === 'short_scoreboard') {
    findings.push(`Shared-memory bank conflicts (${banks.toLocaleString()}) paired with short_scoreboard stalls (${topStall.value}); pad shared tile stride or swizzle.`);
  }
  if (dram != null && dram >= 60 && (sm == null || dram >= sm)) {
    findings.push(`High DRAM/HBM throughput (${dram}% of sustained peak vs SM ${sm ?? '?'}%); likely memory-bandwidth limited — reduce bytes moved (quantize, fuse passes, improve L2 reuse) and verify whether cache vs DRAM traffic dominates.`);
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

  const totalBlocks = parseDim3Total(rec.gridSizeMetric ?? rec.gridSize);
  const threadsPerBlock = parseDim3Total(rec.blockSizeMetric ?? rec.blockSize);
  const resolvedNumSms = rec.numSms ?? opts.numSms ?? opts.gpuPreset?.numSms ?? null;
  const archHint = opts.arch || opts.gpuPreset?.arch || normalizeArchCompat(rec.cc) || rec.staticPtx?.arch || 'sm_86';
  const isHotKernel = (opts.totalDurationUs > 0 && rec.durationUs != null)
    ? ((rec.durationUs / opts.totalDurationUs) >= 0.10)
    : true;
  let launchGeometry = null;
  if (isHotKernel && (totalBlocks != null || rec.dynamicSmemBytes > 0 || rec.sharedMemBytes > 0)) {
    launchGeometry = evaluateLaunchGeometry({
      kernelName: rec.shortName || rec.kernelName,
      totalBlocks,
      threadsPerBlock,
      registers: rec.registersPerThread ?? rec.staticPtx?.registers ?? null,
      staticSmemBytes: rec.staticSmemBytes || 0,
      dynamicSmemBytes: rec.dynamicSmemBytes || 0,
      totalSmemBytes: rec.dynamicSmemBytes > 0 ? null : (rec.sharedMemBytes || null),
      arch: archHint,
      numSms: resolvedNumSms,
      occupancyLimitWarps: rec.occupancyLimitWarps,
      theoreticalOccupancyPct: rec.theoreticalOccupancyPct,
      achievedOccupancyPct: rec.achievedOccupancyPct
    });
    if (launchGeometry.findings.length > 0) {
      for (const f of launchGeometry.findings) findings.push(f.message);
    }
  }

  const hasWarpDivergence = rec.activeThreadsPerWarp != null && rec.activeThreadsPerWarp < 22.0;
  const hasGlobalAtomicEvidence = (rec.atomicSectors || 0) > 0 ||
    Boolean(rec.staticPtx?.ptxRisk?.globalAtomicContention) ||
    (rec.staticPtx?.syncControl?.globalAtomics || 0) > 0;
  const isAtomicContention = hasGlobalAtomicEvidence && (
    topStall?.reason === 'lg_throttle' ||
    (rec.stallLgThrottle != null && rec.stallLgThrottle >= 2.0) ||
    (rec.atomicSectors || 0) >= 10000
  );

  if (hasWarpDivergence) {
    const effPct = +((rec.activeThreadsPerWarp / 32) * 100).toFixed(1);
    findings.push(`Runtime warp divergence: active threads/warp = ${rec.activeThreadsPerWarp}/32 (${effPct}% lane efficiency < 69%); compact/sort work items or replace data-dependent in-loop branches with predication.`);
  }
  if (isAtomicContention) {
    findings.push(`Global atomic contention (atomicSectors=${(rec.atomicSectors || 0).toLocaleString()}, lg_throttle=${rec.stallLgThrottle ?? 'n/a'}); aggregate per-warp via __shfl_down_sync or shared memory before issuing 1 global atomic per warp.`);
  }

  let verdict = 'NCU_BALANCED_OK';
  let action = 'Inspect next hotter kernel on the critical path.';
  if (isUncoalesced) {
    verdict = 'NCU_UNCOALESCED_GLOBAL';
    action = 'Reorganize global memory layout/indexing so consecutive active lanes access contiguous 32B/128B sectors (verify alignment and avoid strided gathers/scatters).';
  } else if (banks > 0 && topStall?.reason === 'short_scoreboard') {
    verdict = 'NCU_SMEM_BANK_CONFLICT';
    action = 'Apply XOR shared-memory swizzle or +1/+4 element stride padding on shared tiles to eliminate bank conflicts.';
  } else if (hasWarpDivergence) {
    verdict = 'NCU_RUNTIME_WARP_DIVERGENCE';
    action = 'Sort/compact active work items by branch outcome or replace data-dependent branches with branchless predication so warp lane efficiency approaches 32/32.';
  } else if (isAtomicContention) {
    verdict = 'NCU_GLOBAL_ATOMIC_CONTENTION';
    action = 'Aggregate per-warp via __shfl_down_sync or per-block shared-memory histogram before issuing 1 global atomic per warp/block.';
  } else if (dram != null && dram >= 60 && (sm == null || dram >= sm)) {
    verdict = 'NCU_DRAM_BW_BOUND';
    action = 'HBM memory-bandwidth bound: cut DRAM traffic via kernel fusion, weight/KV quantization, or larger tile reuse in L2/shared memory.';
  } else if ((tc != null && tc >= 55) || (sm != null && sm >= 65 && topStall?.reason === 'math_pipe_throttle')) {
    verdict = 'NCU_TENSOR_COMPUTE_BOUND';
    action = 'Compute/Tensor pipe saturated: move to lower precision (FP8/FP4 MMA), reduce redundant FLOPs, or keep MMA pipeline fed with async copy.';
  } else if (sm == null && dram == null) {
    verdict = 'NCU_SCHEMA_INCOMPLETE';
    action = 'Core SM/DRAM throughput columns were missing or unrecognized; re-capture with `ncu --csv --page raw` (or `--set full`) so roofline bottlenecks can be classified.';
    findings.push('Core SM/DRAM throughput metrics were missing from NCU CSV; refusing false-positive NCU_BALANCED_OK.');
  } else if (launchGeometry?.verdict) {
    verdict = launchGeometry.verdict;
    action = launchGeometry.action;
  } else if (topStall?.reason === 'barrier') {
    verdict = 'NCU_BARRIER_STALL';
    action = 'Reduce __syncthreads() frequency, balance work across warps, or overlap producer/consumer warps with asynchronous barriers.';
  } else if (topStall?.reason === 'long_scoreboard') {
    verdict = 'NCU_LATENCY_LONG_SCOREBOARD';
    action = 'Latency-bound on global/L2 loads: add cp.async/TMA software pipelining, prefetch next K-tile, or raise active warps per SM.';
  } else if (occ != null && occ < 30 && (sm == null || sm < 40) && (dram == null || dram < 40)) {
    verdict = 'NCU_LOW_UTIL_OCCUPANCY';
    action = 'Low SM & DRAM utilization with low achieved occupancy; check grid size (wave quantization), register cap (__launch_bounds__), or dynamic smem footprint.';
  }

  return {
    ...rec,
    totalBlocks,
    threadsPerBlock,
    excessiveGlobalSectors,
    totalGlobalSectors,
    excessiveSectorsPct,
    coalescing: {
      status: coalescingStatus,
      evidence: coalescingEvidence,
      ldIdealSectorsPerReq: ldIdeal,
      stIdealSectorsPerReq: stIdeal,
      ldWidthStatus: ldWidthInfo.status,
      stWidthStatus: stWidthInfo.status
    },
    ...(launchGeometry ? { launchGeometry } : {}),
    stalls,
    topStall,
    verdict,
    findings,
    uncertainty: [...new Set(uncertainty)],
    action
  };
}

function detectNcuErrorPreamble(text) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  for (const raw of lines.slice(0, 60)) {
    const line = raw.trim();
    if (!line) continue;
    if (/^==ERROR==\b/i.test(line) || /\bERR_NVGPU[A-Z0-9_]*\b/i.test(line) || /^==WARNING==.*(?:No kernels were profiled|failed|error)/i.test(line)) {
      return line.length > 220 ? `${line.slice(0, 217)}...` : line;
    }
  }
  return null;
}

export function isNcuErrorOutput(text) {
  return Boolean(detectNcuErrorPreamble(text)) || /^==PROF==\s+(?:Connected to process|Profiling)/im.test(String(text || '').slice(0, 4096));
}

export function parseNcuCsvDetailed(csvText, opts = {}) {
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
    const errorSnippet = detectNcuErrorPreamble(csvText);
    const diagnostic = errorSnippet
      ? `Nsight Compute (--ncu-csv) reported an error instead of metric rows: ${errorSnippet}`
      : 'Unrecognized or malformed Nsight Compute CSV format (expected "Kernel Name" + "Metric Name" or raw metric columns).';
    return {
      kernels: [],
      uncertainty: [diagnostic],
      schemaHealth: {
        status: 'invalid',
        profiler: 'ncu',
        matchedFields: [],
        missingCoreFields: ['kernelName', 'durationUs', 'smThroughputPct', 'dramThroughputPct'],
        warnings: [diagnostic],
        ...(errorSnippet ? { errorSnippet } : {})
      }
    };
  }

  const hdr = rows[hdrIdx];
  const colIdx = (re) => hdr.findIndex(c => re.test(c));
  const kCol = colIdx(/^kernel name$/i);
  const idCol = colIdx(/^id$/i);
  const devCol = colIdx(/^device$/i);
  const ctxCol = colIdx(/^context$/i);
  const strCol = colIdx(/^stream$/i);
  const ccCol = colIdx(/^cc$/i);
  const blkCol = colIdx(/^block size$/i);
  const grdCol = colIdx(/^grid size$/i);
  const mNameCol = colIdx(/^metric name$/i);
  const mUnitCol = colIdx(/^metric unit$/i);
  const mValCol = colIdx(/^metric value$/i);

  const byKey = new Map();
  const smemTrack = new WeakMap(); // { alloc: number|null, parts: number }
  const dramTrack = new WeakMap(); // { explicit: number|null, generic: number|null }
  const tensorTrack = new WeakMap(); // { primary: number|null, subMax: number|null }
  const bankTrack = new WeakMap(); // { total: number|null, parts: number }
  const matchedFieldsSet = new Set();
  const unrecognizedMetricsSet = new Set();
  const unitWarnings = [];

  const applyMetric = (rec, spec, val, unit) => {
    if (spec.isPct) {
      if (!isPctUnit(unit)) {
        unitWarnings.push(`Ignored non-percentage unit \`${unit}\` for percentage metric \`${spec.key}\`.`);
        return;
      }
      matchedFieldsSet.add(spec.key);
      if (spec.key === 'dramThroughputPct') {
        let tr = dramTrack.get(rec);
        if (!tr) { tr = { explicit: null, generic: null }; dramTrack.set(rec, tr); }
        if (spec.explicitDram) tr.explicit = val;
        else tr.generic = val;
        rec.dramThroughputPct = tr.explicit != null ? tr.explicit : tr.generic;
      } else if (spec.key === 'tensorPipePct') {
        let tr = tensorTrack.get(rec);
        if (!tr) { tr = { primary: null, subMax: null }; tensorTrack.set(rec, tr); }
        if (spec.tensorPrimary) {
          tr.primary = tr.primary != null ? Math.max(tr.primary, val) : val;
        } else {
          tr.subMax = tr.subMax != null ? Math.max(tr.subMax, val) : val;
        }
        rec.tensorPipePct = tr.primary != null ? tr.primary : tr.subMax;
      } else {
        rec[spec.key] = val;
      }
      return;
    }

    matchedFieldsSet.add(spec.key);
    if (spec.isDuration) {
      rec.durationUs = durationToUs(val, unit);
    } else if (spec.isBytes) {
      const bytes = bytesFromUnit(val, unit);
      if (bytes == null) {
        unitWarnings.push(`Ignored metric \`${spec.key}\` with unrecognized byte unit \`${unit}\`.`);
        return;
      }
      if (spec.key === 'sharedMemBytes' || spec.additiveSmem) {
        let tr = smemTrack.get(rec);
        if (!tr) { tr = { alloc: null, parts: 0 }; smemTrack.set(rec, tr); }
        if (spec.additiveSmem) {
          rec[spec.key] = (rec[spec.key] || 0) + bytes;
          tr.parts += bytes;
          matchedFieldsSet.add('sharedMemBytes');
        } else {
          tr.alloc = bytes;
        }
        rec.sharedMemBytes = tr.alloc != null ? tr.alloc : tr.parts;
      } else {
        rec[spec.key] = bytes;
      }
    } else if (spec.key === 'smemBankConflictsTotal' || spec.key === 'smemBankConflictsPart') {
      const scaled = scaleCountFromSiUnit(val, unit);
      let tr = bankTrack.get(rec);
      if (!tr) { tr = { total: null, parts: 0 }; bankTrack.set(rec, tr); }
      if (spec.key === 'smemBankConflictsTotal') {
        tr.total = scaled;
      } else {
        tr.parts += scaled;
      }
      rec.smemBankConflicts = Math.round(tr.total != null ? tr.total : tr.parts);
      matchedFieldsSet.add('smemBankConflicts');
    } else if (spec.key === 'atomicSectors') {
      rec.atomicSectors += Math.round(scaleCountFromSiUnit(val, unit));
    } else if (spec.isSiCount) {
      rec[spec.key] = Math.round(scaleCountFromSiUnit(val, unit));
    } else {
      rec[spec.key] = val;
    }
  };
  const isLongFormat = mNameCol >= 0 && mValCol >= 0;

  if (isLongFormat) {
    // When `ID` column is absent, group contiguous metric rows per (device, context, stream, kernelName)
    // and open a fresh launch record whenever the same metric repeats.
    const implicitLaunchCount = new Map();
    const seenMetricsByKey = new Map();

    for (let i = hdrIdx + 1; i < rows.length; i++) {
      const r = rows[i];
      if (isNcuSourceHeaderRow(r)) break; // Stop before trailing `--page source` section
      if (r[0] && /^==PROF==/i.test(r[0])) continue;
      const kName = r[kCol];
      if (!kName) continue;
      const dev = devCol >= 0 ? (r[devCol] || '') : '';
      const ctx = ctxCol >= 0 ? (r[ctxCol] || '') : '';
      const str = strCol >= 0 ? (r[strCol] || '') : '';
      const rawMetricName = String(r[mNameCol] || '').trim();

      let id;
      let mapKey;
      if (idCol >= 0 && r[idCol] !== '') {
        id = r[idCol];
        mapKey = `${id}::${dev}::${ctx}::${str}::${kName}`;
      } else {
        const baseKey = `${dev}::${ctx}::${str}::${kName}`;
        let idx = implicitLaunchCount.get(baseKey) ?? 0;
        let candKey = `implicit#${idx}::${baseKey}`;
        const seen = seenMetricsByKey.get(candKey);
        if (seen && rawMetricName && seen.has(rawMetricName)) {
          idx += 1;
          implicitLaunchCount.set(baseKey, idx);
          candKey = `implicit#${idx}::${baseKey}`;
        } else if (!implicitLaunchCount.has(baseKey)) {
          implicitLaunchCount.set(baseKey, 0);
        }
        id = String(idx);
        mapKey = candKey;
      }

      if (!byKey.has(mapKey)) {
        const rec = emptyRec(kName, id);
        if (dev) rec.device = dev;
        if (ctx) rec.context = ctx;
        if (str) rec.stream = str;
        if (ccCol >= 0 && r[ccCol]) rec.cc = r[ccCol];
        if (blkCol >= 0 && r[blkCol]) rec.blockSize = r[blkCol];
        if (grdCol >= 0 && r[grdCol]) rec.gridSize = r[grdCol];
        byKey.set(mapKey, rec);
        seenMetricsByKey.set(mapKey, new Set());
      }
      const rec = byKey.get(mapKey);
      if (rawMetricName) seenMetricsByKey.get(mapKey).add(rawMetricName);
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
      if (isNcuSourceHeaderRow(r)) break; // Stop before trailing `--page source` section
      if (r[0] && /^==PROF==/i.test(r[0])) continue;
      const kName = r[kCol];
      if (!kName) continue;
      const dev = devCol >= 0 ? (r[devCol] || '') : '';
      const ctx = ctxCol >= 0 ? (r[ctxCol] || '') : '';
      const str = strCol >= 0 ? (r[strCol] || '') : '';
      const id = (idCol >= 0 && r[idCol] !== '') ? r[idCol] : String(i - startRow);
      const rec = emptyRec(kName, id);
      if (dev) rec.device = dev;
      if (ctx) rec.context = ctx;
      if (str) rec.stream = str;
      if (ccCol >= 0 && r[ccCol]) rec.cc = r[ccCol];
      if (blkCol >= 0 && r[blkCol]) rec.blockSize = r[blkCol];
      if (grdCol >= 0 && r[grdCol]) rec.gridSize = r[grdCol];
      for (const { c, spec, unit } of metricCols) {
        const val = toNum(r[c]);
        if (val == null) continue;
        applyMetric(rec, spec, val, unit);
      }
      // Include row index suffix if duplicate (id, dev, ctx, str, kName) row appears so launches are never silently overwritten
      let mapKey = `${id}::${dev}::${ctx}::${str}::${kName}`;
      if (byKey.has(mapKey)) mapKey = `${mapKey}::row${i}`;
      byKey.set(mapKey, rec);
    }
  }

  const rawRecs = [...byKey.values()];
  for (const r of rawRecs) {
    if (r.globalLdSectorsPerReq == null && r.globalLdSectorsSum != null && r.globalLdRequestsSum != null && r.globalLdRequestsSum > 0) {
      r.globalLdSectorsPerReq = +(r.globalLdSectorsSum / r.globalLdRequestsSum).toFixed(3);
      matchedFieldsSet.add('globalLdSectorsPerReq');
    }
    if (r.globalStSectorsPerReq == null && r.globalStSectorsSum != null && r.globalStRequestsSum != null && r.globalStRequestsSum > 0) {
      r.globalStSectorsPerReq = +(r.globalStSectorsSum / r.globalStRequestsSum).toFixed(3);
      matchedFieldsSet.add('globalStSectorsPerReq');
    }
  }
  const totalDurationUs = rawRecs.reduce((acc, r) => acc + (r.durationUs || 0), 0);
  const kernels = rawRecs
    .map(r => classifyNcuKernel(r, { ...opts, totalDurationUs }))
    .sort((a, b) => (b.durationUs || 0) - (a.durationUs || 0));

  const missingCoreFields = [];
  const warnings = [...new Set(unitWarnings)];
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

export function parseNcuCsv(csvText, opts = {}) {
  return parseNcuCsvDetailed(csvText, opts).kernels;
}

export function isNcuSourceCsv(csvText) {
  const rows = parseCsvRows(String(csvText || '').slice(0, 8192));
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (
      r.some(c => /^(?:source file|file name|file path|file)$/i.test(c)) &&
      r.some(c => /^(?:line|line no|source line|line number|#)$/i.test(c))
    ) {
      return true;
    }
    if (isNcuSourceFileMetaRow(r) || isNcuSourcePreambleMetaRow(r)) {
      for (let j = i + 1; j < Math.min(rows.length, i + 6); j++) {
        const next = rows[j];
        if (!next || next.every(c => !c) || (next[0] && /^==PROF==/i.test(next[0]))) continue;
        if (isNcuSourceFileMetaRow(next) || isNcuSourcePreambleMetaRow(next)) continue;
        if (isNcuSourceTableHeaderRow(next)) return true;
        break;
      }
    }
  }
  return false;
}

/**
 * Parse `ncu --csv --page source` exports containing per-line global load/store sectors
 * and excessive L2 global sectors, returning top uncoalesced `(file, line)` hotspots.
 * Supports legacy single-header CSVs, NCU 2025.2 two-row block format (`"File Name"`),
 * and NCU 2024.3.2 `--print-source cuda,sass` multi-row preamble format:
 *   Row 1: `"File Path","/path/to/kernel.cu"`
 *   Row 2: `"Function Name","kernel_sig(...)"`
 *   Row 3: `"Line No","Source","Address","Source",...,"L2 Theoretical Sectors Global Excessive",...`
 */
export function parseNcuSourceCsv(csvText) {
  const rows = parseCsvRows(csvText);

  const parseBlockHeader = (hdr) => {
    const colIdx = (re) => hdr.findIndex(c => re.test(c));
    const fileCol = colIdx(/^(?:source file|file name|file path|file)$/i);
    const lineCol = colIdx(/^(?:source line|line number|line no|line|#)$/i);
    const addressCol = colIdx(/^address$/i);
    // When `--print-source cuda,sass` emits duplicate "Source" columns
    // (`"Line No","Source","Address","Source",...`), prefer the CUDA Source column
    // adjacent to `"Line No"` (or preceding `"Address"`).
    let codeCol = -1;
    if (lineCol >= 0 && lineCol + 1 < hdr.length && /^(?:source|code|source line text)$/i.test(hdr[lineCol + 1])) {
      codeCol = lineCol + 1;
    } else {
      for (let c = 0; c < hdr.length; c++) {
        if (/^(?:source|code|instruction|source line text)$/i.test(hdr[c])) {
          if (addressCol >= 0 && c > addressCol && codeCol >= 0) continue;
          codeCol = c;
          if (addressCol < 0 || c < addressCol) break;
        }
      }
    }
    const kernelCol = colIdx(/^(?:kernel name|function name)$/i);
    const l2GlobalTotalCols = [];
    const otherSectorCols = [];
    const idealCols = [];
    const excessiveCols = [];
    for (let c = 0; c < hdr.length; c++) {
      const h = hdr[c];
      if (!/sector/i.test(h)) continue;
      if (/excessive/i.test(h)) {
        excessiveCols.push(c);
      } else if (/ideal/i.test(h)) {
        idealCols.push(c);
      } else if (/^l2 theoretical sectors global$/i.test(h) || /^memory_l2_theoretical_sectors_global$/i.test(h)) {
        l2GlobalTotalCols.push(c);
      } else if (/(?:global|l2|l1tex|load|store)/i.test(h) && !/\blocal\b/i.test(h)) {
        otherSectorCols.push(c);
      }
    }
    const sectorCols = l2GlobalTotalCols.length > 0 ? l2GlobalTotalCols : otherSectorCols;
    return { fileCol, lineCol, addressCol, codeCol, kernelCol, sectorCols, idealCols, excessiveCols };
  };

  let curFile = null;
  let curKernel = null;
  let curSpec = null;
  let curUnits = [];
  let curLineNo = null;
  let curLineCode = '';
  let foundAnyHeader = false;
  const matchedFields = ['sourceFile', 'line'];
  const agg = new Map(); // `${kernelName}::${file}:${line}` -> stats

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (r[0] && /^==PROF==/i.test(r[0])) continue;

    // Optional kernel/function metadata row before a source block
    if (isNcuSourcePreambleMetaRow(r)) {
      curKernel = String(r[1]).trim();
      curLineNo = null;
      curLineCode = '';
      continue;
    }

    // Block file metadata: `"File Name","/path/to/file.cu"` or `"File Path","/path/to/file.cu"`
    if (isNcuSourceFileMetaRow(r)) {
      curFile = String(r[1] || '').replace(/\\/g, '/').trim();
      curUnits = [];
      curLineNo = null;
      curLineCode = '';
      continue;
    }

    // Table header row (legacy single-row with File+Line, two-row/multi-row block header, or bare "Line No","Source")
    if (isNcuSourceTableHeaderRow(r)) {
      const spec = parseBlockHeader(r);
      const isExplicitLineSourceHdr = spec.lineCol >= 0 && spec.codeCol >= 0 && /^(?:line no|source line|line number)$/i.test(r[spec.lineCol]);
      if (spec.lineCol >= 0 && (spec.fileCol >= 0 || curFile || isExplicitLineSourceHdr)) {
        curSpec = spec;
        curUnits = [];
        curLineNo = null;
        curLineCode = '';
        foundAnyHeader = true;
        if (spec.excessiveCols.length > 0 && !matchedFields.includes('excessiveSectors')) {
          matchedFields.push('excessiveSectors');
        }
        if ((spec.sectorCols.length > 0 || spec.idealCols.length > 0) && !matchedFields.includes('sectors')) {
          matchedFields.push('sectors');
        }
        // Check optional units row immediately after header
        if (i + 1 < rows.length && rows[i + 1][spec.lineCol] === '' && rows[i + 1].some(c => /sector|byte|inst|%/i.test(c))) {
          curUnits = rows[i + 1];
          i++;
        }
        continue;
      }
    }

    if (!curSpec) continue;

    const rawFile = curSpec.fileCol >= 0
      ? String(r[curSpec.fileCol] || '').replace(/\\/g, '/').trim()
      : (curFile || '');
    const parsedLineNo = parseInt(r[curSpec.lineCol], 10);
    const hasExplicitLine = Number.isFinite(parsedLineNo) && parsedLineNo > 0;
    const rawAddr = curSpec.addressCol >= 0 ? String(r[curSpec.addressCol] || '').trim() : '';
    const hasAddress = Boolean(rawAddr) &&
      rawAddr !== '-' &&
      rawAddr !== '--' &&
      rawAddr.toLowerCase() !== 'n/a' &&
      rawAddr.toLowerCase() !== 'none';
    const isSassChildRow = !hasExplicitLine && hasAddress && curLineNo != null;

    if (!rawFile || (!hasExplicitLine && !isSassChildRow)) continue;

    let sectors = 0;
    for (const c of curSpec.sectorCols) {
      const v = toNum(r[c]);
      if (v != null) sectors += scaleCountFromSiUnit(v, curUnits[c] || '');
    }
    let excessiveSectors = 0;
    for (const c of curSpec.excessiveCols) {
      const v = toNum(r[c]);
      if (v != null) excessiveSectors += scaleCountFromSiUnit(v, curUnits[c] || '');
    }
    if (curSpec.sectorCols.length === 0 && curSpec.idealCols.length > 0) {
      let idealSectors = 0;
      for (const c of curSpec.idealCols) {
        const v = toNum(r[c]);
        if (v != null) idealSectors += scaleCountFromSiUnit(v, curUnits[c] || '');
      }
      if (idealSectors > 0 || excessiveSectors > 0) sectors = idealSectors + excessiveSectors;
    }

    const rowCode = curSpec.codeCol >= 0 ? String(r[curSpec.codeCol] || '').trim() : '';
    if (hasExplicitLine) {
      const lineChanged = parsedLineNo !== curLineNo;
      curLineNo = parsedLineNo;
      if (!hasAddress) {
        curLineCode = rowCode;
      } else if (lineChanged || !curLineCode) {
        curLineCode = rowCode;
      }
    }

    if (sectors <= 0 && excessiveSectors <= 0) continue;

    const lineNo = hasExplicitLine ? parsedLineNo : curLineNo;
    const effectiveCode = (!hasAddress && rowCode) ? rowCode : (curLineCode || rowCode);
    const kName = curSpec.kernelCol >= 0 ? (r[curSpec.kernelCol] || curKernel || null) : (curKernel || null);
    const key = `${kName || ''}::${rawFile}:${lineNo}`;
    let rec = agg.get(key);
    if (!rec) {
      rec = {
        file: rawFile,
        basename: rawFile.split('/').pop(),
        line: lineNo,
        kernelName: kName,
        directSectors: 0,
        directExcessive: 0,
        sassSectors: 0,
        sassExcessive: 0,
        hasCudaCode: false,
        code: ''
      };
      agg.set(key, rec);
    }
    if (hasAddress) {
      rec.sassSectors += sectors;
      rec.sassExcessive += excessiveSectors;
      if (!rec.code && effectiveCode) rec.code = effectiveCode;
    } else {
      rec.directSectors += sectors;
      rec.directExcessive += excessiveSectors;
      if (effectiveCode && (!rec.code || !rec.hasCudaCode)) {
        rec.code = effectiveCode;
        rec.hasCudaCode = true;
      }
    }
  }

  if (!foundAnyHeader) {
    const errorSnippet = detectNcuErrorPreamble(csvText);
    const diagnostic = errorSnippet
      ? `Nsight Compute --ncu-source-csv reported an error instead of source-page metrics: ${errorSnippet}`
      : 'Unrecognized or malformed Nsight Compute --ncu-source-csv (expected "Source File"/"File Name"/"File Path" and "Line"/"Line No"/"Source Line" columns).';
    return {
      ok: false,
      profiler: 'ncu-source',
      uncoalescedLines: [],
      sourceSchemaHealth: 'invalid',
      warnings: [diagnostic],
      uncertainty: [diagnostic],
      schemaHealth: {
        status: 'invalid',
        profiler: 'ncu-source',
        matchedFields: [],
        missingCoreFields: ['sourceFile', 'line', 'sectors'],
        warnings: [diagnostic],
        ...(errorSnippet ? { errorSnippet } : {})
      }
    };
  }

  const uncoalescedLines = [...agg.values()]
    .map(rec => {
      const useDirect = rec.directSectors > 0 || rec.directExcessive > 0;
      const rawSectors = useDirect ? rec.directSectors : rec.sassSectors;
      const rawExcessive = useDirect ? rec.directExcessive : rec.sassExcessive;
      return {
        file: rec.file,
        basename: rec.basename,
        line: rec.line,
        kernelName: rec.kernelName,
        sectors: Math.round(rawSectors),
        excessiveSectors: Math.round(rawExcessive),
        code: rec.code,
        excessivePct: rawSectors > 0 ? +((rawExcessive / rawSectors) * 100).toFixed(1) : (rawExcessive > 0 ? 100 : 0)
      };
    })
    .sort((a, b) => b.excessiveSectors - a.excessiveSectors || b.sectors - a.sectors)
    .slice(0, 16);

  const schemaHealth = {
    status: uncoalescedLines.length > 0 ? 'ok' : 'partial',
    profiler: 'ncu-source',
    matchedFields,
    missingCoreFields: uncoalescedLines.length > 0 ? [] : ['sectors'],
    warnings: uncoalescedLines.length > 0 ? [] : ['NCU --page source CSV header matched, but zero global sector line metrics were parsed.']
  };

  return {
    ok: true,
    profiler: 'ncu-source',
    uncoalescedLines,
    sourceSchemaHealth: schemaHealth.status,
    warnings: schemaHealth.warnings,
    schemaHealth
  };
}

export function analyzeNcuSourceCsvFile(sourceCsvPath) {
  if (!sourceCsvPath) return null;
  if (!fs.existsSync(sourceCsvPath)) {
    const diagnostic = `NCU --ncu-source-csv file not found: ${sourceCsvPath}`;
    return {
      ok: false,
      profiler: 'ncu-source',
      uncoalescedLines: [],
      sourceSchemaHealth: 'invalid',
      warnings: [diagnostic],
      uncertainty: [diagnostic],
      schemaHealth: {
        status: 'invalid',
        profiler: 'ncu-source',
        matchedFields: [],
        missingCoreFields: ['sourceFile', 'line', 'sectors'],
        warnings: [diagnostic]
      }
    };
  }
  return parseNcuSourceCsv(fs.readFileSync(sourceCsvPath, 'utf8'));
}

function addToBucket(map, key, val) {
  if (!key) return;
  let arr = map.get(key);
  if (!arr) { arr = []; map.set(key, arr); }
  arr.push(val);
}

function filterCompatiblePtxCandidates(candidates, nk) {
  if (candidates.length === 0) return { compatible: [], mismatched: [], nkArch: null };
  const nkArch = normalizeArchCompat(nk.cc) || normalizeArchCompat(nk.arch);
  if (!nkArch) return { compatible: candidates, mismatched: [], nkArch: null };
  const compatible = [];
  const mismatched = [];
  for (const c of candidates) {
    const pkArch = normalizeArchCompat(c.arch || c.occupancy?.arch);
    if (!pkArch || pkArch === nkArch) compatible.push(c);
    else mismatched.push(c);
  }
  return { compatible, mismatched, nkArch };
}

function summarizePtxCandidate(pk) {
  return {
    kernelName: pk.kernelName,
    shortName: pk.shortName || extractShortKernelName(pk.kernelName),
    arch: pk.arch || pk.occupancy?.arch || null,
    registers: pk.registers ?? null
  };
}

/**
 * Deterministic, order-invariant PTX + NCU join:
 *   1. Unique exact kernelName match (with strict arch/cc compatibility when both known)
 *   2. Unique normalized signature match (preserving namespaces/templates/overloads)
 *   3. Unique compatible shortName match
 * Ambiguous or arch-mismatched candidate sets NEVER fabricate static facts: the runtime NCU row
 * is preserved with `staticPtx: null`, `staticPtxJoin.status = 'ambiguous' | 'arch_mismatch'`,
 * and an explicit uncertainty note.
 */
export function fusePtxAndNcu(ptxKernels = [], ncuKernels = [], opts = {}) {
  const byExact = new Map();
  const bySig = new Map();
  const byShort = new Map();

  for (const pk of ptxKernels) {
    const exact = String(pk.kernelName || '').trim();
    const sig = normalizeKernelSignature(exact);
    const shortKey = extractShortKernelName(pk.shortName || exact);
    addToBucket(byExact, exact, pk);
    addToBucket(bySig, sig, pk);
    addToBucket(byShort, shortKey, pk);
  }

  const totalDurationUs = ncuKernels.reduce((acc, k) => acc + (k.durationUs || 0), 0);

  return ncuKernels.map(nk => {
    const exact = String(nk.kernelName || '').trim();
    const sig = normalizeKernelSignature(exact);
    const shortKey = extractShortKernelName(nk.shortName || exact);

    let matched = null;
    let matchTier = null;
    let ambiguousCandidates = [];
    let archMismatched = [];
    let mismatchNkArch = null;

    const tryTier = (bucket, tierName) => {
      if (matched || ambiguousCandidates.length > 0) return;
      const { compatible, mismatched, nkArch } = filterCompatiblePtxCandidates(bucket || [], nk);
      if (compatible.length === 1) {
        matched = compatible[0];
        matchTier = tierName;
      } else if (compatible.length > 1) {
        ambiguousCandidates = compatible;
      } else if (mismatched.length > 0 && archMismatched.length === 0) {
        archMismatched = mismatched;
        mismatchNkArch = nkArch;
      }
    };

    tryTier(byExact.get(exact), 'exact');
    tryTier(bySig.get(sig), 'signature');
    tryTier(byShort.get(shortKey), 'unique_short');

    if (ambiguousCandidates.length > 1) {
      const sortedSummaries = ambiguousCandidates
        .map(summarizePtxCandidate)
        .sort((a, b) => String(a.kernelName).localeCompare(String(b.kernelName)));
      const note = `Ambiguous PTX-to-NCU kernel join for \`${exact}\`: ${sortedSummaries.length} PTX candidates share short name \`${shortKey}\` (${sortedSummaries.map(c => c.kernelName).join(', ')}); omitted static PTX facts instead of guessing.`;
      const existingUnc = Array.isArray(nk.uncertainty) ? nk.uncertainty : [];
      return {
        ...nk,
        staticPtx: null,
        staticPtxJoin: {
          status: 'ambiguous',
          shortName: shortKey,
          reason: note,
          candidates: sortedSummaries
        },
        uncertainty: [...new Set([...existingUnc, note])]
      };
    }

    if (!matched && archMismatched.length > 0) {
      const sortedSummaries = archMismatched
        .map(summarizePtxCandidate)
        .sort((a, b) => String(a.kernelName).localeCompare(String(b.kernelName)));
      const ptxArchList = [...new Set(sortedSummaries.map(c => c.arch || 'unknown'))].join(', ');
      const note = `Refused PTX-to-NCU kernel join for \`${exact}\`: PTX target arch (${ptxArchList}) does not match NCU device arch (${mismatchNkArch}); recompile PTX for ${mismatchNkArch} instead of fusing stale static facts.`;
      const existingUnc = Array.isArray(nk.uncertainty) ? nk.uncertainty : [];
      return {
        ...nk,
        staticPtx: null,
        staticPtxJoin: {
          status: 'arch_mismatch',
          ncuArch: mismatchNkArch,
          reason: note,
          candidates: sortedSummaries
        },
        uncertainty: [...new Set([...existingUnc, note])]
      };
    }

    if (!matched) {
      return {
        ...nk,
        staticPtxJoin: {
          status: 'unmatched',
          candidates: []
        }
      };
    }

    const fused = {
      ...nk,
      staticPtxJoin: {
        status: 'matched',
        matchTier,
        matchedKernel: matched.kernelName
      },
      staticPtx: {
        kernelName: matched.kernelName,
        kernelProfile: matched.kernelProfile,
        arch: matched.arch || matched.occupancy?.arch || null,
        registers: matched.registers,
        spillStores: matched.spillStores,
        spillLoads: matched.spillLoads,
        limitingFactor: matched.limitingFactor,
        runtimeStride: matched.runtimeStride || null,
        ptxRisk: matched.ptxRisk || null,
        compute: matched.compute,
        memory: matched.memory,
        syncControl: matched.syncControl
      }
    };
    return classifyNcuKernel(fused, { ...opts, totalDurationUs });
  });
}

export function analyzeNcuCsvFile({ csvPath, ptxKernels = [], sourceCsvPath = null, gpuPreset = null, arch = null, numSms = null }) {
  const csvText = fs.readFileSync(csvPath, 'utf8');
  const hasKernelHeader = /kernel name/i.test(csvText) && (/metric name/i.test(csvText) || /gpu__time_duration|sm__throughput|dram(?:__|_)?throughput|hbm__throughput|l1tex__|block size/i.test(csvText));
  const hasInlineSourcePage = isNcuSourceCsv(csvText);

  let sourcePage = null;
  if (sourceCsvPath) {
    sourcePage = analyzeNcuSourceCsvFile(sourceCsvPath);
  } else if (hasInlineSourcePage) {
    const inlineSrc = parseNcuSourceCsv(csvText);
    sourcePage = inlineSrc.ok ? inlineSrc : null;
  }

  // Standalone `--page source` CSV without kernel summary table
  if (!hasKernelHeader && sourcePage && sourcePage.ok) {
    const top = sourcePage.uncoalescedLines[0] || null;
    const syntheticKernel = top
      ? classifyNcuKernel({
          ...emptyRec(top.kernelName || `${top.basename}:L${top.line}`, '0'),
          excessiveGlobalSectors: top.excessiveSectors,
          totalGlobalSectors: top.sectors || top.excessiveSectors,
          uncoalescedLines: sourcePage.uncoalescedLines
        })
      : null;
    return {
      ok: true,
      profiler: 'ncu',
      totalDurationUs: 0,
      kernels: syntheticKernel ? [syntheticKernel] : [],
      uncoalescedLines: sourcePage.uncoalescedLines,
      sourceSchemaHealth: sourcePage.sourceSchemaHealth || sourcePage.schemaHealth?.status || 'ok',
      schemaHealth: sourcePage.schemaHealth
    };
  }

  const { kernels: parsed, schemaHealth, uncertainty: mainUnc = [] } = parseNcuCsvDetailed(csvText, { gpuPreset, arch, numSms });
  let kernels = ptxKernels.length > 0 ? fusePtxAndNcu(ptxKernels, parsed, { gpuPreset, arch, numSms }) : parsed;
  const uncoalescedLines = sourcePage?.ok ? (sourcePage.uncoalescedLines || []) : [];
  const totalDurationUs = +kernels.reduce((acc, k) => acc + (k.durationUs || 0), 0).toFixed(2);

  if (uncoalescedLines.length > 0 && kernels.length > 0) {
    const shortCounts = new Map();
    for (const k of kernels) {
      const sk = extractShortKernelName(k.shortName || k.kernelName);
      shortCounts.set(sk, (shortCounts.get(sk) || 0) + 1);
    }

    kernels = kernels.map(k => {
      const kSig = normalizeKernelSignature(k.kernelName);
      const kShort = extractShortKernelName(k.shortName || k.kernelName);
      const uniqueShort = (shortCounts.get(kShort) || 0) === 1;

      const matchedLines = uncoalescedLines.filter(l => {
        if (!l.kernelName) return kernels.length === 1;
        if (l.kernelName === k.kernelName) return true;
        if (normalizeKernelSignature(l.kernelName) === kSig) return true;
        if (uniqueShort && extractShortKernelName(l.kernelName) === kShort) return true;
        return false;
      });

      if (matchedLines.length === 0) return k;
      // Re-classify with matched `--page source` excessive sector evidence attached
      return classifyNcuKernel({ ...k, uncoalescedLines: matchedLines }, { gpuPreset, arch, numSms, totalDurationUs });
    });
  }

  const sourceSchemaHealth = sourcePage ? (sourcePage.sourceSchemaHealth || sourcePage.schemaHealth?.status || 'ok') : null;
  const sourceWarnings = sourcePage && sourceSchemaHealth === 'invalid' ? (sourcePage.warnings || []) : [];
  const warnings = [...new Set([...(schemaHealth?.warnings || []), ...sourceWarnings])];
  const uncertainty = [...new Set([...mainUnc, ...sourceWarnings])];

  return {
    ok: schemaHealth.status !== 'invalid',
    profiler: 'ncu',
    totalDurationUs,
    kernels,
    ...(uncoalescedLines.length > 0 ? { uncoalescedLines } : {}),
    ...(sourceSchemaHealth ? { sourceSchemaHealth } : {}),
    ...(warnings.length > 0 ? { warnings } : {}),
    ...(uncertainty.length > 0 ? { uncertainty } : {}),
    schemaHealth
  };
}
