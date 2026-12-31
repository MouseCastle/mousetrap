/**
 * mousetrap · Multi-PID/TID System Harmony Trace & Structured Metrics Adapter
 *
 * Normalizes both standard Chrome Trace Event JSON (`--system-trace`) and structured
 * `mousetrap-system-metrics/1` JSON (`--system-metrics`) into a single neutral
 * `SystemHarmonyInput` structure with O(N log N) union intervals, peak CPU concurrency
 * sweep-line, cross-lane contention separation, and honest observer-bias reporting.
 *
 * Strictly zero hardcoded middleware, vendor, or framework names.
 */
import fs from 'node:fs';
import path from 'node:path';
import { mergeIntervals, totalSpan } from '../accel/chrome-trace.mjs';
import { validateSystemProfile, loadSystemProfile } from './profile.mjs';

export const SYSTEM_METRICS_SCHEMA_VERSION = 'mousetrap-system-metrics/1';

const KNOWN_COLLECTION_METHODS = new Set([
  'kernel_ebpf',
  'ftrace',
  'hw_pmu',
  'lockfree_ring',
  'etw',
  'kdebug',
  'userspace_probe',
  'unknown'
]);

function toFiniteNum(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

export function percentile(sortedArr, p) {
  if (!Array.isArray(sortedArr) || sortedArr.length === 0) return null;
  if (sortedArr.length === 1) return +sortedArr[0].toFixed(2);
  const idx = Math.min(sortedArr.length - 1, Math.max(0, Math.ceil((p / 100) * sortedArr.length) - 1));
  return +sortedArr[idx].toFixed(2);
}

export function summarizeSamples(samples) {
  if (!Array.isArray(samples) || samples.length === 0) {
    return {
      count: 0,
      meanUs: null,
      p50Us: null,
      p95Us: null,
      p99Us: null,
      maxUs: null,
      jitterRatio: null,
      p99Reliable: false
    };
  }
  const clean = samples.filter(v => typeof v === 'number' && Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
  if (clean.length === 0) {
    return {
      count: 0,
      meanUs: null,
      p50Us: null,
      p95Us: null,
      p99Us: null,
      maxUs: null,
      jitterRatio: null,
      p99Reliable: false
    };
  }
  const sum = clean.reduce((a, b) => a + b, 0);
  const meanUs = +(sum / clean.length).toFixed(2);
  const p50Us = percentile(clean, 50);
  const p95Us = percentile(clean, 95);
  const p99Us = percentile(clean, 99);
  const maxUs = +clean[clean.length - 1].toFixed(2);
  const jitterRatio = (p50Us != null && p50Us > 0 && p99Us != null) ? +(p99Us / p50Us).toFixed(2) : null;
  return {
    count: clean.length,
    meanUs,
    p50Us,
    p95Us,
    p99Us,
    maxUs,
    jitterRatio,
    p99Reliable: clean.length >= 10
  };
}

/**
 * Sweep-line peak concurrency over half-open intervals [start, end).
 * Ties at the same timestamp process end (-1) before start (+1) so adjacent intervals don't overcount.
 */
export function computePeakConcurrency(intervals) {
  if (!Array.isArray(intervals) || intervals.length === 0) return 0;
  const pts = [];
  for (let i = 0; i < intervals.length; i++) {
    const [s, e] = intervals[i];
    if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) continue;
    pts.push([s, 1], [e, -1]);
  }
  if (pts.length === 0) return 0;
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let cur = 0;
  let peak = 0;
  for (let i = 0; i < pts.length; i++) {
    cur += pts[i][1];
    if (cur > peak) peak = cur;
  }
  return peak;
}

function overlapsAnyMerged(start, end, merged) {
  if (!merged || merged.length === 0 || end <= start) return false;
  let lo = 0;
  let hi = merged.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const [ms, me] = merged[mid];
    if (me <= start) lo = mid + 1;
    else if (ms >= end) hi = mid - 1;
    else return true;
  }
  return false;
}

function extractTimedEvents(rawEvents) {
  const timed = [];
  const stacks = new Map();

  for (let i = 0; i < rawEvents.length; i++) {
    const ev = rawEvents[i];
    if (!ev || typeof ev !== 'object') continue;
    const ph = String(ev.ph || '');
    const ts = toFiniteNum(ev.ts);
    if (ts == null) continue;

    if (ph === 'X') {
      const dur = toFiniteNum(ev.dur);
      if (dur == null || dur < 0) continue;
      timed.push({
        name: String(ev.name || ''),
        cat: String(ev.cat || ''),
        pid: String(ev.pid ?? ''),
        tid: String(ev.tid ?? ''),
        start: ts,
        end: ts + dur,
        dur,
        args: (ev.args && typeof ev.args === 'object') ? ev.args : {}
      });
    } else if (ph === 'B') {
      const key = `${ev.pid ?? ''}::${ev.tid ?? ''}`;
      let st = stacks.get(key);
      if (!st) {
        st = [];
        stacks.set(key, st);
      }
      st.push({
        name: String(ev.name || ''),
        cat: String(ev.cat || ''),
        pid: String(ev.pid ?? ''),
        tid: String(ev.tid ?? ''),
        start: ts,
        args: (ev.args && typeof ev.args === 'object') ? ev.args : {}
      });
    } else if (ph === 'E') {
      const key = `${ev.pid ?? ''}::${ev.tid ?? ''}`;
      const st = stacks.get(key);
      if (!st || st.length === 0) continue;
      const evName = String(ev.name || '');
      let matchIdx = st.length - 1;
      if (evName) {
        for (let k = st.length - 1; k >= 0; k--) {
          if (st[k].name === evName) {
            matchIdx = k;
            break;
          }
        }
      }
      const begin = st.splice(matchIdx, 1)[0];
      const dur = ts - begin.start;
      if (dur < 0) continue;
      timed.push({
        name: begin.name || evName,
        cat: begin.cat || String(ev.cat || ''),
        pid: begin.pid,
        tid: begin.tid,
        start: begin.start,
        end: ts,
        dur,
        args: (ev.args && typeof ev.args === 'object') ? { ...begin.args, ...ev.args } : begin.args
      });
    }
  }
  return timed;
}

function matchTraceRule(rule, ev) {
  if (rule.pidRegex && !rule.pidRegex.test(ev.pid)) return false;
  if (rule.tidRegex && !rule.tidRegex.test(ev.tid)) return false;
  if (rule.catRegex && !rule.catRegex.test(ev.cat)) return false;
  if (rule.nameRegex && !rule.nameRegex.test(ev.name)) return false;
  if (rule.excludeCatRegex && rule.excludeCatRegex.test(ev.cat)) return false;
  if (rule.excludeNameRegex && rule.excludeNameRegex.test(ev.name)) return false;
  return true;
}

function evaluateObserverBias({ collectionMethod, totalEvents, wallUs, threadCount }) {
  const method = KNOWN_COLLECTION_METHODS.has(collectionMethod) ? collectionMethod : 'unknown';
  const wallMs = wallUs > 0 ? wallUs / 1000 : 0;
  const threads = Math.max(1, threadCount || 1);
  const eventsPerMsPerThread = wallMs > 0 ? +(totalEvents / (wallMs * threads)).toFixed(2) : 0;
  const reasons = [];
  if (method === 'userspace_probe') {
    reasons.push('Trace was collected via userspace_probe (higher probe overhead than kernel_ebpf/ftrace/lockfree_ring); tail latency and microsecond lock contention may include observer distortion.');
  }
  if (eventsPerMsPerThread > 500) {
    reasons.push(`High event density (${eventsPerMsPerThread} events/ms/thread > 500 threshold) elevates observer bias risk; prefer coarse/ring-buffered or kernel-level sampling.`);
  }
  return {
    collectionMethod: method,
    eventsPerMsPerThread,
    observerBiasRisk: reasons.length > 0 ? 'elevated' : 'low',
    warnings: reasons
  };
}

/**
 * Normalize a multi-PID/TID Chrome Trace JSON into `SystemHarmonyInput`.
 */
export function parseSystemChromeTrace(rawJson, profileInput = null) {
  const profile = profileInput
    ? (profileInput.stageMap ? profileInput : validateSystemProfile(profileInput))
    : null;
  const warnings = [];
  const uncertainty = [];

  let rawEvents = null;
  let collectionMethod = 'unknown';
  if (Array.isArray(rawJson)) {
    rawEvents = rawJson;
  } else if (rawJson && typeof rawJson === 'object' && Array.isArray(rawJson.traceEvents)) {
    rawEvents = rawJson.traceEvents;
    if (typeof rawJson.metadata?.collectionMethod === 'string') {
      collectionMethod = rawJson.metadata.collectionMethod.trim();
    } else if (typeof rawJson.collectionMethod === 'string') {
      collectionMethod = rawJson.collectionMethod.trim();
    }
  }

  if (!rawEvents) {
    warnings.push('Unrecognized system trace JSON: expected { traceEvents: [...] } or top-level JSON array [...].');
    return {
      ok: false,
      sourceKind: 'system-chrome-trace',
      profileName: profile?.name || null,
      schemaHealth: { status: 'invalid', totalEvents: 0, timedEvents: 0, matchedEvents: 0, warnings },
      wallUs: 0,
      throughputOpsPerSec: null,
      e2eSummary: summarizeSamples([]),
      peakConcurrentCpuThreads: 0,
      observerBias: evaluateObserverBias({ collectionMethod, totalEvents: 0, wallUs: 0, threadCount: 1 }),
      stages: [],
      crossLaneContention: [],
      uncertainty: [...warnings]
    };
  }

  const timedEvents = extractTimedEvents(rawEvents);
  if (rawEvents.length === 0 || timedEvents.length === 0) {
    warnings.push('System trace contains zero timed Complete (X) or Duration Pair (B/E) events.');
    return {
      ok: false,
      sourceKind: 'system-chrome-trace',
      profileName: profile?.name || null,
      schemaHealth: { status: 'invalid', totalEvents: rawEvents.length, timedEvents: 0, matchedEvents: 0, warnings },
      wallUs: 0,
      throughputOpsPerSec: null,
      e2eSummary: summarizeSamples([]),
      peakConcurrentCpuThreads: 0,
      observerBias: evaluateObserverBias({ collectionMethod, totalEvents: rawEvents.length, wallUs: 0, threadCount: 1 }),
      stages: [],
      crossLaneContention: [],
      orderingEvaluations: [],
      teardownNearMisses: [],
      uncertainty: [...warnings]
    };
  }

  const extractSeqId = (args) => {
    if (!args || typeof args !== 'object') return null;
    const raw = args.seq_id ?? args.seqId ?? args.frame_id ?? args.frameId ?? args.request_id ?? args.requestId;
    if (raw === undefined || raw === null || raw === '') return null;
    const num = Number(raw);
    return Number.isFinite(num) ? num : String(raw);
  };

  const isLifecycleTeardownArg = (args) => {
    if (!args || typeof args !== 'object') return false;
    const lc = typeof args.lifecycle === 'string' ? args.lifecycle.trim().toLowerCase() : '';
    return lc === 'teardown' || lc === 'close' || lc === 'destroy';
  };

  const stageBuckets = new Map();
  const ensureBucket = (stageId) => {
    let b = stageBuckets.get(stageId);
    if (!b) {
      const def = profile?.stageMap?.get(stageId) || null;
      b = {
        id: stageId,
        role: def?.role || stageId,
        kind: def?.kind || 'cpu',
        outputCritical: def ? def.outputCritical : true,
        dependsOn: def?.dependsOn || [],
        channelOut: def?.channelOut || null,
        serviceIntervals: [],
        serviceCalls: [],
        ipcCalls: [],
        queueWaitIntervals: [],
        lockWaitIntervals: [],
        ipcSerializeIntervals: [],
        ipcTransferIntervals: [],
        noiseIntervals: [],
        ipcCopyBytes: 0,
        memBytes: null,
        queueDepthMax: null,
        droppedItems: 0
      };
      stageBuckets.set(stageId, b);
    }
    return b;
  };

  if (profile) {
    for (const s of profile.stages) ensureBucket(s.id);
  }

  const uniqueThreads = new Set();
  const cpuActiveIntervals = [];
  const noiseIntervalsAll = [];
  const teardownEvents = [];
  const teardownByStageId = new Map();
  let minTs = Infinity;
  let maxEndTs = -Infinity;
  let matchedEvents = 0;

  const rules = profile?.compiledTraceMapping || [];

  for (let i = 0; i < timedEvents.length; i++) {
    const ev = timedEvents[i];
    if (ev.start < minTs) minTs = ev.start;
    if (ev.end > maxEndTs) maxEndTs = ev.end;
    uniqueThreads.add(`${ev.pid}::${ev.tid}`);

    let matchedRule = null;
    for (let r = 0; r < rules.length; r++) {
      if (matchTraceRule(rules[r], ev)) {
        matchedRule = rules[r];
        break;
      }
    }

    const args = ev.args || {};
    const seqId = extractSeqId(args);
    const isArgTeardown = isLifecycleTeardownArg(args);

    if (matchedRule?.subRole === 'lifecycle_teardown' || (!matchedRule && isArgTeardown)) {
      matchedEvents += 1;
      const tdStageId = matchedRule?.stageId || ev.name || 'lifecycle_teardown';
      const tdEntry = { stageId: tdStageId, start: ev.start, end: ev.end, dur: ev.dur, name: ev.name };
      teardownEvents.push(tdEntry);
      let list = teardownByStageId.get(tdStageId);
      if (!list) {
        list = [];
        teardownByStageId.set(tdStageId, list);
      }
      list.push([ev.start, ev.end]);
      continue;
    }

    if (!matchedRule) continue;
    matchedEvents += 1;

    const bucket = ensureBucket(matchedRule.stageId);
    const subRole = matchedRule.subRole;
    if (subRole === 'noise_worker') {
      bucket.outputCritical = false;
      bucket.noiseIntervals.push([ev.start, ev.end]);
      bucket.serviceIntervals.push([ev.start, ev.end]);
      bucket.serviceCalls.push({ start: ev.start, end: ev.end, dur: ev.dur, seqId });
      noiseIntervalsAll.push([ev.start, ev.end]);
      cpuActiveIntervals.push([ev.start, ev.end]);
    } else if (subRole === 'service') {
      bucket.serviceIntervals.push([ev.start, ev.end]);
      bucket.serviceCalls.push({ start: ev.start, end: ev.end, dur: ev.dur, seqId });
      if (bucket.kind === 'cpu') cpuActiveIntervals.push([ev.start, ev.end]);
      if (bucket.outputCritical === false) {
        bucket.noiseIntervals.push([ev.start, ev.end]);
        noiseIntervalsAll.push([ev.start, ev.end]);
      }
    } else if (subRole === 'queue_wait') {
      bucket.queueWaitIntervals.push([ev.start, ev.end]);
    } else if (subRole === 'lock_wait') {
      bucket.lockWaitIntervals.push([ev.start, ev.end]);
    } else if (subRole === 'ipc_serialize') {
      bucket.ipcSerializeIntervals.push([ev.start, ev.end]);
      bucket.ipcCalls.push({ start: ev.start, end: ev.end, dur: ev.dur, seqId });
      if (bucket.kind === 'cpu' || bucket.kind === 'ipc') cpuActiveIntervals.push([ev.start, ev.end]);
    } else if (subRole === 'ipc_transfer') {
      bucket.ipcTransferIntervals.push([ev.start, ev.end]);
      bucket.ipcCalls.push({ start: ev.start, end: ev.end, dur: ev.dur, seqId });
    }

    // Also record teardown boundary if a matched stage event carries args.lifecycle=teardown|close|destroy
    if (isArgTeardown) {
      const tdEntry = { stageId: bucket.id, start: ev.start, end: ev.end, dur: ev.dur, name: ev.name };
      teardownEvents.push(tdEntry);
      let list = teardownByStageId.get(bucket.id);
      if (!list) {
        list = [];
        teardownByStageId.set(bucket.id, list);
      }
      list.push([ev.start, ev.end]);
    }

    const dropped = toFiniteNum(args.dropped_items ?? args.droppedItems);
    if (dropped != null && dropped > 0) bucket.droppedItems += dropped;
    const qd = toFiniteNum(args.queue_depth ?? args.queueDepth);
    if (qd != null && qd >= 0) bucket.queueDepthMax = bucket.queueDepthMax == null ? qd : Math.max(bucket.queueDepthMax, qd);
    const mb = toFiniteNum(args.mem_bytes ?? args.memBytes);
    if (mb != null && mb >= 0) bucket.memBytes = bucket.memBytes == null ? mb : Math.max(bucket.memBytes, mb);
    const cb = toFiniteNum(args.ipc_copy_bytes ?? args.ipcCopyBytes ?? args.bytes);
    if (cb != null && cb > 0 && (subRole === 'ipc_serialize' || subRole === 'ipc_transfer')) bucket.ipcCopyBytes += cb;
  }

  const wallUs = (Number.isFinite(minTs) && Number.isFinite(maxEndTs) && maxEndTs > minTs)
    ? +(maxEndTs - minTs).toFixed(2)
    : 0;

  const observerBias = evaluateObserverBias({
    collectionMethod,
    totalEvents: rawEvents.length,
    wallUs,
    threadCount: uniqueThreads.size
  });
  for (const w of observerBias.warnings) uncertainty.push(w);

  const noiseMerged = mergeIntervals(noiseIntervalsAll);
  const peakConcurrentCpuThreads = computePeakConcurrency(cpuActiveIntervals);
  const QUANT_FLOOR_MEDIAN_US = 10;
  const QUANT_FLOOR_DELTA_US = 5;

  // Per-non-critical-stage interference attribution
  const nonCriticalSlowdownByStage = new Map();
  const nonCriticalBuckets = [...stageBuckets.values()].filter(b => b.outputCritical === false);
  const criticalBuckets = [...stageBuckets.values()].filter(b => b.outputCritical !== false);
  for (const nb of nonCriticalBuckets) {
    const nbMerged = mergeIntervals(nb.noiseIntervals.length > 0 ? nb.noiseIntervals : nb.serviceIntervals);
    if (nbMerged.length === 0) {
      nonCriticalSlowdownByStage.set(nb.id, null);
      continue;
    }
    let worstRatio = null;
    for (const cb of criticalBuckets) {
      if (cb.serviceCalls.length === 0) continue;
      const contended = [];
      const quiet = [];
      for (let i = 0; i < cb.serviceCalls.length; i++) {
        const c = cb.serviceCalls[i];
        if (overlapsAnyMerged(c.start, c.end, nbMerged)) contended.push(c.dur);
        else if (!overlapsAnyMerged(c.start, c.end, noiseMerged)) quiet.push(c.dur);
      }
      if (contended.length >= 5 && quiet.length >= 5) {
        const cMed = summarizeSamples(contended).p50Us;
        const qMed = summarizeSamples(quiet).p50Us;
        if (qMed != null && qMed > 0 && cMed != null) {
          if (cMed >= QUANT_FLOOR_MEDIAN_US && (cMed - qMed) >= QUANT_FLOOR_DELTA_US) {
            const ratio = +(cMed / qMed).toFixed(2);
            if (worstRatio == null || ratio > worstRatio) worstRatio = ratio;
          } else if (cMed > qMed) {
            uncertainty.push(
              `Per-stage contention for non-critical "${nb.id}" vs "${cb.id}" (${cMed} vs ${qMed} us) is below the sub-microsecond timer quantization floor (>=${QUANT_FLOOR_MEDIAN_US} us median and >=${QUANT_FLOOR_DELTA_US} us delta) — slowdownRatio abstained.`
            );
          }
        }
      } else if (contended.length > 0) {
        uncertainty.push(
          `Per-stage contention attribution for non-critical "${nb.id}" vs "${cb.id}" had insufficient bucket samples (contended=${contended.length}, quiet=${quiet.length}; need >=5 each) — slowdownRatio abstained.`
        );
      }
    }
    nonCriticalSlowdownByStage.set(nb.id, worstRatio);
  }

  // Real seqId-correlated E2E calculation across critical stages
  const e2eBySeq = new Map();
  for (const cb of criticalBuckets) {
    for (let i = 0; i < cb.serviceCalls.length; i++) {
      const c = cb.serviceCalls[i];
      if (c.seqId == null) continue;
      const key = String(c.seqId);
      let entry = e2eBySeq.get(key);
      if (!entry) {
        entry = { minStart: c.start, maxEnd: c.end, stages: new Set([cb.id]) };
        e2eBySeq.set(key, entry);
      } else {
        if (c.start < entry.minStart) entry.minStart = c.start;
        if (c.end > entry.maxEnd) entry.maxEnd = c.end;
        entry.stages.add(cb.id);
      }
    }
  }
  const minStagesForSeqE2e = criticalBuckets.length >= 2 ? 2 : 1;
  const seqE2eSamples = [];
  for (const entry of e2eBySeq.values()) {
    if (entry.stages.size >= minStagesForSeqE2e && entry.maxEnd >= entry.minStart) {
      seqE2eSamples.push(+(entry.maxEnd - entry.minStart).toFixed(2));
    }
  }
  const e2eSummary = seqE2eSamples.length > 0
    ? { ...summarizeSamples(seqE2eSamples), isProxySum: false, source: 'seqId' }
    : summarizeSamples([]);

  const stages = [];
  const crossLaneContention = [];
  let maxSamplesCount = 0;

  for (const b of stageBuckets.values()) {
    const serviceBusyUs = totalSpan(mergeIntervals(b.serviceIntervals));
    const queueWaitUs = totalSpan(mergeIntervals(b.queueWaitIntervals));
    const lockWaitUs = totalSpan(mergeIntervals(b.lockWaitIntervals));
    const ipcSerializeUs = totalSpan(mergeIntervals(b.ipcSerializeIntervals));
    const ipcTransferUs = totalSpan(mergeIntervals(b.ipcTransferIntervals));
    const activeUnionUs = totalSpan(mergeIntervals([
      ...b.serviceIntervals,
      ...b.ipcSerializeIntervals,
      ...b.ipcTransferIntervals
    ]));
    const utilPct = wallUs > 0 ? +Math.min(100, (activeUnionUs / wallUs) * 100).toFixed(1) : 0;
    const headroomPct = +(Math.max(0, 100 - utilPct)).toFixed(1);
    const effectiveCalls = b.serviceCalls.length > 0 ? b.serviceCalls : b.ipcCalls;
    const samples = effectiveCalls.map(c => c.dur);
    const stats = summarizeSamples(samples);
    if (stats.count > maxSamplesCount) maxSamplesCount = stats.count;

    // Cross-lane contention for critical stages when non-critical / noise_worker intervals exist
    let contentionSlowdownRatio = b.outputCritical === false ? (nonCriticalSlowdownByStage.get(b.id) ?? null) : null;
    if (b.outputCritical !== false && noiseMerged.length > 0 && b.serviceCalls.length > 0) {
      const contended = [];
      const quiet = [];
      for (let i = 0; i < b.serviceCalls.length; i++) {
        const c = b.serviceCalls[i];
        if (overlapsAnyMerged(c.start, c.end, noiseMerged)) contended.push(c.dur);
        else quiet.push(c.dur);
      }
      if (contended.length >= 5 && quiet.length >= 5) {
        const cMed = summarizeSamples(contended).p50Us;
        const qMed = summarizeSamples(quiet).p50Us;
        if (qMed != null && qMed > 0 && cMed != null) {
          if (cMed >= QUANT_FLOOR_MEDIAN_US && (cMed - qMed) >= QUANT_FLOOR_DELTA_US) {
            contentionSlowdownRatio = +(cMed / qMed).toFixed(2);
          } else if (cMed > qMed) {
            uncertainty.push(
              `Cross-lane contention for stage "${b.id}" (${cMed} vs ${qMed} us) is below the sub-microsecond timer quantization floor (>=${QUANT_FLOOR_MEDIAN_US} us median and >=${QUANT_FLOOR_DELTA_US} us delta) — slowdownRatio abstained.`
            );
          }
        }
      } else if (contended.length > 0) {
        uncertainty.push(
          `Cross-lane contention for stage "${b.id}" had insufficient bucket samples (contended=${contended.length}, quiet=${quiet.length}; need >=5 each) — slowdownRatio abstained.`
        );
      }
      crossLaneContention.push({
        stageId: b.id,
        contendedCount: contended.length,
        quietCount: quiet.length,
        contendedMedianUs: contended.length > 0 ? summarizeSamples(contended).p50Us : null,
        quietMedianUs: quiet.length > 0 ? summarizeSamples(quiet).p50Us : null,
        slowdownRatio: contentionSlowdownRatio
      });
    }

    const totalStageBudget = Math.max(wallUs, serviceBusyUs + queueWaitUs + lockWaitUs + ipcSerializeUs + ipcTransferUs, 1);
    const share = (us) => +Math.min(100, (us / totalStageBudget) * 100).toFixed(1);

    stages.push({
      id: b.id,
      role: b.role,
      kind: b.kind,
      outputCritical: b.outputCritical,
      dependsOn: b.dependsOn,
      channelOut: b.channelOut,
      serviceUs: serviceBusyUs,
      queueWaitUs,
      lockWaitUs,
      ipcSerializeUs,
      ipcTransferUs,
      ipcCopyBytes: b.ipcCopyBytes > 0 ? b.ipcCopyBytes : null,
      utilPct,
      headroomPct,
      serviceSharePct: share(serviceBusyUs),
      queueWaitSharePct: share(queueWaitUs),
      lockWaitSharePct: share(lockWaitUs),
      ipcSharePct: share(ipcSerializeUs + ipcTransferUs),
      queueDepthMax: b.queueDepthMax,
      queueCapacity: b.channelOut?.queueCapacity ?? null,
      droppedItems: b.droppedItems,
      memBytes: b.memBytes,
      contentionSlowdownRatio,
      ...stats
    });
  }

  // Throughput based on critical sink stage(s) so high-frequency non-critical workers never inflate pipeline throughput
  const criticalStages = stages.filter(s => s.outputCritical !== false);
  const referencedByCritical = new Set();
  for (const s of criticalStages) {
    for (const dep of (s.dependsOn || [])) referencedByCritical.add(dep);
  }
  const criticalSinks = criticalStages.filter(s => !referencedByCritical.has(s.id) && s.count > 0);
  const criticalWithSamples = criticalStages.filter(s => s.count > 0);
  const throughputSampleCount = criticalSinks.length > 0
    ? Math.min(...criticalSinks.map(s => s.count))
    : (criticalWithSamples.length > 0
        ? Math.min(...criticalWithSamples.map(s => s.count))
        : maxSamplesCount);

  const throughputOpsPerSec = (wallUs > 0 && throughputSampleCount > 0)
    ? +((throughputSampleCount / (wallUs / 1e6))).toFixed(2)
    : null;

  // Evaluate declared orderingContracts[]
  const orderingEvaluations = [];
  const getIntervalsForStage = (sid) => {
    const out = [];
    const b = stageBuckets.get(sid);
    if (b) {
      for (const iv of b.serviceIntervals) out.push(iv);
    }
    const td = teardownByStageId.get(sid);
    if (td) {
      for (const iv of td) out.push(iv);
    }
    return out;
  };

  for (const c of (profile?.orderingContracts || [])) {
    if (c.kind === 'happens_before') {
      const beforeBucket = stageBuckets.get(c.beforeStage);
      const afterBucket = stageBuckets.get(c.afterStage);
      const beforeBySeq = new Map();
      for (const call of (beforeBucket?.serviceCalls || [])) {
        if (call.seqId == null) continue;
        const k = String(call.seqId);
        const prev = beforeBySeq.get(k);
        if (!prev || call.end > prev.end) beforeBySeq.set(k, call);
      }
      const afterBySeq = new Map();
      for (const call of (afterBucket?.serviceCalls || [])) {
        if (call.seqId == null) continue;
        const k = String(call.seqId);
        const prev = afterBySeq.get(k);
        if (!prev || call.start < prev.start) afterBySeq.set(k, call);
      }
      let matchedPairs = 0;
      let violationCount = 0;
      let worstInversionUs = 0;
      let minMarginUs = Infinity;
      const sampleViolationSeqIds = [];
      for (const [k, bCall] of beforeBySeq.entries()) {
        const aCall = afterBySeq.get(k);
        if (!aCall) continue;
        matchedPairs += 1;
        const margin = +(aCall.start - bCall.end).toFixed(2);
        if (margin < minMarginUs) minMarginUs = margin;
        if (margin < 0) {
          violationCount += 1;
          const inv = +(-margin).toFixed(2);
          if (inv > worstInversionUs) worstInversionUs = inv;
          if (sampleViolationSeqIds.length < 5) sampleViolationSeqIds.push(bCall.seqId);
        }
      }
      if (matchedPairs === 0) {
        uncertainty.push(
          `Ordering contract "${c.id}" (${c.beforeStage} -> ${c.afterStage}) matched 0 common seqId pairs — unverified.`
        );
        orderingEvaluations.push({
          ...c,
          status: 'unverified',
          matchedPairs: 0,
          violationCount: 0,
          worstInversionUs: null,
          minMarginUs: null,
          sampleViolationSeqIds: []
        });
      } else {
        const status = violationCount > 0
          ? 'violated'
          : (minMarginUs < c.fragileMarginUs && c.mechanism === 'none' ? 'fragile' : 'ok');
        orderingEvaluations.push({
          ...c,
          status,
          matchedPairs,
          violationCount,
          worstInversionUs: violationCount > 0 ? worstInversionUs : 0,
          minMarginUs: Number.isFinite(minMarginUs) ? minMarginUs : null,
          sampleViolationSeqIds
        });
      }
    } else if (c.kind === 'monotonic_seq') {
      const b = stageBuckets.get(c.stage);
      const numericCalls = (b?.serviceCalls || [])
        .filter(call => typeof call.seqId === 'number' && Number.isFinite(call.seqId))
        .sort((a, bCall) => (a.end - bCall.end) || (a.start - bCall.start));
      if (numericCalls.length < 2) {
        uncertainty.push(
          `Ordering contract "${c.id}" (monotonic_seq on "${c.stage}") observed ${numericCalls.length} numeric seqId call(s) (< 2 required) — unverified.`
        );
        orderingEvaluations.push({
          ...c,
          status: 'unverified',
          checkedCount: numericCalls.length,
          violationCount: 0,
          sampleInversions: []
        });
      } else {
        let violationCount = 0;
        const sampleInversions = [];
        for (let i = 1; i < numericCalls.length; i++) {
          if (numericCalls[i].seqId < numericCalls[i - 1].seqId) {
            violationCount += 1;
            if (sampleInversions.length < 5) {
              sampleInversions.push({
                prevSeqId: numericCalls[i - 1].seqId,
                currSeqId: numericCalls[i].seqId,
                endUs: numericCalls[i].end
              });
            }
          }
        }
        orderingEvaluations.push({
          ...c,
          status: violationCount > 0 ? 'violated' : 'ok',
          checkedCount: numericCalls.length,
          violationCount,
          sampleInversions
        });
      }
    } else if (c.kind === 'mutual_exclusion') {
      const ivsA = getIntervalsForStage(c.stageA);
      const ivsB = getIntervalsForStage(c.stageB);
      if (ivsA.length === 0 || ivsB.length === 0) {
        uncertainty.push(
          `Ordering contract "${c.id}" (mutual_exclusion ${c.stageA} <-> ${c.stageB}) observed 0 interval(s) on one or both sides — unverified.`
        );
        orderingEvaluations.push({
          ...c,
          status: 'unverified',
          intervalsACount: ivsA.length,
          intervalsBCount: ivsB.length,
          overlapCount: 0,
          maxOverlapUs: null
        });
      } else {
        let overlapCount = 0;
        let maxOverlapUs = 0;
        for (let i = 0; i < ivsA.length; i++) {
          const [aStart, aEnd] = ivsA[i];
          for (let j = 0; j < ivsB.length; j++) {
            const [bStart, bEnd] = ivsB[j];
            const ov = Math.min(aEnd, bEnd) - Math.max(aStart, bStart);
            if (ov > 0) {
              overlapCount += 1;
              const ovFixed = +ov.toFixed(2);
              if (ovFixed > maxOverlapUs) maxOverlapUs = ovFixed;
            }
          }
        }
        orderingEvaluations.push({
          ...c,
          status: overlapCount > 0 ? 'violated' : 'ok',
          intervalsACount: ivsA.length,
          intervalsBCount: ivsB.length,
          overlapCount,
          maxOverlapUs: overlapCount > 0 ? maxOverlapUs : 0
        });
      }
    }
  }

  // Lifecycle / Teardown boundary In-Flight Near-Miss detection (default window = 500 us)
  const NEAR_MISS_WINDOW_US = 500;
  const teardownNearMisses = [];
  if (teardownEvents.length > 0) {
    const agg = new Map();
    for (const td of teardownEvents) {
      for (const b of stageBuckets.values()) {
        if (b.id === td.stageId || b.serviceCalls.length === 0) continue;
        for (const call of b.serviceCalls) {
          const ov = Math.min(call.end, td.end) - Math.max(call.start, td.start);
          let gapUs = null;
          let overlapped = false;
          if (ov > 0) {
            overlapped = true;
            gapUs = +(-ov).toFixed(2);
          } else {
            const dist = call.end <= td.start ? (td.start - call.end) : (call.start - td.end);
            if (dist <= NEAR_MISS_WINDOW_US) {
              gapUs = +dist.toFixed(2);
            }
          }
          if (gapUs === null) continue;
          const key = `${td.stageId}::${b.id}`;
          let rec = agg.get(key);
          if (!rec) {
            rec = {
              teardownStageId: td.stageId,
              stageId: b.id,
              nearMissCount: 0,
              overlapCount: 0,
              minGapUs: Infinity,
              maxOverlapUs: 0,
              nearMissWindowUs: NEAR_MISS_WINDOW_US
            };
            agg.set(key, rec);
          }
          rec.nearMissCount += 1;
          if (overlapped) {
            rec.overlapCount += 1;
            const ovPos = +(-gapUs).toFixed(2);
            if (ovPos > rec.maxOverlapUs) rec.maxOverlapUs = ovPos;
          }
          if (gapUs < rec.minGapUs) rec.minGapUs = gapUs;
        }
      }
    }
    for (const rec of agg.values()) {
      teardownNearMisses.push(rec);
    }
  }

  return {
    ok: matchedEvents > 0 && wallUs > 0,
    sourceKind: 'system-chrome-trace',
    profileName: profile?.name || null,
    schemaHealth: {
      status: matchedEvents > 0 && wallUs > 0 ? 'ok' : (matchedEvents === 0 ? 'invalid' : 'partial'),
      totalEvents: rawEvents.length,
      timedEvents: timedEvents.length,
      matchedEvents,
      warnings: matchedEvents === 0 ? ['Zero timed events matched any traceMapping rule in system profile.'] : warnings
    },
    wallUs,
    throughputOpsPerSec,
    e2eSummary,
    peakConcurrentCpuThreads,
    observerBias,
    stages,
    crossLaneContention,
    orderingEvaluations,
    teardownNearMisses,
    uncertainty
  };
}

/**
 * Normalize a structured `mousetrap-system-metrics/1` JSON document into `SystemHarmonyInput`.
 */
export function parseSystemMetricsJson(rawJson, profileInput = null) {
  const profile = profileInput
    ? (profileInput.stageMap ? profileInput : validateSystemProfile(profileInput))
    : null;
  const warnings = [];
  const uncertainty = [];

  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson)) {
    warnings.push('Invalid system metrics JSON: root must be an object.');
    return {
      ok: false,
      sourceKind: 'system-metrics',
      profileName: profile?.name || null,
      schemaHealth: { status: 'invalid', totalEvents: 0, timedEvents: 0, matchedEvents: 0, warnings },
      wallUs: 0,
      throughputOpsPerSec: null,
      e2eSummary: summarizeSamples([]),
      peakConcurrentCpuThreads: 0,
      observerBias: evaluateObserverBias({ collectionMethod: 'unknown', totalEvents: 0, wallUs: 0, threadCount: 1 }),
      stages: [],
      crossLaneContention: [],
      uncertainty: [...warnings]
    };
  }

  if (rawJson.schemaVersion !== SYSTEM_METRICS_SCHEMA_VERSION) {
    warnings.push(`Invalid system metrics JSON: schemaVersion must be "${SYSTEM_METRICS_SCHEMA_VERSION}", got "${rawJson.schemaVersion}".`);
    return {
      ok: false,
      sourceKind: 'system-metrics',
      profileName: profile?.name || null,
      schemaHealth: { status: 'invalid', totalEvents: 0, timedEvents: 0, matchedEvents: 0, warnings },
      wallUs: 0,
      throughputOpsPerSec: null,
      e2eSummary: summarizeSamples([]),
      peakConcurrentCpuThreads: 0,
      observerBias: evaluateObserverBias({ collectionMethod: 'unknown', totalEvents: 0, wallUs: 0, threadCount: 1 }),
      stages: [],
      crossLaneContention: [],
      uncertainty: [...warnings]
    };
  }

  const wallUs = toFiniteNum(rawJson.wallUs) || 0;
  const rawStages = Array.isArray(rawJson.stages) ? rawJson.stages : [];
  if (wallUs <= 0 || rawStages.length === 0) {
    warnings.push('System metrics JSON must provide positive wallUs and at least one stage entry.');
    return {
      ok: false,
      sourceKind: 'system-metrics',
      profileName: profile?.name || null,
      schemaHealth: { status: 'invalid', totalEvents: 0, timedEvents: 0, matchedEvents: 0, warnings },
      wallUs,
      throughputOpsPerSec: toFiniteNum(rawJson.throughputOpsPerSec),
      e2eSummary: summarizeSamples(rawJson.e2eSamplesUs || []),
      peakConcurrentCpuThreads: toFiniteNum(rawJson.peakConcurrentCpuThreads) || 0,
      observerBias: evaluateObserverBias({ collectionMethod: rawJson.collectionMethod || 'unknown', totalEvents: 0, wallUs, threadCount: 1 }),
      stages: [],
      crossLaneContention: [],
      uncertainty: [...warnings]
    };
  }

  const stages = [];
  let totalSampleEvents = 0;

  for (const rs of rawStages) {
    if (!rs || typeof rs !== 'object' || !rs.id) continue;
    const def = profile?.stageMap?.get(rs.id) || null;
    const outputCritical = rs.outputCritical !== undefined ? Boolean(rs.outputCritical) : (def ? def.outputCritical : true);
    const kind = rs.kind || def?.kind || 'cpu';
    const channelOut = def?.channelOut || null;
    const samples = Array.isArray(rs.serviceSamplesUs) ? rs.serviceSamplesUs : [];
    const stats = summarizeSamples(samples);
    totalSampleEvents += stats.count;

    const serviceUs = toFiniteNum(rs.serviceUs) ?? (stats.count > 0 ? +(stats.meanUs * stats.count).toFixed(2) : 0);
    const queueWaitUs = toFiniteNum(rs.queueWaitUs) ?? 0;
    const lockWaitUs = toFiniteNum(rs.lockWaitUs) ?? 0;
    const ipcSerializeUs = toFiniteNum(rs.ipcSerializeUs) ?? 0;
    const ipcTransferUs = toFiniteNum(rs.ipcTransferUs) ?? 0;
    const utilPct = toFiniteNum(rs.utilPct) != null
      ? +Math.min(100, Math.max(0, toFiniteNum(rs.utilPct))).toFixed(1)
      : (wallUs > 0 ? +Math.min(100, ((serviceUs + ipcSerializeUs + ipcTransferUs) / wallUs) * 100).toFixed(1) : 0);
    const headroomPct = +(Math.max(0, 100 - utilPct)).toFixed(1);
    const totalBudget = Math.max(wallUs, serviceUs + queueWaitUs + lockWaitUs + ipcSerializeUs + ipcTransferUs, 1);
    const share = (us) => +Math.min(100, (us / totalBudget) * 100).toFixed(1);

    stages.push({
      id: String(rs.id),
      role: def?.role || String(rs.id),
      kind,
      outputCritical,
      channelOut,
      serviceUs,
      queueWaitUs,
      lockWaitUs,
      ipcSerializeUs,
      ipcTransferUs,
      ipcCopyBytes: toFiniteNum(rs.ipcCopyBytes),
      utilPct,
      headroomPct,
      serviceSharePct: share(serviceUs),
      queueWaitSharePct: share(queueWaitUs),
      lockWaitSharePct: share(lockWaitUs),
      ipcSharePct: share(ipcSerializeUs + ipcTransferUs),
      queueDepthMax: toFiniteNum(rs.queueDepthMax),
      queueCapacity: rs.queueCapacity !== undefined ? rs.queueCapacity : (channelOut?.queueCapacity ?? null),
      droppedItems: toFiniteNum(rs.droppedItems) ?? 0,
      memBytes: toFiniteNum(rs.memBytes),
      contentionSlowdownRatio: toFiniteNum(rs.contentionSlowdownRatio),
      ...stats
    });
  }

  const rawE2e = Array.isArray(rawJson.e2eSamplesUs) ? rawJson.e2eSamplesUs : [];
  const e2eSummary = rawE2e.length > 0
    ? { ...summarizeSamples(rawE2e), isProxySum: false, source: 'direct' }
    : summarizeSamples([]);
  const observerBias = evaluateObserverBias({
    collectionMethod: rawJson.collectionMethod || 'unknown',
    totalEvents: Math.max(totalSampleEvents, stages.length),
    wallUs,
    threadCount: Math.max(1, toFiniteNum(rawJson.peakConcurrentCpuThreads) || stages.length)
  });
  for (const w of observerBias.warnings) uncertainty.push(w);

  return {
    ok: stages.length > 0,
    sourceKind: 'system-metrics',
    profileName: profile?.name || null,
    schemaHealth: {
      status: stages.length > 0 ? 'ok' : 'invalid',
      totalEvents: totalSampleEvents,
      timedEvents: totalSampleEvents,
      matchedEvents: stages.length,
      warnings
    },
    wallUs,
    throughputOpsPerSec: toFiniteNum(rawJson.throughputOpsPerSec),
    e2eSummary,
    peakConcurrentCpuThreads: toFiniteNum(rawJson.peakConcurrentCpuThreads) ?? 0,
    observerBias,
    stages,
    crossLaneContention: [],
    orderingEvaluations: [],
    teardownNearMisses: [],
    uncertainty
  };
}

export function analyzeSystemTraceFile({ tracePath, profilePath = null, profile = null }) {
  const absTrace = path.resolve(tracePath);
  if (!fs.existsSync(absTrace)) {
    throw new Error(`System trace file not found: ${absTrace}`);
  }
  const resolvedProfile = profile || (profilePath ? loadSystemProfile(profilePath) : null);
  if (!resolvedProfile) {
    throw new Error('`--system-trace` requires `--system-profile <profile.json>` (mousetrap-system/1).');
  }
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(absTrace, 'utf8'));
  } catch (err) {
    return parseSystemChromeTrace(null, resolvedProfile);
  }
  return parseSystemChromeTrace(parsed, resolvedProfile);
}

export function analyzeSystemMetricsFile({ metricsPath, profilePath = null, profile = null }) {
  const absMetrics = path.resolve(metricsPath);
  if (!fs.existsSync(absMetrics)) {
    throw new Error(`System metrics file not found: ${absMetrics}`);
  }
  const resolvedProfile = profile || (profilePath ? loadSystemProfile(profilePath) : null);
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(absMetrics, 'utf8'));
  } catch {
    return parseSystemMetricsJson(null, resolvedProfile);
  }
  return parseSystemMetricsJson(parsed, resolvedProfile);
}
