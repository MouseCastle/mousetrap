/**
 * mousetrap · Accelerator-Agnostic Chrome Trace Interval Adapter
 *
 * Parses standard Chrome Trace Event Format JSON (`{ traceEvents: [...] }` or top-level `[...]`),
 * supports both Complete (`X`) and Duration Pair (`B`/`E`) events, classifies events strictly via
 * a declarative `mousetrap-accel/1` profile (zero hardcoded vendor/runtime/SDK strings), and
 * computes O(N log N) sweep-line union intervals, overlap ratios, cold-init separation, and
 * cross-lane sequence patterns.
 */
import fs from 'node:fs';
import path from 'node:path';
import { VALID_LANES, validateAccelProfile, loadAccelProfile } from './profile.mjs';

const LANE_MATCH_ORDER = [
  'dma_h2d',
  'dma_d2h',
  'compile_or_capture',
  'sync_wait',
  'host_fallback',
  'matrix_compute',
  'special_fn',
  'dma_dram_sram'
];

const OFF_CHIP_MEM_RE = /^(?:dram|hbm|offchip|global|ddr|gddr)$/i;

/**
 * Merge half-open intervals [start, end] in O(N log N).
 */
export function mergeIntervals(intervals) {
  if (!Array.isArray(intervals) || intervals.length === 0) return [];
  const sorted = intervals
    .filter(iv => Number.isFinite(iv[0]) && Number.isFinite(iv[1]) && iv[1] > iv[0])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (sorted.length === 0) return [];
  const merged = [[sorted[0][0], sorted[0][1]]];
  for (let i = 1; i < sorted.length; i++) {
    const [s, e] = sorted[i];
    const last = merged[merged.length - 1];
    if (s <= last[1]) {
      if (e > last[1]) last[1] = e;
    } else {
      merged.push([s, e]);
    }
  }
  return merged;
}

export function totalSpan(merged) {
  let sum = 0;
  for (let i = 0; i < merged.length; i++) {
    sum += merged[i][1] - merged[i][0];
  }
  return +sum.toFixed(2);
}

/**
 * Two-pointer O(N + M) intersection length between two already-merged interval lists.
 */
export function intersectionSpan(mergedA, mergedB) {
  let i = 0;
  let j = 0;
  let overlap = 0;
  while (i < mergedA.length && j < mergedB.length) {
    const start = Math.max(mergedA[i][0], mergedB[j][0]);
    const end = Math.min(mergedA[i][1], mergedB[j][1]);
    if (end > start) overlap += end - start;
    if (mergedA[i][1] < mergedB[j][1]) i++;
    else j++;
  }
  return +overlap.toFixed(2);
}

function toFiniteNum(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function isTruthySpill(v) {
  if (v === true) return true;
  if (typeof v === 'number') return Number.isFinite(v) && v > 0;
  if (typeof v === 'string') {
    const s = v.trim().toLowerCase();
    return s !== '' && s !== '0' && s !== 'false' && s !== 'no' && s !== 'none';
  }
  return false;
}

function extractTimedEvents(rawEvents) {
  const timed = [];
  const stacks = new Map(); // `${pid}::${tid}` -> stack of B events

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
      const mergedArgs = (ev.args && typeof ev.args === 'object')
        ? { ...begin.args, ...ev.args }
        : begin.args;
      timed.push({
        name: begin.name || evName,
        cat: begin.cat || String(ev.cat || ''),
        pid: begin.pid,
        tid: begin.tid,
        start: begin.start,
        end: ts,
        dur,
        args: mergedArgs
      });
    }
  }
  return timed;
}

function matchesRule(matcher, fields) {
  if (matcher.catRegex && !matcher.catRegex.test(fields.cat)) return false;
  if (matcher.nameRegex && !matcher.nameRegex.test(fields.name)) return false;
  if (matcher.providerRegex && !matcher.providerRegex.test(fields.provider)) return false;
  if (matcher.opNameRegex && !matcher.opNameRegex.test(fields.opName)) return false;
  if (matcher.pidRegex && !matcher.pidRegex.test(fields.pid)) return false;
  if (matcher.tidRegex && !matcher.tidRegex.test(fields.tid)) return false;
  if (matcher.excludeCatRegex && matcher.excludeCatRegex.test(fields.cat)) return false;
  if (matcher.excludeNameRegex && matcher.excludeNameRegex.test(fields.name)) return false;
  if (matcher.excludeProviderRegex && matcher.excludeProviderRegex.test(fields.provider)) return false;
  if (matcher.excludeOpNameRegex && matcher.excludeOpNameRegex.test(fields.opName)) return false;
  return true;
}

function classifyEvent(ev, compiledMapping, fieldMapping) {
  const provider = fieldMapping.providerArgKey ? String(ev.args?.[fieldMapping.providerArgKey] ?? '') : '';
  const opName = fieldMapping.opNameArgKey ? String(ev.args?.[fieldMapping.opNameArgKey] ?? '') : '';
  const fields = {
    name: ev.name,
    cat: ev.cat,
    pid: ev.pid,
    tid: ev.tid,
    provider,
    opName
  };
  for (const lane of LANE_MATCH_ORDER) {
    const rules = compiledMapping[lane];
    if (!rules) continue;
    for (let i = 0; i < rules.length; i++) {
      if (matchesRule(rules[i], fields)) return lane;
    }
  }
  return null;
}

/**
 * Parse a Chrome Trace JSON object or array using a validated `mousetrap-accel/1` profile.
 */
export function parseAccelChromeTrace(rawJson, profileInput) {
  const profile = profileInput?.compiledMapping ? profileInput : validateAccelProfile(profileInput);
  const warnings = [];

  let rawEvents = null;
  if (Array.isArray(rawJson)) {
    rawEvents = rawJson;
  } else if (rawJson && typeof rawJson === 'object' && Array.isArray(rawJson.traceEvents)) {
    rawEvents = rawJson.traceEvents;
  }

  if (!rawEvents) {
    warnings.push('Unrecognized accelerator trace JSON: expected { traceEvents: [...] } or a top-level JSON array [...].');
    return {
      ok: false,
      profiler: 'accel-chrome-trace',
      profileName: profile.name,
      target: profile.target,
      schemaHealth: {
        status: 'invalid',
        totalEvents: 0,
        timedEvents: 0,
        matchedEvents: 0,
        lanesPresent: [],
        warnings
      },
      summary: null,
      topEventsByLane: {}
    };
  }

  const timedEvents = extractTimedEvents(rawEvents);
  if (rawEvents.length === 0 || timedEvents.length === 0) {
    warnings.push(
      rawEvents.length === 0
        ? 'Accelerator trace contains 0 events.'
        : 'Accelerator trace contains 0 timed Complete (X) or Duration Pair (B/E) events.'
    );
    return {
      ok: false,
      profiler: 'accel-chrome-trace',
      profileName: profile.name,
      target: profile.target,
      schemaHealth: {
        status: 'invalid',
        totalEvents: rawEvents.length,
        timedEvents: timedEvents.length,
        matchedEvents: 0,
        lanesPresent: [],
        warnings
      },
      summary: null,
      topEventsByLane: {}
    };
  }

  const fm = profile.fieldMapping || {};
  const laneIntervals = Object.fromEntries(VALID_LANES.map(l => [l, []]));
  const laneCounts = Object.fromEntries(VALID_LANES.map(l => [l, 0]));
  const topEventsByLane = Object.fromEntries(VALID_LANES.map(l => [l, []]));
  const classified = [];

  let minTs = Infinity;
  let maxEndTs = -Infinity;
  let maxWorkingSetBytes = null;
  let explicitSpillEvents = 0;
  let totalObservedBytes = 0;
  let bytesSampleCount = 0;

  for (let i = 0; i < timedEvents.length; i++) {
    const ev = timedEvents[i];
    if (ev.start < minTs) minTs = ev.start;
    if (ev.end > maxEndTs) maxEndTs = ev.end;

    const lane = classifyEvent(ev, profile.compiledMapping, fm);
    if (!lane) continue;

    laneIntervals[lane].push([ev.start, ev.end]);
    laneCounts[lane] += 1;

    const memSpace = fm.memSpaceArgKey && ev.args?.[fm.memSpaceArgKey] != null
      ? String(ev.args[fm.memSpaceArgKey]).trim()
      : null;

    if (fm.workingSetBytesArgKey && ev.args?.[fm.workingSetBytesArgKey] != null) {
      const ws = toFiniteNum(ev.args[fm.workingSetBytesArgKey]);
      if (ws != null && ws >= 0) {
        maxWorkingSetBytes = maxWorkingSetBytes == null ? ws : Math.max(maxWorkingSetBytes, ws);
      }
    }
    if (fm.spillArgKey && ev.args?.[fm.spillArgKey] != null && isTruthySpill(ev.args[fm.spillArgKey])) {
      explicitSpillEvents += 1;
    }
    if (fm.bytesArgKey && ev.args?.[fm.bytesArgKey] != null) {
      const b = toFiniteNum(ev.args[fm.bytesArgKey]);
      if (b != null && b > 0) {
        totalObservedBytes += b;
        bytesSampleCount += 1;
      }
    }

    classified.push({
      lane,
      name: ev.name,
      start: ev.start,
      end: ev.end,
      dur: ev.dur,
      memSpace
    });
  }

  const matchedEvents = classified.length;
  const lanesPresent = VALID_LANES.filter(l => laneCounts[l] > 0);
  if (matchedEvents === 0) {
    warnings.push(`Zero timed events matched any traceMapping rule in profile "${profile.name}".`);
  }

  const traceWallUs = (Number.isFinite(minTs) && Number.isFinite(maxEndTs) && maxEndTs > minTs)
    ? +(maxEndTs - minTs).toFixed(2)
    : 0;

  // Sweep-line union per lane
  const mergedByLane = {};
  for (const lane of VALID_LANES) {
    mergedByLane[lane] = mergeIntervals(laneIntervals[lane]);
  }

  const matrixBusyUs = totalSpan(mergedByLane.matrix_compute);
  const sfuBusyUs = totalSpan(mergedByLane.special_fn);
  const dmaDramSramBusyUs = totalSpan(mergedByLane.dma_dram_sram);
  const dmaH2dBusyUs = totalSpan(mergedByLane.dma_h2d);
  const dmaD2hBusyUs = totalSpan(mergedByLane.dma_d2h);
  const hostFallbackBusyUs = totalSpan(mergedByLane.host_fallback);
  const compileBusyUs = totalSpan(mergedByLane.compile_or_capture);
  const syncWaitBusyUs = totalSpan(mergedByLane.sync_wait);

  const dmaTotalMerged = mergeIntervals([
    ...mergedByLane.dma_dram_sram,
    ...mergedByLane.dma_h2d,
    ...mergedByLane.dma_d2h
  ]);
  const dmaTotalBusyUs = totalSpan(dmaTotalMerged);

  const deviceComputeMerged = mergeIntervals([
    ...mergedByLane.matrix_compute,
    ...mergedByLane.special_fn
  ]);
  const deviceComputeBusyUs = totalSpan(deviceComputeMerged);

  // Cold init vs steady-state compile separation & steady-state execution window
  let firstExecTs = Infinity;
  let lastExecEndTs = -Infinity;
  let executionLaneEventCount = 0;
  for (let i = 0; i < classified.length; i++) {
    const ev = classified[i];
    if (ev.lane === 'compile_or_capture') continue;
    executionLaneEventCount += 1;
    if (ev.start < firstExecTs) firstExecTs = ev.start;
    if (ev.end > lastExecEndTs) lastExecEndTs = ev.end;
  }

  const firstComputeTs = deviceComputeMerged.length > 0 ? deviceComputeMerged[0][0] : firstExecTs;
  const steadyCompileIntervals = [];
  const coldCompileIntervals = [];
  let steadyStateCompileCount = 0;
  let coldInitCompileCount = 0;

  for (let i = 0; i < classified.length; i++) {
    const ev = classified[i];
    if (ev.lane !== 'compile_or_capture') continue;
    if (ev.start >= firstComputeTs) {
      steadyStateCompileCount += 1;
      steadyCompileIntervals.push([ev.start, ev.end]);
    } else {
      coldInitCompileCount += 1;
      coldCompileIntervals.push([ev.start, ev.end]);
    }
  }
  const steadyStateCompileUs = totalSpan(mergeIntervals(steadyCompileIntervals));
  const coldInitCompileUs = totalSpan(mergeIntervals(coldCompileIntervals));

  // Steady-state wall spans first execution event to last execution event (excluding cold init)
  const steadyWallUs = (coldInitCompileCount > 0 && Number.isFinite(firstExecTs) && Number.isFinite(lastExecEndTs) && lastExecEndTs > firstExecTs)
    ? +(lastExecEndTs - firstExecTs).toFixed(2)
    : traceWallUs;

  // Real timeline overlap ratios
  const dmaComputeOverlapUs = intersectionSpan(dmaTotalMerged, deviceComputeMerged);
  const dmaComputeOverlapPct = dmaTotalBusyUs > 0
    ? +((dmaComputeOverlapUs / dmaTotalBusyUs) * 100).toFixed(1)
    : 0;

  const sfuMatrixOverlapUs = intersectionSpan(mergedByLane.special_fn, mergedByLane.matrix_compute);
  const sfuMatrixOverlapPct = sfuBusyUs > 0
    ? +((sfuMatrixOverlapUs / sfuBusyUs) * 100).toFixed(1)
    : 0;

  // Async drain sync separation: subtract sync time overlapped with active device compute OR DMA
  const syncOverlapComputeUs = intersectionSpan(mergedByLane.sync_wait, deviceComputeMerged);
  const deviceActiveMerged = mergeIntervals([...deviceComputeMerged, ...dmaTotalMerged]);
  const syncOverlapActiveUs = intersectionSpan(mergedByLane.sync_wait, deviceActiveMerged);
  const syncIdleUs = Math.max(0, +(syncWaitBusyUs - syncOverlapActiveUs).toFixed(2));

  // Time-ordered sequence pattern counts
  classified.sort((a, b) => a.start - b.start || a.end - b.end);

  // 1) fallbackSplits: device_compute -> (dma_d2h?) -> host_fallback -> (dma_h2d?) -> device_compute
  let fbState = 0; // 0: init, 1: saw device_compute, 2: saw host_fallback after device_compute
  let fallbackSplits = 0;
  for (let i = 0; i < classified.length; i++) {
    const lane = classified[i].lane;
    const isDevCompute = lane === 'matrix_compute' || lane === 'special_fn';
    if (isDevCompute) {
      if (fbState === 2) fallbackSplits += 1;
      fbState = 1;
    } else if (lane === 'host_fallback') {
      if (fbState === 1) fbState = 2;
    }
  }

  // 2) unfusedDramRoundtrips: matrix_compute -> dma_dram_sram(or off-chip) -> special_fn -> dma_dram_sram(or off-chip) -> matrix_compute
  let rtState = 0; // 0: init, 1: matrix, 2: matrix+dram, 3: matrix+dram+sfu, 4: matrix+dram+sfu+dram
  let unfusedDramRoundtrips = 0;
  for (let i = 0; i < classified.length; i++) {
    const ev = classified[i];
    const isOffChipTransfer = ev.lane === 'dma_dram_sram' || (ev.memSpace != null && OFF_CHIP_MEM_RE.test(ev.memSpace));
    if (ev.lane === 'matrix_compute') {
      if (rtState === 4) unfusedDramRoundtrips += 1;
      rtState = 1;
    } else if (ev.lane === 'special_fn') {
      if (rtState === 2) rtState = 3;
      else if (rtState === 1 && isOffChipTransfer) rtState = 3;
    } else if (isOffChipTransfer) {
      if (rtState === 1) rtState = 2;
      else if (rtState === 3) rtState = 4;
    }
  }

  // Top events per lane (for compact reporting)
  for (const lane of lanesPresent) {
    const byName = new Map();
    for (let i = 0; i < classified.length; i++) {
      const ev = classified[i];
      if (ev.lane !== lane) continue;
      let rec = byName.get(ev.name);
      if (!rec) {
        rec = { name: ev.name, count: 0, totalUs: 0 };
        byName.set(ev.name, rec);
      }
      rec.count += 1;
      rec.totalUs += ev.dur;
    }
    topEventsByLane[lane] = [...byName.values()]
      .map(r => ({ ...r, totalUs: +r.totalUs.toFixed(2) }))
      .sort((a, b) => b.totalUs - a.totalUs)
      .slice(0, 5);
  }

  const steadyPct = (us) => (steadyWallUs > 0 ? +Math.min(100, (us / steadyWallUs) * 100).toFixed(1) : 0);
  const totalPct = (us) => (traceWallUs > 0 ? +Math.min(100, (us / traceWallUs) * 100).toFixed(1) : 0);

  return {
    ok: matchedEvents > 0,
    profiler: 'accel-chrome-trace',
    profileName: profile.name,
    target: profile.target,
    schemaHealth: {
      status: matchedEvents > 0 ? 'ok' : 'partial',
      totalEvents: rawEvents.length,
      timedEvents: timedEvents.length,
      matchedEvents,
      lanesPresent,
      warnings
    },
    summary: {
      traceWallUs,
      steadyWallUs,
      deviceComputeBusyUs,
      deviceUtilPct: steadyPct(deviceComputeBusyUs),
      matrixBusyUs,
      matrixUtilPct: steadyPct(matrixBusyUs),
      sfuBusyUs,
      sfuSharePct: steadyPct(sfuBusyUs),
      dmaDramSramBusyUs,
      dmaH2dBusyUs,
      dmaD2hBusyUs,
      dmaTotalBusyUs,
      dmaSharePct: steadyPct(dmaTotalBusyUs),
      hostFallbackBusyUs,
      hostFallbackSharePct: steadyPct(hostFallbackBusyUs),
      compileBusyUs,
      compileSharePct: totalPct(compileBusyUs),
      coldInitCompileCount,
      coldInitCompileUs,
      coldInitSharePct: totalPct(coldInitCompileUs),
      steadyStateCompileCount,
      steadyStateCompileUs,
      steadyStateCompileSharePct: steadyPct(steadyStateCompileUs),
      syncWaitBusyUs,
      syncWaitSharePct: steadyPct(syncWaitBusyUs),
      syncOverlapComputeUs,
      syncOverlapActiveUs,
      syncIdleUs,
      syncIdleSharePct: steadyPct(syncIdleUs),
      dmaComputeOverlapUs,
      dmaComputeOverlapPct,
      sfuMatrixOverlapUs,
      sfuMatrixOverlapPct,
      fallbackSplits,
      unfusedDramRoundtrips,
      maxWorkingSetBytes,
      explicitSpillEvents,
      totalObservedBytes: bytesSampleCount > 0 ? totalObservedBytes : null,
      laneCounts,
      executionLaneEventCount
    },
    topEventsByLane
  };
}

export function analyzeAccelTraceFile({ tracePath, profilePath = null, profile = null }) {
  const absTrace = path.resolve(tracePath);
  if (!fs.existsSync(absTrace)) {
    throw new Error(`Accelerator trace file not found: ${absTrace}`);
  }
  const resolvedProfile = profile || (profilePath ? loadAccelProfile(profilePath) : null);
  if (!resolvedProfile) {
    throw new Error('Accelerator trace analysis requires `--accel-profile <profile.json>` (mousetrap-accel/1).');
  }
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(absTrace, 'utf8'));
  } catch (err) {
    return {
      ok: false,
      profiler: 'accel-chrome-trace',
      profileName: resolvedProfile.name,
      target: resolvedProfile.target,
      schemaHealth: {
        status: 'invalid',
        totalEvents: 0,
        timedEvents: 0,
        matchedEvents: 0,
        lanesPresent: [],
        warnings: [`Failed to parse accelerator trace JSON (${absTrace}): ${err.message}`]
      },
      summary: null,
      topEventsByLane: {}
    };
  }
  return parseAccelChromeTrace(parsed, resolvedProfile);
}
