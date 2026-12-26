/**
 * mousetrap · Python CPU Sampling Profiler Adapter (`scalene --json` & `py-spy` Speedscope JSON)
 * Zero-dependency parser for low-overhead CPU-only Python profilers:
 *   1. Scalene JSON: line-level Python CPU % vs Native C/C++ % vs GPU % vs memory copy MB/s
 *   2. py-spy Speedscope JSON (`sampled` and `evented` profiles): self/inclusive time + Python vs Native share
 *
 * Works cleanly across Windows (`D:\...\file.py`) and POSIX (`/home/.../file.py`) file paths.
 */
import fs from 'node:fs';
import path from 'node:path';
import { normalizePyFilePath } from './kineto.mjs';

function isNativeFrameFile(file = '', name = '') {
  const f = String(file || '').toLowerCase();
  const n = String(name || '').toLowerCase();
  if (!f || f === '<native>' || f === '[native]') return true;
  if (/\.(?:so(?:\.\d+)*|dll|pyd|dylib|c|cc|cpp|cxx|h|hpp|cu|rs)$/.test(f)) return true;
  if (/libtorch|libcuda|libopenblas|libmkl|numpy|scipy|aten::|c10::/.test(f) && !f.endsWith('.py')) return true;
  if (/^\[native\]|cuda|aten::/.test(n)) return true;
  return false;
}

export function isScaleneJsonObject(obj) {
  return Boolean(obj && typeof obj === 'object' && obj.files && typeof obj.files === 'object' && !Array.isArray(obj.files) && (obj.elapsed_time_sec != null || obj.alloc_samples != null || Object.values(obj.files).some(f => Array.isArray(f?.lines))));
}

export function isSpeedscopeJsonObject(obj) {
  return Boolean(obj && typeof obj === 'object' && obj.shared && Array.isArray(obj.shared.frames) && Array.isArray(obj.profiles));
}

export function isCProfileJsonObject(obj) {
  return Boolean(obj && typeof obj === 'object' && obj.schema === 'mousetrap-cprofile/1' && Array.isArray(obj.entries));
}

export function parseScaleneJson(rawJsonOrObj) {
  const data = typeof rawJsonOrObj === 'string'
    ? JSON.parse(rawJsonOrObj.replace(/^\uFEFF/, ''))
    : rawJsonOrObj;
  if (!isScaleneJsonObject(data)) {
    throw new Error('Unrecognized Scalene JSON format (expected `files` map with `lines` arrays).');
  }

  const elapsedSec = Number(data.elapsed_time_sec || 0) || 0;
  const totalWallUs = +(elapsedSec * 1e6).toFixed(2);

  let totalPyPct = 0;
  let totalNativePct = 0;
  let totalSysPct = 0;
  let totalGpuPct = 0;
  let maxCopyMbS = 0;
  let totalLineRows = 0;
  const matchedFieldsSet = new Set();

  const pickMetric = (obj, k1, k2) => {
    if (obj[k1] != null) { matchedFieldsSet.add(k1); return Number(obj[k1]) || 0; }
    if (obj[k2] != null) { matchedFieldsSet.add(k2); return Number(obj[k2]) || 0; }
    return 0;
  };

  const hotLocations = [];
  for (const [rawFile, fInfo] of Object.entries(data.files || {})) {
    const file = normalizePyFilePath(rawFile);
    const basename = path.posix.basename(file);
    const linesArr = Array.isArray(fInfo?.lines) ? fInfo.lines : [];
    totalLineRows += linesArr.length;
    for (const ln of linesArr) {
      const pyPct = pickMetric(ln, 'n_cpu_percent_python', 'cpu_percent_python');
      const cPct = pickMetric(ln, 'n_cpu_percent_c', 'cpu_percent_c');
      const sysPct = pickMetric(ln, 'n_sys_percent', 'sys_percent');
      const gpuPct = pickMetric(ln, 'n_gpu_percent', 'gpu_percent');
      const copyMbS = pickMetric(ln, 'n_copy_mb_s', 'copy_mb_s');
      const peakMb = pickMetric(ln, 'n_peak_mb', 'peak_mb');
      const wallSharePct = +(pyPct + cPct + sysPct).toFixed(1);

      totalPyPct += pyPct;
      totalNativePct += cPct;
      totalSysPct += sysPct;
      totalGpuPct += gpuPct;
      if (copyMbS > maxCopyMbS) maxCopyMbS = copyMbS;

      if (wallSharePct < 0.5 && copyMbS < 50 && gpuPct < 1) continue;
      const lineNo = Number(ln.lineno || ln.line_no || 0);
      hotLocations.push({
        file,
        basename,
        line: lineNo,
        func: ln.func || '<line>',
        code: String(ln.line || '').trim(),
        wallSharePct,
        pythonPct: +pyPct.toFixed(1),
        nativePct: +cPct.toFixed(1),
        sysPct: +sysPct.toFixed(1),
        gpuPct: +gpuPct.toFixed(1),
        copyMbS: +copyMbS.toFixed(1),
        peakMb: +peakMb.toFixed(1),
        selfUs: totalWallUs > 0 ? +((wallSharePct / 100) * totalWallUs).toFixed(2) : 0
      });
    }
  }

  hotLocations.sort((a, b) => b.wallSharePct - a.wallSharePct || b.copyMbS - a.copyMbS);
  const combinedCpuPct = Math.max(0.1, totalPyPct + totalNativePct + totalSysPct);
  const nativeShareOfCpuPct = +((totalNativePct / combinedCpuPct) * 100).toFixed(1);
  const pythonShareOfCpuPct = +((totalPyPct / combinedCpuPct) * 100).toFixed(1);

  const missingCoreFields = [];
  const warnings = [];
  let schemaStatus = 'ok';
  if (totalLineRows > 0 && totalPyPct === 0 && totalNativePct === 0 && totalSysPct === 0 && totalGpuPct === 0 && maxCopyMbS === 0) {
    schemaStatus = 'partial';
    missingCoreFields.push('cpu_percent_python', 'cpu_percent_c', 'gpu_percent', 'copy_mb_s');
    warnings.push('Scalene JSON had non-empty line arrays, but all CPU/GPU/copy metrics summed to 0; possible Scalene schema drift or empty sample run.');
  }
  const schemaHealth = {
    status: schemaStatus,
    profiler: 'scalene',
    matchedFields: [...matchedFieldsSet],
    missingCoreFields,
    warnings
  };

  return {
    ok: true,
    profiler: 'scalene',
    schemaHealth,
    summary: {
      totalWallUs,
      elapsedSec: +elapsedSec.toFixed(3),
      pythonPct: +totalPyPct.toFixed(1),
      nativePct: +totalNativePct.toFixed(1),
      sysPct: +totalSysPct.toFixed(1),
      gpuPct: +totalGpuPct.toFixed(1),
      pythonShareOfCpuPct,
      nativeShareOfCpuPct,
      maxCopyMbS: +maxCopyMbS.toFixed(1)
    },
    hotLocations
  };
}

function unitToUsMultiplier(unit) {
  const u = String(unit || 'seconds').toLowerCase();
  if (u === 'nanoseconds') return 1e-3;
  if (u === 'microseconds') return 1;
  if (u === 'milliseconds') return 1e3;
  if (u === 'seconds') return 1e6;
  return 1; // none / samples
}

export function parseSpeedscopeJson(rawJsonOrObj) {
  const data = typeof rawJsonOrObj === 'string'
    ? JSON.parse(rawJsonOrObj.replace(/^\uFEFF/, ''))
    : rawJsonOrObj;
  if (!isSpeedscopeJsonObject(data)) {
    throw new Error('Unrecognized Speedscope JSON format (expected `shared.frames` and `profiles`).');
  }

  const frames = data.shared.frames.map(fr => {
    const file = normalizePyFilePath(fr.file || '');
    const name = String(fr.name || '<unknown>');
    return {
      name,
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(fr.line || 0) || 0,
      isNative: isNativeFrameFile(file, name)
    };
  });

  const selfByKey = new Map();
  const totalByKey = new Map();
  let totalWeight = 0;
  let pythonSelfWeight = 0;
  let nativeSelfWeight = 0;
  let unitMult = 1;

  const ensure = (map, fr) => {
    const key = `${fr.file}:${fr.line}:${fr.name}`;
    let rec = map.get(key);
    if (!rec) {
      rec = { ...fr, weight: 0 };
      map.set(key, rec);
    }
    return rec;
  };

  for (const prof of data.profiles) {
    unitMult = unitToUsMultiplier(prof.unit);
    if (prof.type === 'sampled' && Array.isArray(prof.samples)) {
      const weights = Array.isArray(prof.weights) ? prof.weights : [];
      for (let i = 0; i < prof.samples.length; i++) {
        const stack = prof.samples[i];
        const w = Number(weights[i] ?? 1) || 0;
        if (!Array.isArray(stack) || !stack.length || w <= 0) continue;
        totalWeight += w;

        const leaf = frames[stack[stack.length - 1]];
        if (leaf) {
          ensure(selfByKey, leaf).weight += w;
          if (leaf.isNative) nativeSelfWeight += w;
          else pythonSelfWeight += w;
        }
        const seenInStack = new Set();
        for (const fIdx of stack) {
          const fr = frames[fIdx];
          if (!fr) continue;
          const k = `${fr.file}:${fr.line}:${fr.name}`;
          if (seenInStack.has(k)) continue;
          seenInStack.add(k);
          ensure(totalByKey, fr).weight += w;
        }
      }
    } else if (prof.type === 'evented' && Array.isArray(prof.events)) {
      const stack = [];
      for (const ev of prof.events) {
        const at = Number(ev.at || 0);
        if (ev.type === 'O') {
          stack.push({ frame: ev.frame, start: at, childDur: 0 });
        } else if (ev.type === 'C' && stack.length > 0) {
          const top = stack.pop();
          const dur = Math.max(0, at - top.start);
          const selfDur = Math.max(0, dur - top.childDur);
          if (stack.length > 0) stack[stack.length - 1].childDur += dur;
          totalWeight += selfDur;
          const fr = frames[top.frame];
          if (fr) {
            ensure(selfByKey, fr).weight += selfDur;
            ensure(totalByKey, fr).weight += dur;
            if (fr.isNative) nativeSelfWeight += selfDur;
            else pythonSelfWeight += selfDur;
          }
        }
      }
    }
  }

  const denom = Math.max(1e-9, totalWeight);
  const totalWallUs = +(totalWeight * unitMult).toFixed(2);
  const pythonShareOfCpuPct = +((pythonSelfWeight / denom) * 100).toFixed(1);
  const nativeShareOfCpuPct = +((nativeSelfWeight / denom) * 100).toFixed(1);

  // Build hot locations from Python frames (inclusive + self) plus top native frames
  const allKeys = new Set([...selfByKey.keys(), ...totalByKey.keys()]);
  const hotLocations = [];
  const topNativeFrames = [];

  for (const k of allKeys) {
    const selfRec = selfByKey.get(k);
    const totRec = totalByKey.get(k);
    const fr = selfRec || totRec;
    const selfPct = +(((selfRec?.weight || 0) / denom) * 100).toFixed(1);
    const totalPct = +(((totRec?.weight || 0) / denom) * 100).toFixed(1);
    if (fr.isNative) {
      if (selfPct >= 1) {
        topNativeFrames.push({
          name: fr.name,
          file: fr.file,
          selfPct,
          totalUs: +(((selfRec?.weight || 0) * unitMult)).toFixed(2)
        });
      }
      continue;
    }
    if (totalPct < 1 && selfPct < 1) continue;
    hotLocations.push({
      file: fr.file,
      basename: fr.basename,
      line: fr.line,
      func: fr.name,
      code: '',
      wallSharePct: selfPct >= 1 ? selfPct : totalPct,
      selfPct,
      inclusivePct: totalPct,
      pythonPct: selfPct,
      nativePct: Math.max(0, +(totalPct - selfPct).toFixed(1)),
      sysPct: 0,
      gpuPct: 0,
      copyMbS: 0,
      selfUs: +(((selfRec?.weight || 0) * unitMult)).toFixed(2)
    });
  }

  hotLocations.sort((a, b) => b.selfPct - a.selfPct || b.inclusivePct - a.inclusivePct);
  topNativeFrames.sort((a, b) => b.selfPct - a.selfPct);

  const schemaHealth = {
    status: totalWeight > 0 ? 'ok' : 'partial',
    profiler: 'py-spy',
    matchedFields: ['shared.frames', 'profiles', ...(totalWeight > 0 ? ['samples'] : [])],
    missingCoreFields: totalWeight > 0 ? [] : ['samples'],
    warnings: totalWeight > 0 ? [] : ['Speedscope JSON parsed, but total sample/event weight summed to 0.']
  };

  return {
    ok: true,
    profiler: 'py-spy',
    schemaHealth,
    summary: {
      totalWallUs,
      pythonPct: pythonShareOfCpuPct,
      nativePct: nativeShareOfCpuPct,
      pythonShareOfCpuPct,
      nativeShareOfCpuPct,
      maxCopyMbS: 0
    },
    hotLocations,
    topNativeFrames: topNativeFrames.slice(0, 8)
  };
}

export function parseCProfileJson(rawJsonOrObj) {
  const data = typeof rawJsonOrObj === 'string'
    ? JSON.parse(rawJsonOrObj.replace(/^\uFEFF/, ''))
    : rawJsonOrObj;
  if (!isCProfileJsonObject(data)) {
    throw new Error('Unrecognized cProfile JSON format (expected `schema: "mousetrap-cprofile/1"` and `entries`).');
  }

  const isCoreImportBootstrap = (file, func) => (
    /^<frozen importlib/.test(file) ||
    /\/importlib\//.test(file) ||
    /^<frozen zipimport/.test(file) ||
    /^<frozen abc/.test(file) ||
    func === '_find_and_load' ||
    func === '_find_and_load_unlocked' ||
    func === '_load_unlocked' ||
    func === 'exec_module' ||
    func === '_call_with_frames_removed' ||
    (func === '<module>' && /(?:^|\/)(?:site-packages|dist-packages|lib\/python\d|python\d+\/lib)(?:\/|$)/i.test(file)) ||
    /io\.open_code|marshal\.loads|_imp\.create_dynamic|_imp\.exec_dynamic|nt\.stat|posix\.stat|nt\.listdir|posix\.listdir/.test(func)
  );
  const isImportHelperFrame = (file, func) => (
    /^_?add_newdoc/i.test(func) ||
    /(?:^|\/)(?:inspect|typing|pkgutil|sysconfig|site|abc|enum|dataclasses)\.py$/i.test(file) ||
    (/(?:^|\/)(?:site-packages|dist-packages)\//i.test(file) && /(?:^|\/)_?(?:add_newdoc|typing|inspect|docstrings?)[^/]*\.py$/i.test(file))
  );

  const rawEntries = data.entries.map(e => {
    const selfUs = Math.max(0, Number(e.selfUs || 0) || 0);
    const cumUs = Math.max(selfUs, Number(e.cumUs || 0) || 0);
    const file = normalizePyFilePath(e.file || '');
    const func = String(e.func || '<unknown>');
    const isNative = Boolean(e.isNative) || isNativeFrameFile(file, func) || file === '~';
    const isCoreImport = isCoreImportBootstrap(file, func);
    return {
      file,
      basename: file && file !== '~' ? path.posix.basename(file) : '',
      line: Number(e.line || 0) || 0,
      func,
      calls: Number(e.calls || 0) || 0,
      selfUs,
      cumUs,
      isNative,
      isCoreImport,
      isImport: isCoreImport
    };
  });

  const rawTotalSelfUs = rawEntries.reduce((s, e) => s + e.selfUs, 0);
  const rawWallRef = Math.max(rawTotalSelfUs, Number(data.totalWallUs || 0) || 0);
  const maxImportCumUs = rawEntries
    .filter(e => e.isCoreImport && (/^<frozen importlib|\/importlib\//.test(e.file) || e.func === '_find_and_load' || e.func === '_find_and_load_unlocked' || e.func === 'exec_module'))
    .reduce((m, e) => Math.max(m, e.cumUs), 0);
  const maxImportCumPct = rawWallRef > 0 ? +((maxImportCumUs / rawWallRef) * 100).toFixed(1) : 0;

  // When importlib inclusive time is non-trivial (>=25% of wall), transitive import-time helper frames
  // (inspect, typing, _add_newdoc, etc.) belong to module import bootstrap rather than steady-state work.
  if (maxImportCumPct >= 25) {
    for (const e of rawEntries) {
      if (!e.isImport && isImportHelperFrame(e.file, e.func)) {
        e.isImport = true;
      }
    }
  }

  const importSelfUs = rawEntries.filter(e => e.isImport).reduce((s, e) => s + e.selfUs, 0);
  const nonImportUs = Math.max(0, rawTotalSelfUs - importSelfUs);
  const importBootstrapSharePct = rawWallRef > 0 ? +((importSelfUs / rawWallRef) * 100).toFixed(1) : 0;
  const hasNonImportEntries = rawEntries.some(e => !e.isImport && e.selfUs > 0);
  const importDiluted = importBootstrapSharePct > 50 || (hasNonImportEntries && (importBootstrapSharePct >= 30 || maxImportCumPct >= 50));
  const entries = nonImportUs > 0 ? rawEntries.filter(e => !e.isImport) : rawEntries;

  let totalSelfUs = 0;
  let pythonSelfUs = 0;
  let nativeSelfUs = 0;
  let maxMicroDispatchCalls = 0;
  for (const e of entries) {
    totalSelfUs += e.selfUs;
    if (e.isNative) nativeSelfUs += e.selfUs;
    else pythonSelfUs += e.selfUs;
    if (e.calls >= 1000 && (e.selfUs / e.calls) < 20) {
      if (e.calls > maxMicroDispatchCalls) maxMicroDispatchCalls = e.calls;
    }
  }

  const denom = Math.max(1e-9, totalSelfUs || Number(data.totalWallUs || 0) || 1);
  const pythonShareOfCpuPct = +((pythonSelfUs / denom) * 100).toFixed(1);
  const nativeShareOfCpuPct = +((nativeSelfUs / denom) * 100).toFixed(1);

  const hotLocations = [];
  const topNativeFrames = [];

  for (const e of entries) {
    const selfPct = Math.min(100, +((e.selfUs / denom) * 100).toFixed(1));
    const adjCumUs = (importDiluted && e.func === '<module>')
      ? Math.max(e.selfUs, e.cumUs - importSelfUs)
      : e.cumUs;
    const cumPct = Math.min(100, +((adjCumUs / denom) * 100).toFixed(1));
    if (e.isNative) {
      if (selfPct >= 1) {
        topNativeFrames.push({
          name: e.func,
          file: e.file,
          selfPct,
          calls: e.calls,
          avgUs: e.calls > 0 ? +(e.selfUs / e.calls).toFixed(2) : null,
          totalUs: +e.selfUs.toFixed(2)
        });
      }
      continue;
    }
    if (e.func === '<module>' && cumPct >= 95 && selfPct < 5) continue;
    if (cumPct < 1 && selfPct < 1) continue;
    // Attribute Python vs native share honestly: if global workload is native-dominated (>=80%)
    // and this frame's own Python self-time is tiny (<15%), mark its delegated time as native.
    const nativeDominated = nativeShareOfCpuPct >= 80 && selfPct < 15;
    const pythonPct = nativeDominated ? selfPct : +((cumPct * (pythonShareOfCpuPct / 100))).toFixed(1);
    const nativePct = nativeDominated ? Math.max(0, +(cumPct - selfPct).toFixed(1)) : +((cumPct * (nativeShareOfCpuPct / 100))).toFixed(1);
    hotLocations.push({
      file: e.file,
      basename: e.basename,
      line: e.line,
      func: e.func,
      code: '',
      wallSharePct: cumPct,
      selfPct,
      inclusivePct: cumPct,
      pythonPct,
      nativePct,
      sysPct: 0,
      gpuPct: 0,
      copyMbS: 0,
      calls: e.calls,
      selfUs: +e.selfUs.toFixed(2)
    });
  }

  hotLocations.sort((a, b) => b.inclusivePct - a.inclusivePct || b.selfPct - a.selfPct);
  topNativeFrames.sort((a, b) => b.selfPct - a.selfPct);

  const schemaHealth = {
    status: entries.length > 0 && totalSelfUs > 0 ? 'ok' : 'partial',
    profiler: 'cprofile',
    matchedFields: ['entries', ...(totalSelfUs > 0 ? ['selfUs'] : [])],
    missingCoreFields: entries.length > 0 && totalSelfUs > 0 ? [] : ['selfUs'],
    warnings: entries.length > 0 && totalSelfUs > 0 ? [] : ['cProfile JSON contained zero timed entries.']
  };

  const tensorLayouts = (Array.isArray(data.tensorLayouts) ? data.tensorLayouts : []).map(tl => {
    const file = normalizePyFilePath(tl.file || '');
    const shape = Array.isArray(tl.shape) ? tl.shape.map(Number) : [];
    const strides = Array.isArray(tl.strides) ? tl.strides.map(Number) : [];
    let innerStride = Number(tl.innerStride ?? tl.inner_stride);
    if (!Number.isFinite(innerStride)) {
      innerStride = 1;
      for (let i = shape.length - 1; i >= 0; i--) {
        if (shape[i] > 1 && strides[i] != null) { innerStride = strides[i]; break; }
      }
    }
    const isContiguous = tl.is_contiguous !== undefined ? Boolean(tl.is_contiguous) : Boolean(tl.isContiguous ?? true);
    const dynamicShape = Boolean(tl.dynamic_shape ?? tl.dynamicShape ?? false);
    const ptrMod128 = tl.ptr_mod_128 !== undefined ? tl.ptr_mod_128 : (tl.ptrMod128 ?? null);
    return {
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(tl.line || 0) || 0,
      func: String(tl.func || '<unknown>'),
      argName: String(tl.argName || tl.arg_name || 'arg'),
      shape,
      strides,
      innerStride,
      itemsize: Number(tl.itemsize || 0) || 0,
      is_contiguous: isContiguous,
      isContiguous,
      ptr_mod_128: ptrMod128,
      ptrMod128,
      device: String(tl.device || 'cpu'),
      dtype: String(tl.dtype || ''),
      dynamic_shape: dynamicShape,
      dynamicShape
    };
  });

  const returnAliases = (Array.isArray(data.returnAliases) ? data.returnAliases : []).map(ra => {
    const file = normalizePyFilePath(ra.file || '');
    return {
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(ra.line || 0) || 0,
      callee: String(ra.callee || '<unknown>'),
      matchedArgPosition: Number(ra.matchedArgPosition ?? 0),
      matchedArgName: ra.matchedArgName ? String(ra.matchedArgName) : null,
      dataPtr: ra.dataPtr ? String(ra.dataPtr) : null,
      isInPlaceAlias: Boolean(ra.isInPlaceAlias ?? true)
    };
  });

  const runtimeSlotClobbers = (Array.isArray(data.runtimeSlotClobbers) ? data.runtimeSlotClobbers : []).map(sc => {
    const file = normalizePyFilePath(sc.file || '');
    return {
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(sc.line || 0) || 0,
      func: String(sc.func || '<unknown>'),
      container: String(sc.container || '<return>'),
      dataPtr: sc.dataPtr ? String(sc.dataPtr) : null,
      collidingIndices: Array.isArray(sc.collidingIndices) ? sc.collidingIndices.map(Number) : [],
      sampledLen: Number(sc.sampledLen || 0) || 0,
      repeatedReturnCallees: Array.isArray(sc.repeatedReturnCallees) ? sc.repeatedReturnCallees.map(String) : []
    };
  });

  const runtimePtrMoves = (Array.isArray(data.runtimePtrMoves) ? data.runtimePtrMoves : []).map(pm => {
    const file = normalizePyFilePath(pm.file || '');
    return {
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(pm.line || 0) || 0,
      callee: String(pm.callee || '<unknown>'),
      kind: pm.kind ? String(pm.kind) : 'arg_inplace_realloc',
      argPosition: Number(pm.argPosition ?? 0),
      argName: pm.argName ? String(pm.argName) : null,
      ...(pm.attrName ? { attrName: String(pm.attrName) } : {}),
      ...(pm.stableHits != null ? { stableHits: Number(pm.stableHits) } : {}),
      entryPtr: pm.entryPtr ? String(pm.entryPtr) : null,
      exitPtr: pm.exitPtr ? String(pm.exitPtr) : null
    };
  });

  const runtimeAttrRebindWarnings = (Array.isArray(data.runtimeAttrRebindWarnings) ? data.runtimeAttrRebindWarnings : []).map(rw => {
    const file = normalizePyFilePath(rw.file || '');
    return {
      file,
      basename: file ? path.posix.basename(file) : '',
      line: Number(rw.line || 0) || 0,
      callee: String(rw.callee || '<unknown>'),
      kind: rw.kind ? String(rw.kind) : 'partial_sibling_attr_rebind',
      argPosition: Number(rw.argPosition ?? 0),
      argName: rw.argName ? String(rw.argName) : null,
      attrName: rw.attrName ? String(rw.attrName) : null,
      pinnedSiblings: Array.isArray(rw.pinnedSiblings) ? rw.pinnedSiblings.map(String) : [],
      entryPtr: rw.entryPtr ? String(rw.entryPtr) : null,
      exitPtr: rw.exitPtr ? String(rw.exitPtr) : null
    };
  });

  return {
    ok: true,
    profiler: 'cprofile',
    schemaHealth,
    summary: {
      totalWallUs: +denom.toFixed(2),
      threadsProfiled: Number(data.threadsProfiled || 1),
      sniffLayoutsEnabled: data.sniffLayoutsEnabled !== false,
      importBootstrapSharePct,
      importBootstrapCumPct: maxImportCumPct,
      importDiluted,
      maxMicroDispatchCalls,
      pythonPct: pythonShareOfCpuPct,
      nativePct: nativeShareOfCpuPct,
      pythonShareOfCpuPct,
      nativeShareOfCpuPct,
      maxCopyMbS: 0,
      tensorLayoutCount: tensorLayouts.length,
      returnAliasCount: returnAliases.length,
      runtimeSlotClobberCount: runtimeSlotClobbers.length,
      runtimePtrMoveCount: runtimePtrMoves.length,
      runtimeAttrRebindWarningCount: runtimeAttrRebindWarnings.length
    },
    hotLocations,
    topNativeFrames: topNativeFrames.slice(0, 8),
    tensorLayouts,
    returnAliases,
    runtimeSlotClobbers,
    runtimePtrMoves,
    runtimeAttrRebindWarnings
  };
}

export function analyzeCpuProfFile({ profPath, format = 'auto' }) {
  const raw = fs.readFileSync(path.resolve(profPath), 'utf8');
  const data = JSON.parse(raw.replace(/^\uFEFF/, ''));
  if (format === 'scalene' || (format === 'auto' && isScaleneJsonObject(data))) {
    return parseScaleneJson(data);
  }
  if (format === 'py-spy' || format === 'speedscope' || (format === 'auto' && isSpeedscopeJsonObject(data))) {
    return parseSpeedscopeJson(data);
  }
  if (format === 'cprofile' || (format === 'auto' && isCProfileJsonObject(data))) {
    return parseCProfileJson(data);
  }
  throw new Error(`Unrecognized Python CPU profiler JSON: ${profPath} (expected Scalene, py-spy Speedscope, or mousetrap-cprofile/1 JSON).`);
}
