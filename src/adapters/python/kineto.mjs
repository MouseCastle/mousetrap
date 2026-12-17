/**
 * mousetrap · PyTorch Profiler Kineto Chrome Trace JSON Adapter (IR v0.3)
 * Zero-dependency parser for `torch.profiler.profile(with_stack=True).export_chrome_trace(...)`.
 *
 * Mechanically correlates:
 *   Python `file:line` (`python_function`)
 *     <-> CPU ops (`cpu_op`: aten::*) & CUDA runtime (`cuda_runtime`: launch/sync/memcpy)
 *     <-> GPU device execution (`kernel`, `gpu_memcpy`) via `corr` / `correlation` ID.
 *
 * Works cross-platform (Windows `D:\...\file.py(42): fn` and POSIX `/.../file.py(42): fn`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { demangleCudaSymbolShort, evaluateLaunchGeometry } from '../native/cuda.mjs';

function parseKinetoDim3(raw) {
  if (Array.isArray(raw)) {
    const nums = raw.map(Number).filter(n => Number.isFinite(n) && n > 0);
    if (nums.length === 0) return null;
    return { dims: nums, total: nums.reduce((a, b) => a * b, 1) };
  }
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
    return { dims: [raw], total: Math.floor(raw) };
  }
  if (typeof raw === 'string') {
    const nums = (raw.match(/\d+/g) || []).map(Number).filter(n => Number.isFinite(n) && n > 0);
    if (nums.length > 0) return { dims: nums, total: nums.reduce((a, b) => a * b, 1) };
  }
  return null;
}

export function normalizePyFilePath(rawPath) {
  return String(rawPath || '').replace(/\\/g, '/').trim();
}

/**
 * Parses Kineto python_function event names like:
 *   "D:\\repo\\model.py(42): forward"
 *   "/home/user/model.py(42): forward"
 *   "model.py(42): <listcomp>"
 */
export function parsePythonFrameName(name) {
  const s = String(name || '').trim();
  const m = s.match(/^(.+?)\((\d+)\):\s*(.+)$/);
  if (!m) return null;
  const file = normalizePyFilePath(m[1]);
  const line = Number(m[2]);
  const func = m[3].trim();
  if (!Number.isFinite(line) || line <= 0) return null;
  return { file, basename: path.posix.basename(file), line, func };
}

function mergeIntervalsDurationUs(intervals) {
  if (!intervals.length) return 0;
  const sorted = [...intervals].sort((a, b) => a[0] - b[0]);
  let total = 0;
  let [curS, curE] = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    const [s, e] = sorted[i];
    if (s <= curE) {
      if (e > curE) curE = e;
    } else {
      total += (curE - curS);
      curS = s;
      curE = e;
    }
  }
  total += (curE - curS);
  return +total.toFixed(2);
}

/**
 * Find innermost enclosing Python frame on the same thread for timestamp `ts`.
 * `frames` for a tid are sorted by `ts` ascending (narrowest span wins on nested calls).
 */
function findEnclosingPyFrame(frames, ts) {
  if (!frames || !frames.length) return null;
  // Binary search rightmost frame with frame.ts <= ts
  let lo = 0;
  let hi = frames.length - 1;
  let right = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].ts <= ts) { right = mid; lo = mid + 1; }
    else hi = mid - 1;
  }
  if (right < 0) return null;
  // Walk backwards across active ancestors (capped window to stay O(depth))
  let best = null;
  const floorIdx = Math.max(0, right - 64);
  for (let i = right; i >= floorIdx; i--) {
    const f = frames[i];
    if (f.endTs >= ts) {
      if (!best || f.dur < best.dur) best = f;
    }
  }
  return best;
}

export function isKinetoTraceObject(obj) {
  const evs = Array.isArray(obj) ? obj : (Array.isArray(obj?.traceEvents) ? obj.traceEvents : null);
  if (!evs || evs.length === 0) return false;
  const sample = evs.slice(0, 60);
  return sample.some(e => e && typeof e === 'object' && typeof e.ph === 'string' && typeof e.cat === 'string');
}

export function parseKinetoTrace(rawJsonOrObj, opts = {}) {
  const data = typeof rawJsonOrObj === 'string'
    ? JSON.parse(rawJsonOrObj.replace(/^\uFEFF/, ''))
    : rawJsonOrObj;
  const events = Array.isArray(data) ? data : (Array.isArray(data?.traceEvents) ? data.traceEvents : null);
  if (!events) {
    throw new Error('Unrecognized Kineto Chrome Trace JSON (expected `traceEvents` array or JSON event array).');
  }

  const pyFramesByTid = new Map();
  const cpuOps = [];
  const cudaRuntime = [];
  const gpuKernels = [];
  const gpuMemcpys = [];
  const gpuByCorr = new Map(); // corr -> { kernelUs, kernelNames[], memcpyUs, h2dUs, d2hUs, pageableMemcpyUs, bytes }

  let minTs = Infinity;
  let maxEndTs = -Infinity;

  // Single pass: keep only mechanical fields, drop heavy args immediately
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (!e || e.ph !== 'X') continue;
    const ts = Number(e.ts);
    const dur = Number(e.dur);
    if (!Number.isFinite(ts) || !Number.isFinite(dur) || dur < 0) continue;
    const endTs = ts + dur;
    const cat = String(e.cat || '').toLowerCase();
    const name = String(e.name || '');
    const tid = String(e.tid ?? '0');
    const args = e.args || {};
    const corr = args.correlation ?? args.corr ?? args['External id'] ?? null;

    if (cat === 'python_function' || cat === 'cpu_op' || cat === 'cuda_runtime' || cat === 'cuda_driver' || cat === 'kernel' || cat === 'gpu_memcpy' || cat === 'memcpy') {
      if (ts < minTs) minTs = ts;
      if (endTs > maxEndTs) maxEndTs = endTs;
    }

    if (cat === 'python_function') {
      const parsed = parsePythonFrameName(name);
      if (!parsed) continue;
      const frame = { ...parsed, ts, dur, endTs, tid };
      if (!pyFramesByTid.has(tid)) pyFramesByTid.set(tid, []);
      pyFramesByTid.get(tid).push(frame);
    } else if (cat === 'kernel') {
      const shortName = demangleCudaSymbolShort(name.split('(')[0].replace(/^void\s+/, '').trim());
      const gridParsed = parseKinetoDim3(args.grid);
      const blockParsed = parseKinetoDim3(args.block);
      const rawSmem = args['shared memory'] ?? args.shared_memory ?? args.sharedMemory ?? null;
      const sharedMemoryBytes = rawSmem != null && Number.isFinite(Number(rawSmem)) ? Math.max(0, Number(rawSmem)) : null;
      const rawRegs = args['registers per thread'] ?? args.registers_per_thread ?? args.registersPerThread ?? null;
      const registersPerThread = rawRegs != null && Number.isFinite(Number(rawRegs)) ? Math.max(0, Number(rawRegs)) : null;
      const rec = {
        name,
        shortName,
        ts,
        dur,
        endTs,
        corr,
        grid: gridParsed?.dims || null,
        totalBlocks: gridParsed?.total || null,
        block: blockParsed?.dims || null,
        threadsPerBlock: blockParsed?.total || null,
        sharedMemoryBytes,
        registersPerThread
      };
      gpuKernels.push(rec);
      if (corr != null) {
        let g = gpuByCorr.get(corr);
        if (!g) { g = { kernelUs: 0, kernelNames: [], memcpyUs: 0, h2dUs: 0, d2hUs: 0, pageableMemcpyUs: 0, bytes: 0 }; gpuByCorr.set(corr, g); }
        g.kernelUs += dur;
        g.kernelNames.push(shortName);
      }
    } else if (cat === 'gpu_memcpy' || cat === 'memcpy') {
      const low = name.toLowerCase();
      const isH2D = /htod|host-to-device|h2d/.test(low);
      const isD2H = /dtoh|device-to-host|d2h/.test(low);
      const isPageable = /pageable/.test(low) || args.pinned === false;
      const bytes = Number(args.bytes || 0) || 0;
      const rec = { name, ts, dur, endTs, corr, isH2D, isD2H, isPageable, bytes };
      gpuMemcpys.push(rec);
      if (corr != null) {
        let g = gpuByCorr.get(corr);
        if (!g) { g = { kernelUs: 0, kernelNames: [], memcpyUs: 0, h2dUs: 0, d2hUs: 0, pageableMemcpyUs: 0, bytes: 0 }; gpuByCorr.set(corr, g); }
        g.memcpyUs += dur;
        if (isH2D) g.h2dUs += dur;
        if (isD2H) g.d2hUs += dur;
        if (isPageable) g.pageableMemcpyUs += dur;
        g.bytes += bytes;
      }
    } else if (cat === 'cuda_runtime' || cat === 'cuda_driver') {
      cudaRuntime.push({ name, ts, dur, endTs, tid, corr });
    } else if (cat === 'cpu_op') {
      const inputDims = Array.isArray(args['Input Dims']) ? args['Input Dims'] : (Array.isArray(args.input_dims) ? args.input_dims : null);
      const inputStrides = Array.isArray(args['Input Strides']) ? args['Input Strides'] : (Array.isArray(args.input_strides) ? args.input_strides : null);
      const inputTypes = Array.isArray(args['Input type'])
        ? args['Input type']
        : (Array.isArray(args['Input Type']) ? args['Input Type'] : (Array.isArray(args.input_types) ? args.input_types : null));
      cpuOps.push({ name, ts, dur, endTs, tid, corr, inputDims, inputStrides, inputTypes });
    }
  }

  for (const list of pyFramesByTid.values()) {
    list.sort((a, b) => a.ts - b.ts || b.dur - a.dur);
  }

  const traceWallUs = (Number.isFinite(minTs) && Number.isFinite(maxEndTs) && maxEndTs > minTs)
    ? +(maxEndTs - minTs).toFixed(2)
    : 0;

  const gpuIntervals = [
    ...gpuKernels.map(k => [k.ts, k.endTs]),
    ...gpuMemcpys.map(m => [m.ts, m.endTs])
  ];
  const gpuBusyUs = mergeIntervalsDurationUs(gpuIntervals);
  const gpuIdleGapUs = +Math.max(0, traceWallUs - gpuBusyUs).toFixed(2);
  const gpuUtilizationPct = traceWallUs > 0 ? +((gpuBusyUs / traceWallUs) * 100).toFixed(1) : 0;

  // Aggregate per-location Python attributions
  const locMap = new Map(); // `${file}:${line}` -> stats
  const getLoc = (frame) => {
    const key = `${frame.file}:${frame.line}`;
    let loc = locMap.get(key);
    if (!loc) {
      loc = {
        file: frame.file,
        basename: frame.basename,
        line: frame.line,
        func: frame.func,
        calls: 0,
        pyWallUs: 0,
        cpuOpUs: 0,
        syncUs: 0,
        syncCalls: 0,
        launchUs: 0,
        launchCount: 0,
        gpuKernelUs: 0,
        memcpyUs: 0,
        h2dUs: 0,
        d2hUs: 0,
        pageableMemcpyUs: 0,
        atenCopyUs: 0,
        events: new Set(),
        kernels: new Map(),
        nonContiguousOps: [],
        hiddenCopyOps: [],
        misalignedGemmOps: []
      };
      locMap.set(key, loc);
    }
    return loc;
  };

  // Account Python frame durations
  for (const frames of pyFramesByTid.values()) {
    for (const f of frames) {
      const loc = getLoc(f);
      loc.calls += 1;
      loc.pyWallUs += f.dur;
    }
  }

  let totalSyncUs = 0;
  let totalLaunchUs = 0;
  let totalLaunchCount = 0;
  let totalAllocUs = 0;
  let totalSyncMemcpyApiUs = 0;

  // Correlate CUDA runtime APIs to enclosing Python frames + correlated GPU work
  for (const rt of cudaRuntime) {
    const frames = pyFramesByTid.get(rt.tid);
    const frame = findEnclosingPyFrame(frames, rt.ts);
    const loc = frame ? getLoc(frame) : null;
    const isSync = /(?:cuda(?:Stream|Device|Event|Ctx)|cu(?:Stream|Ctx|Event))Synchronize\b/i.test(rt.name);
    const isLaunch = /(?:cudaLaunchKernel(?:ExC?)?|cuLaunchKernel(?:Ex)?|cudaGraphLaunch|cuGraphLaunch)\b/i.test(rt.name);
    const isSyncMemcpy = /^(?:cuda|cu)Memcpy(?:2D|3D|Peer|HtoD|DtoH)?(?:_v\d+)?$/i.test(rt.name);
    const isAlloc = /^(?:cuda(?:Malloc|Free|HostAlloc)|cuMemAlloc)/i.test(rt.name);

    if (isSync) {
      totalSyncUs += rt.dur;
      if (loc) { loc.syncUs += rt.dur; loc.syncCalls += 1; loc.events.add(rt.name); }
    } else if (isLaunch) {
      totalLaunchUs += rt.dur;
      totalLaunchCount += 1;
      if (loc) { loc.launchUs += rt.dur; loc.launchCount += 1; loc.events.add(rt.name); }
    } else if (isSyncMemcpy) {
      totalSyncMemcpyApiUs += rt.dur;
      if (loc) { loc.memcpyUs += rt.dur; loc.events.add(rt.name); }
    } else if (isAlloc) {
      totalAllocUs += rt.dur;
      if (loc) loc.events.add(rt.name);
    }

    if (loc && rt.corr != null && gpuByCorr.has(rt.corr)) {
      const g = gpuByCorr.get(rt.corr);
      loc.gpuKernelUs += g.kernelUs;
      loc.memcpyUs += g.memcpyUs;
      loc.h2dUs += g.h2dUs;
      loc.d2hUs += g.d2hUs;
      loc.pageableMemcpyUs += g.pageableMemcpyUs;
      if (g.h2dUs > 0) loc.events.add('Memcpy HtoD');
      if (g.d2hUs > 0) loc.events.add('Memcpy DtoH');
      for (const kn of g.kernelNames) {
        loc.kernels.set(kn, (loc.kernels.get(kn) || 0) + g.kernelUs / g.kernelNames.length);
      }
    }
  }

  // Helper: check if Kineto (dims, strides) represents a non-contiguous >=2D layout
  const inspectOpLayout = (dims, strides) => {
    if (!Array.isArray(dims) || !Array.isArray(strides) || dims.length < 2 || dims.length !== strides.length) return null;
    const dArr = dims.map(Number);
    const sArr = strides.map(Number);
    if (dArr.some(x => !Number.isFinite(x)) || sArr.some(x => !Number.isFinite(x))) return null;
    const nonTrivialCount = dArr.filter(d => d > 1).length;
    if (nonTrivialCount < 2) return null;
    let innerStride = 1;
    for (let i = dArr.length - 1; i >= 0; i--) {
      if (dArr[i] > 1) { innerStride = sArr[i]; break; }
    }
    if (innerStride > 1) {
      return { dims: dArr, strides: sArr, innerStride };
    }
    return null;
  };

  // Index correlated CUDA runtime launches by thread for tight `[op.ts, op.endTs]` window matching
  const rtByTid = new Map();
  for (const rt of cudaRuntime) {
    if (rt.corr == null || !gpuByCorr.has(rt.corr)) continue;
    if (!rtByTid.has(rt.tid)) rtByTid.set(rt.tid, []);
    rtByTid.get(rt.tid).push(rt);
  }
  const getKernelsForOp = (op) => {
    if (op.corr != null && gpuByCorr.has(op.corr)) {
      return gpuByCorr.get(op.corr).kernelNames;
    }
    const list = rtByTid.get(op.tid) || [];
    const matched = [];
    for (const rt of list) {
      if (rt.ts >= op.ts && rt.ts <= op.endTs) {
        for (const kn of gpuByCorr.get(rt.corr).kernelNames) {
          if (!matched.includes(kn)) matched.push(kn);
        }
      }
    }
    return matched;
  };

  // Attribute cpu_op (aten::copy_, aten::contiguous, Input Strides, GEMM alignment) to enclosing Python frame
  let totalAtenCopyUs = 0;
  let nonContiguousOpCount = 0;
  let misalignedGemmCount = 0;
  const GEMM_OP_RE = /aten::(?:mm|bmm|addmm|linear|matmul)\b/i;
  const LOW_PREC_TYPE_RE = /float16|half|bfloat16|bf16|fp16|c10::half/i;
  const UNALIGNED_KERNEL_RE = /(?:^|[_-])(?:align[12]|notaligned|unaligned)(?:$|[_-])/i;

  for (const op of cpuOps) {
    const frames = pyFramesByTid.get(op.tid);
    const frame = findEnclosingPyFrame(frames, op.ts);
    if (!frame) continue;
    const loc = getLoc(frame);
    loc.cpuOpUs += op.dur;
    if (/aten::(?:copy_|contiguous|_to_copy|clone)/i.test(op.name)) {
      loc.atenCopyUs += op.dur;
      totalAtenCopyUs += op.dur;
      loc.events.add(op.name);
      if (/aten::(?:contiguous|_to_copy|clone)/i.test(op.name) && loc.hiddenCopyOps.length < 8) {
        loc.hiddenCopyOps.push({ op: op.name, durUs: +op.dur.toFixed(2) });
      }
    } else if (/aten::(?:_local_scalar_dense|nonzero|_unique|cat|stack|empty|zeros)/i.test(op.name)) {
      loc.events.add(op.name);
    }

    // Check Input Dims / Input Strides for non-contiguous views
    if (Array.isArray(op.inputDims) && Array.isArray(op.inputStrides)) {
      const nInputs = Math.min(op.inputDims.length, op.inputStrides.length);
      for (let k = 0; k < nInputs; k++) {
        const nc = inspectOpLayout(op.inputDims[k], op.inputStrides[k]);
        if (nc) {
          nonContiguousOpCount++;
          if (loc.nonContiguousOps.length < 8) {
            const dtype = Array.isArray(op.inputTypes) && op.inputTypes[k] ? String(op.inputTypes[k]) : '';
            loc.nonContiguousOps.push({ op: op.name, inputIndex: k, ...nc, dtype });
          }
          loc.events.add(`non_contiguous:${op.name}`);
          break;
        }
      }
    }

    // Check GEMM ops (aten::mm/bmm/addmm/linear) for Tensor Core misalignment or align1/align2 fallback kernels.
    // Never flag batch/token count M == 1 (e.g. single-token LLM decode `[1, 4096] x [4096, 4096]`).
    if (GEMM_OP_RE.test(op.name)) {
      const corrKernels = getKernelsForOp(op);
      const unalignedKernel = corrKernels.find(kn => UNALIGNED_KERNEL_RE.test(kn)) || null;
      const types = Array.isArray(op.inputTypes) ? op.inputTypes.map(String) : [];
      const isLowPrec = types.some(t => LOW_PREC_TYPE_RE.test(t)) ||
        corrKernels.some(kn => /fp16|bf16|f16|half|h1688|s1688/i.test(kn));

      let dimIssue = null;
      if (isLowPrec && Array.isArray(op.inputDims)) {
        const isLinear = /aten::linear\b/i.test(op.name);
        const isAddmm = /aten::addmm\b/i.test(op.name);
        const matDims = op.inputDims.filter(d => Array.isArray(d) && d.length >= 2);
        const dimA = isAddmm ? op.inputDims[1] : matDims[0];
        const dimB = isAddmm ? op.inputDims[2] : matDims[1];

        const checkKN = [];
        if (Array.isArray(dimA) && dimA.length >= 2) {
          const K = Number(dimA[dimA.length - 1]);
          if (Number.isFinite(K) && K > 0) checkKN.push({ axis: 'K', val: K, dims: dimA });
        }
        if (Array.isArray(dimB) && dimB.length >= 2) {
          if (isLinear) {
            // weight is [out_features (N), in_features (K)]
            const N = Number(dimB[dimB.length - 2]);
            const K = Number(dimB[dimB.length - 1]);
            if (Number.isFinite(N) && N > 0) checkKN.push({ axis: 'N', val: N, dims: dimB });
            if (Number.isFinite(K) && K > 0) checkKN.push({ axis: 'K', val: K, dims: dimB });
          } else {
            // B is [..., K, N]
            const K = Number(dimB[dimB.length - 2]);
            const N = Number(dimB[dimB.length - 1]);
            if (Number.isFinite(K) && K > 0) checkKN.push({ axis: 'K', val: K, dims: dimB });
            if (Number.isFinite(N) && N > 0) checkKN.push({ axis: 'N', val: N, dims: dimB });
          }
        }
        const bad = checkKN.find(x => x.val % 8 !== 0);
        if (bad) {
          dimIssue = `FP16/BF16 GEMM ${bad.axis}=${bad.val} in [${bad.dims.join(', ')}] not divisible by 8 (breaks 16B Tensor Core MMA alignment)`;
        }
      }
      if (!dimIssue && isLowPrec && Array.isArray(op.inputStrides)) {
        for (let k = 0; k < op.inputStrides.length; k++) {
          const s = op.inputStrides[k];
          const d = Array.isArray(op.inputDims) ? op.inputDims[k] : null;
          if (!Array.isArray(s) || s.length < 2) continue;
          const rows = Array.isArray(d) && d.length >= 2 ? Number(d[d.length - 2]) : 2;
          if (rows <= 1) continue; // Single-row M=1 vector/decode row does not step across outer row stride
          const ld = Number(s[s.length - 2]);
          if (Number.isFinite(ld) && ld > 1 && ld % 8 !== 0) {
            dimIssue = `FP16/BF16 GEMM leading stride ${ld} not divisible by 8 (breaks 16B Tensor Core alignment)`;
            break;
          }
        }
      }

      if (unalignedKernel || dimIssue) {
        misalignedGemmCount++;
        if (loc.misalignedGemmOps.length < 6) {
          loc.misalignedGemmOps.push({
            op: op.name,
            kernelName: unalignedKernel,
            dims: op.inputDims || null,
            strides: op.inputStrides || null,
            dtype: types.find(t => LOW_PREC_TYPE_RE.test(t)) || (isLowPrec ? 'fp16/bf16' : ''),
            reason: [
              unalignedKernel ? `correlated unaligned kernel \`${unalignedKernel}\`` : null,
              dimIssue
            ].filter(Boolean).join('; ')
          });
        }
        loc.events.add(`misaligned_gemm:${op.name}`);
      }
    }
  }

  const totalGpuKernelUs = +gpuKernels.reduce((a, k) => a + k.dur, 0).toFixed(2);
  const totalMemcpyUs = +gpuMemcpys.reduce((a, m) => a + m.dur, 0).toFixed(2);
  const totalPageableMemcpyUs = +gpuMemcpys.filter(m => m.isPageable).reduce((a, m) => a + m.dur, 0).toFixed(2);
  const avgKernelUs = gpuKernels.length > 0 ? +(totalGpuKernelUs / gpuKernels.length).toFixed(2) : null;

  // Top GPU kernels globally + runtime launch geometry evaluation on hot kernels (>= 10% GPU time)
  const corrToFrame = new Map();
  for (const rt of cudaRuntime) {
    if (rt.corr == null) continue;
    const frames = pyFramesByTid.get(rt.tid);
    const frame = findEnclosingPyFrame(frames, rt.ts);
    if (frame && !corrToFrame.has(rt.corr)) corrToFrame.set(rt.corr, frame);
  }

  const archHint = opts.arch || opts.gpuPreset?.arch || 'sm_86';
  const numSmsHint = opts.numSms ?? opts.gpuPreset?.numSms ?? null;
  const kernelAgg = new Map();
  for (const k of gpuKernels) {
    let rec = kernelAgg.get(k.shortName);
    if (!rec) {
      rec = {
        name: k.name,
        shortName: k.shortName,
        count: 0,
        totalUs: 0,
        grid: k.grid,
        totalBlocks: k.totalBlocks,
        block: k.block,
        threadsPerBlock: k.threadsPerBlock,
        sharedMemoryBytes: k.sharedMemoryBytes,
        registersPerThread: k.registersPerThread,
        frame: k.corr != null ? (corrToFrame.get(k.corr) || null) : null
      };
      kernelAgg.set(k.shortName, rec);
    }
    rec.count += 1;
    rec.totalUs += k.dur;
    if (k.totalBlocks != null && (rec.totalBlocks == null || k.totalBlocks < rec.totalBlocks)) {
      rec.grid = k.grid;
      rec.totalBlocks = k.totalBlocks;
    }
    if (k.threadsPerBlock != null && rec.threadsPerBlock == null) {
      rec.block = k.block;
      rec.threadsPerBlock = k.threadsPerBlock;
    }
    if (k.sharedMemoryBytes != null && (rec.sharedMemoryBytes == null || k.sharedMemoryBytes > rec.sharedMemoryBytes)) {
      rec.sharedMemoryBytes = k.sharedMemoryBytes;
    }
    if (k.registersPerThread != null && (rec.registersPerThread == null || k.registersPerThread > rec.registersPerThread)) {
      rec.registersPerThread = k.registersPerThread;
    }
    if (!rec.frame && k.corr != null && corrToFrame.has(k.corr)) {
      rec.frame = corrToFrame.get(k.corr);
    }
  }
  const launchGeometryFindings = [];
  const topKernels = [...kernelAgg.values()]
    .sort((a, b) => b.totalUs - a.totalUs)
    .slice(0, 12)
    .map(k => {
      const totalUs = +k.totalUs.toFixed(2);
      const avgUs = +(k.totalUs / k.count).toFixed(2);
      const gpuSharePct = totalGpuKernelUs > 0 ? +((k.totalUs / totalGpuKernelUs) * 100).toFixed(1) : 100;
      const hasGeom = k.totalBlocks != null || k.threadsPerBlock != null || k.sharedMemoryBytes != null || k.registersPerThread != null;
      let launchGeometry = null;
      if (hasGeom && gpuSharePct >= 10) {
        launchGeometry = evaluateLaunchGeometry({
          kernelName: k.shortName,
          totalBlocks: k.totalBlocks,
          threadsPerBlock: k.threadsPerBlock,
          registers: k.registersPerThread,
          dynamicSmemBytes: k.sharedMemoryBytes || 0,
          arch: archHint,
          numSms: numSmsHint
        });
        if (launchGeometry.verdict) {
          for (const f of launchGeometry.findings) {
            launchGeometryFindings.push({
              verdict: f.verdict,
              kernelName: k.shortName,
              gpuSharePct,
              totalUs,
              file: k.frame?.file || null,
              basename: k.frame?.basename || k.shortName,
              line: k.frame?.line || 0,
              func: k.frame?.func || k.shortName,
              evidence: f.message,
              action: f.action,
              launchGeometry
            });
          }
        }
      }
      return {
        name: k.name,
        shortName: k.shortName,
        count: k.count,
        totalUs,
        avgUs,
        gpuSharePct,
        ...(k.grid ? { grid: k.grid, totalBlocks: k.totalBlocks } : {}),
        ...(k.block ? { block: k.block, threadsPerBlock: k.threadsPerBlock } : {}),
        ...(k.sharedMemoryBytes != null ? { sharedMemoryBytes: k.sharedMemoryBytes } : {}),
        ...(k.registersPerThread != null ? { registersPerThread: k.registersPerThread } : {}),
        ...(launchGeometry?.runtimeOccupancy ? { runtimeOccupancy: launchGeometry.runtimeOccupancy } : {}),
        ...(launchGeometry ? { launchGeometry } : {})
      };
    });

  // Format hot Python locations ranked by wall/critical impact
  const denomUs = traceWallUs > 0 ? traceWallUs : Math.max(1, totalGpuKernelUs + totalSyncUs + totalLaunchUs);
  const hotLocations = [...locMap.values()]
    .map(loc => {
      const effectiveUs = Math.max(loc.pyWallUs, loc.syncUs + loc.launchUs + loc.gpuKernelUs + loc.memcpyUs);
      const wallSharePct = +((effectiveUs / denomUs) * 100).toFixed(1);
      const topLocKernels = [...loc.kernels.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([kn, us]) => ({ name: kn, totalUs: +us.toFixed(2) }));
      return {
        file: loc.file,
        basename: loc.basename,
        line: loc.line,
        func: loc.func,
        calls: loc.calls,
        pyWallUs: +loc.pyWallUs.toFixed(2),
        cpuOpUs: +loc.cpuOpUs.toFixed(2),
        syncUs: +loc.syncUs.toFixed(2),
        syncCalls: loc.syncCalls,
        launchUs: +loc.launchUs.toFixed(2),
        launchCount: loc.launchCount,
        gpuKernelUs: +loc.gpuKernelUs.toFixed(2),
        avgKernelUs: loc.launchCount > 0 ? +(loc.gpuKernelUs / loc.launchCount).toFixed(2) : null,
        memcpyUs: +loc.memcpyUs.toFixed(2),
        h2dUs: +loc.h2dUs.toFixed(2),
        d2hUs: +loc.d2hUs.toFixed(2),
        pageableMemcpyUs: +loc.pageableMemcpyUs.toFixed(2),
        atenCopyUs: +loc.atenCopyUs.toFixed(2),
        wallSharePct,
        events: [...loc.events],
        topKernels: topLocKernels,
        nonContiguousOps: loc.nonContiguousOps,
        hiddenCopyOps: loc.hiddenCopyOps,
        misalignedGemmOps: loc.misalignedGemmOps
      };
    })
    .sort((a, b) => b.wallSharePct - a.wallSharePct || (b.syncUs + b.launchUs + b.gpuKernelUs) - (a.syncUs + a.launchUs + a.gpuKernelUs));

  const matchedFields = [];
  if (pyFramesByTid.size > 0) matchedFields.push('python_function');
  if (cpuOps.length > 0) matchedFields.push('cpu_op');
  if (cudaRuntime.length > 0) matchedFields.push('cuda_runtime');
  if (gpuKernels.length > 0) matchedFields.push('kernel');
  if (gpuMemcpys.length > 0) matchedFields.push('gpu_memcpy');

  const missingCoreFields = [];
  const warnings = [];
  let schemaStatus = 'ok';
  if ((gpuKernels.length > 0 || cpuOps.length > 0) && pyFramesByTid.size === 0) {
    schemaStatus = 'partial';
    missingCoreFields.push('python_function');
    warnings.push('No python_function frames found in Kineto trace; capture with torch.profiler.profile(..., with_stack=True) for file:line attribution.');
  } else if (gpuKernels.length === 0 && cpuOps.length === 0 && cudaRuntime.length === 0 && pyFramesByTid.size === 0) {
    schemaStatus = 'mismatch';
    missingCoreFields.push('python_function', 'cpu_op', 'kernel');
    warnings.push('Kineto JSON contained traceEvents but no recognized python_function, cpu_op, cuda_runtime/cuda_driver, or kernel X-events.');
  }
  const schemaHealth = {
    status: schemaStatus,
    profiler: 'kineto',
    matchedFields,
    missingCoreFields,
    warnings
  };

  return {
    ok: true,
    profiler: 'kineto',
    schemaHealth,
    summary: {
      traceWallUs,
      gpuBusyUs,
      gpuIdleGapUs,
      gpuUtilizationPct,
      totalGpuKernelUs,
      kernelInstances: gpuKernels.length,
      avgKernelUs,
      totalSyncUs: +totalSyncUs.toFixed(2),
      totalLaunchUs: +totalLaunchUs.toFixed(2),
      totalLaunchCount,
      totalAllocUs: +totalAllocUs.toFixed(2),
      totalSyncMemcpyApiUs: +totalSyncMemcpyApiUs.toFixed(2),
      totalMemcpyUs,
      totalPageableMemcpyUs,
      totalAtenCopyUs: +totalAtenCopyUs.toFixed(2),
      nonContiguousOpCount,
      misalignedGemmCount,
      nativeKernelSharePct: traceWallUs > 0 ? +((gpuBusyUs / traceWallUs) * 100).toFixed(1) : 0
    },
    topKernels,
    hotLocations,
    ...(launchGeometryFindings.length > 0 ? { launchGeometryFindings } : {})
  };
}

export function analyzeKinetoTraceFile({ tracePath, gpuPreset = null, arch = null, numSms = null }) {
  const raw = fs.readFileSync(path.resolve(tracePath), 'utf8');
  return parseKinetoTrace(raw, { gpuPreset, arch, numSms });
}
