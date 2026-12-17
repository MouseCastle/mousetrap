/**
 * mousetrap · CUDA & PTX Adapter (`nvcc -cubin -Xptxas -v` + `-ptx -lineinfo`, plus direct `.ptx` analysis)
 * Cross-platform (Windows with auto MSVC `-ccbin` + Linux with system `g++`).
 *
 * Extracts strictly factual mechanical GPU metrics (zero fake coalescing guesses):
 *   - ptxas resource report: registers, local spill bytes, static smem, stack frame, cmem, barriers
 *   - Arch-aware 4-factor theoretical SM occupancy (registers, smem, blockDim, maxBlocks/SM) + limitingFactor
 *   - Real inference kernel PTX instruction mix: Tensor Core (mma/wgmma), FP16/BF16/DP4A/CVT,
 *     vectorized global loads (v2/v4), cp.async / TMA / ldmatrix, bar.sync / mbarrier / shfl.sync
 *   - Honest uncertainty flags whenever runtime/launch facts (blockDim, dynamic smem, ptxas, ncu coalescing) are absent
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { resolveMsvcToolchain } from './msvc.mjs';

let cachedNvcc = null;

function withEnglishLocale(baseEnv = process.env) {
  return {
    ...baseEnv,
    LC_ALL: 'C',
    LANG: 'C',
    LANGUAGE: 'C',
    VSLANG: '1033'
  };
}

/**
 * Hardware SM resource limits by compute capability (NVIDIA CUDA Programming Guide / Occupancy Calculator).
 * All sm_70+ architectures allocate 256 registers per warp across 4 SM sub-partitions (warp schedulers).
 */
export const CUDA_ARCH_SPECS = {
  sm_70:  { arch: 'sm_70',  name: 'Volta',           maxWarpsPerSm: 64, maxBlocksPerSm: 32, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 98304,  smemAllocUnit: 256 },
  sm_75:  { arch: 'sm_75',  name: 'Turing',          maxWarpsPerSm: 32, maxBlocksPerSm: 16, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 65536,  smemAllocUnit: 256 },
  sm_80:  { arch: 'sm_80',  name: 'Ampere (A100)',   maxWarpsPerSm: 64, maxBlocksPerSm: 32, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 167936, smemAllocUnit: 128 },
  sm_86:  { arch: 'sm_86',  name: 'Ampere (GA10x)',  maxWarpsPerSm: 48, maxBlocksPerSm: 16, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 102400, smemAllocUnit: 128 },
  sm_87:  { arch: 'sm_87',  name: 'Ampere (Orin)',   maxWarpsPerSm: 48, maxBlocksPerSm: 16, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 167936, smemAllocUnit: 128 },
  sm_89:  { arch: 'sm_89',  name: 'Ada Lovelace',    maxWarpsPerSm: 48, maxBlocksPerSm: 24, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 102400, smemAllocUnit: 128 },
  sm_90:  { arch: 'sm_90',  name: 'Hopper (H100)',   maxWarpsPerSm: 64, maxBlocksPerSm: 32, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 233472, smemAllocUnit: 128 },
  sm_100: { arch: 'sm_100', name: 'Blackwell (B200)',maxWarpsPerSm: 64, maxBlocksPerSm: 32, regsPerSm: 65536, maxRegsPerThread: 255, regAllocUnit: 256, subPartitions: 4, maxSmemBytes: 233472, smemAllocUnit: 128 }
};

export function resolveArchSpec(arch = 'sm_86') {
  const norm = String(arch || 'sm_86').trim().toLowerCase()
    .replace(/^compute_/, 'sm_')
    .replace(/^sm_(\d+)[a-z]$/, 'sm_$1');
  if (CUDA_ARCH_SPECS[norm]) return { ...CUDA_ARCH_SPECS[norm], specExact: true };
  return { ...CUDA_ARCH_SPECS.sm_86, arch: norm || 'sm_86', specExact: false };
}

export function resolveNvccToolchain(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return { bin: explicitPath, compiler: 'nvcc' };
  if (cachedNvcc) return cachedNvcc;

  const tryBin = (bin) => {
    const r = spawnSync(bin, ['--version'], { env: withEnglishLocale(), encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
    if (r.error || r.status !== 0) return null;
    const verM = `${r.stdout || ''}\n${r.stderr || ''}`.match(/release\s+(\d+\.\d+)/i);
    return { bin, compiler: 'nvcc', version: verM ? verM[1] : 'nvcc', isa: 'ptx', platform: process.platform };
  };

  let found = tryBin('nvcc');
  if (!found && process.platform === 'win32' && process.env.CUDA_PATH) {
    const c = path.join(process.env.CUDA_PATH, 'bin', 'nvcc.exe');
    if (fs.existsSync(c)) found = tryBin(c);
  } else if (!found && process.env.CUDA_PATH) {
    const c = path.join(process.env.CUDA_PATH, 'bin', 'nvcc');
    if (fs.existsSync(c)) found = tryBin(c);
  }
  if (!found && process.platform === 'win32') {
    const base = path.join(process.env.ProgramFiles || 'C:\\Program Files', 'NVIDIA GPU Computing Toolkit', 'CUDA');
    if (fs.existsSync(base)) {
      for (const v of fs.readdirSync(base).sort().reverse()) {
        const c = path.join(base, v, 'bin', 'nvcc.exe');
        if (fs.existsSync(c)) { found = tryBin(c); if (found) break; }
      }
    }
  }
  cachedNvcc = found;
  return found;
}

export function parsePtxasReport(output) {
  const map = new Map();
  let cur = null;
  for (const ln of String(output || '').split(/\r?\n/)) {
    const km = ln.match(/Compiling entry function '([^']+)'/);
    if (km) {
      cur = km[1];
      map.set(cur, {
        registers: 0,
        spillStores: 0,
        spillLoads: 0,
        stackFrameBytes: 0,
        smemBytes: 0,
        cmemBytes: 0,
        barriers: 0
      });
      continue;
    }
    if (!cur) continue;
    const rec = map.get(cur);
    const sp = ln.match(/(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads/);
    if (sp) { rec.spillStores = parseInt(sp[1], 10); rec.spillLoads = parseInt(sp[2], 10); }
    const st = ln.match(/(\d+)\s+bytes stack frame/);
    if (st) rec.stackFrameBytes = parseInt(st[1], 10);
    const rg = ln.match(/Used\s+(\d+)\s+registers/);
    if (rg) rec.registers = parseInt(rg[1], 10);
    const sm = ln.match(/(\d+)\s+bytes smem/);
    if (sm) rec.smemBytes = parseInt(sm[1], 10);
    const cm = ln.match(/(\d+)\s+bytes cmem\[0\]/);
    if (cm) rec.cmemBytes = parseInt(cm[1], 10);
    const br = ln.match(/used\s+(\d+)\s+barriers/);
    if (br) rec.barriers = parseInt(br[1], 10);
  }
  return map;
}

export function parsePtxHeader(ptxText) {
  const txt = String(ptxText || '');
  const verM = txt.match(/^\s*\.version\s+([0-9.]+)/m);
  const tgtM = txt.match(/^\s*\.target\s+(sm_\w+)/m);
  const externSmemSymbols = [];
  const extRe = /\.extern\s+\.shared\b[^;\n]*\b([A-Za-z_.$][\w.$]*)\s*\[\s*\]\s*;/g;
  let em;
  while ((em = extRe.exec(txt)) !== null) {
    if (!externSmemSymbols.includes(em[1])) externSmemSymbols.push(em[1]);
  }
  return {
    ptxVersion: verM ? verM[1] : null,
    targetArch: tgtM ? tgtM[1] : null,
    externSmemSymbols
  };
}

function parseNtidDirective(body, directive) {
  const re = new RegExp(`\\.${directive}\\s+(\\d+)(?:\\s*,\\s*(\\d+))?(?:\\s*,\\s*(\\d+))?`);
  const m = body.match(re);
  if (!m) return null;
  const x = parseInt(m[1], 10);
  const y = m[2] ? parseInt(m[2], 10) : 1;
  const z = m[3] ? parseInt(m[3], 10) : 1;
  return x * y * z;
}

function estimatePtxStaticSmemBytes(body) {
  const typeBytes = {
    b8: 1, s8: 1, u8: 1,
    b16: 2, s16: 2, u16: 2, f16: 2, bf16: 2,
    b32: 4, s32: 4, u32: 4, f32: 4,
    b64: 8, s64: 8, u64: 8, f64: 8,
    b128: 16
  };
  let total = 0;
  const re = /^\s*\.shared\b(?![^\n]*\.extern)[^\n;]*\.(b8|s8|u8|b16|s16|u16|f16|bf16|b32|s32|u32|f32|b64|s64|u64|f64|b128)\s+[^;\n]+;/gm;
  let m;
  while ((m = re.exec(body)) !== null) {
    const elemSize = typeBytes[m[1]] || 4;
    const arrM = m[0].match(/\[\s*(\d+)\s*\]/);
    const count = arrM ? parseInt(arrM[1], 10) : 1;
    total += elemSize * count;
  }
  return total;
}

function countGlobalOps(body, opKind) {
  const re = new RegExp(`\\b${opKind}\\.global(?:\\.[A-Za-z0-9_]+)*\\b`, 'g');
  let scalar = 0;
  let vec = 0;
  let m;
  while ((m = re.exec(body)) !== null) {
    if (/\.v[24]\b/.test(m[0])) vec++;
    else scalar++;
  }
  return { scalar, vec };
}

export function demangleCudaSymbolShort(name) {
  const s = String(name || '');
  const m = s.match(/^_Z(?:N)?(\d+)([A-Za-z_]\w*)/);
  if (!m) return s;
  const len = parseInt(m[1], 10);
  const base = m[2].slice(0, len);
  if (!base) return s;
  const rest = s.slice(m[0].length - (m[2].length - base.length));
  const isTpl = rest.startsWith('I');
  return isTpl ? `${base}<...>` : base;
}

function findMatchingPtxBrace(text, openIdx) {
  let depth = 0;
  let inLineComment = false;
  let inBlockComment = false;
  let inStr = false;
  for (let i = openIdx; i < text.length; i++) {
    const ch = text[i];
    const nxt = text[i + 1];
    if (inLineComment) { if (ch === '\n') inLineComment = false; continue; }
    if (inBlockComment) { if (ch === '*' && nxt === '/') { inBlockComment = false; i++; } continue; }
    if (inStr) { if (ch === '\\') { i++; continue; } if (ch === '"') inStr = false; continue; }
    if (ch === '/' && nxt === '/') { inLineComment = true; i++; continue; }
    if (ch === '/' && nxt === '*') { inBlockComment = true; i++; continue; }
    if (ch === '"') { inStr = true; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

function parsePtxOperands(rest) {
  return String(rest || '')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean);
}

/**
 * Forward register-provenance pass inside a PTX `.entry` body:
 * detects `%tid.x` (including global tid `blockIdx.x * blockDim.x + threadIdx.x`)
 * multiplied by a `.param`-loaded runtime register feeding `ld.global` / `st.global`.
 */
export function analyzePtxRuntimeStride(body) {
  const tidRegs = new Set(['%tid.x']);
  const tyRegs = new Set(['%tid.y', '%tid.z']);
  const paramRegs = new Map();   // reg -> paramSymbol
  const stridedRegs = new Map(); // reg -> { kind, paramReg, paramName, mulInst }
  const hits = [];

  const clean = String(body || '')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, '');

  for (const rawStmt of clean.split(/[;\n]/)) {
    const stmt = rawStmt.replace(/^@!?%p\d+\s+/, '').trim();
    if (!stmt || stmt.startsWith('.') || stmt.endsWith(':')) continue;

    // 1. Parameter load: `ld.param.u32 %r2, [stride_param]`
    const ldParamM = stmt.match(/^ld\.param(?:\.[a-z0-9]+)+\s+(%[A-Za-z0-9_]+)\s*,\s*\[([^\]]+)\]/);
    if (ldParamM) {
      paramRegs.set(ldParamM[1], ldParamM[2].trim());
      continue;
    }

    // 2. Global memory load/store: check whether address register carries runtime stride
    const globMemM = stmt.match(/^(?:ld|st)\.global(?:\.[a-z0-9]+)+[^\[]*\[\s*(%[A-Za-z0-9_]+)/);
    if (globMemM) {
      const addrReg = globMemM[1];
      if (stridedRegs.has(addrReg)) {
        const info = stridedRegs.get(addrReg);
        hits.push({ ...info, memInst: stmt });
      }
      continue;
    }

    // 3. `mov` / `cvt`: propagate tidRegs, tyRegs, paramRegs, stridedRegs
    const movCvtM = stmt.match(/^(?:mov|cvt)(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (movCvtM) {
      const ops = parsePtxOperands(movCvtM[1]);
      if (ops.length >= 2) {
        const [dst, src] = ops;
        if (tidRegs.has(src)) tidRegs.add(dst);
        if (tyRegs.has(src)) tyRegs.add(dst);
        if (paramRegs.has(src)) paramRegs.set(dst, paramRegs.get(src));
        if (stridedRegs.has(src)) stridedRegs.set(dst, stridedRegs.get(src));
      }
      continue;
    }

    // 4. `mul` / `mad`: detect `tidReg * paramReg` (or propagate `stridedReg * const` element scale)
    const mulMadM = stmt.match(/^(mul|mad)(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (mulMadM) {
      const op = mulMadM[1];
      const ops = parsePtxOperands(mulMadM[2]);
      if (ops.length >= 3) {
        const [dst, a, b, c] = ops;
        const aTid = tidRegs.has(a);
        const bTid = tidRegs.has(b);
        const aParam = paramRegs.has(a);
        const bParam = paramRegs.has(b);

        if ((aTid && bParam) || (bTid && aParam)) {
          const pReg = aParam ? a : b;
          const pName = paramRegs.get(pReg);
          const hasUnitTy = op === 'mad' && c && tyRegs.has(c);
          stridedRegs.set(dst, {
            kind: hasUnitTy ? 'definite-uncoalesced' : 'parametric-stride',
            paramReg: pReg,
            paramName: pName,
            mulInst: stmt
          });
        } else if (op === 'mad' && c && tidRegs.has(c) && !aTid && !bTid) {
          // Standard global thread ID: `mad.lo.s32 %r_gid, %ctaid.x, %ntid.x, %r_tx`
          tidRegs.add(dst);
        } else if (op === 'mad' && c && tyRegs.has(c) && !tidRegs.has(a) && !tidRegs.has(b)) {
          tyRegs.add(dst);
        } else if (stridedRegs.has(a) || stridedRegs.has(b)) {
          const base = stridedRegs.get(a) || stridedRegs.get(b);
          const upgraded = (op === 'mad' && c && tyRegs.has(c))
            ? { ...base, kind: 'definite-uncoalesced' }
            : base;
          stridedRegs.set(dst, upgraded);
        }
      }
      continue;
    }

    // 5. `shl`: propagate stridedRegs (e.g. byte-offset `shl.b64 %rd_off, %rd_idx, 2`)
    const shlM = stmt.match(/^shl(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (shlM) {
      const ops = parsePtxOperands(shlM[1]);
      if (ops.length >= 3) {
        const [dst, src] = ops;
        if (stridedRegs.has(src)) stridedRegs.set(dst, stridedRegs.get(src));
        else if (paramRegs.has(src)) paramRegs.set(dst, paramRegs.get(src));
      }
      continue;
    }

    // 6. `add` / `sub`: propagate tidRegs / stridedRegs (upgrade to definite-uncoalesced if added to %tid.y!)
    const addSubM = stmt.match(/^(?:add|sub)(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (addSubM) {
      const ops = parsePtxOperands(addSubM[1]);
      if (ops.length >= 3) {
        const [dst, a, b] = ops;
        if (stridedRegs.has(a) || stridedRegs.has(b)) {
          const base = stridedRegs.get(a) || stridedRegs.get(b);
          const other = stridedRegs.has(a) ? b : a;
          const upgraded = tyRegs.has(other)
            ? { ...base, kind: 'definite-uncoalesced' }
            : base;
          stridedRegs.set(dst, upgraded);
        } else if (tidRegs.has(a) || tidRegs.has(b)) {
          tidRegs.add(dst);
        } else if (tyRegs.has(a) || tyRegs.has(b)) {
          tyRegs.add(dst);
        }
      }
    }
  }

  if (hits.length === 0) return null;
  const anyDefinite = hits.some(h => h.kind === 'definite-uncoalesced');
  const instructions = [];
  for (const h of hits) {
    if (h.mulInst && !instructions.includes(h.mulInst)) instructions.push(h.mulInst);
    if (h.memInst && !instructions.includes(h.memInst)) instructions.push(h.memInst);
    if (instructions.length >= 6) break;
  }
  return {
    kind: anyDefinite ? 'definite-uncoalesced' : 'parametric-stride',
    paramReg: hits[0].paramReg,
    paramName: hits[0].paramName,
    instructions
  };
}

/**
 * Detect backward branch loop spans in PTX, in-loop conditional branches (data-dependent warp
 * divergence risk), and global atomic/reduction instructions (L2 atomic contention risk).
 */
function analyzePtxLoopDivergenceAndAtomics(body) {
  const clean = String(body || '')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, '');
  const lines = clean.split(/\r?\n/).map(l => l.trim());

  const labelPos = new Map();
  for (let i = 0; i < lines.length; i++) {
    const lm = lines[i].match(/^(\$?[A-Za-z0-9_.$]+):/);
    if (lm && !labelPos.has(lm[1])) {
      labelPos.set(lm[1], i);
    }
  }

  const loopSpans = [];
  const branches = [];
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (!ln || ln.startsWith('.')) continue;
    const bm = ln.match(/^(?:(@!?%p\d+)\s+)?bra(?:\.(uni))?\s+(\$?[A-Za-z0-9_.$]+)\s*;?/);
    if (!bm) continue;
    const isPredicated = Boolean(bm[1]);
    const isUniform = Boolean(bm[2]);
    const target = bm[3];
    const targetIdx = labelPos.get(target);
    const isBackEdge = targetIdx != null && targetIdx < i;
    if (isBackEdge) {
      loopSpans.push({ start: targetIdx, end: i, label: target });
    }
    branches.push({ lineIdx: i, isPredicated, isUniform, target, isBackEdge });
  }

  let loopCondBranches = 0;
  for (const b of branches) {
    if (!b.isPredicated || b.isUniform) continue;
    // Exclude loop back-edges themselves; count conditional branches strictly inside any loop span
    if (b.isBackEdge) continue;
    const insideLoop = loopSpans.some(sp => b.lineIdx > sp.start && b.lineIdx < sp.end);
    if (insideLoop) loopCondBranches++;
  }

  const globalAtomics = (clean.match(/\b(?:atom|red)\.global\b/g) || []).length;
  return {
    loopCount: loopSpans.length,
    loopCondBranches,
    globalAtomics,
    ptxRisk: {
      dataDependentBranch: loopCondBranches > 0,
      globalAtomicContention: globalAtomics > 0
    }
  };
}

export function parsePtxEntries(ptxText) {
  const txt = String(ptxText || '');
  const header = parsePtxHeader(txt);
  const blocks = new Map();
  const entryHdrRe = /^[ \t]*(?:\.(?:visible|weak)\s+)?\.entry\s+([A-Za-z_.$][\w.$]*)\s*\(/gm;
  let em;
  while ((em = entryHdrRe.exec(txt)) !== null) {
    const kName = em[1];
    const openBraceIdx = txt.indexOf('{', entryHdrRe.lastIndex);
    if (openBraceIdx < 0) continue;
    const closeBraceIdx = findMatchingPtxBrace(txt, openBraceIdx);
    const body = txt.slice(em.index, closeBraceIdx + 1);
    entryHdrRe.lastIndex = closeBraceIdx + 1;

    const ldGlob = countGlobalOps(body, 'ld');
    const stGlob = countGlobalOps(body, 'st');
    const hasNarrowGlobalLoads = /\bld\.global(?:\.[a-z0-9]+)*\.(?:b8|u8|s8|b16|u16|s16|f16|bf16)\b/.test(body);
    const ldShared = (body.match(/\bld\.shared\b/g) || []).length;
    const stShared = (body.match(/\bst\.shared\b/g) || []).length;
    const ldMatrix = (body.match(/\b(?:ldmatrix|stmatrix)\./g) || []).length;
    const cpAsync = (body.match(/\bcp\.async\.(?:ca|cg)\b/g) || []).length;
    const tmaAsync = (body.match(/\bcp\.async\.bulk(?:\.tensor)?\b/g) || []).length;
    const ldLocal = (body.match(/\bld\.local\b/g) || []).length;
    const stLocal = (body.match(/\bst\.local\b/g) || []).length;

    const tensorCoreMma = (body.match(/\b(?:mma\.sync|wmma\.mma)\./g) || []).length;
    const tensorCoreWgmma = (body.match(/\b(?:wgmma\.mma_async|tcgen05\.mma)\./g) || []).length;
    const fmaF32 = (body.match(/\b(?:fma|mad)\.(?:rn|rz|rm|rp)\.f32\b/g) || []).length;
    const fmaF16Bf16 = (body.match(/\b(?:fma|mad)\.(?:rn|rz|rm|rp)\.(?:f16|f16x2|bf16|bf16x2)\b/g) || []).length;
    const dp4aInt8 = (body.match(/\bdp[24]a\./g) || []).length;
    const cvtOps = (body.match(/\bcvt\./g) || []).length;
    const sfuDivOps = (body.match(/\b(?:div|rcp|sqrt|rsqrt|ex2|lg2|sin|cos)\.(?:rn|rz|approx|ftz)/g) || []).length;

    const barSync = (body.match(/\b(?:bar|barrier)\.(?:sync|arrive)\b/g) || []).length;
    const mbarrier = (body.match(/\bmbarrier\./g) || []).length;
    const warpShuffle = (body.match(/\bshfl\.sync\./g) || []).length;
    const atomics = (body.match(/\b(?:atom|red)\.(?:global|shared)\b/g) || []).length;
    const condBranches = (body.match(/@!?%p\d+\s+bra\b/g) || []).length;

    const maxntid = parseNtidDirective(body, 'maxntid');
    const reqntid = parseNtidDirective(body, 'reqntid');
    const minctasmM = body.match(/\.minnctapersm\s+(\d+)/);
    const minnctapersm = minctasmM ? parseInt(minctasmM[1], 10) : null;
    const refsExternSmem = header.externSmemSymbols.some(sym => body.includes(sym));
    const hasDynamicSmem = /\.extern\s+\.shared\b/.test(body) || refsExternSmem;
    const ptxStaticSmemBytes = estimatePtxStaticSmemBytes(body);

    const ldGlobalTotal = ldGlob.scalar + ldGlob.vec;
    const globalVecRatioPct = ldGlobalTotal > 0 ? Math.round((ldGlob.vec / ldGlobalTotal) * 100) : null;

    const runtimeStride = analyzePtxRuntimeStride(body);
    const loopDivAtom = analyzePtxLoopDivergenceAndAtomics(body);

    const ptxLines = body
      .split(/\r?\n/)
      .map(l => l.trim())
      .filter(l => l && !l.startsWith('.loc') && !l.startsWith('//'));

    blocks.set(kName, {
      launchBounds: { reqntid, maxntid, minnctapersm },
      hasDynamicSmem,
      ptxStaticSmemBytes,
      runtimeStride,
      ptxRisk: loopDivAtom.ptxRisk,
      compute: {
        tensorCoreMma,
        tensorCoreWgmma,
        fmaF32,
        fmaF16Bf16,
        dp4aInt8,
        cvtOps,
        sfuDivOps
      },
      memory: {
        ldGlobalScalar: ldGlob.scalar,
        ldGlobalVec: ldGlob.vec,
        stGlobalScalar: stGlob.scalar,
        stGlobalVec: stGlob.vec,
        ldShared,
        stShared,
        ldMatrix,
        cpAsync,
        tmaAsync,
        ldLocal,
        stLocal,
        globalVecRatioPct,
        hasNarrowGlobalLoads
      },
      syncControl: {
        barSync,
        mbarrier,
        warpShuffle,
        atomics,
        globalAtomics: loopDivAtom.globalAtomics,
        condBranches,
        loopCondBranches: loopDivAtom.loopCondBranches,
        loopCount: loopDivAtom.loopCount
      },
      snippet: ptxLines.slice(0, 28)
    });
  }
  return blocks;
}

/**
 * Arch-aware 4-factor theoretical SM occupancy calculator (NVIDIA Occupancy Calculator model).
 * Evaluates all four hardware constraints: registers, shared memory (static + dynamic),
 * blockDim (warps/block), and max resident blocks/SM.
 */
export function estimateSmOccupancy({
  arch = 'sm_86',
  registers = null,
  staticSmemBytes = 0,
  dynamicSmemBytes = 0,
  blockDim = null,
  launchBounds = null,
  hasDynamicSmem = false
} = {}) {
  const spec = resolveArchSpec(arch);
  const uncertainty = [];

  if (!spec.specExact) {
    uncertainty.push(`Unknown arch '${arch}'; fell back to sm_86 resource table.`);
  }

  let effBlockDim = null;
  let blockDimSource = 'explicit';
  if (blockDim != null && blockDim > 0) {
    effBlockDim = Math.trunc(blockDim);
  } else if (launchBounds?.reqntid > 0) {
    effBlockDim = launchBounds.reqntid;
    blockDimSource = 'reqntid';
  } else if (launchBounds?.maxntid > 0) {
    effBlockDim = launchBounds.maxntid;
    blockDimSource = 'maxntid';
  } else {
    effBlockDim = 256;
    blockDimSource = 'assumed_256';
    uncertainty.push('blockDim not specified and no .reqntid/.maxntid in PTX; occupancy assumes 256 threads/block (pass --block-dim).');
  }

  if (hasDynamicSmem && (!dynamicSmemBytes || dynamicSmemBytes <= 0)) {
    uncertainty.push('Kernel declares extern __shared__; pass --dynamic-smem <bytes> for exact smem-limited occupancy.');
  }

  const warpsPerBlock = Math.max(1, Math.ceil(effBlockDim / 32));
  const blocksByWarps = Math.floor(spec.maxWarpsPerSm / warpsPerBlock);
  const blocksByMaxBlocks = spec.maxBlocksPerSm;

  const totalSmemBytes = (staticSmemBytes || 0) + (dynamicSmemBytes || 0);
  let blocksBySmem = Infinity;
  if (totalSmemBytes > 0) {
    const alignedSmem = Math.ceil(totalSmemBytes / spec.smemAllocUnit) * spec.smemAllocUnit;
    blocksBySmem = Math.floor(spec.maxSmemBytes / alignedSmem);
  }

  let blocksByRegs = Infinity;
  const hasRegisters = typeof registers === 'number' && registers > 0;
  if (hasRegisters) {
    if (registers > spec.maxRegsPerThread) {
      blocksByRegs = 0;
    } else {
      const regsPerWarp = Math.ceil((registers * 32) / spec.regAllocUnit) * spec.regAllocUnit;
      const regsPerSub = Math.floor(spec.regsPerSm / spec.subPartitions);
      const maxWarpsByReg = Math.floor(regsPerSub / regsPerWarp) * spec.subPartitions;
      blocksByRegs = Math.floor(maxWarpsByReg / warpsPerBlock);
    }
  } else if (registers === null) {
    uncertainty.push('PTX-only analysis without ptxas report: register count and local spill bytes are unknown (pass --ptxas-log or compile .cu).');
  }

  const activeBlocksPerSm = Math.min(blocksByWarps, blocksByMaxBlocks, blocksByRegs, blocksBySmem);
  const activeWarpsPerSm = Math.min(spec.maxWarpsPerSm, activeBlocksPerSm * warpsPerBlock);
  const occupancyPct = hasRegisters || blocksBySmem < blocksByWarps || blocksByMaxBlocks < blocksByWarps
    ? Math.min(100, Math.round((activeWarpsPerSm / spec.maxWarpsPerSm) * 100))
    : null;

  const limiters = [];
  if (activeWarpsPerSm < spec.maxWarpsPerSm) {
    if (hasRegisters && blocksByRegs === activeBlocksPerSm && blocksByRegs < blocksByWarps) limiters.push('registers');
    if (Number.isFinite(blocksBySmem) && blocksBySmem === activeBlocksPerSm && blocksBySmem < blocksByWarps) limiters.push('smem');
    if (blocksByMaxBlocks === activeBlocksPerSm && blocksByMaxBlocks * warpsPerBlock < spec.maxWarpsPerSm) limiters.push('maxBlocks');
    if (blocksByWarps === activeBlocksPerSm && blocksByWarps * warpsPerBlock < spec.maxWarpsPerSm) limiters.push('blockDim');
  }
  const limitingFactor = limiters[0] || (occupancyPct === null ? 'unknown' : 'none');

  return {
    arch: spec.arch,
    archName: spec.name,
    blockDim: effBlockDim,
    blockDimSource,
    warpsPerBlock,
    maxWarpsPerSm: spec.maxWarpsPerSm,
    activeBlocksPerSm,
    activeWarpsPerSm,
    occupancyPct,
    limitingFactor,
    limiters,
    limits: {
      byWarps: blocksByWarps,
      byMaxBlocks: blocksByMaxBlocks,
      byRegs: Number.isFinite(blocksByRegs) ? blocksByRegs : null,
      bySmem: Number.isFinite(blocksBySmem) ? blocksBySmem : null
    },
    totalSmemBytes,
    maxSmemBytes: spec.maxSmemBytes,
    uncertainty
  };
}

/**
 * Evaluate runtime GPU launch geometry cliffs on hot kernels (>= 10% GPU time):
 *   1. GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF: dynamic smem drops occupancy <= 25% (from >= 50%) or exceeds 48 KB default limit
 *   2. GPU_TINY_GRID_UNDERUTILIZED: totalBlocks < floor(0.5 * numSms) when SM count is known
 *   3. GPU_WAVE_QUANTIZATION_TAIL: 2..4 waves with a nearly-empty final wave (tailBlocks / waveCapacity <= 0.25)
 */
export function evaluateLaunchGeometry({
  kernelName = '',
  totalBlocks = null,
  threadsPerBlock = null,
  registers = null,
  staticSmemBytes = 0,
  dynamicSmemBytes = 0,
  totalSmemBytes = null,
  arch = 'sm_86',
  numSms = null,
  activeBlocksPerSm = null,
  occupancyLimitWarps = null,
  theoreticalOccupancyPct = null,
  achievedOccupancyPct = null
} = {}) {
  const spec = resolveArchSpec(arch);
  const effBlockDim = Number.isFinite(Number(threadsPerBlock)) && Number(threadsPerBlock) > 0
    ? Number(threadsPerBlock)
    : null;
  const effStaticSmem = Math.max(0, Number(staticSmemBytes) || 0);
  const explicitDynSmem = Math.max(0, Number(dynamicSmemBytes) || 0);
  const effDynamicSmem = explicitDynSmem > 0
    ? explicitDynSmem
    : (Number(totalSmemBytes) > 0 && effStaticSmem === 0 ? Number(totalSmemBytes) : 0);

  let runtimeOccupancy = null;
  let baselineNoDynOccupancy = null;
  const hasResourceInputs = (registers != null && Number.isFinite(Number(registers))) ||
    effDynamicSmem > 0 || effStaticSmem > 0 || effBlockDim != null;

  if (hasResourceInputs) {
    runtimeOccupancy = estimateSmOccupancy({
      registers: registers != null ? Number(registers) : null,
      staticSmemBytes: effStaticSmem,
      dynamicSmemBytes: effDynamicSmem,
      blockDim: effBlockDim || 256,
      arch: spec.arch
    });
    if (effDynamicSmem > 0) {
      baselineNoDynOccupancy = estimateSmOccupancy({
        registers: registers != null ? Number(registers) : null,
        staticSmemBytes: effStaticSmem,
        dynamicSmemBytes: 0,
        blockDim: effBlockDim || 256,
        arch: spec.arch
      });
    }
  }

  let effActiveBlocksPerSm = Number.isFinite(Number(activeBlocksPerSm)) && Number(activeBlocksPerSm) >= 1
    ? Math.floor(Number(activeBlocksPerSm))
    : null;

  const warpsPerBlock = effBlockDim ? Math.max(1, Math.ceil(effBlockDim / 32)) : null;
  if (effActiveBlocksPerSm == null && occupancyLimitWarps != null && warpsPerBlock) {
    const byLim = Math.floor(Number(occupancyLimitWarps) / warpsPerBlock);
    if (byLim >= 1) effActiveBlocksPerSm = byLim;
  }
  if (effActiveBlocksPerSm == null && runtimeOccupancy?.activeBlocksPerSm >= 1 && (registers != null || effDynamicSmem > 0 || effStaticSmem > 0)) {
    effActiveBlocksPerSm = runtimeOccupancy.activeBlocksPerSm;
  }
  if (effActiveBlocksPerSm == null && warpsPerBlock) {
    const occPct = theoreticalOccupancyPct ?? achievedOccupancyPct;
    if (occPct != null && Number.isFinite(Number(occPct)) && Number(occPct) > 0) {
      const estWarps = Math.round((Number(occPct) / 100) * spec.maxWarpsPerSm);
      const byOcc = Math.max(1, Math.floor(estWarps / warpsPerBlock));
      effActiveBlocksPerSm = byOcc;
    }
  }
  if (effActiveBlocksPerSm == null && runtimeOccupancy?.activeBlocksPerSm >= 1) {
    effActiveBlocksPerSm = runtimeOccupancy.activeBlocksPerSm;
  }

  const effOccPct = runtimeOccupancy?.occupancyPct ?? theoreticalOccupancyPct ?? achievedOccupancyPct ?? null;
  const findings = [];
  let verdict = null;
  let action = null;

  // 1. Dynamic shared memory occupancy cliff
  const occDroppedByDynSmem = effDynamicSmem > 0 &&
    effOccPct != null && effOccPct <= 25 &&
    (baselineNoDynOccupancy?.occupancyPct == null || baselineNoDynOccupancy.occupancyPct >= 50);
  const exceedsDefault48KB = effDynamicSmem > 49152;
  if (occDroppedByDynSmem || exceedsDefault48KB) {
    const kb = +(effDynamicSmem / 1024).toFixed(1);
    const reasonParts = [];
    if (occDroppedByDynSmem) {
      reasonParts.push(`active occupancy collapsed to ${effOccPct}% (static without dynamic smem: ${baselineNoDynOccupancy?.occupancyPct ?? '?'}%)`);
    }
    if (exceedsDefault48KB) {
      reasonParts.push(`exceeds default 48 KB (49152 B) per-block limit (requires cudaFuncSetAttribute opt-in and caps concurrent blocks/SM)`);
    }
    const msg = `Dynamic shared memory (${kb} KB = ${effDynamicSmem} B) on \`${kernelName || 'kernel'}\`: ${reasonParts.join('; ')}.`;
    const fix = 'Shrink per-block tile/shared-memory footprint (smaller tile or FP16/BF16 staging) to restore >= 2 active blocks/SM, and verify cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize) if > 48 KB is unavoidable.';
    findings.push({ verdict: 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF', message: msg, action: fix });
    if (!verdict) { verdict = 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF'; action = fix; }
  }

  // 2. Tiny grid underutilizing GPU SMs
  const effNumSms = Number.isFinite(Number(numSms)) && Number(numSms) > 0 ? Math.floor(Number(numSms)) : null;
  const effTotalBlocks = Number.isFinite(Number(totalBlocks)) && Number(totalBlocks) > 0 ? Math.floor(Number(totalBlocks)) : null;
  let activeSmPct = null;
  if (effNumSms && effTotalBlocks) {
    activeSmPct = +Math.min(100, (effTotalBlocks / effNumSms) * 100).toFixed(1);
    if (effTotalBlocks < Math.floor(0.5 * effNumSms)) {
      const msg = `Tiny grid launch (${effTotalBlocks} blocks across ${effNumSms} SMs -> only ${activeSmPct}% of GPU SMs active) on \`${kernelName || 'kernel'}\`.`;
      const fix = 'Split reduction/KV-sequence dimension across blocks (Split-K / FlashDecoding / Stream-K) to populate all SMs.';
      findings.push({ verdict: 'GPU_TINY_GRID_UNDERUTILIZED', message: msg, action: fix });
      if (!verdict) { verdict = 'GPU_TINY_GRID_UNDERUTILIZED'; action = fix; }
    }
  }

  // 3. Wave quantization tail cliff
  let waveCapacity = null;
  let numWaves = null;
  let tailBlocks = null;
  let tailFillRatio = null;
  let tailWastePct = null;
  if (effNumSms && effTotalBlocks && effActiveBlocksPerSm >= 1) {
    waveCapacity = effNumSms * effActiveBlocksPerSm;
    numWaves = Math.ceil(effTotalBlocks / waveCapacity);
    tailBlocks = effTotalBlocks % waveCapacity;
    tailFillRatio = tailBlocks > 0 ? +(tailBlocks / waveCapacity).toFixed(4) : 1;
    if (effTotalBlocks > waveCapacity && numWaves >= 2 && numWaves <= 4 && tailBlocks > 0 && tailFillRatio <= 0.25) {
      tailWastePct = +(((1 - tailFillRatio) / numWaves) * 100).toFixed(1);
      const msg = `Wave quantization tail cliff on \`${kernelName || 'kernel'}\`: ${effTotalBlocks} blocks with waveCapacity=${waveCapacity} (${effNumSms} SMs x ${effActiveBlocksPerSm} blk/SM) runs ${numWaves} waves where final wave has only ${tailBlocks}/${waveCapacity} blocks (${(tailFillRatio * 100).toFixed(1)}% full -> ~${tailWastePct}% duration wasted).`;
      const fix = 'Adjust tile size or persistent/Stream-K grid sizing to avoid a nearly-empty final wave.';
      findings.push({ verdict: 'GPU_WAVE_QUANTIZATION_TAIL', message: msg, action: fix });
      if (!verdict) { verdict = 'GPU_WAVE_QUANTIZATION_TAIL'; action = fix; }
    }
  }

  return {
    arch: spec.arch,
    totalBlocks: effTotalBlocks,
    threadsPerBlock: effBlockDim,
    numSms: effNumSms,
    activeSmPct,
    dynamicSmemBytes: effDynamicSmem,
    activeBlocksPerSm: effActiveBlocksPerSm,
    waveCapacity,
    numWaves,
    tailBlocks,
    tailFillRatio,
    tailWastePct,
    runtimeOccupancy,
    verdict,
    action,
    findings
  };
}

function classifyKernelProfile(ptx) {
  const c = ptx.compute || {};
  const m = ptx.memory || {};
  const s = ptx.syncControl || {};
  if ((c.tensorCoreWgmma || 0) > 0 || (m.tmaAsync || 0) > 0) return 'tensor-core-wgmma';
  if ((c.tensorCoreMma || 0) > 0 || (m.ldMatrix || 0) > 0) return 'tensor-core-mma';
  if ((c.dp4aInt8 || 0) > 0 || ((c.cvtOps || 0) >= 4 && (c.fmaF16Bf16 || 0) > 0)) return 'quantized-dequant';
  if ((s.warpShuffle || 0) > 0 && ((c.sfuDivOps || 0) > 0 || (s.barSync || 0) > 0)) return 'warp-reduction-norm';
  if ((c.fmaF16Bf16 || 0) > 0 && (c.fmaF32 || 0) === 0) return 'simt-fp16-bf16';
  return 'simt-fp32';
}

function buildKernelRecord({ kName, ptxasRes, ptx, arch, blockDim, dynamicSmemBytes }) {
  const registers = ptxasRes ? ptxasRes.registers : null;
  const spillStores = ptxasRes ? ptxasRes.spillStores : 0;
  const spillLoads = ptxasRes ? ptxasRes.spillLoads : 0;
  const stackFrameBytes = ptxasRes ? (ptxasRes.stackFrameBytes || 0) : 0;
  const staticSmemBytes = ptxasRes ? ptxasRes.smemBytes : (ptx.ptxStaticSmemBytes || 0);
  const barriers = ptxasRes ? (ptxasRes.barriers || 0) : 0;

  const occ = estimateSmOccupancy({
    arch,
    registers,
    staticSmemBytes,
    dynamicSmemBytes: dynamicSmemBytes || 0,
    blockDim,
    launchBounds: ptx.launchBounds,
    hasDynamicSmem: ptx.hasDynamicSmem
  });

  const kernelProfile = classifyKernelProfile(ptx);
  const isTensorCore = kernelProfile === 'tensor-core-mma' || kernelProfile === 'tensor-core-wgmma';
  const mem = ptx.memory || {
    ldGlobalScalar: 0, ldGlobalVec: 0, stGlobalScalar: 0, stGlobalVec: 0,
    ldShared: 0, stShared: 0, ldMatrix: 0, cpAsync: 0, tmaAsync: 0,
    ldLocal: 0, stLocal: 0, globalVecRatioPct: null
  };
  const comp = ptx.compute || {
    tensorCoreMma: 0, tensorCoreWgmma: 0, fmaF32: 0, fmaF16Bf16: 0,
    dp4aInt8: 0, cvtOps: 0, sfuDivOps: 0
  };
  const sync = ptx.syncControl || {
    barSync: 0, mbarrier: 0, warpShuffle: 0, atomics: 0, globalAtomics: 0, condBranches: 0, loopCondBranches: 0, loopCount: 0
  };
  const ptxRisk = ptx.ptxRisk || {
    dataDependentBranch: (sync.loopCondBranches || 0) > 0,
    globalAtomicContention: (sync.globalAtomics || 0) > 0
  };

  const hasSpill = ptxasRes ? (spillStores + spillLoads) > 0 : false;
  const hasPtxLocalOnly = !ptxasRes && (mem.ldLocal + mem.stLocal) > 0;
  const findings = [];
  const uncertainty = [...occ.uncertainty];

  if (hasSpill) {
    findings.push(
      `Local register spill detected (${spillStores}B stores / ${spillLoads}B loads, ${registers} regs); spills hit local memory (L1/L2/VRAM).`
    );
  } else if (hasPtxLocalOnly) {
    findings.push(
      `PTX local memory ops (${mem.ldLocal} ld.local / ${mem.stLocal} st.local) before ptxas optimization; verify actual spill bytes with ptxas -v.`
    );
  }
  if (occ.occupancyPct !== null && occ.occupancyPct < 50) {
    if (isTensorCore) {
      findings.push(`Theoretical SM occupancy is ${occ.occupancyPct}% (${occ.activeWarpsPerSm}/${occ.maxWarpsPerSm} warps, limited by ${occ.limitingFactor}) — common for large Tensor Core register/smem tiles; verify Tensor pipe utilization via ncu.`);
    } else {
      findings.push(`Low theoretical SM occupancy: ${occ.occupancyPct}% (${occ.activeWarpsPerSm}/${occ.maxWarpsPerSm} warps on ${occ.arch}, limited by ${occ.limiters.join(' + ') || occ.limitingFactor}).`);
    }
  }
  const scalarGlobalIssue = !isTensorCore && mem.ldGlobalScalar >= 4 && mem.ldGlobalVec === 0 && mem.cpAsync === 0 && mem.tmaAsync === 0;
  if (scalarGlobalIssue) {
    findings.push(`All ${mem.ldGlobalScalar} global loads are scalar (0 v2/v4 or cp.async); check 128-bit vectorized loads (float4 / half8) if accesses are contiguous.`);
  }
  if ((sync.barSync + sync.mbarrier) >= 4 && mem.cpAsync === 0 && mem.tmaAsync === 0) {
    findings.push(`High barrier count (${sync.barSync} bar.sync, ${sync.mbarrier} mbarrier) without cp.async/TMA pipelining; inspect stall_barrier in ncu.`);
  }
  const tcOpsTotal = (comp.tensorCoreMma || 0) + (comp.tensorCoreWgmma || 0);
  if (comp.cvtOps >= 8 && (comp.dp4aInt8 > 0 || comp.fmaF16Bf16 > 0 || isTensorCore)) {
    findings.push(`High conversion density (${comp.cvtOps} cvt ops alongside low-precision/Tensor ops); watch SIMT dequantization ALU bottleneck.`);
  }
  if (ptx.runtimeStride) {
    const rs = ptx.runtimeStride;
    findings.push(
      `PTX %tid.x register-provenance (${rs.kind}): lane index multiplied by runtime .param ${rs.paramReg} (${rs.paramName}) feeding global memory (${rs.instructions[0]}); specialize a unit-stride (stride == 1) fast path or verify coalescing via ncu.`
    );
  }
  if (ptxRisk.dataDependentBranch) {
    findings.push(
      `Data-dependent conditional branch inside PTX loop (${sync.loopCondBranches} in-loop @%p bra across ${sync.loopCount || 1} loop(s)); verify active warp lane efficiency (smsp__thread_inst_executed_per_inst_executed.ratio) via ncu.`
    );
  }
  if (ptxRisk.globalAtomicContention) {
    findings.push(
      `Global atomic/reduction ops detected (${sync.globalAtomics} atom/red.global): if runtime keys collide (e.g. bucket/pad 0), L2 atomics serialize; aggregate per-warp via __shfl_down_sync / shared memory before 1 atomic per warp.`
    );
  }

  uncertainty.push('Global coalescing sector efficiency, shared-memory bank conflicts, and L2 hit rate require runtime hardware counters (Nsight Compute / ncu).');

  let verdict = 'GPU_STATIC_OK';
  if (hasSpill) {
    verdict = 'GPU_REG_SPILL';
  } else if (occ.occupancyPct !== null && occ.occupancyPct < 50) {
    if (isTensorCore) verdict = 'GPU_TENSOR_TILE_LOW_OCCUPANCY';
    else if (occ.limitingFactor === 'smem') verdict = 'GPU_LOW_OCCUPANCY_SMEM';
    else if (occ.limitingFactor === 'registers') verdict = 'GPU_LOW_OCCUPANCY_REGS';
    else verdict = 'GPU_LOW_OCCUPANCY_BLOCK';
  } else if (ptx.runtimeStride) {
    verdict = 'GPU_RUNTIME_STRIDE_RISK';
  } else if (scalarGlobalIssue) {
    verdict = 'GPU_SCALAR_GLOBAL_LOADS';
  } else if ((sync.barSync + sync.mbarrier) >= 4 && mem.cpAsync === 0 && mem.tmaAsync === 0) {
    verdict = 'GPU_SYNC_HEAVY';
  } else if (isTensorCore && comp.cvtOps >= 32 && comp.cvtOps >= tcOpsTotal * 2) {
    verdict = 'GPU_DEQUANT_ALU_HEAVY';
  }

  return {
    kernelName: kName,
    shortName: demangleCudaSymbolShort(kName),
    kernelProfile,
    registers,
    spillStores,
    spillLoads,
    stackFrameBytes,
    smemBytes: staticSmemBytes,
    dynamicSmemBytes: dynamicSmemBytes || 0,
    hasDynamicSmem: Boolean(ptx.hasDynamicSmem),
    runtimeStride: ptx.runtimeStride || null,
    ptxRisk,
    barriers,
    occupancyPct: occ.occupancyPct,
    limitingFactor: occ.limitingFactor,
    limiters: occ.limiters,
    occupancy: occ,
    launchBounds: ptx.launchBounds || { reqntid: null, maxntid: null, minnctapersm: null },
    compute: comp,
    memory: mem,
    syncControl: sync,
    // Convenience flat counters kept for concise reporting
    ldGlobal: mem.ldGlobalScalar + mem.ldGlobalVec,
    stGlobal: mem.stGlobalScalar + mem.stGlobalVec,
    ldShared: mem.ldShared,
    fmaOps: comp.fmaF32 + comp.fmaF16Bf16,
    condBranches: sync.condBranches,
    verdict,
    findings,
    uncertainty,
    snippet: ptx.snippet || []
  };
}

export function analyzePtxText({
  ptxText,
  ptxasLog = '',
  arch = null,
  blockDim = null,
  dynamicSmemBytes = 0
}) {
  const header = parsePtxHeader(ptxText);
  const effectiveArch = arch || header.targetArch || 'sm_86';
  const ptxasMap = ptxasLog ? parsePtxasReport(ptxasLog) : new Map();
  const ptxMap = parsePtxEntries(ptxText);

  const kernelNames = ptxasMap.size > 0
    ? [...new Set([...ptxasMap.keys(), ...ptxMap.keys()])]
    : [...ptxMap.keys()];

  const anyUsesDynSmem = [...ptxMap.values()].some(p => p.hasDynamicSmem);
  const kernels = kernelNames.map(kName => {
    const ptx = ptxMap.get(kName) || {};
    const effDynSmem = (dynamicSmemBytes > 0 && (!anyUsesDynSmem || ptx.hasDynamicSmem)) ? dynamicSmemBytes : 0;
    return buildKernelRecord({
      kName,
      ptxasRes: ptxasMap.get(kName) || null,
      ptx,
      arch: effectiveArch,
      blockDim,
      dynamicSmemBytes: effDynSmem
    });
  });

  return {
    ok: true,
    toolchain: {
      compiler: ptxasLog ? 'ptx+ptxas' : 'ptx',
      version: header.ptxVersion || 'unknown',
      isa: 'ptx',
      arch: effectiveArch,
      platform: process.platform
    },
    kernels
  };
}

export function analyzePtxFile({
  sourcePath,
  ptxasLogPath = null,
  arch = null,
  blockDim = null,
  dynamicSmemBytes = 0
}) {
  const ptxText = fs.readFileSync(sourcePath, 'utf8');
  const ptxasLog = ptxasLogPath && fs.existsSync(ptxasLogPath)
    ? fs.readFileSync(ptxasLogPath, 'utf8')
    : '';
  return analyzePtxText({ ptxText, ptxasLog, arch, blockDim, dynamicSmemBytes });
}

export function compileCuda({
  sourcePath,
  buildDir,
  includeDirs = [],
  defines = [],
  std = 'c++17',
  nvccFlags = [],
  arch = 'sm_86',
  compilerPath = '',
  blockDim = null,
  dynamicSmemBytes = 0
}) {
  const tc = resolveNvccToolchain(compilerPath);
  if (!tc) return { ok: false, error: 'CUDA nvcc not found on PATH or CUDA_PATH.' };
  fs.mkdirSync(buildDir, { recursive: true });

  const stem = path.basename(sourcePath, path.extname(sourcePath));
  const cubinPath = path.join(buildDir, `${stem}.cubin`);
  const ptxPath = path.join(buildDir, `${stem}.ptx`);

  let env = withEnglishLocale(process.env);
  const ccbinArgs = [];
  if (process.platform === 'win32') {
    try {
      const msvc = resolveMsvcToolchain();
      env = withEnglishLocale(msvc.env);
      if (msvc.binDir) ccbinArgs.push('-ccbin', msvc.binDir);
    } catch { /* rely on nvcc default */ }
  }

  const incArgs = includeDirs.map(d => `-I${d}`);
  const defArgs = defines.map(d => `-D${d}`);
  const stdArgs = std ? [`-std=${std}`] : [];
  const extraArgs = ['--extended-lambda', '--expt-relaxed-constexpr', ...nvccFlags];
  const cubinRes = spawnSync(
    tc.bin,
    ['-O3', ...stdArgs, ...extraArgs, `-arch=${arch}`, '-cubin', '-Xptxas', '-v', ...ccbinArgs, ...incArgs, ...defArgs, '-o', cubinPath, sourcePath],
    { cwd: buildDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
  );
  const ptxasLog = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
  if (cubinRes.status !== 0) {
    return { ok: false, toolchain: { ...tc, arch }, log: ptxasLog, error: `nvcc failed:\n${ptxasLog.trim()}` };
  }

  spawnSync(
    tc.bin,
    ['-O3', ...stdArgs, ...extraArgs, `-arch=${arch}`, '-ptx', '-lineinfo', ...ccbinArgs, ...incArgs, ...defArgs, '-o', ptxPath, sourcePath],
    { cwd: buildDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
  );

  const ptxText = fs.existsSync(ptxPath) ? fs.readFileSync(ptxPath, 'utf8') : '';
  const analyzed = analyzePtxText({ ptxText, ptxasLog, arch, blockDim, dynamicSmemBytes });

  return {
    ok: true,
    toolchain: { ...tc, arch },
    log: ptxasLog,
    ptxText,
    kernels: analyzed.kernels
  };
}
