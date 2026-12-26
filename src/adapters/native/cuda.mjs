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

function ptxScalarTypeBytes(typeToken) {
  switch (String(typeToken || '').toLowerCase()) {
    case 'b8': case 'u8': case 's8': return 1;
    case 'b16': case 'u16': case 's16': case 'f16': case 'bf16': return 2;
    case 'b32': case 'u32': case 's32': case 'f32': return 4;
    case 'b64': case 'u64': case 's64': case 'f64': return 8;
    case 'b128': return 16;
    default: return null;
  }
}

function countGlobalOps(body, opKind) {
  const re = new RegExp(`\\b${opKind}\\.global(?:\\.[A-Za-z0-9_]+)*\\b`, 'g');
  let scalar = 0;
  let vec = 0;
  const widthSet = new Set();
  let m;
  while ((m = re.exec(body)) !== null) {
    const op = m[0];
    const vecM = op.match(/\.v([24])\b/);
    const vecMult = vecM ? parseInt(vecM[1], 10) : 1;
    if (vecM) vec++;
    else scalar++;
    const tokens = op.split('.');
    for (let i = tokens.length - 1; i >= 2; i--) {
      const b = ptxScalarTypeBytes(tokens[i]);
      if (b != null) {
        widthSet.add(b * vecMult);
        break;
      }
    }
  }
  const accessBytes = [...widthSet].sort((a, b) => a - b);
  return { scalar, vec, accessBytes };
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

function extractPtxWriteTargets(stmt) {
  // Stores/branches/barriers do not write a destination register in operand 0
  if (/^(?:st|bra|bar|barrier|mbarrier|ret|exit|prefetch|cp\.async|fence|membar)\b/.test(stmt)) return [];
  const m = stmt.match(/^[A-Za-z][A-Za-z0-9_.]*\s+(.+)$/);
  if (!m) return [];
  const firstOp = m[1].trim();
  // Vector destination `{ %r1, %r2 }`
  if (firstOp.startsWith('{')) {
    const closeIdx = firstOp.indexOf('}');
    if (closeIdx > 0) {
      return firstOp.slice(1, closeIdx).split(',').map(s => s.trim()).filter(s => /^%[A-Za-z0-9_]+$/.test(s));
    }
    return [];
  }
  const op0 = firstOp.split(',')[0].trim();
  // Optional predicate pair `p|q`
  if (op0.includes('|')) {
    return op0.split('|').map(s => s.trim()).filter(s => /^%[A-Za-z0-9_]+$/.test(s));
  }
  return /^%[A-Za-z0-9_]+$/.test(op0) ? [op0] : [];
}

/**
 * Forward register-provenance pass inside a PTX `.entry` body:
 * detects `%tid.x` (including global tid `blockIdx.x * blockDim.x + threadIdx.x`)
 * multiplied by a `.param`-loaded runtime register feeding `ld.global` / `st.global`.
 * Conservatively invalidates:
 *   - overwritten destination registers
 *   - loop-modified registers upon reaching any backward-branch loop header
 *   - both stride AND lane-uniformity on predicated writes (`@%p`), `selp`, or divergent/unknown branch merges
 * Separates partial unknown properties (`overflowStatus`, `warpContiguity`) from `whollyUnknownRegs`.
 */
export function analyzePtxRuntimeStride(body) {
  const tidRegs = new Set(['%tid.x']);
  const tyRegs = new Set(['%tid.y', '%tid.z']);
  const uniformRegs = new Set(['%ctaid.x', '%ctaid.y', '%ctaid.z', '%ntid.x', '%ntid.y', '%ntid.z', '%nctaid.x', '%nctaid.y', '%nctaid.z']);
  const uniformPreds = new Set();
  const constRegs = new Map();   // reg -> literal constant string
  const paramRegs = new Map();   // reg -> paramSymbol
  const stridedRegs = new Map(); // reg -> { kind, paramReg, paramName, mulInst, narrow32Bit: boolean }
  const whollyUnknownRegs = new Set();
  const modifiedSinceBranch = new Set();
  let sawNonUniformBranch = false;
  const hits = [];

  const isLiteralConst = (tok) => /^-?(?:0x[0-9a-fA-F]+|\d+)$/.test(String(tok || '').trim());
  const isRegUniform = (tok) => isLiteralConst(tok) || uniformRegs.has(tok) || paramRegs.has(tok);

  const killReg = (reg, markUnknown = false) => {
    if (!reg || reg === '%tid.x' || reg === '%tid.y' || reg === '%tid.z') return;
    tidRegs.delete(reg);
    tyRegs.delete(reg);
    uniformRegs.delete(reg);
    uniformPreds.delete(reg);
    constRegs.delete(reg);
    paramRegs.delete(reg);
    stridedRegs.delete(reg);
    if (markUnknown) whollyUnknownRegs.add(reg);
  };

  const clean = String(body || '')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, '');

  const stmts = clean.split(/[;\n]/).map(s => s.trim()).filter(Boolean);

  // Pre-scan labels and backward branches (loop headers) to collect registers modified inside each loop
  const labelIdx = new Map();
  for (let i = 0; i < stmts.length; i++) {
    const s = stmts[i];
    if (s.endsWith(':')) {
      const lbl = s.slice(0, -1).trim();
      if (lbl && !labelIdx.has(lbl)) labelIdx.set(lbl, i);
    }
  }
  const loopModifiedByHeader = new Map(); // label -> Set<reg>
  for (let i = 0; i < stmts.length; i++) {
    const bm = stmts[i].match(/^(?:@!?%p\d+\s+)?bra(?:\.uni)?\s+(\$?[A-Za-z0-9_.$]+)$/);
    if (!bm) continue;
    const target = bm[1];
    const startIdx = labelIdx.get(target);
    if (startIdx == null || startIdx >= i) continue;
    let modSet = loopModifiedByHeader.get(target);
    if (!modSet) { modSet = new Set(); loopModifiedByHeader.set(target, modSet); }
    for (let j = startIdx + 1; j < i; j++) {
      const inner = stmts[j].replace(/^@!?%p\d+\s+/, '').trim();
      if (!inner || inner.startsWith('.') || inner.endsWith(':')) continue;
      for (const dst of extractPtxWriteTargets(inner)) {
        modSet.add(dst);
      }
    }
  }

  for (const trimmed of stmts) {
    if (!trimmed || trimmed.startsWith('.')) continue;

    // Label: loop-header invalidation (back-edge modified regs) + branch-merge invalidation
    if (trimmed.endsWith(':')) {
      const lbl = trimmed.slice(0, -1).trim();
      const loopMods = loopModifiedByHeader.get(lbl);
      if (loopMods && loopMods.size > 0) {
        for (const r of loopMods) killReg(r, true);
      }
      if (sawNonUniformBranch && modifiedSinceBranch.size > 0) {
        for (const r of modifiedSinceBranch) killReg(r, true);
        modifiedSinceBranch.clear();
      }
      continue;
    }

    const predM = trimmed.match(/^@(!?)(%p\d+)\s+(.+)$/);
    const isPredicated = Boolean(predM);
    const predReg = predM ? predM[2] : null;
    const stmt = predM ? predM[3].trim() : trimmed;
    if (!stmt || stmt.startsWith('.')) continue;

    if (/^bra\b/.test(stmt)) {
      const isUniBra = /^bra\.uni\b/.test(stmt);
      if (isPredicated && !isUniBra && !(predReg && uniformPreds.has(predReg))) {
        sawNonUniformBranch = true;
      }
      continue;
    }

    // Track `setp`: predicate is uniform ONLY if all source operands are uniform
    const setpM = stmt.match(/^setp(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (setpM) {
      const ops = parsePtxOperands(setpM[1]);
      if (ops.length >= 3) {
        const dstPreds = ops[0].split('|').map(x => x.trim());
        const srcs = ops.slice(1);
        const allUni = !isPredicated && srcs.every(isRegUniform);
        for (const p of dstPreds) {
          uniformPreds.delete(p);
          if (allUni) uniformPreds.add(p);
        }
      }
      continue;
    }

    // `selp dst, a, b, %p`: preserve constant ONLY if a and b are identical constants;
    // otherwise invalidate BOTH stride AND lane-uniformity when predicate is divergent or unknown.
    const selpM = stmt.match(/^selp(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (selpM) {
      const ops = parsePtxOperands(selpM[1]);
      if (ops.length >= 4) {
        const [dst, a, b, pReg] = ops;
        const aVal = isLiteralConst(a) ? a : (constRegs.get(a) ?? null);
        const bVal = isLiteralConst(b) ? b : (constRegs.get(b) ?? null);
        const sameConst = aVal != null && bVal != null && aVal === bVal;
        const predIsUni = !isPredicated && uniformPreds.has(pReg);
        killReg(dst, !sameConst && !predIsUni);
        if (sameConst) {
          constRegs.set(dst, aVal);
          uniformRegs.add(dst);
        } else if (predIsUni && isRegUniform(a) && isRegUniform(b)) {
          uniformRegs.add(dst);
        }
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 2. Global memory load/store: check whether address register carries runtime stride
    const globMemM = stmt.match(/^(?:ld|st)\.global(?:\.[a-z0-9]+)+[^\[]*\[\s*(%[A-Za-z0-9_]+)/);
    if (globMemM) {
      const addrReg = globMemM[1];
      if (stridedRegs.has(addrReg)) {
        const info = stridedRegs.get(addrReg);
        hits.push({ ...info, memInst: stmt, predicated: isPredicated });
      }
      // If `ld.global` writes destination register(s), invalidate their prior provenance
      if (stmt.startsWith('ld.global')) {
        for (const dst of extractPtxWriteTargets(stmt)) {
          killReg(dst, true);
          if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
        }
      }
      continue;
    }

    // Predicated register writes merge old and new values per-lane -> invalidate BOTH stride and lane-uniformity
    if (isPredicated) {
      for (const dst of extractPtxWriteTargets(stmt)) {
        killReg(dst, true);
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 1. Parameter load: `ld.param.u32 %r2, [stride_param]`
    const ldParamM = stmt.match(/^ld\.param(?:\.[a-z0-9]+)+\s+(%[A-Za-z0-9_]+)\s*,\s*\[([^\]]+)\]/);
    if (ldParamM) {
      const dst = ldParamM[1];
      killReg(dst);
      paramRegs.set(dst, ldParamM[2].trim());
      uniformRegs.add(dst);
      if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      continue;
    }

    // 3. `mov` / `cvt` / `cvta`: propagate tidRegs, tyRegs, paramRegs, stridedRegs, uniformRegs (kill-before-write)
    const movCvtM = stmt.match(/^(mov|cvt|cvta)(?:\.([a-z0-9.]+))?\s+(.+)$/);
    if (movCvtM) {
      const opKind = movCvtM[1];
      const mods = movCvtM[2] || '';
      const ops = parsePtxOperands(movCvtM[3]);
      if (ops.length >= 2) {
        const [dst, src] = ops;
        const srcTid = tidRegs.has(src);
        const srcTy = tyRegs.has(src);
        const srcParam = paramRegs.has(src) ? paramRegs.get(src) : null;
        const srcStrided = stridedRegs.has(src) ? stridedRegs.get(src) : null;
        const srcUni = isRegUniform(src);
        const srcConst = isLiteralConst(src) ? src : (constRegs.get(src) ?? null);
        const isWidenFrom32 = opKind === 'cvt' && /(?:s64|u64)\.(?:s32|u32)/.test(mods);
        killReg(dst);
        if (srcTid) tidRegs.add(dst);
        if (srcTy) tyRegs.add(dst);
        if (srcParam != null) paramRegs.set(dst, srcParam);
        if (srcUni) uniformRegs.add(dst);
        if (srcConst != null) constRegs.set(dst, srcConst);
        if (srcStrided) {
          stridedRegs.set(dst, {
            ...srcStrided,
            widenedFrom32: Boolean(srcStrided.widenedFrom32 || (isWidenFrom32 && srcStrided.narrow32Bit))
          });
        }
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 3b. `rem` (`rem.s32` / `rem.u32` / `rem.s64` / `rem.u64`): conservative modulo boundary (D03)
    // Never claim linear contiguity or retain stale %tid/strided provenance across modulo wrap.
    const remM = stmt.match(/^rem(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (remM) {
      const ops = parsePtxOperands(remM[1]);
      if (ops.length >= 3) {
        const [dst, a, b] = ops;
        const allUni = isRegUniform(a) && isRegUniform(b);
        killReg(dst, !allUni);
        if (allUni) uniformRegs.add(dst);
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 4. `mul` / `mad` (including `mul.wide.s32`/`u32`, `mad.wide`, `mad.lo`): detect `tidReg * paramReg`
    // and propagate 32-bit index * constant/uniform element-size byte offsets cleanly under D03 rules.
    const mulMadM = stmt.match(/^(mul|mad)(?:\.([a-z0-9.]+))?\s+(.+)$/);
    if (mulMadM) {
      const op = mulMadM[1];
      const mods = mulMadM[2] || '';
      const isNarrow32 = /(?:^|\.)(?:lo|hi)\.(?:s32|u32|b32)\b/.test(mods);
      const isWideFrom32 = /(?:^|\.)wide\.(?:s32|u32)\b/.test(mods);
      const ops = parsePtxOperands(mulMadM[3]);
      if (ops.length >= 3) {
        const [dst, a, b, c] = ops;
        const aTid = tidRegs.has(a);
        const bTid = tidRegs.has(b);
        const aParam = paramRegs.has(a);
        const bParam = paramRegs.has(b);
        const cTid = Boolean(c && tidRegs.has(c));
        const cTy = Boolean(c && tyRegs.has(c));
        const aStrided = stridedRegs.get(a) || null;
        const bStrided = stridedRegs.get(b) || null;
        const cStrided = (op === 'mad' && c) ? (stridedRegs.get(c) || null) : null;
        const pNameA = aParam ? paramRegs.get(a) : null;
        const pNameB = bParam ? paramRegs.get(b) : null;
        const aUni = isRegUniform(a);
        const bUni = isRegUniform(b);
        const allUni = aUni && bUni && (!c || isRegUniform(c));

        killReg(dst);
        if ((aTid && bParam) || (bTid && aParam)) {
          const pReg = aParam ? a : b;
          const pName = aParam ? pNameA : pNameB;
          const hasUnitTy = op === 'mad' && cTy;
          stridedRegs.set(dst, {
            kind: hasUnitTy ? 'definite-uncoalesced' : 'parametric-stride',
            paramReg: pReg,
            paramName: pName,
            mulInst: stmt,
            narrow32Bit: isNarrow32,
            widenedFrom32: isWideFrom32
          });
        } else if (op === 'mad' && cTid && !aTid && !bTid && !aStrided && !bStrided && aUni && bUni) {
          // Standard global thread ID: `mad.lo.s32 %r_gid, %ctaid.x, %ntid.x, %r_tx`
          tidRegs.add(dst);
        } else if (op === 'mad' && cTy && !aTid && !bTid && !aStrided && !bStrided && aUni && bUni) {
          tyRegs.add(dst);
        } else if ((aStrided && bUni) || (bStrided && aUni) || (cStrided && aUni && bUni)) {
          // Linear scale (e.g. `mul.wide.s32 %rd2, %r4, 4` element-size byte offset) or uniform-scaled mad
          const base = aStrided || bStrided || cStrided;
          const upgraded = {
            ...base,
            kind: (op === 'mad' && cTy) ? 'definite-uncoalesced' : base.kind,
            widenedFrom32: Boolean(base.widenedFrom32 || (isWideFrom32 && base.narrow32Bit))
          };
          stridedRegs.set(dst, upgraded);
        } else if (aStrided || bStrided || cStrided) {
          // Multiplying a strided register by a non-uniform lane-varying register breaks linear stride -> invalidate
          whollyUnknownRegs.add(dst);
        } else if (allUni) {
          uniformRegs.add(dst);
        } else {
          whollyUnknownRegs.add(dst);
        }
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 5. `shl`: propagate stridedRegs / paramRegs / tidRegs (e.g. byte-offset `shl.b64 %rd_off, %rd_idx, 2`)
    const shlM = stmt.match(/^shl(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (shlM) {
      const ops = parsePtxOperands(shlM[1]);
      if (ops.length >= 3) {
        const [dst, src, amt] = ops;
        const srcStrided = stridedRegs.get(src) || null;
        const srcParam = paramRegs.has(src) ? paramRegs.get(src) : null;
        const srcTid = tidRegs.has(src);
        const allUni = isRegUniform(src) && isRegUniform(amt);
        killReg(dst);
        if (srcStrided) stridedRegs.set(dst, srcStrided);
        else if (srcParam != null) { paramRegs.set(dst, srcParam); uniformRegs.add(dst); }
        else if (srcTid) tidRegs.add(dst);
        else if (allUni) uniformRegs.add(dst);
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 6. `add` / `sub`: propagate tidRegs / stridedRegs (upgrade to definite-uncoalesced if added to %tid.y!)
    const addSubM = stmt.match(/^(?:add|sub)(?:\.[a-z0-9]+)+\s+(.+)$/);
    if (addSubM) {
      const ops = parsePtxOperands(addSubM[1]);
      if (ops.length >= 3) {
        const [dst, a, b] = ops;
        const aStrided = stridedRegs.get(a) || null;
        const bStrided = stridedRegs.get(b) || null;
        const aTid = tidRegs.has(a);
        const bTid = tidRegs.has(b);
        const aTy = tyRegs.has(a);
        const bTy = tyRegs.has(b);
        const allUni = isRegUniform(a) && isRegUniform(b);
        killReg(dst);
        if (aStrided || bStrided) {
          const base = aStrided || bStrided;
          const otherIsTy = aStrided ? bTy : aTy;
          const upgraded = otherIsTy
            ? { ...base, kind: 'definite-uncoalesced' }
            : base;
          stridedRegs.set(dst, upgraded);
        } else if (aTid || bTid) {
          tidRegs.add(dst);
        } else if (aTy || bTy) {
          tyRegs.add(dst);
        } else if (allUni) {
          uniformRegs.add(dst);
        }
        if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
      }
      continue;
    }

    // 7. Any other instruction writing a destination register kills its old provenance
    for (const dst of extractPtxWriteTargets(stmt)) {
      killReg(dst, true);
      if (sawNonUniformBranch) modifiedSinceBranch.add(dst);
    }
  }

  if (hits.length === 0) return null;
  const anyDefinite = hits.some(h => h.kind === 'definite-uncoalesced');
  const any32BitWrap = hits.some(h => h.widenedFrom32 || h.narrow32Bit);
  const instructions = [];
  for (const h of hits) {
    if (h.mulInst && !instructions.includes(h.mulInst)) instructions.push(h.mulInst);
    if (h.memInst && !instructions.includes(h.memInst)) instructions.push(h.memInst);
    if (instructions.length >= 6) break;
  }
  const overflowStatus = any32BitWrap ? 'unproven_32bit_wrap' : 'none';
  const warpContiguity = anyDefinite ? 'definite_strided' : 'unknown_block_dim_or_pitch';
  const partialUnknowns = [];
  if (overflowStatus !== 'none') partialUnknowns.push(overflowStatus);
  if (warpContiguity !== 'definite_strided') partialUnknowns.push(warpContiguity);

  return {
    kind: anyDefinite ? 'definite-uncoalesced' : 'parametric-stride',
    paramReg: hits[0].paramReg,
    paramName: hits[0].paramName,
    overflowStatus,
    warpContiguity,
    partialUnknowns,
    whollyUnknownRegCount: whollyUnknownRegs.size,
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
        ldGlobalAccessBytes: ldGlob.accessBytes,
        stGlobalAccessBytes: stGlob.accessBytes,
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

function normalizeBlockDimInput(raw) {
  if (raw == null) return { total: null, dims: null, invalid: false };
  if (typeof raw === 'number') {
    if (!Number.isFinite(raw) || raw <= 0) return { total: null, dims: null, invalid: true };
    const t = Math.trunc(raw);
    return { total: t, dims: [t, 1, 1], invalid: false };
  }
  if (Array.isArray(raw)) {
    const nums = raw.map(Number);
    if (nums.length === 0 || nums.some(n => !Number.isFinite(n) || n <= 0)) {
      return { total: null, dims: null, invalid: true };
    }
    const [x, y = 1, z = 1] = nums.map(Math.trunc);
    return { total: x * y * z, dims: [x, y, z], invalid: false };
  }
  if (typeof raw === 'object') {
    const x = Number(raw.x);
    const y = raw.y != null ? Number(raw.y) : 1;
    const z = raw.z != null ? Number(raw.z) : 1;
    if (!Number.isFinite(x) || x <= 0 || !Number.isFinite(y) || y <= 0 || !Number.isFinite(z) || z <= 0) {
      return { total: null, dims: null, invalid: true };
    }
    const xi = Math.trunc(x), yi = Math.trunc(y), zi = Math.trunc(z);
    return { total: xi * yi * zi, dims: [xi, yi, zi], invalid: false };
  }
  const s = String(raw).trim();
  if (!s) return { total: null, dims: null, invalid: false };
  const parts = s.match(/\d+/g);
  if (!parts || parts.length === 0) return { total: null, dims: null, invalid: true };
  const nums = parts.map(Number);
  if (nums.some(n => !Number.isFinite(n) || n <= 0)) return { total: null, dims: null, invalid: true };
  const [x, y = 1, z = 1] = nums;
  return { total: x * y * z, dims: [x, y, z], invalid: false };
}

/**
 * Arch-aware 4-factor theoretical SM occupancy calculator (NVIDIA Occupancy Calculator model).
 * Evaluates all four hardware constraints: registers, shared memory (static + dynamic),
 * blockDim (warps/block), and max resident blocks/SM.
 * Treats `.reqntid` as an exact launch constraint and `.maxntid` strictly as an upper bound.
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
  const maxThreadsPerBlock = spec.maxThreadsPerBlock || 1024;
  const uncertainty = [];
  const conflicts = [];

  if (!spec.specExact) {
    uncertainty.push(`Unknown/unsupported arch '${arch}'; fell back to sm_86 resource table (theoretical limits are approximate).`);
  }

  const parsedExplicit = normalizeBlockDimInput(blockDim);
  if (parsedExplicit.invalid) {
    conflicts.push(`Invalid explicit blockDim '${JSON.stringify(blockDim)}'; must be positive integer or (x,y,z) dimensions.`);
  }

  const reqntid = launchBounds?.reqntid > 0 ? Math.trunc(launchBounds.reqntid) : null;
  const maxntid = launchBounds?.maxntid > 0 ? Math.trunc(launchBounds.maxntid) : null;
  const minnctapersm = launchBounds?.minnctapersm > 0 ? Math.trunc(launchBounds.minnctapersm) : null;

  if (reqntid && maxntid && reqntid > maxntid) {
    conflicts.push(`Conflicting PTX launch bounds: .reqntid (${reqntid}) exceeds .maxntid (${maxntid}).`);
  }

  let effBlockDim = null;
  let blockDimDims = parsedExplicit.dims;
  let blockDimSource = 'explicit';
  let blockDimIsUpperBound = false;
  let isAssumedScenario = false;

  if (parsedExplicit.total != null && parsedExplicit.total > 0) {
    effBlockDim = parsedExplicit.total;
    if (reqntid && effBlockDim !== reqntid) {
      conflicts.push(`Observed/explicit blockDim (${effBlockDim}) conflicts with PTX .reqntid (${reqntid}).`);
    }
    if (maxntid && effBlockDim > maxntid) {
      conflicts.push(`Observed/explicit blockDim (${effBlockDim}) exceeds PTX .maxntid (${maxntid}) launch upper bound.`);
    }
  } else if (reqntid) {
    effBlockDim = reqntid;
    blockDimDims = [reqntid, 1, 1];
    blockDimSource = 'reqntid';
  } else if (maxntid) {
    effBlockDim = maxntid;
    blockDimDims = [maxntid, 1, 1];
    blockDimSource = 'maxntid';
    blockDimIsUpperBound = true;
    isAssumedScenario = true;
    uncertainty.push(
      `PTX .maxntid=${maxntid} is only an upper bound (not guaranteed runtime blockDim); theoretical residency shown assumes upper-bound blockDim=${maxntid} (pass --block-dim or NCU launch__block_size for observed per-launch geometry).`
    );
  } else {
    effBlockDim = 256;
    blockDimDims = [256, 1, 1];
    blockDimSource = 'assumed_256';
    isAssumedScenario = true;
    uncertainty.push('blockDim not specified and no .reqntid/.maxntid in PTX; theoretical residency assumes 256 threads/block (pass --block-dim).');
  }

  if (hasDynamicSmem && (!dynamicSmemBytes || dynamicSmemBytes <= 0)) {
    isAssumedScenario = true;
    uncertainty.push('Kernel declares extern __shared__; pass --dynamic-smem <bytes> for exact smem-limited occupancy.');
  }

  const exceedsMaxBlockThreads = effBlockDim > maxThreadsPerBlock;
  if (exceedsMaxBlockThreads) {
    conflicts.push(`blockDim (${effBlockDim}) exceeds hardware maximum ${maxThreadsPerBlock} threads/block on ${spec.arch}.`);
  }

  const warpsPerBlock = Math.max(1, Math.ceil(effBlockDim / 32));
  const blocksByWarps = exceedsMaxBlockThreads ? 0 : Math.floor(spec.maxWarpsPerSm / warpsPerBlock);
  const blocksByMaxBlocks = spec.maxBlocksPerSm;

  const totalSmemBytes = Math.max(0, (staticSmemBytes || 0) + (dynamicSmemBytes || 0));
  let blocksBySmem = Infinity;
  if (totalSmemBytes > 0) {
    if (totalSmemBytes > spec.maxSmemBytes) {
      blocksBySmem = 0;
      conflicts.push(`Total shared memory (${totalSmemBytes} B) exceeds ${spec.arch} maximum (${spec.maxSmemBytes} B/SM); zero blocks can reside.`);
    } else {
      const alignedSmem = Math.ceil(totalSmemBytes / spec.smemAllocUnit) * spec.smemAllocUnit;
      blocksBySmem = Math.floor(spec.maxSmemBytes / alignedSmem);
    }
  }

  let blocksByRegs = Infinity;
  const hasRegisters = typeof registers === 'number' && registers > 0;
  if (hasRegisters) {
    if (registers > spec.maxRegsPerThread) {
      blocksByRegs = 0;
      conflicts.push(`Registers per thread (${registers}) exceeds hardware limit (${spec.maxRegsPerThread}); zero blocks can reside.`);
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
  const zeroResidency = activeBlocksPerSm <= 0;
  const activeWarpsPerSm = zeroResidency ? 0 : Math.min(spec.maxWarpsPerSm, activeBlocksPerSm * warpsPerBlock);
  const occupancyPct = (zeroResidency || hasRegisters || blocksBySmem < blocksByWarps || blocksByMaxBlocks < blocksByWarps)
    ? Math.min(100, Math.round((activeWarpsPerSm / spec.maxWarpsPerSm) * 100))
    : null;

  if (minnctapersm && activeBlocksPerSm < minnctapersm) {
    conflicts.push(`Theoretical active blocks/SM (${activeBlocksPerSm}) is below PTX .minnctapersm (${minnctapersm}) target.`);
  }
  for (const c of conflicts) uncertainty.push(c);

  const limiters = [];
  if (exceedsMaxBlockThreads) {
    limiters.push('invalid_block_dim');
  } else if (activeWarpsPerSm < spec.maxWarpsPerSm) {
    if (hasRegisters && blocksByRegs === activeBlocksPerSm && (blocksByRegs < blocksByWarps || blocksByRegs === 0)) limiters.push('registers');
    if (Number.isFinite(blocksBySmem) && blocksBySmem === activeBlocksPerSm && (blocksBySmem < blocksByWarps || blocksBySmem === 0)) limiters.push('smem');
    if (blocksByMaxBlocks === activeBlocksPerSm && blocksByMaxBlocks * warpsPerBlock < spec.maxWarpsPerSm) limiters.push('maxBlocks');
    if (blocksByWarps === activeBlocksPerSm && blocksByWarps * warpsPerBlock < spec.maxWarpsPerSm) limiters.push('blockDim');
  }
  const limitingFactor = limiters[0] || (occupancyPct === null ? 'unknown' : 'none');

  return {
    arch: spec.arch,
    archName: spec.name,
    specExact: spec.specExact,
    blockDim: effBlockDim,
    blockDimDims,
    blockDimSource,
    blockDimIsUpperBound,
    isAssumedScenario,
    zeroResidency,
    conflicts,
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

function buildKernelRecord({ kName, ptxasRes, ptx, arch, blockDim, dynamicSmemBytes, ptxDiagnostic = null }) {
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

  const hasPtxBody = Boolean(ptx && ptx.memory);
  const kernelProfile = classifyKernelProfile(ptx);
  const isTensorCore = kernelProfile === 'tensor-core-mma' || kernelProfile === 'tensor-core-wgmma';
  const mem = ptx.memory || {
    ldGlobalScalar: 0, ldGlobalVec: 0, stGlobalScalar: 0, stGlobalVec: 0,
    ldGlobalAccessBytes: [], stGlobalAccessBytes: [],
    ldShared: 0, stShared: 0, ldMatrix: 0, cpAsync: 0, tmaAsync: 0,
    ldLocal: 0, stLocal: 0, globalVecRatioPct: null, hasNarrowGlobalLoads: false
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
  if (ptxDiagnostic) uncertainty.push(ptxDiagnostic);

  if (hasSpill) {
    findings.push(
      `Local register spill detected (${spillStores}B stores / ${spillLoads}B loads, ${registers} regs); spills hit local memory (L1/L2/VRAM).`
    );
  } else if (hasPtxLocalOnly) {
    findings.push(
      `PTX local memory ops (${mem.ldLocal} ld.local / ${mem.stLocal} st.local) before ptxas optimization; verify actual spill bytes with ptxas -v.`
    );
  }
  if (occ.zeroResidency) {
    findings.push(
      `Zero theoretical SM residency on ${occ.arch} (activeBlocksPerSm=0, limited by ${occ.limitingFactor}); launch configuration or resource usage exceeds hardware limits.`
    );
  } else if (occ.occupancyPct !== null && occ.occupancyPct < 50) {
    if (isTensorCore) {
      findings.push(`Theoretical SM residency is ${occ.occupancyPct}% (${occ.activeWarpsPerSm}/${occ.maxWarpsPerSm} warps, limited by ${occ.limitingFactor}) — common for large Tensor Core register/smem tiles; higher occupancy alone does not guarantee faster execution, verify Tensor pipe utilization via ncu.`);
    } else {
      findings.push(`Low theoretical SM residency: ${occ.occupancyPct}% (${occ.activeWarpsPerSm}/${occ.maxWarpsPerSm} warps on ${occ.arch}, limited by ${occ.limiters.join(' + ') || occ.limitingFactor}); verify achieved occupancy and stall reasons via ncu before reducing registers/smem.`);
    }
  }
  const scalarGlobalIssue = !isTensorCore && mem.ldGlobalScalar >= 4 && mem.ldGlobalVec === 0 && mem.cpAsync === 0 && mem.tmaAsync === 0;
  if (scalarGlobalIssue) {
    findings.push(`All ${mem.ldGlobalScalar} static PTX global loads are scalar (0 v2/v4 or cp.async); check 128-bit vectorized loads (float4 / half8) if runtime accesses are contiguous.`);
  }
  if ((sync.barSync + sync.mbarrier) >= 4 && mem.cpAsync === 0 && mem.tmaAsync === 0) {
    findings.push(`High static barrier count (${sync.barSync} bar.sync, ${sync.mbarrier} mbarrier) without cp.async/TMA pipelining; inspect stall_barrier in ncu.`);
  }
  const tcOpsTotal = (comp.tensorCoreMma || 0) + (comp.tensorCoreWgmma || 0);
  if (comp.cvtOps >= 8 && (comp.dp4aInt8 > 0 || comp.fmaF16Bf16 > 0 || isTensorCore)) {
    findings.push(`High static conversion density (${comp.cvtOps} cvt ops alongside low-precision/Tensor ops); watch SIMT dequantization ALU bottleneck.`);
  }
  if (ptx.runtimeStride) {
    const rs = ptx.runtimeStride;
    findings.push(
      `PTX %tid.x register-provenance (${rs.kind}): lane index multiplied by runtime .param ${rs.paramReg} (${rs.paramName}) feeding global memory (${rs.instructions[0]}); runtime stride may still be 1 — verify coalescing via ncu or specialize a unit-stride fast path.`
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

  uncertainty.push('PTX instruction counts are static pre-SASS features (not dynamic traffic); global coalescing efficiency, achieved occupancy, bank conflicts, and L2 hit rate require runtime hardware counters (Nsight Compute / ncu).');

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
    arch: occ.arch,
    hasPtx: hasPtxBody,
    hasPtxas: Boolean(ptxasRes),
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
    // Convenience flat counters (static PTX instruction counts, not dynamic traffic)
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
  dynamicSmemBytes = 0,
  ptxDiagnostic = null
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
      dynamicSmemBytes: effDynSmem,
      ptxDiagnostic
    });
  });

  return {
    ok: true,
    toolchain: {
      compiler: ptxasLog ? (ptxMap.size > 0 ? 'ptx+ptxas' : 'ptxas-only') : 'ptx',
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

function formatSpawnFailure(label, res, logText) {
  const parts = [];
  if (res.error) parts.push(`error=${res.error.message || res.error}`);
  if (res.signal) parts.push(`signal=${res.signal}`);
  if (res.status !== 0 && res.status != null) parts.push(`exit=${res.status}`);
  const summary = parts.length > 0 ? parts.join(', ') : 'unknown failure';
  const detail = String(logText || '').trim();
  return detail ? `${label} failed (${summary}):\n${detail}` : `${label} failed (${summary}).`;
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

  const stem = path.basename(sourcePath, path.extname(sourcePath)).replace(/[^A-Za-z0-9_.-]/g, '_') || 'cuda';
  const scratchDir = fs.mkdtempSync(path.join(buildDir, `.mt-cuda-${stem}-`));
  const cubinPath = path.join(scratchDir, `${stem}.cubin`);
  const ptxPath = path.join(scratchDir, `${stem}.ptx`);

  try {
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
      { cwd: scratchDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
    );
    const ptxasLog = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
    if (cubinRes.error || cubinRes.signal || cubinRes.status !== 0) {
      return {
        ok: false,
        ptxStatus: 'not_run',
        toolchain: { ...tc, arch },
        log: ptxasLog,
        diagnostics: [formatSpawnFailure('nvcc -cubin', cubinRes, ptxasLog)],
        error: formatSpawnFailure('nvcc -cubin', cubinRes, ptxasLog)
      };
    }

    const ptxRes = spawnSync(
      tc.bin,
      ['-O3', ...stdArgs, ...extraArgs, `-arch=${arch}`, '-ptx', '-lineinfo', ...ccbinArgs, ...incArgs, ...defArgs, '-o', ptxPath, sourcePath],
      { cwd: scratchDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
    );
    const ptxLog = `${ptxRes.stdout || ''}\n${ptxRes.stderr || ''}`;
    const ptxasMap = parsePtxasReport(ptxasLog);

    let ptxText = '';
    let ptxStatus = 'ok';
    let ptxDiagnostic = null;

    if (ptxRes.error || ptxRes.signal || ptxRes.status !== 0) {
      ptxStatus = 'failed';
      ptxDiagnostic = formatSpawnFailure('nvcc -ptx', ptxRes, ptxLog);
    } else if (!fs.existsSync(ptxPath)) {
      ptxStatus = 'missing';
      ptxDiagnostic = 'nvcc -ptx exited 0 without producing a fresh PTX output file.';
    } else {
      const rawPtx = fs.readFileSync(ptxPath, 'utf8');
      if (!rawPtx.trim()) {
        ptxStatus = 'empty';
        ptxDiagnostic = 'nvcc -ptx produced an empty PTX file.';
      } else {
        const hdr = parsePtxHeader(rawPtx);
        const entries = parsePtxEntries(rawPtx);
        if (!hdr.ptxVersion && !hdr.targetArch && entries.size === 0) {
          ptxStatus = 'malformed';
          ptxDiagnostic = 'nvcc -ptx output was malformed (missing PTX header and .entry definitions).';
        } else {
          ptxText = rawPtx;
        }
      }
    }

    const diagnostics = ptxDiagnostic ? [ptxDiagnostic] : [];
    if (ptxStatus !== 'ok' && ptxasMap.size === 0) {
      return {
        ok: false,
        ptxStatus,
        toolchain: { ...tc, arch },
        log: ptxasLog,
        ptxLog,
        ptxText: '',
        kernels: [],
        diagnostics,
        error: `${ptxDiagnostic} No cubin/ptxas kernel facts were recovered.`
      };
    }

    const analyzed = analyzePtxText({
      ptxText,
      ptxasLog,
      arch,
      blockDim,
      dynamicSmemBytes,
      ptxDiagnostic: ptxStatus !== 'ok'
        ? `PTX emission ${ptxStatus} (${ptxDiagnostic.split('\n')[0]}); reporting cubin/ptxas-only resource facts without PTX instruction analysis.`
        : null
    });

    return {
      ok: true,
      partial: ptxStatus !== 'ok',
      ptxStatus,
      diagnostics,
      toolchain: { ...tc, arch },
      log: ptxasLog,
      ptxLog,
      ptxText,
      kernels: analyzed.kernels
    };
  } finally {
    try {
      fs.rmSync(scratchDir, { recursive: true, force: true });
    } catch { /* ignore best-effort scratch cleanup */ }
  }
}
