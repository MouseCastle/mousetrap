/**
 * mousetrap · CUDA Adapter (`nvcc -cubin -Xptxas -v` + `-ptx -lineinfo`)
 * Cross-platform (Windows with auto MSVC `-ccbin` + Linux with system `g++`).
 * Extracts exact ptxas registers, local spill bytes, shared memory, theoretical SM occupancy,
 * and PTX global/shared/FMA/branch facts for mechanical GPU bottleneck classification.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { resolveMsvcToolchain } from './msvc.mjs';

let cachedNvcc = null;

export function resolveNvccToolchain(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return { bin: explicitPath, compiler: 'nvcc' };
  if (cachedNvcc) return cachedNvcc;

  const tryBin = (bin) => {
    const r = spawnSync(bin, ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
    if (r.error || r.status !== 0) return null;
    const verM = `${r.stdout || ''}\n${r.stderr || ''}`.match(/release\s+(\d+\.\d+)/i);
    return { bin, compiler: 'nvcc', version: verM ? verM[1] : 'nvcc', isa: 'ptx', platform: process.platform };
  };

  let found = tryBin('nvcc');
  if (!found && process.env.CUDA_PATH) {
    const c = path.join(process.env.CUDA_PATH, 'bin', process.platform === 'win32' ? 'nvcc.exe' : 'nvcc');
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
      map.set(cur, { registers: 0, spillStores: 0, spillLoads: 0, smemBytes: 0, barriers: 0 });
      continue;
    }
    if (!cur) continue;
    const rec = map.get(cur);
    const sp = ln.match(/(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads/);
    if (sp) { rec.spillStores = parseInt(sp[1], 10); rec.spillLoads = parseInt(sp[2], 10); }
    const rg = ln.match(/Used\s+(\d+)\s+registers/);
    if (rg) rec.registers = parseInt(rg[1], 10);
    const sm = ln.match(/(\d+)\s+bytes smem/);
    if (sm) rec.smemBytes = parseInt(sm[1], 10);
    const br = ln.match(/used\s+(\d+)\s+barriers/);
    if (br) rec.barriers = parseInt(br[1], 10);
  }
  return map;
}

export function parsePtxEntries(ptxText) {
  const blocks = new Map();
  const entryRe = /\.visible\s+\.entry\s+([A-Za-z_]\w*)\s*\([\s\S]*?^\}/gm;
  let em;
  while ((em = entryRe.exec(String(ptxText || ''))) !== null) {
    const kName = em[1];
    const body = em[0];
    const ldGlobal = (body.match(/\bld\.global\b/g) || []).length;
    const stGlobal = (body.match(/\bst\.global\b/g) || []).length;
    const ldShared = (body.match(/\bld\.shared\b/g) || []).length;
    const stShared = (body.match(/\bst\.shared\b/g) || []).length;
    const fmaOps = (body.match(/\bfma\.rn\.f32\b/g) || []).length;
    const divOps = (body.match(/\bdiv\.(?:rn|approx)\.f32\b/g) || []).length;
    const condBranches = (body.match(/@%p\d+\s+bra\b/g) || []).length;
    const shlM = body.match(/shl\.b32\s+%r\d+,\s*%r\d+,\s*(\d+)/);
    const ptxStrideElems = shlM ? (1 << parseInt(shlM[1], 10)) : 1;
    const ptxLines = body.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('.loc') && !l.startsWith('//'));
    blocks.set(kName, {
      ldGlobal, stGlobal, ldShared, stShared, fmaOps, divOps, condBranches, ptxStrideElems,
      snippet: ptxLines.slice(0, 28)
    });
  }
  return blocks;
}

function estimateSmOccupancyPct(registers) {
  // Ampere/Ada (sm_86/sm_89): 65,536 32-bit registers per SM, 48 warps (1536 threads) max
  if (!registers || registers <= 0) return 100;
  const regsPerWarp = Math.ceil(registers / 2) * 2 * 32;
  const maxWarpsByReg = Math.floor(65536 / regsPerWarp);
  return Math.min(100, Math.round((maxWarpsByReg / 48) * 100));
}

export function compileCuda({ sourcePath, buildDir, includeDirs = [], arch = 'sm_86', compilerPath = '' }) {
  const tc = resolveNvccToolchain(compilerPath);
  if (!tc) return { ok: false, error: 'CUDA nvcc not found on PATH or CUDA_PATH.' };
  fs.mkdirSync(buildDir, { recursive: true });

  const stem = path.basename(sourcePath, path.extname(sourcePath));
  const cubinPath = path.join(buildDir, `${stem}.cubin`);
  const ptxPath = path.join(buildDir, `${stem}.ptx`);

  let env = process.env;
  const ccbinArgs = [];
  if (process.platform === 'win32') {
    try {
      const msvc = resolveMsvcToolchain();
      env = msvc.env;
      if (msvc.binDir) ccbinArgs.push('-ccbin', msvc.binDir);
    } catch { /* rely on nvcc default */ }
  }

  const incArgs = includeDirs.map(d => `-I${d}`);
  const cubinRes = spawnSync(
    tc.bin,
    ['-O3', `-arch=${arch}`, '-cubin', '-Xptxas', '-v', ...ccbinArgs, ...incArgs, '-o', cubinPath, sourcePath],
    { cwd: buildDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
  );
  const ptxasLog = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
  if (cubinRes.status !== 0) {
    return { ok: false, toolchain: { ...tc, arch }, log: ptxasLog, error: `nvcc failed:\n${ptxasLog.trim()}` };
  }

  spawnSync(
    tc.bin,
    ['-O3', `-arch=${arch}`, '-ptx', '-lineinfo', ...ccbinArgs, ...incArgs, '-o', ptxPath, sourcePath],
    { cwd: buildDir, env, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }
  );

  const ptxText = fs.existsSync(ptxPath) ? fs.readFileSync(ptxPath, 'utf8') : '';
  const ptxasMap = parsePtxasReport(ptxasLog);
  const ptxMap = parsePtxEntries(ptxText);

  const kernels = [];
  for (const [kName, res] of ptxasMap.entries()) {
    const ptx = ptxMap.get(kName) || {};
    const occupancyPct = estimateSmOccupancyPct(res.registers);
    const hasSpill = (res.spillStores + res.spillLoads) > 0;
    const coalescingPct = ptx.ptxStrideElems > 1 ? Math.max(3, Math.round(100 / ptx.ptxStrideElems)) : 100;
    const verdict = hasSpill
      ? 'GPU_REG_SPILL'
      : (coalescingPct < 50 ? 'GPU_UNCOALESCED_GLOBAL' : (occupancyPct < 50 ? 'GPU_LOW_OCCUPANCY' : 'GPU_MEM_OR_COMPUTE_OK'));
    kernels.push({
      kernelName: kName,
      registers: res.registers,
      spillStores: res.spillStores,
      spillLoads: res.spillLoads,
      smemBytes: res.smemBytes,
      occupancyPct,
      coalescingPct,
      ptxStrideElems: ptx.ptxStrideElems || 1,
      ldGlobal: ptx.ldGlobal || 0,
      stGlobal: ptx.stGlobal || 0,
      ldShared: ptx.ldShared || 0,
      fmaOps: ptx.fmaOps || 0,
      condBranches: ptx.condBranches || 0,
      verdict,
      snippet: ptx.snippet || []
    });
  }

  return {
    ok: true,
    toolchain: { ...tc, arch },
    log: ptxasLog,
    ptxText,
    kernels
  };
}
