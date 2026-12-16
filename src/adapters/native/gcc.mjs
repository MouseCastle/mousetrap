/**
 * mousetrap · GCC Adapter (Linux x86_64/ARM64 + MinGW)
 * - Uses `-O3 -std=c++17 -march=native -fopt-info-vec-all` for vectorization diagnostics
 * - Emits `-S -g1 -fverbose-asm` for exact `.loc` <-> ASM reverse mapping (reuses shared Unix ASM parser).
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { parseUnixAsmForFunction } from './clang.mjs';

function withEnglishLocale(baseEnv = process.env) {
  return {
    ...baseEnv,
    LC_ALL: 'C',
    LANG: 'C',
    LANGUAGE: 'C',
    VSLANG: '1033'
  };
}

export function resolveGccToolchain(explicitPath = '') {
  const bin = explicitPath || 'g++';
  const childEnv = withEnglishLocale();
  const res = spawnSync(bin, ['--version'], { env: childEnv, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (res.error || res.status !== 0) return null;
  const text = `${res.stdout || ''}\n${res.stderr || ''}`;
  if (/Apple clang|clang/i.test(text)) return null; // macOS aliases g++ -> clang++
  const verM = text.match(/(\d+\.\d+(?:\.\d+)?)/);
  const targetRes = spawnSync(bin, ['-dumpmachine'], { env: childEnv, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  const target = (targetRes.stdout || '').trim() || process.arch;
  return {
    bin,
    compiler: 'gcc',
    version: verM ? verM[1] : 'g++',
    target,
    isa: /arm64|aarch64/i.test(target) ? 'arm64' : 'x86_64',
    platform: process.platform
  };
}

export function compileGcc({
  sourcePath,
  buildDir,
  includeDirs = [],
  extraFlags = [],
  arch = 'native',
  linkExe = true,
  compilerPath = ''
}) {
  const tc = resolveGccToolchain(compilerPath);
  if (!tc) {
    return { ok: false, error: 'g++ not found on PATH. Install GCC (g++) or pass --compiler clang/msvc.' };
  }
  fs.mkdirSync(buildDir, { recursive: true });

  const stem = path.basename(sourcePath, path.extname(sourcePath));
  const asmPath = path.join(buildDir, `${stem}.s`);
  const exePath = path.join(buildDir, `${stem}${process.platform === 'win32' ? '.exe' : ''}`);
  const archFlag = tc.isa === 'arm64'
    ? (arch === 'native' ? '-mcpu=native' : `-mcpu=${arch}`)
    : (arch === 'AVX2' ? '-mavx2 -mfma' : (arch === 'native' ? '-march=native' : `-march=${arch}`));

  const baseArgs = [
    '-O3', '-std=c++17', ...archFlag.split(/\s+/),
    '-fopt-info-vec-optimized',
    '-fopt-info-vec-missed',
    '-g1',
    ...includeDirs.map(d => `-I${d}`),
    ...extraFlags
  ];

  const childEnv = withEnglishLocale();
  const asmRes = spawnSync(tc.bin, [...baseArgs, '-S', '-fverbose-asm', '-o', asmPath, sourcePath], {
    cwd: buildDir,
    env: childEnv,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024
  });
  const combinedLog = `${asmRes.stdout || ''}\n${asmRes.stderr || ''}`;
  if (asmRes.status !== 0) {
    return {
      ok: false,
      toolchain: { compiler: 'gcc', version: tc.version, arch, isa: tc.isa, platform: tc.platform },
      log: combinedLog,
      error: `GCC compile failed (exit ${asmRes.status}):\n${combinedLog.trim()}`
    };
  }

  if (linkExe) {
    const exeRes = spawnSync(tc.bin, [...baseArgs, '-pthread', '-o', exePath, sourcePath], {
      cwd: buildDir,
      env: childEnv,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024
    });
    if (exeRes.status !== 0) {
      return {
        ok: false,
        toolchain: { compiler: 'gcc', version: tc.version, arch, isa: tc.isa, platform: tc.platform },
        log: `${combinedLog}\n${exeRes.stderr || ''}`,
        error: `GCC link failed (exit ${exeRes.status}):\n${exeRes.stderr || exeRes.stdout}`
      };
    }
  }

  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  return {
    ok: true,
    toolchain: { compiler: 'gcc', version: tc.version, arch, isa: tc.isa, platform: tc.platform },
    log: combinedLog,
    asmPath,
    asmText,
    exePath: linkExe && fs.existsSync(exePath) ? exePath : null,
    env: childEnv
  };
}

function classifyGccReason(detail) {
  const d = detail.toLowerCase();
  if (/reduction|unsafe-math|floating-point|fp/.test(d)) return { reason: 'fp-reduction', category: 'fp-reduction' };
  if (/data ref|dependence|aliasing|cannot determine dependence/.test(d)) return { reason: 'data-dep', category: 'data-dep' };
  if (/strided|non-contiguous|gather|scatter|grouped access/.test(d)) return { reason: 'non-unit-stride', category: 'non-unit-stride' };
  if (/number of iterations|induction|step/.test(d)) return { reason: 'induction-var', category: 'induction-var' };
  if (/call|function/.test(d)) return { reason: 'call-in-loop', category: 'call-in-loop' };
  if (/control flow|multiple exits|inner loop/.test(d)) return { reason: 'control-flow', category: 'control-flow' };
  if (/cost model|not profitable/.test(d)) return { reason: 'cost-model', category: 'cost-model' };
  return { reason: 'missed', category: 'blocked' };
}

/**
 * Pure parser for GCC `-fopt-info-vec-optimized` & `-fopt-info-vec-missed`.
 */
export function parseGccRemarks(logText, srcPath) {
  const baseLower = path.basename(srcPath).toLowerCase();
  const byLine = new Map();

  for (const raw of String(logText || '').split(/\r?\n/)) {
    // e.g. foo.cpp:86:21: optimized: loop vectorized using 32 byte vectors
    // e.g. foo.cpp:86:21: missed: couldn't vectorize loop
    // e.g. foo.cpp:89:27: missed: not vectorized: reduction requires -funsafe-math-optimizations
    const m = raw.match(/^(.*):(\d+):(\d+):\s*(optimized|missed):\s*(.+)$/i);
    if (!m) continue;
    const filePart = m[1].trim().toLowerCase();
    if (!filePart.endsWith(baseLower)) continue;
    const ln = parseInt(m[2], 10);
    const kind = m[4].toLowerCase();
    const detail = m[5].trim();

    if (kind === 'optimized' && /loop vectorized/i.test(detail)) {
      const bM = detail.match(/(\d+)\s+byte\s+vectors/i);
      const bytes = bM ? parseInt(bM[1], 10) : 32;
      const width = Math.max(1, Math.round(bytes / 4));
      byLine.set(ln, {
        line: ln,
        code: 'gcc-vec',
        reason: `${bytes}B`,
        tag: `gcc-vec:${bytes}B(w${width})`,
        vectorized: true,
        vectorWidth: width,
        category: 'vectorized',
        explanation: detail
      });
      continue;
    }

    if (kind === 'missed') {
      const existing = byLine.get(ln);
      if (existing && existing.vectorized) continue;
      const { reason, category } = classifyGccReason(detail);
      if (!existing || (existing.category === 'blocked' && category !== 'blocked')) {
        byLine.set(ln, {
          line: ln,
          code: 'gcc-missed',
          reason,
          tag: `gcc-missed:${reason}`,
          vectorized: false,
          vectorWidth: 1,
          category,
          explanation: detail
        });
      }
    }
  }
  return byLine;
}

export { parseUnixAsmForFunction as parseGccAsmForFunction };
