/**
 * mousetrap · Clang / Apple Clang Adapter (Linux x86_64/ARM64 + macOS Apple Silicon/Intel + Windows Clang)
 * - Uses `-O3 -std=c++17 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize`
 * - Generates `-S -gline-tables-only -fverbose-asm` for exact source-line <-> ASM reverse mapping.
 * - Normalizes both x86_64 (AVX2/AVX-512) and ARM64 (Apple Silicon NEON/SVE) into unified MouseTrap facts.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { detectAsmVecVersioning } from '../../analyzer/compiler-facts.mjs';

function withEnglishLocale(baseEnv = process.env) {
  return {
    ...baseEnv,
    LC_ALL: 'C',
    LANG: 'C',
    LANGUAGE: 'C',
    VSLANG: '1033'
  };
}

function detectIsa(archHint = '') {
  const h = String(archHint || '').toLowerCase();
  if (h.includes('arm') || h.includes('aarch64') || h.includes('neon') || h.includes('apple')) return 'arm64';
  if (h.includes('x86') || h.includes('avx')) return 'x86_64';
  return process.arch === 'arm64' ? 'arm64' : 'x86_64';
}

export function resolveClangToolchain(explicitPath = '') {
  const bin = explicitPath || 'clang++';
  const res = spawnSync(bin, ['--version'], { env: withEnglishLocale(), encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (res.error || res.status !== 0) return null;
  const text = `${res.stdout || ''}\n${res.stderr || ''}`;
  const isApple = /Apple clang/i.test(text);
  const verM = text.match(/version\s+(\d+\.\d+(?:\.\d+)?)/i);
  const targetM = text.match(/Target:\s*([^\r\n]+)/i);
  const target = targetM ? targetM[1].trim() : process.arch;
  return {
    bin,
    compiler: isApple ? 'apple-clang' : 'clang',
    version: verM ? verM[1] : 'clang',
    target,
    isa: /arm64|aarch64/i.test(target) ? 'arm64' : 'x86_64',
    platform: process.platform
  };
}

export function compileClang({
  sourcePath,
  buildDir,
  includeDirs = [],
  extraFlags = [],
  arch = 'native',
  linkExe = true,
  compilerPath = ''
}) {
  const tc = resolveClangToolchain(compilerPath);
  if (!tc) {
    return { ok: false, error: 'clang++ not found on PATH. Install LLVM/Clang or Xcode Command Line Tools.' };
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
    '-Rpass=loop-vectorize',
    '-Rpass-missed=loop-vectorize',
    '-Rpass-analysis=loop-vectorize',
    '-gline-tables-only',
    ...includeDirs.map(d => `-I${d}`),
    ...extraFlags
  ];

  const childEnv = withEnglishLocale();

  // 1. Emit annotated ASM + capture -Rpass remarks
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
      toolchain: { compiler: tc.compiler, version: tc.version, arch, isa: tc.isa, platform: tc.platform },
      log: combinedLog,
      error: `Clang compile failed (exit ${asmRes.status}):\n${combinedLog.trim()}`
    };
  }

  // 2. Link executable if requested
  if (linkExe) {
    const linkFlags = process.platform === 'linux' ? ['-pthread'] : (process.platform === 'darwin' ? ['-pthread'] : []);
    const exeRes = spawnSync(tc.bin, [...baseArgs, ...linkFlags, '-o', exePath, sourcePath], {
      cwd: buildDir,
      env: childEnv,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024
    });
    if (exeRes.status !== 0) {
      return {
        ok: false,
        toolchain: { compiler: tc.compiler, version: tc.version, arch, isa: tc.isa, platform: tc.platform },
        log: `${combinedLog}\n${exeRes.stderr || ''}`,
        error: `Clang link failed (exit ${exeRes.status}):\n${exeRes.stderr || exeRes.stdout}`
      };
    }
  }

  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  return {
    ok: true,
    toolchain: { compiler: tc.compiler, version: tc.version, arch, isa: tc.isa, platform: tc.platform },
    log: combinedLog,
    asmPath,
    asmText,
    exePath: linkExe && fs.existsSync(exePath) ? exePath : null,
    env: childEnv
  };
}

function classifyClangReason(detail) {
  const d = detail.toLowerCase();
  if (/floating-point|reorder|fast-math|\bfp\b|reduction|recurrence|loop-carried/.test(d)) return { reason: 'fp-reduction', category: 'fp-reduction' };
  if (/cannot identify array bounds|aliasing|unsafe dependent memory|dependence/.test(d)) return { reason: 'data-dep', category: 'data-dep' };
  if (/non-contiguous|strided|interleave|gather|scatter/.test(d)) return { reason: 'non-unit-stride', category: 'non-unit-stride' };
  if (/induction|trip count|could not determine number of loop iterations/.test(d)) return { reason: 'induction-var', category: 'induction-var' };
  if (/call instruction|cannot be vectorized/.test(d) && /call/.test(d)) return { reason: 'call-in-loop', category: 'call-in-loop' };
  if (/control flow|multiple exits|switch|branch/.test(d)) return { reason: 'control-flow', category: 'control-flow' };
  if (/cost-model|not beneficial|too few iterations/.test(d)) return { reason: 'cost-model', category: 'cost-model' };
  return { reason: 'missed', category: 'blocked' };
}

/**
 * Pure parser for Clang `-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, `-Rpass-analysis=loop-vectorize`.
 * Works identically on Linux Clang and macOS Apple Clang.
 */
export function parseClangRemarks(logText, srcPath) {
  const baseLower = path.basename(srcPath).toLowerCase();
  const byLine = new Map();

  for (const raw of String(logText || '').split(/\r?\n/)) {
    // e.g. foo.cpp:86:9: remark: vectorized loop (vectorization width: 4, interleaved count: 2) [-Rpass=loop-vectorize]
    // e.g. foo.cpp:86:9: remark: loop not vectorized: cannot prove it is safe to reorder floating-point operations [-Rpass-analysis=loop-vectorize]
    const m = raw.match(/^(.*):(\d+):(\d+):\s*remark:\s*(.+?)\s*\[-(Rpass(?:-[a-z]+)?)=loop-vectorize\]/i);
    if (!m) continue;
    const filePart = m[1].trim().toLowerCase();
    if (!filePart.endsWith(baseLower)) continue;
    const ln = parseInt(m[2], 10);
    const detail = m[4].trim();
    const passKind = m[5].toLowerCase(); // rpass | rpass-missed | rpass-analysis

    if (passKind === 'rpass' && /vectorized loop/i.test(detail)) {
      const wM = detail.match(/vectorization width:\s*(\d+)/i);
      const width = wM ? parseInt(wM[1], 10) : null;
      byLine.set(ln, {
        line: ln,
        code: 'Rpass',
        reason: width ? `w${width}` : 'vec',
        tag: width ? `Rpass:vec(w${width})` : 'Rpass:vec',
        vectorized: true,
        vectorWidth: width,
        category: 'vectorized',
        explanation: detail
      });
      continue;
    }

    // Prefer -Rpass-analysis detail (gives exact cause like FP reorder) over generic -Rpass-missed
    const { reason, category } = classifyClangReason(detail);
    const existing = byLine.get(ln);
    if (existing && existing.vectorized) continue;
    if (!existing || (passKind === 'rpass-analysis' && existing.category === 'blocked')) {
      byLine.set(ln, {
        line: ln,
        code: 'Rpass-missed',
        reason,
        tag: `Rpass-missed:${reason}`,
        vectorized: false,
        vectorWidth: 1,
        category,
        explanation: detail
      });
    }
  }
  return byLine;
}

/**
 * Pure ASM parser for Clang/GCC `.s` output (supports BOTH x86_64 AT&T/Intel AND ARM64 Apple Silicon NEON/SVE).
 */
export function parseUnixAsmForFunction(asmText, fnName, srcPath, fnStartLine, fnEndLine, srcLines, isaHint = '') {
  const text = String(asmText || '');
  const isArm64 = detectIsa(isaHint) === 'arm64' || /\.(?:4s|2d|8h|16b)\b|\bldaxr\b|\bstlxr\b|\bmov\s+x\d+,\s*x\d+/m.test(text);
  const maxLanes = isArm64 ? 4 : 8; // NEON 128-bit = 4xf32; AVX2 256-bit = 8xf32

  // Match demangled/mangled label containing fnName (Linux `_Z...fnName...:` or macOS `__Z...fnName...: ; @...`)
  const labelRe = new RegExp(`^(_?_Z[A-Za-z0-9_]*${fnName}[A-Za-z0-9_]*|_?${fnName}):(?:\\s*(?:;|#|//).*)?$`, 'm');
  const m = labelRe.exec(text);
  if (!m) {
    return {
      found: false, isa: isArm64 ? 'arm64' : 'x86_64', maxLanes,
      ymms: 0, vecOps: 0, xmms: 0, mtxLocks: 0, xchgLocks: 0, gathers: 0, divs: 0, spills: 0,
      mtxLine: null, xchgLine: null, firstYmmLine: null, snippet: []
    };
  }

  // Extract function body until `.size` / `.cfi_endproc` / next top-level function label
  const tail = text.slice(m.index);
  const endM = /^\s*(?:\.cfi_endproc|\.size\s+\S+,)/m.exec(tail.slice(m[0].length));
  const body = endM ? tail.slice(0, m[0].length + endM.index) : tail.slice(0, 16000);

  let curLine = fnStartLine;
  let vecOps = 0, scalarOps = 0, mtxLocks = 0, xchgLocks = 0, gathers = 0, divs = 0, spills = 0;
  let mtxLine = null, xchgLine = null, firstVecLine = null;
  const snippet = [];

  for (const raw of body.split(/\r?\n/)) {
    // DWARF `.loc <fileId> <line> <col>`
    const locM = raw.match(/^\s*\.loc\s+\d+\s+(\d+)/);
    if (locM) {
      const ln = parseInt(locM[1], 10);
      if (ln >= fnStartLine && ln <= fnEndLine) curLine = ln;
      continue;
    }
    const t = raw.trim();
    if (!t || t.startsWith('.') || t.startsWith('#') || t.startsWith('//') || t.startsWith(';')) continue;
    const code = t.replace(/(?:#|\/\/|;).*$/, '').trim();
    if (!code) continue;

    const isVec = isArm64
      ? /\bv\d+\.(?:4s|2d|8h|16b|2s)\b|\bz\d+\.(?:s|d)\b/i.test(code)
      : /%?(?:ymm|zmm)\d+\b/i.test(code);
    const isScalar = isArm64
      ? /\b(?:fadd|fsub|fmul|fdiv|fmadd|fmsub)\s+[sd]\d+/i.test(code)
      : /%?xmm\d+\b/i.test(code);
    const isMtx = /\bpthread_mutex_lock\b|std::__1::mutex::lock|_Mtx_lock/.test(code);
    const isAtomic = isArm64
      ? /\b(?:ldaxr|stlxr|ldxr|stxr|casal|ldaddal|swpal|dmb\s+ish)\b/i.test(code)
      : /^\s*(?:lock\s+|xchg[bwlq]?\b)/i.test(code);
    const isGather = /\bv?gather|v?scatter/i.test(code);
    const isDiv = isArm64 ? /\bfdiv\b/i.test(code) : /\bv?div(?:ss|sd|ps|pd)\b/i.test(code);
    const isSpill = isArm64
      ? /\b(?:str|ldr)\s+[qsdvx]\d+,\s*\[sp\b/i.test(code)
      : /\b(?:v?mov[a-z]+)\b.*(?:%rsp|\[rsp)/i.test(code);

    if (isVec) { vecOps++; if (!firstVecLine) firstVecLine = curLine; }
    if (isScalar) scalarOps++;
    if (isMtx) { mtxLocks++; if (!mtxLine) mtxLine = curLine; }
    if (isAtomic) { xchgLocks++; if (!xchgLine) xchgLine = curLine; }
    if (isGather) gathers++;
    if (isDiv) divs++;
    if (isSpill) spills++;

    if (snippet.length < 28 && (isVec || isMtx || isAtomic || isDiv || /^\.?LBB\d+_|^LBB\d+_/.test(t))) {
      snippet.push(t.slice(0, 96));
    }
  }

  const vecVersioning = detectAsmVecVersioning(body, {
    isArm64,
    isMsvc: false,
    fnStartLine,
    fnEndLine,
    maxLanes
  });

  return {
    found: true,
    isa: isArm64 ? 'arm64' : 'x86_64',
    maxLanes,
    ymms: vecOps,
    vecOps,
    xmms: scalarOps,
    mtxLocks,
    xchgLocks,
    gathers,
    divs,
    spills,
    mtxLine,
    xchgLine,
    firstYmmLine: firstVecLine,
    vecVersioning,
    snippet
  };
}
