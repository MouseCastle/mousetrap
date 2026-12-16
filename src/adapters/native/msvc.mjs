/**
 * mousetrap · Portable MSVC Toolchain Adapter
 * - Auto-discovers MSVC via PATH (ONLY when INCLUDE is also configured) or Windows vswhere.exe + vcvars64.bat.
 * - Locale-agnostic version detection and C/English locale env forcing (works across localized Windows installs).
 * - Compiles C++17 targets with `/O2 /arch:AVX2 /Qvec-report:2 /FAs` and captures compiler output + ASM listing.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

let cachedToolchain = null;

function withEnglishLocale(baseEnv = process.env) {
  return {
    ...baseEnv,
    LC_ALL: 'C',
    LANG: 'C',
    LANGUAGE: 'C',
    VSLANG: '1033'
  };
}

function findVsInstallViaVswhere() {
  if (process.platform !== 'win32') return null;
  const vswhere = path.join(
    process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)',
    'Microsoft Visual Studio', 'Installer', 'vswhere.exe'
  );
  if (fs.existsSync(vswhere)) {
    const res = spawnSync(
      vswhere,
      ['-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
    );
    const installDir = (res.stdout || '').trim().split(/\r?\n/)[0];
    if (installDir && fs.existsSync(installDir)) return installDir;
  }
  // Direct filesystem fallback (works even when COM/vswhere is restricted)
  const pf = process.env.ProgramFiles || 'C:\\Program Files';
  for (const year of ['2022', '2019']) {
    for (const ed of ['Community', 'Professional', 'Enterprise', 'BuildTools']) {
      const dir = path.join(pf, 'Microsoft Visual Studio', year, ed);
      if (fs.existsSync(path.join(dir, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat'))) {
        return dir;
      }
    }
  }
  return null;
}

function captureVcvars64Env(vsInstallDir) {
  const vcvars = path.join(vsInstallDir, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat');
  if (!fs.existsSync(vcvars)) return null;
  const res = spawnSync(
    'cmd.exe',
    ['/d', '/s', '/c', `"call "${vcvars}" >nul 2>&1 && set"`],
    { encoding: 'utf8', windowsVerbatimArguments: true, stdio: ['ignore', 'pipe', 'pipe'] }
  );
  if (res.status !== 0 || !res.stdout) return null;
  const env = { ...process.env };
  for (const line of res.stdout.split(/\r?\n/)) {
    const idx = line.indexOf('=');
    if (idx > 0) env[line.slice(0, idx)] = line.slice(idx + 1);
  }
  return env;
}

function findClExeInVsInstall(vsInstallDir) {
  const msvcRoot = path.join(vsInstallDir, 'VC', 'Tools', 'MSVC');
  if (!fs.existsSync(msvcRoot)) return null;
  const vers = fs.readdirSync(msvcRoot).sort().reverse();
  for (const v of vers) {
    const candidate = path.join(msvcRoot, v, 'bin', 'Hostx64', 'x64', 'cl.exe');
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function probeClVersion(bin, env) {
  const res = spawnSync(bin, [], { env: withEnglishLocale(env), encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (res.error) return null;
  const text = `${res.stderr || ''}\n${res.stdout || ''}`;
  const m = text.match(/\b(\d{2}\.\d+(?:\.\d+)?)\b/);
  if (m) return m[1];
  return /Microsoft/i.test(text) ? 'cl' : null;
}

export function resolveMsvcToolchain(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) {
    const binDir = path.dirname(explicitPath);
    const env = withEnglishLocale({ ...process.env, PATH: `${binDir}${path.delimiter}${process.env.PATH || ''}` });
    const ver = probeClVersion(explicitPath, env);
    return { bin: explicitPath, binDir, env, version: ver || 'cl' };
  }
  if (cachedToolchain) return cachedToolchain;

  // Fast path ONLY when cl.exe is on PATH AND INCLUDE + LIB are already populated
  // (avoids C1034 missing STL headers when cl.exe is on PATH outside Developer Prompt).
  const hasIncludeEnv = Boolean((process.env.INCLUDE || process.env.Include || '').trim());
  const hasLibEnv = Boolean((process.env.LIB || process.env.Lib || '').trim());
  if (hasIncludeEnv && hasLibEnv) {
    const baseEnv = withEnglishLocale(process.env);
    const directVer = probeClVersion('cl', baseEnv);
    if (directVer) {
      let resolvedBin = 'cl';
      if (process.platform === 'win32') {
        const w = spawnSync('where', ['cl'], { env: baseEnv, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
        const first = (w.stdout || '').trim().split(/\r?\n/)[0];
        if (first && fs.existsSync(first)) resolvedBin = first;
      }
      cachedToolchain = {
        bin: resolvedBin,
        binDir: path.isAbsolute(resolvedBin) ? path.dirname(resolvedBin) : null,
        env: baseEnv,
        version: directVer
      };
      return cachedToolchain;
    }
  }

  // Standard path: vswhere.exe + vcvars64.bat
  const vsDir = findVsInstallViaVswhere();
  if (vsDir) {
    const vcEnv = captureVcvars64Env(vsDir);
    const clBin = findClExeInVsInstall(vsDir) || 'cl';
    const env = withEnglishLocale(vcEnv || process.env);
    const ver = probeClVersion(clBin, env);
    if (ver) {
      cachedToolchain = {
        bin: clBin,
        binDir: path.isAbsolute(clBin) ? path.dirname(clBin) : null,
        env,
        version: ver
      };
      return cachedToolchain;
    }
  }

  throw new Error('MSVC cl.exe not found. Install Visual Studio C++ Build Tools or pass --msvc <path>.');
}

/**
 * Compile a C++ source file with MSVC `/O2 /arch:AVX2 /Qvec-report:2 /FAs`.
 * If `linkExe` is true, also links an executable for live probe execution.
 */
export function compileMsvc({
  sourcePath,
  buildDir,
  includeDirs = [],
  extraFlags = [],
  arch = 'AVX2',
  linkExe = true,
  msvcPath = ''
}) {
  const tc = resolveMsvcToolchain(msvcPath);
  fs.mkdirSync(buildDir, { recursive: true });

  const stem = path.basename(sourcePath, path.extname(sourcePath));
  const asmPath = path.join(buildDir, `${stem}.asm`);
  const objPath = path.join(buildDir, `${stem}.obj`);
  const exePath = path.join(buildDir, `${stem}.exe`);

  const args = [
    '/nologo', '/O2', `/arch:${arch}`, '/std:c++17', '/EHsc',
    '/Qvec-report:2', '/FAs', `/Fa${asmPath}`, `/Fo${objPath}`,
    ...includeDirs.map(d => `/I${d}`),
    ...extraFlags,
    ...(linkExe ? [`/Fe${exePath}`] : ['/c']),
    sourcePath
  ];

  const res = spawnSync(tc.bin, args, {
    cwd: buildDir,
    env: withEnglishLocale(tc.env),
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024
  });

  const combinedLog = `${res.stdout || ''}\n${res.stderr || ''}`;
  if (res.status !== 0) {
    return {
      ok: false,
      toolchain: { compiler: 'msvc', version: tc.version, arch },
      log: combinedLog,
      error: `MSVC compile failed (exit ${res.status}):\n${combinedLog.trim()}`
    };
  }

  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  return {
    ok: true,
    toolchain: { compiler: 'msvc', version: tc.version, arch },
    log: combinedLog,
    asmPath,
    asmText,
    exePath: linkExe && fs.existsSync(exePath) ? exePath : null,
    env: tc.env
  };
}
