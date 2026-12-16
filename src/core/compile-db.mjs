/**
 * mousetrap · CMake `compile_commands.json` & Multi-File Project Discovery (Zero-Dependency)
 *
 * Cross-platform (Windows MSVC + Linux GCC/Clang + macOS Apple Clang + CUDA nvcc):
 *   - Auto-discovers `compile_commands.json` in project root, `build/`, `out/build/**`, or up to 3 parents
 *   - Expands `@response.rsp` files safely (depth-bounded)
 *   - Extracts `-I`/`/I`/`-isystem`, `-D`/`/D`, `-std=`/`/std:`, and CUDA `-arch=`/`-gencode` flags
 *     while stripping compilation-only / output flags (`-c`, `-o`, `/Fo`, `-MD`, `-MF`)
 *   - Collects project C++/CUDA/header/Python sources skipping build & vendor directories
 */
import fs from 'node:fs';
import path from 'node:path';

const SKIP_DIRS = new Set([
  '.git', '.svn', '.hg',
  'build', 'out', 'dist', 'target',
  'node_modules', 'third_party', 'vendor',
  '__pycache__', '.venv', 'venv', '.pytest_cache'
]);

function shouldSkipDir(name) {
  const low = name.toLowerCase();
  if (SKIP_DIRS.has(low)) return true;
  if (low.startsWith('.mousetrap')) return true;
  if (low.startsWith('build-') || low.startsWith('build_') || low.startsWith('cmake-build-')) return true;
  return false;
}

export function normalizePathKey(p) {
  const abs = path.resolve(p).replace(/\\/g, '/');
  return process.platform === 'win32' ? abs.toLowerCase() : abs;
}

/**
 * Shell-like argument tokenizer that preserves Windows backslashes inside paths
 * while supporting double/single quotes and `\"` escapes.
 */
export function tokenizeShellArgs(cmdStr) {
  const s = String(cmdStr || '').replace(/^\uFEFF/, '');
  const tokens = [];
  let cur = '';
  let quote = null; // '"' | "'" | null
  let hasToken = false;

  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote === '"') {
      if (ch === '\\' && (s[i + 1] === '"' || s[i + 1] === '\\')) {
        cur += s[i + 1];
        i++;
      } else if (ch === '"') {
        quote = null;
      } else {
        cur += ch;
      }
      hasToken = true;
    } else if (quote === '\'') {
      if (ch === '\'') {
        quote = null;
      } else {
        cur += ch;
      }
      hasToken = true;
    } else {
      if (/\s/.test(ch)) {
        if (hasToken) {
          tokens.push(cur);
          cur = '';
          hasToken = false;
        }
      } else if (ch === '"' || ch === '\'') {
        quote = ch;
        hasToken = true;
      } else if (ch === '\\' && (s[i + 1] === '"' || s[i + 1] === ' ')) {
        cur += s[i + 1];
        i++;
        hasToken = true;
      } else {
        cur += ch;
        hasToken = true;
      }
    }
  }
  if (hasToken) tokens.push(cur);
  return tokens;
}

export function expandResponseFiles(tokens, baseDir, depth = 0) {
  if (depth > 3) return tokens;
  const out = [];
  for (const tok of tokens) {
    if (tok.startsWith('@') && tok.length > 1) {
      const rspRaw = tok.slice(1).replace(/^["']|["']$/g, '');
      const rspPath = path.isAbsolute(rspRaw) ? rspRaw : path.resolve(baseDir || process.cwd(), rspRaw);
      if (fs.existsSync(rspPath) && fs.statSync(rspPath).isFile()) {
        const rspText = fs.readFileSync(rspPath, 'utf8');
        const expanded = tokenizeShellArgs(rspText);
        out.push(...expandResponseFiles(expanded, path.dirname(rspPath), depth + 1));
        continue;
      }
    }
    out.push(tok);
  }
  return out;
}

function resolveMaybeRel(dir, p) {
  const clean = String(p || '').trim().replace(/^["']|["']$/g, '');
  if (!clean) return null;
  return path.isAbsolute(clean) ? path.normalize(clean) : path.resolve(dir || process.cwd(), clean);
}

/**
 * Extract safe compiler flags (`includeDirs`, `defines`, `std`, `arch`) from one
 * `compile_commands.json` entry while stripping `-c`, `-o`, `/Fo`, `-MD`, `-MF`, etc.
 */
export function extractCompileFlags(entry) {
  const directory = entry?.directory ? path.resolve(entry.directory) : process.cwd();
  const fileRaw = entry?.file || '';
  const absFile = fileRaw
    ? (path.isAbsolute(fileRaw) ? path.resolve(fileRaw) : path.resolve(directory, fileRaw))
    : null;

  let rawTokens = [];
  if (Array.isArray(entry?.arguments) && entry.arguments.length > 0) {
    rawTokens = entry.arguments.map(String);
  } else if (typeof entry?.command === 'string' && entry.command.trim()) {
    rawTokens = tokenizeShellArgs(entry.command);
  }

  // Drop compiler binary (token 0)
  const argTokens = expandResponseFiles(rawTokens.slice(1), directory);

  const includeDirs = [];
  const defines = [];
  let std = null;
  let arch = null;

  const pushUnique = (arr, v) => {
    if (v && !arr.includes(v)) arr.push(v);
  };

  for (let i = 0; i < argTokens.length; i++) {
    const t = argTokens[i];
    if (!t) continue;

    // Strip compilation/output/depfile flags and their values
    if (t === '-c' || t === '/c' || t === '-MD' || t === '-MMD' || t === '-MP' || t === '/nologo' || t === '-TP' || t === '/TP') {
      continue;
    }
    if (t === '-o' || t === '-MF' || t === '-MT' || t === '-MQ' || t === '-x' || t === '-ccbin') {
      i++; // skip value
      continue;
    }
    if (/^\/(?:Fo|Fe|Fd|Fa|Fi|Fp)/i.test(t) || /^-o.+/.test(t)) {
      continue;
    }

    // Include directories (`-I`, `/I`, `-isystem`, `/external:I`)
    if (t === '-I' || t === '/I' || t === '-isystem' || t === '/external:I') {
      const next = argTokens[++i];
      pushUnique(includeDirs, resolveMaybeRel(directory, next));
      continue;
    }
    if ((t.startsWith('-I') || t.startsWith('/I')) && t.length > 2) {
      pushUnique(includeDirs, resolveMaybeRel(directory, t.slice(2)));
      continue;
    }
    if (t.startsWith('-isystem') && t.length > 8) {
      pushUnique(includeDirs, resolveMaybeRel(directory, t.slice(8)));
      continue;
    }
    if (t.startsWith('/external:I') && t.length > 11) {
      pushUnique(includeDirs, resolveMaybeRel(directory, t.slice(11)));
      continue;
    }

    // Macro defines (`-D`, `/D`)
    if (t === '-D' || t === '/D') {
      const next = argTokens[++i];
      if (next) pushUnique(defines, next);
      continue;
    }
    if ((t.startsWith('-D') || t.startsWith('/D')) && t.length > 2) {
      pushUnique(defines, t.slice(2));
      continue;
    }

    // C++ standard (`-std=c++20`, `/std:c++20`)
    const stdM = t.match(/^(?:-std=|\/std:)([A-Za-z0-9+_-]+)$/i);
    if (stdM) {
      std = stdM[1].toLowerCase();
      continue;
    }

    // CUDA architecture (`-arch=sm_86`, `--gpu-architecture=sm_90`, `-gencode arch=compute_86,code=sm_86`)
    const archM = t.match(/^(?:--?arch=|--gpu-architecture=)(sm_\d+[a-z]?|compute_\d+[a-z]?)$/i);
    if (archM) {
      arch = archM[1].toLowerCase().replace(/^compute_/, 'sm_');
      continue;
    }
    if (t === '-gencode' || t === '--generate-code') {
      const next = argTokens[++i] || '';
      const smM = next.match(/code=(?:\[[^\]]*)?(sm_\d+[a-z]?)/i) || next.match(/arch=(compute_\d+[a-z]?)/i);
      if (smM) arch = smM[1].toLowerCase().replace(/^compute_/, 'sm_');
      continue;
    }
    const gencodeInline = t.match(/^(?:-gencode=|--generate-code=)(.+)$/i);
    if (gencodeInline) {
      const smM = gencodeInline[1].match(/code=(?:\[[^\]]*)?(sm_\d+[a-z]?)/i) || gencodeInline[1].match(/arch=(compute_\d+[a-z]?)/i);
      if (smM) arch = smM[1].toLowerCase().replace(/^compute_/, 'sm_');
      continue;
    }
  }

  return {
    file: absFile,
    directory,
    includeDirs,
    defines,
    std,
    arch
  };
}

function findOutBuildCompileCommands(dir) {
  const outBuild = path.join(dir, 'out', 'build');
  if (!fs.existsSync(outBuild) || !fs.statSync(outBuild).isDirectory()) return null;
  const direct = path.join(outBuild, 'compile_commands.json');
  if (fs.existsSync(direct)) return direct;
  try {
    for (const sub of fs.readdirSync(outBuild, { withFileTypes: true })) {
      if (!sub.isDirectory()) continue;
      const cand1 = path.join(outBuild, sub.name, 'compile_commands.json');
      if (fs.existsSync(cand1)) return cand1;
      for (const sub2 of fs.readdirSync(path.join(outBuild, sub.name), { withFileTypes: true })) {
        if (!sub2.isDirectory()) continue;
        const cand2 = path.join(outBuild, sub.name, sub2.name, 'compile_commands.json');
        if (fs.existsSync(cand2)) return cand2;
      }
    }
  } catch { /* ignore unreadable subdirs */ }
  return null;
}

/**
 * Auto-discover `compile_commands.json` from an explicit path, project root,
 * `build/`, `out/build/**`, or up to 3 parent directories.
 */
export function discoverCompileCommands(startPath, explicitPath = null) {
  if (explicitPath) {
    const absExp = path.resolve(explicitPath);
    if (fs.existsSync(absExp) && fs.statSync(absExp).isFile()) return absExp;
    throw new Error(`compile_commands.json not found at explicit path: ${absExp}`);
  }
  const absStart = path.resolve(startPath);
  let cur = fs.existsSync(absStart) && fs.statSync(absStart).isDirectory()
    ? absStart
    : path.dirname(absStart);

  for (let depth = 0; depth <= 3; depth++) {
    const candidates = [
      path.join(cur, 'compile_commands.json'),
      path.join(cur, 'build', 'compile_commands.json'),
      path.join(cur, 'build-release', 'compile_commands.json')
    ];
    for (const c of candidates) {
      if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
    }
    const outBuildHit = findOutBuildCompileCommands(cur);
    if (outBuildHit) return outBuildHit;

    const parent = path.dirname(cur);
    if (!parent || parent === cur) break;
    cur = parent;
  }
  return null;
}

export function loadCompileDatabase(startPath, explicitPath = null) {
  const dbPath = discoverCompileCommands(startPath, explicitPath);
  if (!dbPath) return null;
  const raw = JSON.parse(fs.readFileSync(dbPath, 'utf8').replace(/^\uFEFF/, ''));
  if (!Array.isArray(raw)) {
    throw new Error(`Invalid compile_commands.json (expected JSON array): ${dbPath}`);
  }
  const entries = [];
  const entriesByFile = new Map();
  const byBasename = new Map();
  for (const item of raw) {
    const extracted = extractCompileFlags(item);
    if (!extracted.file) continue;
    entries.push(extracted);
    const key = normalizePathKey(extracted.file);
    entriesByFile.set(key, extracted);
    const bn = path.basename(extracted.file).toLowerCase();
    if (!byBasename.has(bn)) byBasename.set(bn, []);
    byBasename.get(bn).push(extracted);
  }
  return { dbPath, entries, entriesByFile, byBasename };
}

export function lookupCompileFlags(db, filePath) {
  if (!db || !filePath) return null;
  const exact = db.entriesByFile.get(normalizePathKey(filePath));
  if (exact) return exact;
  const bn = path.basename(filePath).toLowerCase();
  const matches = db.byBasename.get(bn) || [];
  if (matches.length === 1) return matches[0];
  return null;
}

/**
 * Recursively collect C++, CUDA, header, and Python files under `rootDir`,
 * skipping build/vendor/vcs directories.
 */
export function collectProjectSourceFiles(rootDir) {
  const absRoot = path.resolve(rootDir);
  const cppFiles = [];
  const cudaFiles = [];
  const headerFiles = [];
  const pyFiles = [];

  const walk = (dir) => {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      if (ent.isDirectory()) {
        if (shouldSkipDir(ent.name)) continue;
        walk(path.join(dir, ent.name));
      } else if (ent.isFile()) {
        const full = path.join(dir, ent.name);
        const ext = path.extname(ent.name).toLowerCase();
        if (ext === '.cpp' || ext === '.cc' || ext === '.cxx') cppFiles.push(full);
        else if (ext === '.cu') cudaFiles.push(full);
        else if (ext === '.h' || ext === '.hpp' || ext === '.cuh') headerFiles.push(full);
        else if (ext === '.py') pyFiles.push(full);
      }
    }
  };

  walk(absRoot);
  return {
    rootDir: absRoot,
    cppFiles,
    cudaFiles,
    headerFiles,
    pyFiles,
    allCppCudaFiles: [...cppFiles, ...cudaFiles, ...headerFiles]
  };
}
