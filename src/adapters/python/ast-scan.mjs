/**
 * mousetrap · Cross-Platform Python AST Scanner Orchestrator
 * Resolves a real Python 3 interpreter across Windows (skipping Microsoft Store stubs),
 * Linux, and macOS, invokes `py_ast_scan.py` (zero npm dependencies), and falls back
 * gracefully to a lightweight pure-JS scanner if no Python interpreter is installed.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SCANNER_PY = path.join(__dirname, 'py_ast_scan.py');

let cachedPython = undefined; // { bin, prefixArgs, version } | null

function probePythonCandidate(bin, prefixArgs = []) {
  try {
    const res = spawnSync(bin, [...prefixArgs, '-c', 'import ast,json,sys;print(sys.version.split()[0])'], {
      encoding: 'utf8',
      timeout: 4000,
      windowsHide: true
    });
    if (res.status === 0 && res.stdout && /^\d+\.\d+/.test(res.stdout.trim())) {
      return { bin, prefixArgs, version: res.stdout.trim() };
    }
  } catch { /* ignore */ }
  return null;
}

export function resolvePythonInterpreter(explicitBin = '') {
  if (explicitBin) {
    const hit = probePythonCandidate(explicitBin);
    if (hit) return hit;
    return null;
  }
  if (cachedPython !== undefined) return cachedPython;

  const candidates = [];
  if (process.env.MOUSETRAP_PYTHON) {
    candidates.push([process.env.MOUSETRAP_PYTHON, []]);
  }
  const envRoots = [process.env.VIRTUAL_ENV, process.env.CONDA_PREFIX].filter(Boolean);
  for (const root of envRoots) {
    if (process.platform === 'win32') {
      const p = path.join(root, 'Scripts', 'python.exe');
      const p2 = path.join(root, 'python.exe');
      if (fs.existsSync(p)) candidates.push([p, []]);
      if (fs.existsSync(p2)) candidates.push([p2, []]);
    } else {
      const p = path.join(root, 'bin', 'python3');
      const p2 = path.join(root, 'bin', 'python');
      if (fs.existsSync(p)) candidates.push([p, []]);
      if (fs.existsSync(p2)) candidates.push([p2, []]);
    }
  }

  if (process.platform === 'win32') {
    candidates.push(['py', ['-3']], ['python', []], ['python3', []]);
    const home = os.homedir();
    const progData = process.env.ProgramData || 'C:\\ProgramData';
    const localApp = process.env.LOCALAPPDATA || path.join(home, 'AppData', 'Local');
    const winPaths = [
      path.join(progData, 'anaconda3', 'python.exe'),
      path.join(progData, 'miniconda3', 'python.exe'),
      path.join(home, 'anaconda3', 'python.exe'),
      path.join(home, 'miniconda3', 'python.exe'),
      path.join(home, 'miniforge3', 'python.exe')
    ];
    for (const p of winPaths) {
      if (fs.existsSync(p)) candidates.push([p, []]);
    }
    const pyProgDir = path.join(localApp, 'Programs', 'Python');
    if (fs.existsSync(pyProgDir)) {
      try {
        const dirs = fs.readdirSync(pyProgDir).filter(d => /^Python3\d+$/i.test(d)).sort().reverse();
        for (const d of dirs) {
          const p = path.join(pyProgDir, d, 'python.exe');
          if (fs.existsSync(p)) candidates.push([p, []]);
        }
      } catch { /* ignore */ }
    }
  } else {
    candidates.push(['python3', []], ['python', []]);
  }

  for (const [bin, prefixArgs] of candidates) {
    const hit = probePythonCandidate(bin, prefixArgs);
    if (hit) {
      cachedPython = hit;
      return hit;
    }
  }

  cachedPython = null;
  return null;
}

/**
 * Pure-JS fallback scanner when no Python 3 binary is installed on the machine.
 * Extracts imports, def/class indentation scopes, loop depth, and call sites.
 */
export function fallbackJsPythonScan(srcText) {
  const lines = String(srcText || '').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').split('\n');
  const imports = {};
  const importedLibs = new Set();
  const wildcardLibs = new Set();
  const classBasesAll = new Set();
  const functions = [];
  const sites = [];

  const scopeStack = []; // { kind: 'class'|'func'|'loop', name, indent, bases }

  const resolveCallee = (raw) => {
    const parts = raw.split('.');
    if (imports[parts[0]]) return [imports[parts[0]], ...parts.slice(1)].join('.');
    return raw;
  };

  for (let idx = 0; idx < lines.length; idx++) {
    const lineNo = idx + 1;
    const rawLine = lines[idx];
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const indent = rawLine.length - rawLine.trimStart().length;

    while (scopeStack.length > 0 && indent <= scopeStack[scopeStack.length - 1].indent) {
      const closed = scopeStack.pop();
      if (closed.kind === 'func' && closed.fnRef) closed.fnRef.endLine = lineNo - 1;
    }

    const impM = trimmed.match(/^import\s+([A-Za-z_][\w.]*)(?:\s+as\s+([A-Za-z_]\w*))?/);
    if (impM) {
      importedLibs.add(impM[1].split('.')[0]);
      imports[impM[2] || impM[1]] = impM[1];
      continue;
    }
    const fromM = trimmed.match(/^from\s+([A-Za-z_][\w.]*)\s+import\s+(.+)$/);
    if (fromM) {
      const topLib = fromM[1].split('.')[0];
      importedLibs.add(topLib);
      for (const part of fromM[2].split(',')) {
        const p = part.trim();
        if (p === '*') {
          wildcardLibs.add(topLib);
          continue;
        }
        const am = p.match(/^([A-Za-z_]\w*)(?:\s+as\s+([A-Za-z_]\w*))?$/);
        if (am) imports[am[2] || am[1]] = `${fromM[1]}.${am[1]}`;
      }
      continue;
    }

    const clsM = trimmed.match(/^class\s+([A-Za-z_]\w*)(?:\s*\(([^)]*)\))?/);
    if (clsM) {
      const bases = (clsM[2] || '').split(',').map(s => s.trim()).filter(Boolean);
      for (const b of bases) {
        classBasesAll.add(b);
        const tail = b.split('.').pop();
        if (tail) classBasesAll.add(tail);
      }
      scopeStack.push({ kind: 'class', name: clsM[1], indent, bases });
      continue;
    }
    const defM = trimmed.match(/^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/);
    if (defM) {
      const classes = scopeStack.filter(s => s.kind === 'class');
      const qualname = classes.length ? `${classes.map(c => c.name).join('.')}.${defM[1]}` : defM[1];
      const classBases = classes.flatMap(c => c.bases || []);
      const fnRef = {
        name: defM[1],
        qualname,
        kind: classes.length ? 'method' : 'func',
        isAsync: trimmed.startsWith('async '),
        className: classes.length ? classes.map(c => c.name).join('.') : null,
        classBases,
        decorators: [],
        resolvedDecorators: [],
        receiverMethods: {},
        startLine: lineNo,
        endLine: lines.length
      };
      functions.push(fnRef);
      scopeStack.push({ kind: 'func', name: qualname, funcName: defM[1], isAsync: fnRef.isAsync, indent, classBases, fnRef });
      continue;
    }

    const curFn = [...scopeStack].reverse().find(s => s.kind === 'func');
    const loopDepth = scopeStack.filter(s => s.kind === 'loop').length;
    const isFor = /^(?:async\s+)?for\s+.+\s+in\s+/.test(trimmed);
    const isWhile = /^while\s+/.test(trimmed);
    const inBranch = /^(?:if|elif|while)\s+/.test(trimmed);

    if (isFor || isWhile) {
      scopeStack.push({ kind: 'loop', name: 'loop', indent });
      if (isFor) {
        sites.push({
          nodeType: 'for_loop',
          line: lineNo,
          endLine: lineNo,
          func: curFn ? curFn.name : '<module>',
          funcName: curFn ? curFn.funcName : '<module>',
          classBases: curFn ? curFn.classBases : [],
          loopDepth: loopDepth + 1,
          inBranch: false,
          activeContexts: [],
          rawCallee: '',
          resolvedCallee: '',
          owner: '',
          attr: '',
          keywords: {},
          posArg0: null,
          argCount: 0,
          isRangeLen: /\brange\s*\(\s*len\s*\(/.test(trimmed),
          hasSubscriptArith: false,
          code: trimmed
        });
      }
    }

    const effLoopDepth = scopeStack.filter(s => s.kind === 'loop').length;
    const callRe = /([A-Za-z_][\w.]*)\s*\(([^()]*)\)/g;
    let m;
    while ((m = callRe.exec(trimmed)) !== null) {
      const raw = m[1];
      if (/^(?:if|elif|while|for|return|assert|def|class)$/.test(raw)) continue;
      const argStr = m[2] || '';
      const dotIdx = raw.lastIndexOf('.');
      const attr = dotIdx >= 0 ? raw.slice(dotIdx + 1) : '';
      const owner = dotIdx >= 0 ? raw.slice(0, dotIdx) : raw;
      const keywords = {};
      for (const kw of argStr.matchAll(/([A-Za-z_]\w*)\s*=\s*([^,]+)/g)) {
        keywords[kw[1]] = kw[2].trim().replace(/^['"]|['"]$/g, '');
      }
      const posParts = argStr.split(',').map(s => s.trim()).filter(s => s && !s.includes('='));
      const posArg0 = posParts[0] ? posParts[0].replace(/^['"]|['"]$/g, '') : null;
      sites.push({
        nodeType: 'call',
        line: lineNo,
        endLine: lineNo,
        func: curFn ? curFn.name : '<module>',
        funcName: curFn ? curFn.funcName : '<module>',
        inAsyncFunc: Boolean(curFn?.isAsync),
        isAwaited: /\bawait\s+$/.test(trimmed.slice(0, m.index)),
        classBases: curFn ? curFn.classBases : [],
        loopDepth: effLoopDepth,
        inBranch,
        activeContexts: [],
        rawCallee: raw,
        resolvedCallee: resolveCallee(raw),
        owner,
        attr,
        keywords,
        posArg0,
        argCount: posParts.length,
        code: trimmed
      });
    }
  }

  for (const s of scopeStack) {
    if (s.kind === 'func' && s.fnRef) s.fnRef.endLine = lines.length;
  }

  return {
    ok: true,
    parser: 'js-fallback',
    pythonVersion: null,
    lineCount: lines.length,
    imports,
    importedLibs: [...importedLibs].sort(),
    wildcardLibs: [...wildcardLibs].sort(),
    classBases: [...classBasesAll].sort(),
    functions,
    sites
  };
}

export function scanPythonFile({ sourcePath, pythonBin = '' }) {
  const absPath = path.resolve(sourcePath);
  const srcText = fs.readFileSync(absPath, 'utf8');
  const py = resolvePythonInterpreter(pythonBin);
  if (py) {
    const res = spawnSync(py.bin, [...py.prefixArgs, '-B', SCANNER_PY, absPath], {
      encoding: 'utf8',
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONIOENCODING: 'utf-8' },
      maxBuffer: 16 * 1024 * 1024,
      windowsHide: true
    });
    if (res.status === 0 && res.stdout) {
      try {
        const parsed = JSON.parse(res.stdout);
        if (parsed.ok) return { ...parsed, pythonBin: py.bin, sourcePath: absPath };
        throw new Error(parsed.error || 'Python AST parse failed');
      } catch (err) {
        if (/SyntaxError/.test(err.message)) throw err;
      }
    }
  }
  const fb = fallbackJsPythonScan(srcText);
  return { ...fb, pythonBin: null, sourcePath: absPath };
}
