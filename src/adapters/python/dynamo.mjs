/**
 * mousetrap · PyTorch Compile (`torch._dynamo.explain()` / `TORCH_LOGS="graph_breaks,recompiles"`) Adapter
 * Zero-dependency parser for Python's equivalent of MSVC `C5002` / Clang `-Rpass-analysis`:
 * pinpoints the exact `file:line` where `torch.compile` graph breaks or dynamic-shape guard
 * recompiles occur across Windows, Linux, and macOS paths.
 */
import fs from 'node:fs';
import path from 'node:path';
import { normalizePyFilePath } from './kineto.mjs';

function suggestBreakFix(reason = '') {
  const r = String(reason).toLowerCase();
  if (/\bitem\b|\btolist\b|\bcpu\b|_local_scalar/.test(r)) {
    return 'Remove `.item()` / `.tolist()` / `.cpu()` from the compiled region; accumulate scalar tensors on GPU until after `forward()`.';
  }
  if (/generic_jump|data[- ]dependent|bool\(|branch|nonzero/.test(r)) {
    return 'Replace data-dependent Python `if`/`while` branches with branchless `torch.where(...)` or `torch.cond(...)`.';
  }
  if (/print|logging|stdout|stderr/.test(r)) {
    return 'Remove `print()` / `logging` from compiled `forward()` or wrap with `if not torch.compiler.is_compiling():`.';
  }
  if (/numpy|ndarray/.test(r)) {
    return 'Replace NumPy calls inside the compiled region with equivalent `torch.*` tensor operations.';
  }
  if (/builtin|dict|setattr|hasattr|mutation/.test(r)) {
    return 'Avoid mutating module attributes or non-tensor Python structures inside compiled `forward()`.';
  }
  return 'Refactor the offending operation into pure tensor ops or isolate unavoidable side effects outside the `torch.compile` boundary.';
}

function suggestRecompileFix(guardReason = '') {
  const r = String(guardReason).toLowerCase();
  if (/size|shape|dim|stride|symint|mismatch/.test(r)) {
    return 'Mark varying dimensions dynamic with `torch._dynamo.mark_dynamic(t, dim)` / `torch.compile(..., dynamic=True)`, or bucket/pad sequence lengths.';
  }
  if (/cache_size_limit|recompile_limit/.test(r)) {
    return 'Dynamic guard thrashing hit `cache_size_limit` (fell back to eager); stabilize input shapes/dtypes or mark dynamic dims before increasing `torch._dynamo.config.cache_size_limit`.';
  }
  if (/dtype|device/.test(r)) {
    return 'Normalize input tensor dtypes/devices before entering the compiled region to avoid per-type specialization.';
  }
  return 'Stabilize changing Python scalar/shape arguments or wrap scalar hyperparameters as 0-D tensors / dynamic dims.';
}

function splitFileLine(rawLoc) {
  const s = normalizePyFilePath(rawLoc);
  // Match trailing `:123` while preserving Windows drive letter `C:/...`
  const m = s.match(/^(.+):(\d+)$/);
  if (!m) return null;
  const file = m[1].trim();
  const line = Number(m[2]);
  if (!file || !Number.isFinite(line) || line <= 0) return null;
  return { file, basename: path.posix.basename(file), line };
}

export function isDynamoLogText(text) {
  const s = String(text || '');
  return (
    /Graph Break Count:\s*\d+/i.test(s) ||
    /\[__graph_breaks\]|\[__recompiles\]/i.test(s) ||
    /Graph break\s+(?:in|from)\s+user\s+code\s+at/i.test(s) ||
    (/Graph break/i.test(s) && /Explanation:/i.test(s)) ||
    /Recompiling function\s+\S+\s+in\s+/i.test(s)
  );
}

export function parseDynamoLog(rawText) {
  const text = String(rawText || '').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
  const lines = text.split('\n');

  let graphCount = null;
  let declaredBreakCount = null;
  let opCount = null;
  let cacheLimitHit = /cache_size_limit|recompile_limit|skipping frame/i.test(text);

  const gcM = text.match(/Graph Count:\s*(\d+)/i);
  if (gcM) graphCount = Number(gcM[1]);
  const gbcM = text.match(/Graph Break Count:\s*(\d+)/i);
  if (gbcM) declaredBreakCount = Number(gbcM[1]);
  const opM = text.match(/Op Count:\s*(\d+)/i);
  if (opM) opCount = Number(opM[1]);

  const breaksMap = new Map();
  const recompilesMap = new Map();

  const addBreak = (file, line, func, reason, sourceFormat) => {
    const norm = normalizePyFilePath(file);
    const cleanReason = String(reason || 'graph break').trim();
    const key = `${norm}:${line}:${cleanReason.slice(0, 60)}`;
    if (!breaksMap.has(key)) {
      breaksMap.set(key, {
        file: norm,
        basename: path.posix.basename(norm),
        line,
        func: func || '<unknown>',
        reason: cleanReason,
        count: 0,
        sourceFormat,
        fixPattern: suggestBreakFix(cleanReason)
      });
    }
    breaksMap.get(key).count += 1;
  };

  const addRecompile = (file, line, func, guardReason) => {
    const norm = normalizePyFilePath(file);
    const cleanReason = String(guardReason || 'guard failure').trim();
    const key = `${norm}:${line}:${func || '<unknown>'}`;
    if (!recompilesMap.has(key)) {
      recompilesMap.set(key, {
        file: norm,
        basename: path.posix.basename(norm),
        line,
        func: func || '<unknown>',
        guardReasons: [],
        count: 0,
        fixPattern: suggestRecompileFix(cleanReason)
      });
    }
    const rec = recompilesMap.get(key);
    rec.count += 1;
    if (cleanReason && !rec.guardReasons.includes(cleanReason)) {
      rec.guardReasons.push(cleanReason);
      rec.fixPattern = suggestRecompileFix(rec.guardReasons.join(' '));
    }
  };

  // Pass 1: `torch._dynamo.explain()` Break Reason blocks
  let curExplainReason = null;
  let inUserStack = false;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    const brM = l.match(/^\s*Break Reason\s+\d+:/i);
    if (brM) {
      curExplainReason = null;
      inUserStack = false;
      continue;
    }
    const rM = l.match(/^\s*(?:Reason|Explanation):\s*(.*)$/i);
    if (rM && !l.includes('[__graph_breaks]')) {
      const inlineReason = rM[1].trim();
      if (inlineReason) {
        curExplainReason = inlineReason;
      } else if (i + 1 < lines.length && lines[i + 1].trim()) {
        curExplainReason = lines[i + 1].trim();
      }
      continue;
    }
    if (/^\s*User Stack:/i.test(l)) {
      inUserStack = true;
      continue;
    }
    if (inUserStack) {
      const fsM = l.match(/<FrameSummary\s+file\s+(.+?),\s+line\s+(\d+)\s+in\s+([^>]+)>/);
      if (fsM) {
        addBreak(fsM[1].trim(), Number(fsM[2]), fsM[3].trim(), curExplainReason || 'graph break', 'dynamo-explain');
        inUserStack = false;
        continue;
      }
      const pyFileM = l.match(/File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+(\S+)/);
      if (pyFileM) {
        addBreak(pyFileM[1].trim(), Number(pyFileM[2]), pyFileM[3].trim(), curExplainReason || 'graph break', 'dynamo-explain');
        inUserStack = false;
        continue;
      }
      if (l.trim() === '') inUserStack = false;
    }
  }

  // Pass 2: `TORCH_LOGS="graph_breaks,recompiles"` structured log lines
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    // Graph break log: `Graph break in user code at /path/file.py:42` or indented PyTorch 2.5+/2.6+ `Graph break ...` + `Explanation:`
    const gbM = l.match(/Graph break(?:\s+(?:in|from)\s+user\s+code)?\s+at\s+(\S+:\d+)/i);
    if (gbM) {
      const loc = splitFileLine(gbM[1]);
      if (loc) {
        let reason = '';
        let func = '<unknown>';
        for (let j = i + 1; j < Math.min(lines.length, i + 14); j++) {
          const next = lines[j];
          if (/Graph break(?:\s+(?:in|from)\s+user\s+code)?\s+at|Recompiling function/i.test(next)) break;
          const rm = next.match(/(?:Reason|Explanation):\s*(.*)$/i);
          if (rm && !reason) {
            reason = rm[1].trim() || (j + 1 < lines.length ? lines[j + 1].trim() : '');
          }
          const fm = next.match(/File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+(\S+)/);
          if (fm && func === '<unknown>') func = fm[3].trim();
        }
        addBreak(loc.file, loc.line, func, reason || 'graph break', 'torch-logs');
      }
      continue;
    }
    if (/^\s*(?:\[[^\]]*__graph_breaks[^\]]*\]\s*)?Graph break\b/i.test(l) && !/Graph Break Count:/i.test(l)) {
      let reason = '';
      let foundFile = null;
      let foundLine = null;
      let func = '<unknown>';
      const inlineReasonM = l.match(/Graph break\s*:\s*(.+)$/i);
      if (inlineReasonM) reason = inlineReasonM[1].trim();
      for (let j = i + 1; j < Math.min(lines.length, i + 16); j++) {
        const next = lines[j];
        if (/Graph break\b|Recompiling function/i.test(next)) break;
        const rm = next.match(/(?:Reason|Explanation):\s*(.*)$/i);
        if (rm && !reason) {
          reason = rm[1].trim() || (j + 1 < lines.length ? lines[j + 1].trim() : '');
        }
        const fm = next.match(/File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+(\S+)/);
        if (fm && !foundFile) {
          foundFile = fm[1].trim();
          foundLine = Number(fm[2]);
          func = fm[3].trim();
        }
        const atM = next.match(/^\s*at\s+(\S+:\d+)/i);
        if (atM && !foundFile) {
          const loc = splitFileLine(atM[1]);
          if (loc) { foundFile = loc.file; foundLine = loc.line; }
        }
      }
      if (foundFile && foundLine) {
        addBreak(foundFile, foundLine, func, reason || 'graph break', 'torch-logs');
      }
      continue;
    }

    // Recompile log: `Recompiling function forward in /path/file.py:12`
    const rcM = l.match(/Recompiling function\s+(\S+)\s+in\s+(\S+:\d+)/i);
    if (rcM) {
      const func = rcM[1].trim();
      const loc = splitFileLine(rcM[2]);
      if (loc) {
        const guards = [];
        for (let j = i + 1; j < Math.min(lines.length, i + 10); j++) {
          const next = lines[j];
          if (/Recompiling function|Graph break/i.test(next)) break;
          const gm = next.match(/-\s*(?:\d+\/\d+:\s*)?(.+)$/);
          if (gm) guards.push(gm[1].trim());
          else if (/cache_size_limit|size mismatch|guard/i.test(next) && !/triggered by/i.test(next)) {
            guards.push(next.replace(/^.*\[__recompiles\]\s*/i, '').trim());
          }
        }
        addRecompile(loc.file, loc.line, func, guards.join('; ') || 'guard failure');
      }
    }
  }

  const breaks = [...breaksMap.values()].sort((a, b) => b.count - a.count || a.line - b.line);
  const recompiles = [...recompilesMap.values()].sort((a, b) => b.count - a.count || a.line - b.line);
  const totalBreaks = declaredBreakCount != null ? declaredBreakCount : breaks.reduce((a, x) => a + x.count, 0);
  const totalRecompiles = recompiles.reduce((a, x) => a + x.count, 0);

  const matchedFields = [];
  if (graphCount !== null) matchedFields.push('graphCount');
  if (declaredBreakCount !== null) matchedFields.push('graphBreakCount');
  if (breaks.length > 0) matchedFields.push('breaks');
  if (recompiles.length > 0) matchedFields.push('recompiles');

  const missingCoreFields = [];
  const warnings = [];
  let schemaStatus = 'ok';
  if (text.trim().length > 0 && breaks.length === 0 && recompiles.length === 0 && graphCount === null) {
    schemaStatus = 'mismatch';
    missingCoreFields.push('graphCount', 'breaks', 'recompiles');
    warnings.push("Unrecognized torch._dynamo log format; capture via torch._dynamo.explain() or TORCH_LOGS='graph_breaks,recompiles'.");
  }
  const schemaHealth = {
    status: schemaStatus,
    profiler: 'dynamo',
    matchedFields,
    missingCoreFields,
    warnings
  };

  return {
    ok: true,
    profiler: 'dynamo',
    schemaHealth,
    summary: {
      graphCount,
      graphBreakCount: totalBreaks,
      opCount,
      recompileCount: totalRecompiles,
      cacheLimitHit
    },
    breaks,
    recompiles
  };
}

export function analyzeDynamoLogFile({ logPath }) {
  const text = fs.readFileSync(path.resolve(logPath), 'utf8');
  return parseDynamoLog(text);
}
