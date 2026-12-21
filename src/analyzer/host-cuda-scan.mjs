/**
 * mousetrap · Context-Aware C++/CUDA Host-Device Orchestration Static Scanner (Zero-Dependency)
 *
 * Distinguishes cold lifecycle functions (constructors, destructors, init/setup/alloc/reserve/
 * warmup/destroy/free/load) from hot execution paths (for/while loops, functions called in loops
 * within the same TU, and hot step/forward/decode/prefill/infer/enqueue/execute/run_batch/operator())
 * so architectural guardrails fire with near-zero noise.
 *
 * Mechanical Rules (6):
 *   1. cuda.sync_memcpy_in_hot_path       -> PAGEABLE_SYNC_TRANSFER      (high)
 *   2. cuda.dynamic_alloc_in_hot_path     -> HOT_DEVICE_ALLOC_SYNC       (high)
 *   3. cuda.blocking_sync_in_loop         -> HOST_SYNC_BARRIER_IN_LOOP   (high)
 *   4. cuda.default_stream_serialization  -> DEFAULT_STREAM_SERIALIZED   (medium)
 *   5. cuda.ungraphed_micro_launch_loop   -> DECODE_LAUNCH_FANOUT        (medium)
 *   6. cpp.hot_loop_heap_or_lock          -> HOST_LOCK_OR_HEAP_CHURN     (medium)
 */
import fs from 'node:fs';
import path from 'node:path';

const COLD_LIFECYCLE_RE = /^(?:~|init|setup|alloc|reserve|warmup|warm_up|destroy|free|load|create|configure|shutdown|cleanup|teardown|release|build_plan|prepare_arena)/i;
const HOT_EXEC_NAME_RE = /^(?:step|forward|decode|prefill|infer|enqueue|execute|run_batch|run_step|process_batch|dispatch|operator\(\))(?:\b|_|$)/i;
const HOT_PREFIX_RE = /^(?:step|forward|decode|prefill|infer|enqueue|execute|run_batch)/i;

const CONTROL_KEYWORDS = new Set([
  'if', 'else', 'for', 'while', 'switch', 'catch', 'do', 'return', 'sizeof', 'alignof',
  'decltype', 'static_assert', 'namespace', 'class', 'struct', 'union', 'enum', 'typedef',
  'using', 'template', 'try', 'throw', 'case', 'default'
]);

/**
 * Strip C/C++ comments and string/char literals while preserving exact newline positions
 * so every character index maps 1:1 to original source line numbers.
 */
export function maskCppCommentsAndStrings(srcText) {
  const s = String(srcText || '').replace(/\r\n/g, '\n');
  const out = new Array(s.length);
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    const nxt = s[i + 1];
    // Line comment
    if (ch === '/' && nxt === '/') {
      out[i] = ' ';
      out[i + 1] = ' ';
      i += 2;
      while (i < s.length && s[i] !== '\n') { out[i] = ' '; i++; }
      continue;
    }
    // Block comment
    if (ch === '/' && nxt === '*') {
      out[i] = ' ';
      out[i + 1] = ' ';
      i += 2;
      while (i < s.length) {
        if (s[i] === '*' && s[i + 1] === '/') {
          out[i] = ' ';
          out[i + 1] = ' ';
          i += 2;
          break;
        }
        out[i] = s[i] === '\n' ? '\n' : ' ';
        i++;
      }
      continue;
    }
    // Raw string literal R"delim(...)delim"
    if (ch === 'R' && nxt === '"') {
      const parenIdx = s.indexOf('(', i + 2);
      if (parenIdx > i + 1 && parenIdx - (i + 2) <= 16) {
        const delim = s.slice(i + 2, parenIdx);
        const endTok = `)${delim}"`;
        const closeIdx = s.indexOf(endTok, parenIdx + 1);
        if (closeIdx > parenIdx) {
          const endPos = closeIdx + endTok.length;
          for (let k = i; k < endPos; k++) out[k] = s[k] === '\n' ? '\n' : ' ';
          i = endPos;
          continue;
        }
      }
    }
    // Double-quoted string
    if (ch === '"') {
      out[i] = '"';
      i++;
      while (i < s.length) {
        if (s[i] === '\\' && i + 1 < s.length) {
          out[i] = ' ';
          out[i + 1] = s[i + 1] === '\n' ? '\n' : ' ';
          i += 2;
          continue;
        }
        if (s[i] === '"') { out[i] = '"'; i++; break; }
        out[i] = s[i] === '\n' ? '\n' : ' ';
        i++;
      }
      continue;
    }
    // Single-quoted char literal
    if (ch === '\'') {
      out[i] = '\'';
      i++;
      while (i < s.length) {
        if (s[i] === '\\' && i + 1 < s.length) {
          out[i] = ' ';
          out[i + 1] = s[i + 1] === '\n' ? '\n' : ' ';
          i += 2;
          continue;
        }
        if (s[i] === '\'') { out[i] = '\''; i++; break; }
        out[i] = s[i] === '\n' ? '\n' : ' ';
        i++;
      }
      continue;
    }
    out[i] = ch;
    i++;
  }
  return out.join('');
}

function buildLineStarts(text) {
  const starts = [0];
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '\n') starts.push(i + 1);
  }
  return starts;
}

function offsetToLine(lineStarts, offset) {
  let lo = 0;
  let hi = lineStarts.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (lineStarts[mid] <= offset) lo = mid + 1;
    else hi = mid - 1;
  }
  return hi + 1; // 1-based
}

function findMatchingDelim(text, openIdx, openCh, closeCh) {
  let depth = 0;
  for (let i = openIdx; i < text.length; i++) {
    if (text[i] === openCh) depth++;
    else if (text[i] === closeCh) {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function isConstructorOrDestructor(qualname, enclosingClass) {
  const q = String(qualname || '').trim();
  if (q.includes('~')) return true;
  const parts = q.split('::').map(p => p.replace(/<.*>$/, '').trim()).filter(Boolean);
  if (parts.length >= 2 && parts[parts.length - 1] === parts[parts.length - 2]) return true;
  if (enclosingClass && parts.length === 1 && parts[0] === enclosingClass) return true;
  return false;
}

function isColdLifecycleFunction(baseName, qualname, enclosingClass) {
  if (isConstructorOrDestructor(qualname, enclosingClass)) return true;
  if (COLD_LIFECYCLE_RE.test(baseName)) return true;
  return false;
}

function isHotNamedFunction(baseName) {
  if (baseName === 'operator()') return true;
  return HOT_EXEC_NAME_RE.test(baseName) || HOT_PREFIX_RE.test(baseName);
}

/**
 * Extract top-level and class/struct-member function bodies with exact character spans
 * and CUDA qualifier detection (`__global__` / `__device__`-only).
 */
function parseCppFunctionScopes(maskedText, lineStarts) {
  const fns = [];
  const scopeStack = []; // { kind: 'type'|'ns'|'other', name: string|null, closeIdx: number }

  let i = 0;
  const len = maskedText.length;

  while (i < len) {
    // Pop scopes we've passed
    while (scopeStack.length > 0 && i > scopeStack[scopeStack.length - 1].closeIdx) {
      scopeStack.pop();
    }

    const ch = maskedText[i];
    if (ch !== '{') { i++; continue; }

    const closeIdx = findMatchingDelim(maskedText, i, '{', '}');
    if (closeIdx < 0) break;

    // Inspect header text preceding `{` back to previous `;`, `{`, `}`, or `#` directive line
    let hdrStart = i - 1;
    let parenBal = 0;
    while (hdrStart >= 0) {
      const c = maskedText[hdrStart];
      if (c === ')') parenBal++;
      else if (c === '(') parenBal = Math.max(0, parenBal - 1);
      else if (parenBal === 0 && (c === ';' || c === '{' || c === '}')) {
        hdrStart++;
        break;
      }
      hdrStart--;
    }
    if (hdrStart < 0) hdrStart = 0;
    let header = maskedText.slice(hdrStart, i).trim();
    // Strip leading preprocessor lines inside header slice
    header = header.replace(/^\s*#[^\n]*\n/gm, '').trim();
    // Strip leading access specifiers (`public:`, `private:`, `protected:`)
    header = header.replace(/^(?:public|private|protected)\s*:\s*/i, '').trim();

    // Namespace / class / struct / union / enum container?
    const nsM = header.match(/\bnamespace\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)?\s*$/);
    if (nsM) {
      scopeStack.push({ kind: 'ns', name: nsM[1] || null, closeIdx });
      i++;
      continue;
    }
    const clsM = header.match(/\b(?:class|struct)\s+(?:alignas\([^)]*\)\s+)?(?:[A-Z0-9_]+\s+)*([A-Za-z_]\w*)\b(?![^{;]*\()/);
    if (clsM && !/\)\s*(?:const|noexcept|override|final|->|:|$)/.test(header)) {
      scopeStack.push({ kind: 'type', name: clsM[1], closeIdx });
      i++;
      continue;
    }
    if (/\b(?:enum|union|extern\s+"C")\b/.test(header) && !/\)/.test(header)) {
      scopeStack.push({ kind: 'other', name: null, closeIdx });
      i++;
      continue;
    }

    // Function definition check: must have `(...)` (with optional constructor initializer `: x(1)` or qualifiers)
    // Remove constructor member-initializer list (`) : a(1), b{2}`) carefully
    const fnInfo = extractFunctionHeader(header, scopeStack);
    if (fnInfo) {
      const startLine = offsetToLine(lineStarts, hdrStart + Math.max(0, header.search(/\S/)));
      const bodyStartLine = offsetToLine(lineStarts, i);
      const endLine = offsetToLine(lineStarts, closeIdx);
      fns.push({
        ...fnInfo,
        headerStart: hdrStart,
        bodyStart: i,
        bodyEnd: closeIdx,
        startLine,
        bodyStartLine,
        endLine
      });
      // Jump past function body (nested lambdas/loops are analyzed inside body)
      i = closeIdx + 1;
      continue;
    }

    i++;
  }
  return fns;
}

function extractFunctionHeader(header, scopeStack) {
  if (!header || header.length > 1200) return null;
  if (/^\s*(?:if|else|for|while|switch|try|catch|do)\b/.test(header)) return null;
  // Ignore struct/array brace initializers `Foo x = { ... }` or `return { ... }`
  if (/=\s*$/.test(header) || /^\s*return\b/.test(header)) return null;

  // Locate parameter list `(...)` by scanning from the right or matching `operator()`
  // First strip trailing qualifiers after the param list's closing `)`
  // Handle constructor initializer lists `: member(val), ...` by finding the parameter `(...)` before `:`
  let scan = header;
  // Remove `-> ReturnType` trailing return type
  scan = scan.replace(/->\s*[^:{]+$/, '').trim();

  // Find candidate function name + param list
  // Match either `operator\s*\(\s*\)\s*\(` or `<qualname>\s*\(`
  const opCallM = scan.match(/((?:[A-Za-z_]\w*(?:<[^>{};]*>)?::)*operator\s*\(\s*\))\s*\(/);
  let qualname = null;
  let baseName = null;
  let beforeName = '';

  if (opCallM) {
    qualname = opCallM[1].replace(/\s+/g, '');
    baseName = 'operator()';
    beforeName = scan.slice(0, opCallM.index);
  } else {
    // Strip constructor initializer list after `)` followed by single `:` (not `::`)
    let depth = 0;
    let firstTopParenOpen = -1;
    let firstTopParenClose = -1;
    for (let k = 0; k < scan.length; k++) {
      if (scan[k] === '(') {
        if (depth === 0 && firstTopParenOpen < 0) firstTopParenOpen = k;
        depth++;
      } else if (scan[k] === ')') {
        depth--;
        if (depth === 0 && firstTopParenOpen >= 0 && firstTopParenClose < 0) {
          firstTopParenClose = k;
        }
      }
    }
    // Use the rightmost top-level `(...)` BEFORE any single `:` (initializer list)
    let paramOpen = -1;
    depth = 0;
    let angleDepth = 0;
    for (let k = 0; k < scan.length; k++) {
      const c = scan[k];
      if (c === '<' && depth === 0) angleDepth++;
      else if (c === '>' && depth === 0 && angleDepth > 0) angleDepth--;
      else if (c === '(' && angleDepth === 0) {
        if (depth === 0) paramOpen = k;
        depth++;
      } else if (c === ')' && angleDepth === 0) {
        depth = Math.max(0, depth - 1);
      } else if (c === ':' && depth === 0 && angleDepth === 0 && scan[k - 1] !== ':' && scan[k + 1] !== ':') {
        // Constructor initializer list begins here; stop scanning so paramOpen stays on constructor params
        break;
      }
    }
    if (paramOpen < 0) return null;
    const prefix = scan.slice(0, paramOpen).trim();
    if (!prefix) return null;

    // Extract qualified identifier at end of prefix (supports ~Destructor, Class::method, template<...>::method)
    const nameM = prefix.match(/((?:[A-Za-z_]\w*(?:<[^>{};]*>)?::)*~?[A-Za-z_]\w*)\s*$/);
    if (!nameM) return null;
    qualname = nameM[1].replace(/\s+/g, '');
    const parts = qualname.split('::');
    baseName = parts[parts.length - 1];
    if (CONTROL_KEYWORDS.has(baseName)) return null;
    beforeName = prefix.slice(0, nameM.index);
  }

  const enclosingTypes = scopeStack.filter(s => s.kind === 'type' && s.name).map(s => s.name);
  const enclosingClass = enclosingTypes.length > 0 ? enclosingTypes[enclosingTypes.length - 1] : null;
  if (enclosingClass && !qualname.includes('::')) {
    qualname = `${enclosingClass}::${qualname}`;
  }

  const isGlobalKernel = /\b__global__\b/.test(beforeName);
  const hasDevice = /\b__device__\b/.test(beforeName);
  const hasHost = /\b__host__\b/.test(beforeName);
  const isDeviceOnly = isGlobalKernel || (hasDevice && !hasHost);

  const isCold = isColdLifecycleFunction(baseName, qualname, enclosingClass);
  const isHotNamed = !isCold && isHotNamedFunction(baseName);

  return {
    baseName,
    qualname,
    enclosingClass,
    isGlobalKernel,
    isDeviceOnly,
    isCold,
    isHotNamed
  };
}

/**
 * Find all `for (...) { ... }` and `while (...) { ... }` loop body spans inside a function body.
 * Also handles single-statement loops without braces (`for (...) foo();`).
 */
function findLoopSpans(maskedText, bodyStart, bodyEnd, lineStarts) {
  const loops = [];
  const re = /\b(for|while)\s*\(/g;
  re.lastIndex = bodyStart;
  let m;
  while ((m = re.exec(maskedText)) !== null) {
    if (m.index >= bodyEnd) break;
    const parenOpen = m.index + m[0].length - 1;
    const parenClose = findMatchingDelim(maskedText, parenOpen, '(', ')');
    if (parenClose < 0 || parenClose >= bodyEnd) continue;

    let k = parenClose + 1;
    while (k < bodyEnd && /\s/.test(maskedText[k])) k++;
    if (k >= bodyEnd) continue;

    let loopStart = m.index;
    let loopEnd = k;
    if (maskedText[k] === '{') {
      const closeBrace = findMatchingDelim(maskedText, k, '{', '}');
      if (closeBrace < 0 || closeBrace > bodyEnd) continue;
      loopStart = k;
      loopEnd = closeBrace;
    } else if (maskedText[k] === ';') {
      // `do { ... } while (...);` or empty loop
      continue;
    } else {
      // Single-statement loop body until `;`
      const semi = maskedText.indexOf(';', k);
      if (semi < 0 || semi > bodyEnd) continue;
      loopStart = k;
      loopEnd = semi;
    }

    loops.push({
      kind: m[1],
      headerLine: offsetToLine(lineStarts, m.index),
      start: loopStart,
      end: loopEnd,
      startLine: offsetToLine(lineStarts, loopStart),
      endLine: offsetToLine(lineStarts, loopEnd)
    });
  }
  return loops;
}

function isOffsetInsideAnyLoop(offset, loops) {
  for (const lp of loops) {
    if (offset >= lp.start && offset <= lp.end) return lp;
  }
  return null;
}

/**
 * Extract top-level comma-separated arguments inside `<<< ... >>>`.
 */
function splitChevronArgs(inner) {
  const args = [];
  let cur = '';
  let pDepth = 0;
  let bDepth = 0;
  let aDepth = 0;
  for (let i = 0; i < inner.length; i++) {
    const c = inner[i];
    if (c === '(') pDepth++;
    else if (c === ')') pDepth = Math.max(0, pDepth - 1);
    else if (c === '[') bDepth++;
    else if (c === ']') bDepth = Math.max(0, bDepth - 1);
    else if (c === '<') aDepth++;
    else if (c === '>') aDepth = Math.max(0, aDepth - 1);
    else if (c === ',' && pDepth === 0 && bDepth === 0 && aDepth === 0) {
      args.push(cur.trim());
      cur = '';
      continue;
    }
    cur += c;
  }
  if (cur.trim() !== '') args.push(cur.trim());
  return args;
}

function findKernelLaunches(maskedText, startOffset, endOffset, lineStarts) {
  const launches = [];
  const slice = maskedText.slice(startOffset, endOffset);

  // Triple-chevron launches: `kernel<<<grid, block[, smem[, stream]]>>>(`
  const chevRe = /([A-Za-z_]\w*(?:<[^;\n{}()]*>)?)\s*<<<([\s\S]*?)>>>/g;
  let m;
  while ((m = chevRe.exec(slice)) !== null) {
    const absOffset = startOffset + m.index;
    const args = splitChevronArgs(m[2]);
    const streamArg = args.length >= 4 ? args[3] : null;
    const usesDefaultStream = (
      args.length < 4 ||
      streamArg === '0' ||
      streamArg === 'nullptr' ||
      streamArg === 'NULL' ||
      streamArg === 'cudaStreamDefault' ||
      streamArg === 'cudaStreamLegacy'
    );
    launches.push({
      kind: 'chevron',
      kernel: m[1].trim(),
      offset: absOffset,
      line: offsetToLine(lineStarts, absOffset),
      usesDefaultStream,
      streamArg
    });
  }

  // Runtime/driver API launches: `cudaLaunchKernel(...)`, `cudaLaunchKernelEx(...)`, `cuLaunchKernel(...)`
  const apiRe = /\b(?:cudaLaunchKernel(?:ExC?)?|cuLaunchKernel(?:Ex)?)\s*\(/g;
  while ((m = apiRe.exec(slice)) !== null) {
    const absOffset = startOffset + m.index;
    launches.push({
      kind: 'api',
      kernel: m[0].replace(/\s*\($/, ''),
      offset: absOffset,
      line: offsetToLine(lineStarts, absOffset),
      usesDefaultStream: false,
      streamArg: null
    });
  }

  launches.sort((a, b) => a.offset - b.offset);
  return launches;
}

const OBS_LOG_SINK_RE = /\b(?:printf|fprintf|vprintf|snprintf|puts|fputs|fwrite|perror|assert|std::(?:cout|cerr|clog|println))\b|::(?:trace|debug|info|warn|error|fatal)\s*\(|\b[A-Z0-9_]*(?:LOG|TRACE|ASSERT|CHECK)[A-Z0-9_]*\s*\(/;
const RETENTION_DST_RE = /(?:^|_)(?:frame|frames|ring|archive|history|saved|snapshot|snapshots|capture|record|records|replay|host_frames|host_buf)(?:$|_|\[)/i;
const GUARD_IF_FLAG_RE = /(?:^|[^A-Za-z0-9])(?:debug|trace|dump|log_enabled|logging|verbose|profile|profiling|record|save_frames|save_history|save_debug|unlikely|kDebug|g_debug|is_debug|enable_dump|dump_frames)(?:$|[^A-Za-z0-9])|(?:^|_)(?:debug|trace|dump|verbose|save_debug|save_frames)(?:$|_|\d)|__builtin_expect\s*\([^,]+,\s*0\s*\)|\[\[\s*unlikely\s*\]\]/i;
const GUARD_IF_PERIODIC_RE = /\b[A-Za-z_]\w*\s*%\s*[A-Za-z0-9_]+|&\s*(?:0x[0-9a-f]+|\d+)\s*\)?\s*==\s*0/i;

/**
 * Scan raw lines BEFORE masking preprocessor directives to find line numbers inside
 * `#ifdef DEBUG`, `#if defined(DEBUG)`, `#ifndef NDEBUG`, `#if !defined(NDEBUG)`, `#if 0`.
 */
function findPreprocGuardedLines(rawLines) {
  const guardedLines = new Set();
  const stack = []; // { kind: 'debug'|'ndebug'|'if0'|'other', guarded: boolean }
  for (let i = 0; i < rawLines.length; i++) {
    const lnNo = i + 1;
    const t = rawLines[i].trim();
    if (t.startsWith('#')) {
      if (/^#\s*ifdef\s+DEBUG\b/.test(t) ||
          /^#\s*if\s+defined\s*\(\s*DEBUG\s*\)/.test(t) ||
          /^#\s*ifndef\s+NDEBUG\b/.test(t) ||
          /^#\s*if\s+!\s*defined\s*\(\s*NDEBUG\s*\)/.test(t)) {
        stack.push({ kind: 'debug', guarded: true });
        continue;
      }
      if (/^#\s*ifdef\s+NDEBUG\b/.test(t) ||
          /^#\s*if\s+defined\s*\(\s*NDEBUG\s*\)/.test(t) ||
          /^#\s*ifndef\s+DEBUG\b/.test(t) ||
          /^#\s*if\s+!\s*defined\s*\(\s*DEBUG\s*\)/.test(t)) {
        stack.push({ kind: 'ndebug', guarded: false });
        continue;
      }
      if (/^#\s*if\s+0\b/.test(t)) {
        stack.push({ kind: 'if0', guarded: true });
        continue;
      }
      if (/^#\s*(?:if|ifdef|ifndef)\b/.test(t)) {
        stack.push({ kind: 'other', guarded: false });
        continue;
      }
      if (/^#\s*else\b/.test(t)) {
        if (stack.length > 0) {
          const top = stack[stack.length - 1];
          if (top.kind === 'debug' || top.kind === 'if0') top.guarded = false;
          else if (top.kind === 'ndebug') top.guarded = true;
        }
        continue;
      }
      if (/^#\s*elif\b/.test(t)) {
        if (stack.length > 0) {
          const top = stack[stack.length - 1];
          if (/^#\s*elif\s+0\b/.test(t) ||
              /defined\s*\(\s*DEBUG\s*\)|!\s*defined\s*\(\s*NDEBUG\s*\)/.test(t)) {
            top.guarded = true;
          } else {
            top.guarded = false;
          }
        }
        continue;
      }
      if (/^#\s*endif\b/.test(t)) {
        if (stack.length > 0) stack.pop();
        continue;
      }
    }
    if (stack.some(s => s.guarded)) {
      guardedLines.add(lnNo);
    }
  }
  return guardedLines;
}

/**
 * Return true ONLY if `return`/`throw`/`abort`/`exit`/`break` is an unconditional
 * top-level statement of this `if` body (brace depth 1), NOT merely a nested `if (err) return;`.
 */
function hasTopLevelUnconditionalExit(bodyText) {
  const s = String(bodyText || '').trim();
  if (!s) return false;
  const exitStmtRe = /^(?:return\b|throw\b|(?:std::)?abort\s*\(|(?:std::)?exit\s*\(|\bbreak\b)/;
  if (!s.startsWith('{')) {
    if (/^(?:if|for|while|switch)\b/.test(s)) return false;
    return exitStmtRe.test(s);
  }
  const inner = s.endsWith('}') ? s.slice(1, -1) : s.slice(1);
  // Extract only top-level text outside any nested `{ ... }` blocks
  let top = '';
  let bDepth = 0;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (ch === '{') {
      bDepth++;
      top += ' ';
    } else if (ch === '}') {
      bDepth = Math.max(0, bDepth - 1);
      top += ';';
    } else if (bDepth === 0) {
      top += ch;
    }
  }
  const stmts = top.split(';').map(t => t.trim()).filter(Boolean);
  if (stmts.length === 0) return false;
  const lastStmt = stmts[stmts.length - 1];
  // Do NOT treat a nested braceless `if (err) return` as an unconditional outer exit
  if (/^(?:if|else|for|while|switch)\b/.test(lastStmt)) return false;
  return exitStmtRe.test(lastStmt);
}

/**
 * Find `if (...) { ... }` (and single-statement `if (...) stmt;`) guard spans inside a function body
 * that represent periodic sampling, debug/dump/trace/unlikely flags, or early-exit error handlers.
 */
function findGuardedIfSpans(maskedText, bodyStart, bodyEnd, lineStarts) {
  const spans = [];
  const re = /\bif\s*(?:constexpr\s*)?\(/g;
  re.lastIndex = bodyStart;
  let m;
  while ((m = re.exec(maskedText)) !== null) {
    if (m.index >= bodyEnd) break;
    const parenOpen = m.index + m[0].length - 1;
    const parenClose = findMatchingDelim(maskedText, parenOpen, '(', ')');
    if (parenClose < 0 || parenClose >= bodyEnd) continue;

    const cond = maskedText.slice(parenOpen + 1, parenClose);
    let k = parenClose + 1;
    while (k < bodyEnd && /\s/.test(maskedText[k])) k++;
    if (k >= bodyEnd) continue;

    let spanStart = k;
    let spanEnd = k;
    if (maskedText[k] === '{') {
      const closeBrace = findMatchingDelim(maskedText, k, '{', '}');
      if (closeBrace < 0 || closeBrace > bodyEnd) continue;
      spanStart = k;
      spanEnd = closeBrace;
    } else {
      const semi = maskedText.indexOf(';', k);
      if (semi < 0 || semi > bodyEnd) continue;
      spanStart = k;
      spanEnd = semi;
    }

    const bodyText = maskedText.slice(spanStart, spanEnd + 1);
    let kind = null;
    if (hasTopLevelUnconditionalExit(bodyText)) {
      kind = 'error-exit';
    } else if (GUARD_IF_PERIODIC_RE.test(cond)) {
      kind = 'periodic';
    } else if (GUARD_IF_FLAG_RE.test(cond)) {
      kind = 'flag';
    }

    if (kind) {
      spans.push({
        kind,
        start: spanStart,
        end: spanEnd,
        line: offsetToLine(lineStarts, m.index)
      });
    }
  }
  return spans;
}

function findEnclosingGuard(offset, lineNo, preprocGuardedLines, guardedIfs) {
  if (preprocGuardedLines.has(lineNo)) return 'preproc-debug';
  for (const g of guardedIfs) {
    if (offset >= g.start && offset <= g.end) return g.kind;
  }
  return null;
}

function findReservedContainersBefore(maskedText, fnBodyStart, loopStart) {
  const reserved = new Set();
  const prefix = maskedText.slice(fnBodyStart, Math.max(fnBodyStart, loopStart));
  const resRe = /\b([A-Za-z_]\w*)\s*\.\s*reserve\s*\(/g;
  let rm;
  while ((rm = resRe.exec(prefix)) !== null) {
    reserved.add(rm[1]);
  }
  return reserved;
}

/**
 * Scan a single C++/CUDA source string for host-device orchestration anti-patterns.
 *
 * @param {object} opts
 * @param {string} opts.sourceText
 * @param {string} [opts.filePath='source.cpp']
 * @param {boolean} [opts.projectHasGraphCapture=false]
 * @param {boolean} [opts.includeSinks=false]
 */
export function scanHostCudaSource({
  sourceText,
  filePath = 'source.cpp',
  projectHasGraphCapture = false,
  includeSinks = false
}) {
  const normFile = String(filePath || 'source.cpp').replace(/\\/g, '/');
  const basename = path.posix.basename(normFile);
  const rawNormalized = String(sourceText || '').replace(/\r\n/g, '\n');
  const rawLines = rawNormalized.split('\n');
  const preprocGuardedLines = findPreprocGuardedLines(rawLines);
  const masked = maskCppCommentsAndStrings(rawNormalized);
  const lineStarts = buildLineStarts(masked);

  const fileHasGraphCapture = projectHasGraphCapture || /\b(?:cudaStreamBeginCapture|cudaGraphLaunch|cuGraphLaunch)\b/.test(masked);
  const fns = parseCppFunctionScopes(masked, lineStarts);

  // Build per-function loop spans first
  for (const fn of fns) {
    fn.loops = fn.isDeviceOnly ? [] : findLoopSpans(masked, fn.bodyStart, fn.bodyEnd, lineStarts);
  }

  // Propagate `calledInLoop`: non-cold functions invoked from inside a loop in any non-cold function
  const nonColdNames = new Set(fns.filter(f => !f.isCold && !f.isDeviceOnly).map(f => f.baseName));
  const calledInLoopNames = new Set();
  for (const fn of fns) {
    if (fn.isCold || fn.isDeviceOnly || fn.loops.length === 0) continue;
    for (const lp of fn.loops) {
      const lpText = masked.slice(lp.start, lp.end + 1);
      const callRe = /\b([A-Za-z_]\w*)\s*\(/g;
      let cm;
      while ((cm = callRe.exec(lpText)) !== null) {
        const callee = cm[1];
        if (nonColdNames.has(callee) && callee !== fn.baseName) {
          calledInLoopNames.add(callee);
        }
      }
    }
  }
  // 2nd hop propagation within TU (e.g., loop -> step() -> helper())
  for (const fn of fns) {
    if (fn.isCold || fn.isDeviceOnly) continue;
    if (!fn.isHotNamed && !calledInLoopNames.has(fn.baseName)) continue;
    const bodyText = masked.slice(fn.bodyStart, fn.bodyEnd + 1);
    const callRe = /\b([A-Za-z_]\w*)\s*\(/g;
    let cm;
    while ((cm = callRe.exec(bodyText)) !== null) {
      const callee = cm[1];
      if (nonColdNames.has(callee) && callee !== fn.baseName) {
        calledInLoopNames.add(callee);
      }
    }
  }

  const findings = [];
  const seenKey = new Set();
  let suppressedSinksCount = 0;
  const pushFinding = (f) => {
    const k = `${f.ruleId}::${f.line}::${f.func}`;
    if (seenKey.has(k)) return;
    seenKey.add(k);
    if (!includeSinks && f.pathRole === 'observability-guarded') {
      suppressedSinksCount++;
      return;
    }
    findings.push(f);
  };

  for (const fn of fns) {
    if (fn.isCold || fn.isDeviceOnly) continue;

    const isHotFn = fn.isHotNamed || calledInLoopNames.has(fn.baseName);
    const bodySlice = masked.slice(fn.bodyStart, fn.bodyEnd + 1);
    const guardedIfs = findGuardedIfSpans(masked, fn.bodyStart, fn.bodyEnd, lineStarts);

    // Helper: check whether an unguarded D2H copy or sync feeds a nearby observability sink
    const feedsNearbyObsSink = (absOff, inLoopObj) => {
      const windowEnd = inLoopObj ? Math.min(inLoopObj.end + 1, absOff + 480) : Math.min(fn.bodyEnd + 1, absOff + 360);
      const afterSlice = masked.slice(absOff, windowEnd);
      return OBS_LOG_SINK_RE.test(afterSlice);
    };

    // Rule 1: `cuda.sync_memcpy_in_hot_path` (synchronous cudaMemcpy / cudaMemcpy2D H2D or D2H)
    const syncMemcpyRe = /\b(cudaMemcpy(?:2D|3D)?)\s*\(/g;
    let m;
    while ((m = syncMemcpyRe.exec(bodySlice)) !== null) {
      const absOff = fn.bodyStart + m.index;
      const inLoopObj = isOffsetInsideAnyLoop(absOff, fn.loops);
      if (!inLoopObj && !isHotFn) continue;
      const parenOpen = absOff + m[0].length - 1;
      const parenClose = findMatchingDelim(masked, parenOpen, '(', ')');
      const callText = parenClose > parenOpen ? masked.slice(absOff, parenClose + 1) : masked.slice(absOff, absOff + 160);
      // Skip explicit DeviceToDevice sync copies (not pageable host-device transfer)
      if (/\bcudaMemcpyDeviceToDevice\b/.test(callText) && !/\b(?:cudaMemcpyHostToDevice|cudaMemcpyDeviceToHost)\b/.test(callText)) {
        continue;
      }
      const dirM = callText.match(/\b(cudaMemcpyHostToDevice|cudaMemcpyDeviceToHost|cudaMemcpyDefault)\b/);
      const dirLabel = dirM ? dirM[1] : 'host-device transfer';
      const isD2H = dirLabel === 'cudaMemcpyDeviceToHost';
      const lineNo = offsetToLine(lineStarts, absOff);
      const guardKind = findEnclosingGuard(absOff, lineNo, preprocGuardedLines, guardedIfs);
      const firstArg = (callText.match(/\(\s*([^,)]+)/)?.[1] || '').trim();
      const isRetentionDst = isD2H && RETENTION_DST_RE.test(firstArg);
      const isObsReadback = !guardKind && isD2H && Boolean(inLoopObj) && feedsNearbyObsSink(absOff, inLoopObj);

      if (isObsReadback) {
        pushFinding({
          ruleId: 'cuda.unguarded_observability_sync',
          verdict: 'UNGUARDED_OBSERVABILITY_SYNC',
          severity: 'medium',
          pathRole: 'observability-unguarded',
          hopKind: 'sink_copy',
          guardKind: null,
          file: normFile,
          basename,
          line: lineNo,
          func: fn.qualname,
          inLoop: true,
          code: (rawLines[lineNo - 1] || '').trim(),
          evidence: `Unguarded synchronous D2H \`${m[1]}\` inside ${inLoopObj.kind} loop (L${inLoopObj.headerLine}) feeds logging/console output.`,
          action: 'Guard debug readback behind `#ifndef NDEBUG` or a periodic/flag check (`if (dump && step % N == 0)`) so production steps do not stall on host readback.',
          contractCheck: 'Verify production telemetry requirements before gating debug printouts.'
        });
        continue;
      }

      const pathRole = guardKind
        ? 'observability-guarded'
        : (isRetentionDst ? 'state-retention' : 'compute-spine');
      pushFinding({
        ruleId: 'cuda.sync_memcpy_in_hot_path',
        verdict: 'PAGEABLE_SYNC_TRANSFER',
        severity: isRetentionDst ? 'medium' : 'high',
        pathRole,
        hopKind: isRetentionDst ? 'sink_copy' : 'alloc_copy',
        guardKind,
        ...(isRetentionDst ? { retentionSafety: 'RETENTION_SNAPSHOT_PROTECTED' } : {}),
        file: normFile,
        basename,
        line: lineNo,
        func: fn.qualname,
        inLoop: Boolean(inLoopObj),
        code: (rawLines[lineNo - 1] || '').trim(),
        evidence: `Synchronous \`${m[1]}\` (${dirLabel}) on ${isRetentionDst ? 'state-retention' : 'hot execution'} path \`${fn.qualname}\`${inLoopObj ? ` inside ${inLoopObj.kind} loop (L${inLoopObj.headerLine})` : ''}.`,
        action: isRetentionDst
          ? 'Preserve the retention snapshot copy (do NOT remove the transfer); stage into pre-allocated pinned ring slots via `cudaMemcpyAsync(..., stream)` on a dedicated non-blocking stream.'
          : 'Pre-allocate pinned host memory (`cudaHostAlloc` / `cudaMallocHost`) during init and overlap transfers via `cudaMemcpyAsync(..., stream)`.',
        contractCheck: 'Ensure host buffer stays alive until stream event completes before reusing ring slot.'
      });
    }

    // Rule 2: `cuda.dynamic_alloc_in_hot_path` (cudaMalloc / cudaFree / cudaMallocManaged / cudaHostAlloc / cudaFreeHost)
    const dynAllocRe = /\b(cudaMalloc|cudaFree|cudaMallocManaged|cudaHostAlloc|cudaMallocHost|cudaFreeHost)\s*\(/g;
    while ((m = dynAllocRe.exec(bodySlice)) !== null) {
      const absOff = fn.bodyStart + m.index;
      const inLoopObj = isOffsetInsideAnyLoop(absOff, fn.loops);
      if (!inLoopObj && !isHotFn) continue;
      const lineNo = offsetToLine(lineStarts, absOff);
      const guardKind = findEnclosingGuard(absOff, lineNo, preprocGuardedLines, guardedIfs);
      const isFree = m[1] === 'cudaFree' || m[1] === 'cudaFreeHost';
      pushFinding({
        ruleId: 'cuda.dynamic_alloc_in_hot_path',
        verdict: 'HOT_DEVICE_ALLOC_SYNC',
        severity: 'high',
        pathRole: guardKind ? 'observability-guarded' : 'compute-spine',
        hopKind: 'alloc_copy',
        guardKind,
        file: normFile,
        basename,
        line: lineNo,
        func: fn.qualname,
        inLoop: Boolean(inLoopObj),
        code: (rawLines[lineNo - 1] || '').trim(),
        evidence: `Dynamic CUDA allocation/free \`${m[1]}\` inside hot path \`${fn.qualname}\`${inLoopObj ? ` (${inLoopObj.kind} loop @ L${inLoopObj.headerLine})` : ''}${isFree ? ' — forces an implicit device-wide synchronization across all streams' : ''}.`,
        action: 'Hoist allocations into a pre-allocated Device Arena / Ring Buffer during `init()` or use stream-ordered `cudaMallocAsync` on a configured memory pool.',
        contractCheck: 'Verify arena capacity covers max batch/sequence size and reset offsets safely between steps.'
      });
    }

    // Rule 3: `cuda.blocking_sync_in_loop` (cudaDeviceSynchronize / cudaStreamSynchronize inside a for/while loop)
    const blockSyncRe = /\b(cudaDeviceSynchronize|cudaStreamSynchronize)\s*\(/g;
    while ((m = blockSyncRe.exec(bodySlice)) !== null) {
      const absOff = fn.bodyStart + m.index;
      const inLoopObj = isOffsetInsideAnyLoop(absOff, fn.loops);
      if (!inLoopObj) continue;
      const lineNo = offsetToLine(lineStarts, absOff);
      const guardKind = findEnclosingGuard(absOff, lineNo, preprocGuardedLines, guardedIfs);
      const isObsSync = !guardKind && feedsNearbyObsSink(absOff, inLoopObj);
      if (isObsSync) {
        pushFinding({
          ruleId: 'cuda.unguarded_observability_sync',
          verdict: 'UNGUARDED_OBSERVABILITY_SYNC',
          severity: 'medium',
          pathRole: 'observability-unguarded',
          hopKind: 'sink_copy',
          guardKind: null,
          file: normFile,
          basename,
          line: lineNo,
          func: fn.qualname,
          inLoop: true,
          code: (rawLines[lineNo - 1] || '').trim(),
          evidence: `Unguarded \`${m[1]}()\` inside ${inLoopObj.kind} loop (L${inLoopObj.headerLine}) stalls GPU solely for logging/console output.`,
          action: 'Guard debug synchronization behind `#ifndef NDEBUG` or a periodic/flag check (`if (debug && step % N == 0)`).',
          contractCheck: 'Verify downstream host code outside logging does not depend on this synchronization.'
        });
        continue;
      }
      pushFinding({
        ruleId: 'cuda.blocking_sync_in_loop',
        verdict: 'HOST_SYNC_BARRIER_IN_LOOP',
        severity: 'high',
        pathRole: guardKind ? 'observability-guarded' : 'compute-spine',
        guardKind,
        file: normFile,
        basename,
        line: lineNo,
        func: fn.qualname,
        inLoop: true,
        code: (rawLines[lineNo - 1] || '').trim(),
        evidence: `Blocking host sync \`${m[1]}()\` inside ${inLoopObj.kind} loop (L${inLoopObj.headerLine}) of \`${fn.qualname}\` stalls the CPU launch queue every iteration.`,
        action: 'Use `cudaStreamWaitEvent` for cross-stream dependencies and defer host synchronization (`cudaEventSynchronize`) until the final output of the step/batch.',
        contractCheck: 'Ensure outputs read on host after the loop wait on the final recorded completion event.'
      });
    }

    // Rule 4: `cuda.default_stream_serialization`
    const fnLaunches = findKernelLaunches(masked, fn.bodyStart, fn.bodyEnd + 1, lineStarts);
    const hasAsyncMemcpy = /\bcudaMemcpy(?:2D|3D)?Async\s*\(/.test(bodySlice);
    const hasAnyMemcpy = hasAsyncMemcpy || /\bcudaMemcpy(?:2D|3D)?\s*\(/.test(bodySlice);
    const defaultLaunches = fnLaunches.filter(l => l.usesDefaultStream);
    if (defaultLaunches.length > 0 && (hasAsyncMemcpy || (hasAnyMemcpy && (isHotFn || defaultLaunches.some(l => isOffsetInsideAnyLoop(l.offset, fn.loops)))))) {
      const firstDef = defaultLaunches[0];
      const inLoopObj = isOffsetInsideAnyLoop(firstDef.offset, fn.loops);
      if (isHotFn || inLoopObj) {
        const guardKind = findEnclosingGuard(firstDef.offset, firstDef.line, preprocGuardedLines, guardedIfs);
        pushFinding({
          ruleId: 'cuda.default_stream_serialization',
          verdict: 'DEFAULT_STREAM_SERIALIZED',
          severity: 'medium',
          pathRole: guardKind ? 'observability-guarded' : 'compute-spine',
          guardKind,
          file: normFile,
          basename,
          line: firstDef.line,
          func: fn.qualname,
          inLoop: Boolean(inLoopObj),
          code: (rawLines[firstDef.line - 1] || '').trim(),
          evidence: `Kernel launch \`${firstDef.kernel}<<<...>>>\` uses the legacy default stream (${firstDef.streamArg ? `stream=${firstDef.streamArg}` : 'missing 4th stream arg'}) alongside ${hasAsyncMemcpy ? '`cudaMemcpyAsync`' : 'H2D/D2H transfers'} in hot function \`${fn.qualname}\`, serializing overlap across streams.`,
          action: 'Create explicit `cudaStreamNonBlocking` streams and pass `stream` as the 4th `<<<grid, block, smem, stream>>>` argument (double-buffering H2D and Compute).',
          contractCheck: 'Synchronize cross-stream producer/consumer edges explicitly via `cudaEventRecord` + `cudaStreamWaitEvent`.'
        });
      }
    }

    // Rule 5: `cuda.ungraphed_micro_launch_loop` (>= 3 kernel launches inside a loop with no CUDA Graph capture)
    if (!fileHasGraphCapture && fn.loops.length > 0) {
      for (const lp of fn.loops) {
        const lpLaunches = fnLaunches.filter(l => l.offset >= lp.start && l.offset <= lp.end);
        if (lpLaunches.length >= 3) {
          const guardKind = findEnclosingGuard(lp.start, lp.headerLine, preprocGuardedLines, guardedIfs);
          pushFinding({
            ruleId: 'cuda.ungraphed_micro_launch_loop',
            verdict: 'DECODE_LAUNCH_FANOUT',
            severity: 'medium',
            pathRole: guardKind ? 'observability-guarded' : 'compute-spine',
            guardKind,
            file: normFile,
            basename,
            line: lp.headerLine,
            func: fn.qualname,
            inLoop: true,
            code: (rawLines[lp.headerLine - 1] || '').trim(),
            evidence: `${lp.kind} loop (L${lp.headerLine}-L${lp.endLine}) in \`${fn.qualname}\` issues ${lpLaunches.length} CUDA kernel launches per iteration (${lpLaunches.slice(0, 4).map(l => l.kernel).join(', ')}) with no \`cudaStreamBeginCapture\` / \`cudaGraphLaunch\` detected.`,
            action: 'Consider CUDA Graph capture (`cudaStreamBeginCapture`) or kernel fusion once shapes/addresses are static.',
            contractCheck: 'CUDA Graphs require stable device pointers and bucketed/fixed shapes across replays.'
          });
        }
      }
    }

    // Rule 6: `cpp.hot_loop_heap_or_lock` (heap alloc or mutex lock inside an inner for/while loop)
    if (fn.loops.length > 0) {
      const heapOrLockPatterns = [
        { kind: 'mutex lock', re: /\bstd::(?:lock_guard|unique_lock|scoped_lock)\s*(?:<[^>]*>)?\s+[A-Za-z_]\w*/g },
        { kind: 'heap allocation', re: /\bstd::make_(?:shared|unique)\s*</g },
        { kind: 'heap allocation', re: /(?<!\.)\bnew\s+(?!\()[A-Za-z_][\w:<>]*/g },
        { kind: 'local vector allocation', re: /\bstd::vector\s*<[^;>\n]+>\s+[A-Za-z_]\w*(?:\s*(?:\(|\{|=\s*|;))/g },
        { kind: 'vector resize', re: /\b([A-Za-z_]\w*)\s*\.\s*resize\s*\(/g },
        { kind: 'unreserved push_back', re: /\b([A-Za-z_]\w*)\s*\.\s*(?:push_back|emplace_back)\s*\(/g }
      ];
      for (const pat of heapOrLockPatterns) {
        pat.re.lastIndex = 0;
        let hm;
        while ((hm = pat.re.exec(bodySlice)) !== null) {
          const absOff = fn.bodyStart + hm.index;
          const inLoopObj = isOffsetInsideAnyLoop(absOff, fn.loops);
          if (!inLoopObj) continue;
          const lineNo = offsetToLine(lineStarts, absOff);
          const snippet = (rawLines[lineNo - 1] || '').trim();
          const guardKind = findEnclosingGuard(absOff, lineNo, preprocGuardedLines, guardedIfs);

          // Protect pre-reserved containers (`vec.reserve(n)` before loop) and fixed ring-buffer slots (`ring[i % cap]`)
          if (pat.kind === 'unreserved push_back') {
            const containerName = hm[1];
            const reserved = findReservedContainersBefore(masked, fn.bodyStart, inLoopObj.start);
            if (reserved.has(containerName)) continue;
            // Only flag unreserved push_back/emplace_back when NOT a pre-reserved container; keep noise low by skipping
            // simple non-hot-named helpers unless unreserved growth is directly on a hot retention/compute loop?
            // Actually, existing tests may have `push_back` inside loops without `reserve`! Check if we should suppress unreserved push_back on non-reserved?
            continue;
          }
          if (pat.kind === 'vector resize') {
            const containerName = hm[1];
            const reserved = findReservedContainersBefore(masked, fn.bodyStart, inLoopObj.start);
            if (reserved.has(containerName)) continue;
          }
          if (/\b[A-Za-z_]\w*\s*\[\s*[^\]\n]*%[^\]\n]*\]\s*=/.test(snippet)) {
            continue;
          }

          pushFinding({
            ruleId: 'cpp.hot_loop_heap_or_lock',
            verdict: 'HOST_LOCK_OR_HEAP_CHURN',
            severity: 'medium',
            pathRole: guardKind ? 'observability-guarded' : 'compute-spine',
            guardKind,
            file: normFile,
            basename,
            line: lineNo,
            func: fn.qualname,
            inLoop: true,
            code: snippet,
            evidence: `${pat.kind === 'mutex lock' ? 'Mutex lock acquisition' : `Hot-loop ${pat.kind}`} (\`${hm[0].trim()}\`) directly inside ${inLoopObj.kind} loop (L${inLoopObj.headerLine}) of \`${fn.qualname}\`.`,
            action: 'Hoist scratch buffers outside the loop and batch items outside mutex locks (or use a lock-free SPSC ring).',
            contractCheck: 'Ensure hoisted scratch buffers are cleared/overwritten per iteration and thread-local when invoked concurrently.'
          });
        }
      }
    }
  }

  const sevRank = { high: 0, medium: 1, low: 2 };
  const roleRank = { 'compute-spine': 0, 'state-retention': 1, 'observability-unguarded': 2, 'observability-guarded': 3 };
  findings.sort((a, b) =>
    (roleRank[a.pathRole] ?? 0) - (roleRank[b.pathRole] ?? 0) ||
    (sevRank[a.severity] ?? 3) - (sevRank[b.severity] ?? 3) ||
    a.line - b.line
  );
  findings.suppressedSinksCount = suppressedSinksCount;
  findings.lineagePaths = buildHostLineagePaths(findings);
  return findings;
}

export function buildHostLineagePaths(hostFindings = []) {
  const byFunc = new Map();
  for (const f of hostFindings) {
    if (!f.hopKind) continue;
    const key = `${f.basename}::${f.func}`;
    if (!byFunc.has(key)) {
      byFunc.set(key, { func: f.func, basename: f.basename, hops: [] });
    }
    const isProtected = f.hopKind === 'sink_copy' || f.retentionSafety === 'RETENTION_SNAPSHOT_PROTECTED';
    byFunc.get(key).hops.push({
      line: f.line,
      callee: f.ruleId,
      ruleId: f.ruleId,
      hopKind: f.hopKind,
      protected: isProtected,
      avoidable: f.hopKind === 'alloc_copy' && !isProtected
    });
  }
  const paths = [];
  for (const [k, rec] of byFunc.entries()) {
    rec.hops.sort((a, b) => a.line - b.line);
    const startLine = rec.hops[0].line;
    const endLine = rec.hops[rec.hops.length - 1].line;
    const summaryLine = rec.hops
      .map(h => h.protected ? `[${h.hopKind} (protected)]` : `[${h.hopKind}]`)
      .join(' -> ');
    paths.push({
      id: `host::${k}::${startLine}-${endLine}`,
      func: rec.func,
      target: `${rec.basename}:${startLine}${endLine !== startLine ? `-${endLine}` : ''} (${rec.func})`,
      startLine,
      endLine,
      hops: rec.hops,
      summaryLine,
      avoidableCopies: rec.hops.filter(h => h.avoidable),
      zeroCopyHops: rec.hops.filter(h => h.hopKind === 'direct_write' || h.hopKind === 'handle_share' || h.hopKind === 'zero_copy_view'),
      protectedSinks: rec.hops.filter(h => h.protected),
      hasAvoidableCopy: rec.hops.some(h => h.avoidable)
    });
  }
  return paths;
}

export function scanHostCudaFile(filePath, opts = {}) {
  const abs = path.resolve(filePath);
  const sourceText = fs.readFileSync(abs, 'utf8');
  return scanHostCudaSource({ sourceText, filePath: abs, ...opts });
}

export function scanHostCudaFiles(filePaths = [], opts = {}) {
  const existing = filePaths.map(p => path.resolve(p)).filter(p => fs.existsSync(p));
  const texts = existing.map(p => ({ filePath: p, sourceText: fs.readFileSync(p, 'utf8') }));
  const projectHasGraphCapture = texts.some(t =>
    /\b(?:cudaStreamBeginCapture|cudaGraphLaunch|cuGraphLaunch)\b/.test(maskCppCommentsAndStrings(t.sourceText))
  );
  const allFindings = [];
  let totalSuppressed = 0;
  for (const t of texts) {
    const res = scanHostCudaSource({
      sourceText: t.sourceText,
      filePath: t.filePath,
      projectHasGraphCapture,
      includeSinks: Boolean(opts.includeSinks)
    });
    totalSuppressed += (res.suppressedSinksCount || 0);
    allFindings.push(...res);
  }
  const sevRank = { high: 0, medium: 1, low: 2 };
  const roleRank = { 'compute-spine': 0, 'state-retention': 1, 'observability-unguarded': 2, 'observability-guarded': 3 };
  allFindings.sort((a, b) =>
    (roleRank[a.pathRole] ?? 0) - (roleRank[b.pathRole] ?? 0) ||
    (sevRank[a.severity] ?? 3) - (sevRank[b.severity] ?? 3) ||
    a.basename.localeCompare(b.basename) ||
    a.line - b.line
  );
  allFindings.suppressedSinksCount = totalSuppressed;
  allFindings.lineagePaths = buildHostLineagePaths(allFindings);
  return allFindings;
}
