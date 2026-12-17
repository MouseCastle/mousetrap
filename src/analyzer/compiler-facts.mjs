/**
 * mousetrap · Mechanical Compiler Fact Extractor & C5002 Root-Cause Expression Locator
 * 100% generic (zero hardcoded function/struct/variable names).
 *
 * Extracts strictly mechanical facts from:
 *   1. C++ source + included headers: struct/class field offsets, alignas, false-sharing (<64B), function line spans
 *   2. MSVC `/Qvec-report:2`: exact line-level C5001 (vectorized) / C5002:<reason> (blocked)
 *   3. Mechanical C5002 root-cause locator: pinpoints the exact offending expression line inside the loop body
 *   4. MSVC `/FAs` ASM listing: PROC..ENDP reverse-mapping for ymm/xmm, _Mtx_lock, xchg/lock, div/gather, spills
 */
import fs from 'node:fs';
import path from 'node:path';

export const MSVC_C5002_REASONS = {
  '500':  { category: 'induction-var',  label: 'Complex or multiple loop induction variables' },
  '501':  { category: 'induction-var',  label: 'Induction variable step/bound not analyzable' },
  '1100': { category: 'data-dep',       label: 'Loop-carried data dependency' },
  '1104': { category: 'scalar-dep',     label: 'Scalar variable dependency across iterations' },
  '1105': { category: 'fp-reduction',   label: 'Floating-point reduction blocked under /fp:precise' },
  '1106': { category: 'outer-loop',     label: 'Outer loop not vectorized (inner loop candidate)' },
  '1200': { category: 'non-unit-stride',label: 'Non-unit stride or loop-variant memory access' },
  '1203': { category: 'non-unit-stride',label: 'Non-contiguous strided memory access' },
  '1204': { category: 'non-unit-stride',label: 'Strided store / scatter pattern' },
  '1300': { category: 'body-minimal',   label: 'Loop body contains little/no vectorizable compute or unsupported op' },
  '1301': { category: 'control-flow',   label: 'Non-countable loop or unsupported exit/control flow' },
  '1303': { category: 'cost-model',     label: 'Too few iterations or cost model rejected vectorization' },
  '1304': { category: 'call-in-loop',   label: 'Function call inside loop prevented vectorization' },
  '1305': { category: 'control-flow',   label: 'Not enough/unbounded trip count or early exit' },
  '1402': { category: 'type-conv',      label: 'Unsupported element type or mixed-width conversion' },
  '1404': { category: 'gather-scatter', label: 'Indirect index / gather-scatter not profitable' }
};

function findMatchingBracePos(text, openPos) {
  let d = 0;
  let inStr = false;
  let inLineComment = false;
  let inBlockComment = false;
  for (let i = openPos; i < text.length; i++) {
    const ch = text[i];
    const nxt = text[i + 1];
    if (inLineComment) { if (ch === '\n') inLineComment = false; continue; }
    if (inBlockComment) { if (ch === '*' && nxt === '/') { inBlockComment = false; i++; } continue; }
    if (inStr) { if (ch === '\\') { i++; continue; } if (ch === '"') inStr = false; continue; }
    if (ch === '/' && nxt === '/') { inLineComment = true; i++; continue; }
    if (ch === '/' && nxt === '*') { inBlockComment = true; i++; continue; }
    if (ch === '"') { inStr = true; continue; }
    if (ch === '{') d++;
    else if (ch === '}') { d--; if (d === 0) return i; }
  }
  return text.length - 1;
}

/**
 * Generic C++ struct/class offset & alignment analyzer (scans source + included headers).
 */
export function parseStructsInText(text, sourceFileName = null) {
  const map = new Map();
  const re = /\b(?:struct|class)\s+(?:alignas\s*\(\s*(\d+)\s*\)\s+)?([A-Za-z_]\w*)\s*\{/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    const structAlign = m[1] ? parseInt(m[1], 10) : 4;
    const name = m[2];
    const openPos = re.lastIndex - 1;
    const closePos = findMatchingBracePos(text, openPos);
    const body = text.slice(openPos + 1, closePos);
    const startLine = text.slice(0, m.index).split('\n').length;
    const endLine = text.slice(0, closePos + 1).split('\n').length;

    const fields = [];
    let offset = 0;
    let bodySearchPos = openPos + 1;

    for (const rawDecl of body.split(';')) {
      const t = rawDecl.trim();
      if (!t || /\([^)]*\)/.test(t) || /^(?:public|private|protected)\s*:/.test(t)) continue;
      if (/^(?:using|typedef|friend|static\s+constexpr|enum|struct|class)\b/.test(t)) continue;
      const declIdx = text.indexOf(t, bodySearchPos);
      const declLine = declIdx >= 0 ? text.slice(0, declIdx).split('\n').length : startLine;
      if (declIdx >= 0) bodySearchPos = declIdx + t.length;

      const alignM = t.match(/\balignas\s*\(\s*(\d+)\s*\)/);
      const isMutex = /\bstd::mutex\b/.test(t);
      const isAtomic = /\bstd::atomic\s*</.test(t);
      const isQueue = /\bstd::queue\s*</.test(t);
      const isCv = /\bstd::condition_variable\b/.test(t);
      const isDouble = /\b(?:double|int64_t|uint64_t|size_t)\b/.test(t);
      const isShort = /\b(?:int16_t|uint16_t|short)\b/.test(t);
      const isByte = /\b(?:int8_t|uint8_t|char|bool)\b/.test(t);
      const baseAlign = (isMutex || isQueue || isCv || isDouble) ? 8 : (isShort ? 2 : (isByte ? 1 : 4));
      const align = alignM ? Math.max(baseAlign, parseInt(alignM[1], 10)) : baseAlign;

      if (offset % align !== 0) offset = Math.ceil(offset / align) * align;

      const cleanDecl = t
        .replace(/\balignas\s*\(\s*\d+\s*\)/g, '')
        .replace(/\{[^}]*\}/g, '')
        .replace(/=[^,]+/g, '')
        .trim();
      const parts = cleanDecl.split(',').map(p => p.trim()).filter(Boolean);
      for (const piece of parts) {
        const arrM = piece.match(/([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]$/);
        const fName = arrM ? arrM[1] : (piece.match(/([A-Za-z_]\w*)$/) || [])[1];
        if (!fName) continue;
        const elemSize = isMutex ? 80 : (isCv ? 72 : (isQueue ? 40 : (isDouble ? 8 : (isShort ? 2 : (isByte ? 1 : 4)))));
        const size = arrM ? elemSize * parseInt(arrM[2], 10) : elemSize;
        fields.push({ name: fName, line: declLine, offset, align, size, isMutex, isAtomic, isQueue, isCv });
        offset += size;
      }
    }

    const totalSize = Math.ceil(offset / structAlign) * structAlign;
    const mutexFields = fields.filter(f => f.isMutex);
    const atomicFields = fields.filter(f => f.isAtomic);
    const cvFields = fields.filter(f => f.isCv);
    let atomicGap = null;
    let sameCacheLineAtomics = false;
    if (atomicFields.length >= 2) {
      atomicGap = Math.abs(atomicFields[1].offset - atomicFields[0].offset);
      sameCacheLineAtomics = atomicGap < 64;
    }

    map.set(name, {
      id: name,
      sourceFile: sourceFileName,
      lines: [startLine, endLine],
      totalSize,
      hasMutex: mutexFields.length > 0,
      hasCv: cvFields.length > 0,
      mutexFields: mutexFields.map(f => ({ name: f.name, line: f.line, offset: f.offset })),
      atomicFields: atomicFields.map(f => ({ name: f.name, line: f.line, offset: f.offset })),
      atomicGap,
      sameCacheLineAtomics
    });
    re.lastIndex = closePos + 1;
  }
  return map;
}

export function scanIncludedStructs(srcText, srcPath, includeDirs = []) {
  const map = parseStructsInText(srcText, path.basename(srcPath));
  const searchRoots = [path.dirname(srcPath), ...includeDirs];
  const incRe = /#include\s+"([^"]+)"/g;
  const visited = new Set();

  function visit(text) {
    let m;
    const re = new RegExp(incRe.source, 'g');
    while ((m = re.exec(text)) !== null) {
      const rel = m[1];
      for (const root of searchRoots) {
        const full = path.resolve(root, rel);
        if (fs.existsSync(full) && !visited.has(full)) {
          visited.add(full);
          const hdrText = fs.readFileSync(full, 'utf8').replace(/\r\n/g, '\n');
          const hdrStructs = parseStructsInText(hdrText, path.basename(full));
          for (const [k, v] of hdrStructs.entries()) {
            if (!map.has(k)) map.set(k, v);
          }
          visit(hdrText);
          break;
        }
      }
    }
  }
  visit(srcText);
  return map;
}

/**
 * Find C++ function definitions in source text -> { name, startLine, endLine, body, params }
 */
export function parseFunctions(srcText) {
  const fns = new Map();
  const re = /(?:(?:MT_NOINLINE|__declspec\s*\(\s*noinline\s*\)|__attribute__\s*\(\(\s*noinline\s*\)\))\s+)?(?:static\s+|inline\s+|constexpr\s+)*(?:void|bool|float|double|int|size_t|uint\d+_t|int\d+_t|auto)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  let m;
  while ((m = re.exec(srcText)) !== null) {
    const name = m[1];
    if (['if', 'for', 'while', 'switch', 'catch'].includes(name)) continue;
    const openPos = re.lastIndex - 1;
    const closePos = findMatchingBracePos(srcText, openPos);
    const startLine = srcText.slice(0, m.index).split('\n').length;
    const endLine = srcText.slice(0, closePos + 1).split('\n').length;
    fns.set(name, {
      name,
      params: m[2],
      startLine,
      endLine,
      body: srcText.slice(openPos, closePos + 1)
    });
  }
  return fns;
}

/**
 * Parse MSVC `/Qvec-report:2` lines for the target source file.
 */
export function parseVecReport(logText, srcPath) {
  const baseLower = path.basename(srcPath).toLowerCase();
  const byLine = new Map();
  for (const line of logText.split(/\r?\n/)) {
    const m = line.match(/^(.*)\((\d+)\)\s*:\s*(?:info|[^:\s]+)\s+(C5001|C5002)\s*:\s*(.*)$/i);
    if (!m) continue;
    const filePart = m[1].trim().toLowerCase();
    if (!filePart.endsWith(baseLower)) continue;
    const ln = parseInt(m[2], 10);
    const code = m[3].toUpperCase();
    const detail = m[4].trim();
    const reasonM = detail.match(/['"](\d+)['"]/);
    const reason = reasonM ? reasonM[1] : null;
    const meta = reason ? (MSVC_C5002_REASONS[reason] || { category: 'other', label: `MSVC reason ${reason}` }) : null;
    const entry = {
      line: ln,
      code,
      reason,
      tag: reason ? `${code}:${reason}` : code,
      vectorized: code === 'C5001',
      category: code === 'C5001' ? 'vectorized' : (meta?.category || 'blocked'),
      explanation: code === 'C5001' ? 'Loop auto-vectorized' : (meta?.label || detail)
    };
    // Prefer C5001 if compiler emits both an outer/versioned remark on the same line, else keep first specific reason
    if (!byLine.has(ln) || (entry.vectorized && !byLine.get(ln).vectorized)) {
      byLine.set(ln, entry);
    }
  }
  return byLine;
}

/**
 * Find the line span `[loopLine, loopEndLine]` of a loop starting at `loopLine` (1-based).
 */
function findLoopLineSpan(srcLines, loopLine) {
  let braceDepth = 0;
  let seenOpen = false;
  for (let ln = loopLine; ln <= Math.min(srcLines.length, loopLine + 80); ln++) {
    const text = srcLines[ln - 1] || '';
    for (const ch of text) {
      if (ch === '{') { braceDepth++; seenOpen = true; }
      else if (ch === '}') {
        braceDepth--;
        if (seenOpen && braceDepth === 0) return [loopLine, ln];
      }
    }
    if (!seenOpen && text.includes(';') && ln > loopLine) return [loopLine, ln];
  }
  return [loopLine, Math.min(srcLines.length, loopLine + 12)];
}

/**
 * Mechanical C5002 Root-Cause Expression Locator (Zero hardcoding!).
 * Given a blocked loop at `vecEntry.line`, scans the loop lines to pinpoint the exact statement
 * causing `C5002:<reason>` (e.g., `1105` -> scalar `acc += ...`, `500` -> multi-induction `for(...)`,
 * `1203` -> strided indexing `[i * K]` or AoS `a[i].f`, `1300`/`1304` -> inner call/branch).
 */
export function locateC5002RootCause(srcLines, vecEntry, fnStartLine) {
  if (!vecEntry || vecEntry.vectorized) return null;
  const [lo, hi] = findLoopLineSpan(srcLines, vecEntry.line);
  const reason = vecEntry.reason || '';
  const cat = vecEntry.category || '';

  // Floating-point reduction / loop-carried scalar recurrence (MSVC 1105/1104, Clang/GCC fp-reduction or generic blocked)
  if (cat === 'fp-reduction' || cat === 'scalar-dep' || cat === 'blocked' || cat === 'data-dep' || reason === '1105' || reason === '1104') {
    for (let ln = lo + 1; ln <= hi; ln++) {
      const code = (srcLines[ln - 1] || '').trim();
      if (!code || code.startsWith('//')) continue;
      // Match scalar reduction: `<ident> += ...` (NOT array element `arr[i] +=`)
      const redM = code.match(/^([A-Za-z_]\w*)\s*(\+=|-=|\*=)\s*(.+);/);
      if (redM) {
        const varName = redM[1];
        const beforeLoop = srcLines.slice(Math.max(0, fnStartLine - 1), lo - 1).join('\n');
        const declRe = new RegExp(`\\b(?:float|double)\\s+${varName}\\b`);
        if (declRe.test(beforeLoop) || cat === 'fp-reduction' || reason === '1105') {
          return {
            line: ln,
            code,
            symbol: varName,
            kind: 'fp-reduction',
            fixPattern: `Split scalar FP reduction (${varName}) into a separate pass, use 4-way unrolled accumulators, or relax FP contraction (/fp:fast / -ffast-math)`
          };
        }
      }
    }
  }

  // Complex or multi-variable loop induction (MSVC 500/501, Clang/GCC induction-var)
  if (cat === 'induction-var' || reason === '500' || reason === '501') {
    const hdr = (srcLines[lo - 1] || '').trim();
    const hasMulti = /&&|,/.test(hdr) || srcLines.slice(lo, hi).some(l => /\+=/.test(l) && /idx|index|pos|off/i.test(l));
    return {
      line: lo,
      code: hdr,
      symbol: null,
      kind: 'induction-var',
      fixPattern: hasMulti
        ? 'Replace multiple coupled induction variables with a single linear index `i` and compute offsets as `i * stride`'
        : 'Simplify loop bound/step into a single affine integer counter'
    };
  }

  // Non-unit stride / AoS access (MSVC 1200/1203/1204, Clang/GCC non-unit-stride)
  if (cat === 'non-unit-stride' || reason === '1200' || reason === '1203' || reason === '1204') {
    for (let ln = lo + 1; ln <= hi; ln++) {
      const code = (srcLines[ln - 1] || '').trim();
      if (/\[\s*[^[\]]*\*\s*(?:\d+|[A-Za-z_]\w*)\s*\]/.test(code) || /\w+\s*\[\s*\w+\s*\]\s*\.\s*\w+/.test(code)) {
        return {
          line: ln,
          code,
          symbol: null,
          kind: 'non-unit-stride',
          fixPattern: 'Convert strided / AoS access into contiguous SoA layout (unit stride across inner loop)'
        };
      }
    }
  }

  // Function call, branch, or non-vectorizable body (MSVC 1300/1304/1301, Clang/GCC call-in-loop/control-flow)
  if (cat === 'call-in-loop' || cat === 'control-flow' || cat === 'body-minimal' || reason === '1300' || reason === '1304' || reason === '1301') {
    for (let ln = lo + 1; ln <= hi; ln++) {
      const code = (srcLines[ln - 1] || '').trim();
      if (/\b(?:std::|__)?[A-Za-z_]\w*\s*\(/.test(code) && !/^\s*(?:if|for|while|switch|static_cast)\b/.test(code)) {
        return {
          line: ln,
          code,
          symbol: null,
          kind: 'call-or-op',
          fixPattern: 'Inline helper call or replace with branchless/contiguous arithmetic inside inner loop'
        };
      }
      if (/^\s*if\s*\(/.test(code)) {
        return {
          line: ln,
          code,
          symbol: null,
          kind: 'branch-in-loop',
          fixPattern: 'Replace data-dependent branch with branchless conditional select / min-max if hot'
        };
      }
    }
  }

  // Fallback: point to loop header
  return {
    line: lo,
    code: (srcLines[lo - 1] || '').trim(),
    symbol: null,
    kind: vecEntry.category,
    fixPattern: vecEntry.explanation
  };
}

/**
 * Segment function ASM into basic blocks by label and detect compiler dual-loop versioning
 * ("fake vectorization"): the same source loop line range compiles to BOTH a vector block
 * (`%ymm`/`%zmm`/NEON `vN.4s`) AND a separate scalar arithmetic block (`addss`/`mulss`/`fmadd213ss`
 * or scalar ARM64 `fadd s`) preceded by a runtime trip-count (`cmp` imm >= 8) or pointer-overlap guard.
 */
export function detectAsmVecVersioning(bodyText, {
  isArm64 = false,
  isMsvc = false,
  fnStartLine = 1,
  fnEndLine = 1e9,
  baseLower = '',
  maxLanes = 8
} = {}) {
  const blocks = [];
  let cur = {
    label: '(entry)',
    lines: new Set(),
    hasVec: false,
    hasScalarArith: false,
    cmpImm: null,
    hasPtrDiff: false,
    hasCondJump: false
  };
  blocks.push(cur);

  let inUserFile = true;
  let curLine = null;
  const labelRe = isMsvc
    ? /^\s*(\$[A-Za-z0-9_@$]+):\s*(?:;.*)?$/
    : /^\s*(\.?L[A-Za-z0-9_.$]+|[A-Za-z_.$][\w.$]*):\s*(?:(?:#|\/\/|;).*)?$/;

  for (const raw of String(bodyText || '').split(/\r?\n/)) {
    if (isMsvc) {
      const fileM = raw.match(/^;\s*File\s+(.+)$/i);
      if (fileM) {
        inUserFile = !baseLower || fileM[1].trim().toLowerCase().endsWith(baseLower);
        continue;
      }
      const lnM = raw.match(/^;\s*(\d+)\s*:/);
      if (lnM) {
        if (inUserFile) {
          const ln = parseInt(lnM[1], 10);
          if (ln >= fnStartLine && ln <= fnEndLine) curLine = ln;
        }
        continue;
      }
    } else {
      const locM = raw.match(/^\s*\.loc\s+\d+\s+(\d+)/);
      if (locM) {
        const ln = parseInt(locM[1], 10);
        if (ln >= fnStartLine && ln <= fnEndLine) curLine = ln;
        continue;
      }
    }

    const lblM = raw.match(labelRe);
    if (lblM) {
      cur = {
        label: lblM[1],
        lines: new Set(),
        hasVec: false,
        hasScalarArith: false,
        cmpImm: null,
        hasPtrDiff: false,
        hasCondJump: false
      };
      blocks.push(cur);
      continue;
    }

    const t = raw.trim();
    if (!t || t.startsWith(';') || t.startsWith('#') || t.startsWith('//') || (!isMsvc && t.startsWith('.'))) continue;
    const code = t.replace(/(?:#|\/\/|;).*$/, '').trim();
    if (!code) continue;

    if (curLine != null) cur.lines.add(curLine);

    const isVec = isArm64
      ? /\bv\d+\.(?:4s|2d|8h|16b|2s)\b|\bz\d+\.(?:s|d)\b/i.test(code)
      : /%?(?:ymm|zmm)\d+\b/i.test(code);
    const isScalarArith = isArm64
      ? /\b(?:fadd|fsub|fmul|fdiv|fmadd|fmsub)\s+[sd]\d+/i.test(code)
      : /\bv?(?:add|sub|mul|div|fmadd\d+|fmsub\d+|fnmadd\d+)(?:ss|sd)\b/i.test(code);

    if (isVec) cur.hasVec = true;
    if (isScalarArith) cur.hasScalarArith = true;

    // Immediate trip-count compare (N_min >= 8)
    let immVal = null;
    if (isArm64) {
      const cm = code.match(/\bcmp\s+[wx]\d+\s*,\s*#(0x[0-9a-f]+|\d+)\b/i);
      if (cm) immVal = parseInt(cm[1], cm[1].startsWith('0x') ? 16 : 10);
    } else {
      const attM = code.match(/\bcmp[bwlq]?\s+\$(0x[0-9a-f]+|\d+)\b/i);
      const intelM = code.match(/\bcmp\s+[^,]+,\s*(0x[0-9a-f]+|\d+)(h)?\b/i);
      if (attM) immVal = parseInt(attM[1], attM[1].startsWith('0x') ? 16 : 10);
      else if (intelM) immVal = parseInt(intelM[1], (intelM[1].startsWith('0x') || intelM[2]) ? 16 : 10);
    }
    if (immVal != null && Number.isFinite(immVal) && immVal >= 8 && immVal <= 4096) {
      if (cur.cmpImm == null || immVal > cur.cmpImm) cur.cmpImm = immVal;
    }

    if (isArm64) {
      if (/^\s*(?:sub|subs)\s+x\d+\s*,\s*x\d+\s*,\s*x\d+/i.test(code)) cur.hasPtrDiff = true;
      if (/^\s*(?:b\.[a-z]+|cbn?z|tbn?z)\b/i.test(code)) cur.hasCondJump = true;
    } else {
      if (/^\s*(?:sub[q]?|lea[q]?)\b/i.test(code)) cur.hasPtrDiff = true;
      if (/^\s*j(?:e|ne|z|nz|l|le|g|ge|b|be|a|ae|s|ns)\b/i.test(code)) cur.hasCondJump = true;
    }
  }

  const linesOverlap = (setA, setB) => {
    if (setA.size === 0 || setB.size === 0) return true;
    for (const a of setA) {
      for (const b of setB) {
        if (Math.abs(a - b) <= 2) return true;
      }
    }
    return false;
  };

  for (let vi = 0; vi < blocks.length; vi++) {
    const vb = blocks[vi];
    if (!vb.hasVec) continue;
    const scalarPartner = blocks.find((sb, si) =>
      si !== vi && sb.hasScalarArith && !sb.hasVec && linesOverlap(vb.lines, sb.lines)
    );
    if (!scalarPartner) continue;

    // Look for a runtime trip-count or pointer-overlap guard preceding the vector block
    let detectedMinTrip = null;
    let hasPtrGuard = false;
    for (let gi = 0; gi <= vi; gi++) {
      const gb = blocks[gi];
      if (gb.cmpImm != null && gb.hasCondJump) {
        if (detectedMinTrip == null || gb.cmpImm > detectedMinTrip) detectedMinTrip = gb.cmpImm;
      }
      if (gb.hasPtrDiff && gb.hasCondJump) {
        hasPtrGuard = true;
      }
    }

    if (detectedMinTrip != null || hasPtrGuard) {
      return {
        versioned: true,
        minTripCount: detectedMinTrip || (maxLanes * 2),
        hasRuntimeGuard: true,
        guardKind: detectedMinTrip != null && hasPtrGuard
          ? 'trip-count+alias'
          : (detectedMinTrip != null ? 'trip-count' : 'pointer-alias'),
        vectorLabel: vb.label,
        scalarLabel: scalarPartner.label
      };
    }
  }

  return {
    versioned: false,
    minTripCount: null,
    hasRuntimeGuard: false
  };
}

/**
 * Parse MSVC `/FAs` ASM listing for a single function `fnName`.
 */
export function parseAsmForFunction(asmText, fnName, srcPath, fnStartLine, fnEndLine, srcLines) {
  const baseLower = path.basename(srcPath).toLowerCase();
  const procRe = new RegExp(`^([^\\s;]+\\b${fnName}\\b[^\\s;]*)\\s+PROC\\b`, 'm');
  const m = procRe.exec(asmText);
  if (!m) {
    return {
      found: false,
      ymms: 0, xmms: 0, mtxLocks: 0, xchgLocks: 0, gathers: 0, divs: 0, spills: 0,
      mtxLine: null, xchgLine: null, firstYmmLine: null, snippet: []
    };
  }

  const startIdx = m.index;
  const endM = /^[^\s;]+\s+ENDP\b/m.exec(asmText.slice(startIdx + 10));
  const body = endM ? asmText.slice(startIdx, startIdx + 10 + endM.index + endM[0].length) : asmText.slice(startIdx, startIdx + 16000);

  let inUserFile = true;
  let curLine = fnStartLine;
  let ymms = 0, xmms = 0, mtxLocks = 0, xchgLocks = 0, gathers = 0, divs = 0, spills = 0;
  let mtxLine = null, xchgLine = null, firstYmmLine = null;
  const snippet = [];

  for (const raw of body.split(/\r?\n/)) {
    const fileM = raw.match(/^;\s*File\s+(.+)$/i);
    if (fileM) {
      inUserFile = fileM[1].trim().toLowerCase().endsWith(baseLower);
      continue;
    }
    const lnM = raw.match(/^;\s*(\d+)\s*:/);
    if (lnM) {
      if (inUserFile) curLine = parseInt(lnM[1], 10);
      continue;
    }
    const t = raw.trim();
    if (!t || t.startsWith(';')) continue;
    const code = t.replace(/;.*$/, '').trim();
    const isRealLine = curLine >= fnStartLine && curLine <= fnEndLine;

    if (/\bymm\d+\b/i.test(code)) {
      ymms++;
      if (!firstYmmLine && isRealLine) firstYmmLine = curLine;
    }
    if (/\bxmm\d+\b/i.test(code)) xmms++;
    if (/\bv?gather|v?scatter/i.test(code)) gathers++;
    if (/\bv?div(?:ss|sd|ps|pd)\b/i.test(code)) divs++;
    if (/\b_Mtx_lock\b/.test(code)) {
      mtxLocks++;
      if (!mtxLine) {
        let snapped = isRealLine ? curLine : fnStartLine;
        for (let off = 0; off <= 3 && snapped + off <= fnEndLine; off++) {
          if (/lock_guard|unique_lock|\.lock\s*\(/.test(srcLines[snapped + off - 1] || '')) {
            snapped = snapped + off;
            break;
          }
        }
        mtxLine = snapped;
      }
    }
    if (/^\s*(?:lock\s+|xchg\b)/i.test(code)) {
      xchgLocks++;
      if (!xchgLine) {
        let snapped = isRealLine ? curLine : fnStartLine;
        for (let off = 0; off <= 3 && snapped + off <= fnEndLine; off++) {
          if (/\.store\s*\(|\.exchange\s*\(|fetch_add|compare_exchange/.test(srcLines[snapped + off - 1] || '')) {
            snapped = snapped + off;
            break;
          }
        }
        xchgLine = snapped;
      }
    }
    if (/\b(?:v?mov[a-z]+)\s+(?:DWORD|QWORD|XMMWORD|YMMWORD)\s+PTR\s+\[rsp/i.test(code)) {
      spills++;
    }
    if (snippet.length < 28 && (/^\$LL\d+@/.test(t) || /\bymm\d+|_Mtx_lock|xchg|lock\s|v?div|v?fmadd/i.test(code))) {
      snippet.push(t.slice(0, 96));
    }
  }

  const vecVersioning = detectAsmVecVersioning(body, {
    isArm64: false,
    isMsvc: true,
    fnStartLine,
    fnEndLine,
    baseLower,
    maxLanes: 8
  });

  return {
    found: true,
    ymms, xmms, mtxLocks, xchgLocks, gathers, divs, spills,
    mtxLine, xchgLine, firstYmmLine, vecVersioning, snippet
  };
}

/**
 * Analyze static memory access pattern (stride, AoS, cache-line utilization) inside a function body.
 */
export function analyzeMemoryPattern(fnInfo, structsMap, srcLines) {
  let strideElems = 1;
  let strideBytes = 4;
  let strideLine = null;
  let aosStruct = null;
  let isSymbolicStride = false;

  for (let ln = fnInfo.startLine; ln <= fnInfo.endLine; ln++) {
    const code = srcLines[ln - 1] || '';
    const aosM = code.match(/\b([A-Za-z_]\w*)\s*\[\s*[A-Za-z_]\w*\s*\]\s*\.\s*([A-Za-z_]\w*)/);
    if (aosM) {
      const varName = aosM[1];
      const declRe = new RegExp(`\\b([A-Za-z_]\\w*)\\s*(?:[*&]|\\b__restrict\\b|\\b__restrict__\\b|\\bMT_RESTRICT\\b|\\bconst\\b|\\s)+${varName}\\b`);
      const declM = fnInfo.params.match(declRe);
      if (declM && structsMap.has(declM[1])) {
        const st = structsMap.get(declM[1]);
        if (st.totalSize > 8) {
          aosStruct = st.id;
          strideBytes = st.totalSize;
          strideElems = Math.max(1, Math.round(st.totalSize / 4));
          strideLine = ln;
          break;
        }
      }
    }
    const strideM = code.match(/\[\s*[A-Za-z_]\w*\s*\*\s*(\d+)\s*(?:\+\s*\d+\s*)?\]/);
    if (strideM && parseInt(strideM[1], 10) > 1) {
      strideElems = parseInt(strideM[1], 10);
      strideBytes = strideElems * 4;
      strideLine = ln;
      break;
    }
  }

  const memUtilPct = strideBytes <= 4 ? 100 : Math.max(6, Math.round((4 / Math.min(strideBytes, 64)) * 100));
  return { strideElems, strideBytes, strideLine, aosStruct, isSymbolicStride, memUtilPct };
}

/**
 * Extract complete compiler + AST facts for a named function.
 */
export function extractFunctionFacts({
  fnName, fnMap, structsMap, vecByLine, asmText, srcPath, srcLines,
  asmParser = parseAsmForFunction, isaHint = 'x86_64'
}) {
  const fnInfo = fnMap.get(fnName);
  if (!fnInfo) {
    return { fnName, found: false };
  }

  // Collect all vectorization remarks inside [startLine, endLine]
  const remarks = [];
  for (let ln = fnInfo.startLine; ln <= fnInfo.endLine; ln++) {
    if (vecByLine.has(ln)) remarks.push(vecByLine.get(ln));
  }
  const vecHit = remarks.find(r => r.vectorized);
  const innerBlocked = [...remarks].reverse().find(r => !r.vectorized && r.category !== 'outer-loop') || remarks[remarks.length - 1] || null;
  const primaryVec = vecHit || innerBlocked;

  const asm = asmParser(asmText, fnName, srcPath, fnInfo.startLine, fnInfo.endLine, srcLines, isaHint);
  const mem = analyzeMemoryPattern(fnInfo, structsMap, srcLines);

  const isa = asm.isa || isaHint || 'x86_64';
  const maxLanes = asm.maxLanes || (isa === 'arm64' ? 4 : 8);
  const simdLabel = isa === 'arm64' ? 'NEON' : 'AVX2';

  const isVectorized = Boolean(
    (primaryVec && primaryVec.vectorized) ||
    ((asm.vecOps ?? asm.ymms) >= 2 && (!primaryVec || primaryVec.category !== 'fp-reduction'))
  );
  const lanes = isVectorized ? (primaryVec?.vectorWidth || maxLanes) : 1;

  const rootCause = (!isVectorized && innerBlocked)
    ? locateC5002RootCause(srcLines, innerBlocked, fnInfo.startLine)
    : null;

  const rawVersioning = asm.vecVersioning || null;
  const vecVersioning = (isVectorized && rawVersioning?.versioned)
    ? {
        versioned: true,
        minTripCount: rawVersioning.minTripCount || (lanes * 2),
        hasRuntimeGuard: true,
        guardKind: rawVersioning.guardKind || 'runtime-guard',
        vectorLabel: rawVersioning.vectorLabel || null,
        scalarLabel: rawVersioning.scalarLabel || null
      }
    : { versioned: false, minTripCount: null, hasRuntimeGuard: false };

  const hasRestrict = /\b(?:__restrict__|__restrict|restrict|MT_RESTRICT)\b/.test(fnInfo.params || '');

  return {
    fnName,
    found: true,
    isa,
    simdLabel,
    hasRestrict,
    lines: [fnInfo.startLine, fnInfo.endLine],
    vectorized: isVectorized,
    lanes,
    maxLanes,
    vecRemark: primaryVec,
    allRemarks: remarks,
    vecVersioning,
    rootCause,
    mem,
    asm: {
      found: asm.found,
      isa,
      ymms: asm.ymms ?? asm.vecOps ?? 0,
      xmms: asm.xmms ?? 0,
      mtxLocks: asm.mtxLocks || 0,
      xchgLocks: asm.xchgLocks || 0,
      gathers: asm.gathers || 0,
      divs: asm.divs || 0,
      spills: asm.spills || 0,
      mtxLine: asm.mtxLine ?? null,
      xchgLine: asm.xchgLine ?? null,
      firstYmmLine: asm.firstYmmLine ?? null,
      vecVersioning,
      snippet: asm.snippet || []
    }
  };
}
