/**
 * mousetrap · Compile-Time Affine Lane/Loop Stride & Alignment Classifier (Zero-Dependency)
 *
 * Eliminates silent false-OKs on runtime variables in C++ loops and CUDA kernels without
 * requiring execution:
 *   - UNIT_STRIDE               : active lane/loop var has affine coefficient 1 (with optional
 *                                 vector-cast `alignmentRisk` if paired with symbolic pitch `lda`)
 *   - DEFINITE_STRIDED_VAR      : active var multiplies a runtime dim/pitch var `N` while an
 *                                 outer/orthogonal var (`ty`, `c`) has coefficient 1 -> guaranteed
 *                                 non-unit stride for any `N > 1` (`DEFINITE_NON_COALESCED`)
 *   - PARAMETRIC_RUNTIME_STRIDE : active var multiplies a runtime stride var `s`, or loop steps
 *                                 by a runtime `step` (`RUNTIME_STRIDE_DEPENDENT`)
 *   - INDIRECT_RUNTIME_GATHER   : nested array subscript `A[idx[i]]` (`RUNTIME_INDIRECT_GATHER`)
 */
import { maskCppCommentsAndStrings } from './host-cuda-scan.mjs';

const VECTOR_TYPE_ALIGN = [
  { re: /\b__m512(?:i|d)?\b/, type: '__m512', reqBytes: 64 },
  { re: /\b__m256(?:i|d)?\b/, type: '__m256', reqBytes: 32 },
  { re: /\b__m128(?:i|d)?\b/, type: '__m128', reqBytes: 16 },
  { re: /\b(?:float4|int4|uint4|double2|longlong2|ulonglong2|half8|nv_bfloat168)\b/, type: '128b-vec', reqBytes: 16 },
  { re: /\b(?:float2|int2|uint2|half4|short4|ushort4)\b/, type: '64b-vec', reqBytes: 8 },
  { re: /\b(?:half2|__half2|__nv_bfloat162|nv_bfloat162)\b/, type: 'half2', reqBytes: 4 }
];

const IDENT_RE = /^[A-Za-z_]\w*(?:\.[xyz])?$/;
const NUM_RE = /^(?:0x[0-9a-fA-F]+|\d+)(?:[uUlL]*)$/;
const STRIDE_HINT_RE = /(?:stride|step|inc|skip|hop)/i;

function stripOuterParens(s) {
  let str = String(s || '').trim();
  while (str.startsWith('(') && str.endsWith(')')) {
    let d = 0;
    let wrapsAll = true;
    for (let i = 0; i < str.length - 1; i++) {
      if (str[i] === '(') d++;
      else if (str[i] === ')') {
        d--;
        if (d === 0) { wrapsAll = false; break; }
      }
    }
    if (wrapsAll) str = str.slice(1, -1).trim();
    else break;
  }
  return str;
}

function stripLeadingCasts(s) {
  let str = String(s || '').trim();
  // Remove C++ static_cast<T>(x) wrapper
  const scM = str.match(/^(?:static_cast|reinterpret_cast|const_cast)\s*<[^>]+>\s*\(([\s\S]+)\)$/);
  if (scM) str = scM[1].trim();
  // Remove C-style scalar casts `(size_t)x`, `(int64_t)x`
  str = str.replace(/^\(\s*(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:size_t|ptrdiff_t|int|long|int32_t|int64_t|uint32_t|uint64_t)\s*\)\s*/, '');
  return stripOuterParens(str);
}

/**
 * Split an expression at top-level `+` or `-` (outside `()`, `[]`, `<>`).
 */
function splitTopLevelTerms(expr) {
  const s = stripOuterParens(expr);
  const terms = [];
  let cur = '';
  let p = 0;
  let b = 0;
  let a = 0;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '(') p++;
    else if (ch === ')') p = Math.max(0, p - 1);
    else if (ch === '[') b++;
    else if (ch === ']') b = Math.max(0, b - 1);
    else if (ch === '<' && s[i + 1] !== '<' && s[i - 1] !== '<') a++;
    else if (ch === '>' && s[i + 1] !== '>' && s[i - 1] !== '>' && a > 0) a--;
    else if ((ch === '+' || ch === '-') && p === 0 && b === 0 && a === 0 && cur.trim() !== '') {
      terms.push(cur.trim());
      cur = '';
      continue;
    }
    cur += ch;
  }
  if (cur.trim() !== '') terms.push(cur.trim());
  return terms;
}

/**
 * Split a term at top-level `*` (outside `()`, `[]`).
 */
function splitTopLevelFactors(term) {
  const s = stripLeadingCasts(term);
  const factors = [];
  let cur = '';
  let p = 0;
  let b = 0;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '(') p++;
    else if (ch === ')') p = Math.max(0, p - 1);
    else if (ch === '[') b++;
    else if (ch === ']') b = Math.max(0, b - 1);
    else if (ch === '*' && p === 0 && b === 0 && cur.trim() !== '') {
      factors.push(stripLeadingCasts(cur));
      cur = '';
      continue;
    }
    cur += ch;
  }
  if (cur.trim() !== '') factors.push(stripLeadingCasts(cur));
  return factors;
}

function parseIntConst(tok) {
  if (!NUM_RE.test(tok)) return null;
  const clean = tok.replace(/[uUlL]+$/, '');
  const n = clean.startsWith('0x') || clean.startsWith('0X') ? parseInt(clean, 16) : parseInt(clean, 10);
  return Number.isFinite(n) ? n : null;
}

function exprContainsVar(text, varName) {
  if (!varName) return false;
  const escaped = varName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(?<![A-Za-z0-9_.])${escaped}(?![A-Za-z0-9_])`).test(text);
}

function detectVectorCastAlignment(lineContext, otherTerms) {
  if (!lineContext) return null;
  let matchedVec = null;
  for (const vt of VECTOR_TYPE_ALIGN) {
    if (vt.re.test(lineContext)) {
      const explicitM = lineContext.match(vt.re);
      matchedVec = { type: explicitM ? explicitM[0] : vt.type, reqBytes: vt.reqBytes };
      break;
    }
  }
  if (!matchedVec || matchedVec.reqBytes < 8) return null;

  // Find a symbolic pitch variable in other terms (e.g., `row * lda`) or in pointer offset before `[` (e.g., `in + row * lda`)
  const candidateTerms = [...otherTerms];
  const ptrOffM = lineContext.match(/\(\s*[^()]*\+\s*([^()]+)\)/);
  if (ptrOffM) {
    candidateTerms.push(...splitTopLevelTerms(ptrOffM[1]));
  }
  for (const t of candidateTerms) {
    const factors = splitTopLevelFactors(t);
    if (factors.length >= 2) {
      const symFactors = factors.filter(f => IDENT_RE.test(f) && parseIntConst(f) == null);
      if (symFactors.length >= 2) {
        // Prefer pitch-like name (lda, stride, pitch, N, cols, etc.) or second factor
        const pitchVar = symFactors.find(f => /^(?:ld[a-z]?|pitch|stride|cols?|width|dim|N|M|K|hidden|d_model)/i.test(f)) || symFactors[symFactors.length - 1];
        return {
          pitchVar,
          reqBytes: matchedVec.reqBytes,
          vectorType: matchedVec.type
        };
      }
    }
  }
  return null;
}

/**
 * Classify an array subscript expression `[expr]` with respect to `activeVar`
 * (e.g. GPU `threadIdx.x`/`tx`/`tid`, or innermost CPU loop var `i`).
 */
export function classifySubscriptStride({
  expr,
  activeVar,
  outerVars = [],
  lineContext = '',
  loopStepVar = null,
  domain = 'gpu'
}) {
  const isCpu = domain === 'cpu';
  const cleanExpr = String(expr || '').trim();
  if (!cleanExpr) {
    return { classification: 'UNKNOWN', verdict: null, activeVar, expr: cleanExpr, domain };
  }

  // 1. Nested array indexing -> INDIRECT_RUNTIME_GATHER (e.g. `idx[i]`, `block_table[seq] * B + d`)
  if (/\[[^\]]+\]/.test(cleanExpr)) {
    return {
      classification: 'INDIRECT_RUNTIME_GATHER',
      verdict: 'RUNTIME_INDIRECT_GATHER',
      domain,
      activeVar,
      expr: cleanExpr,
      strideVar: null,
      alignmentRisk: null,
      evidence: `Nested indirect subscript \`[${cleanExpr}]\` causes runtime data-dependent gather/scatter locality.`,
      action: isCpu
        ? 'Verify actual LLC/L1 cache hit rate via `perf` or a runtime stage benchmark (`mousetrap_probe.h`), or sort/bucket indices before gathering.'
        : 'Verify actual L1/L2 hit rate & coalescing sectors via `ncu --csv` / `perf`, or sort/bucket indices before gathering.'
    };
  }

  const terms = splitTopLevelTerms(cleanExpr);
  const activeTerms = [];
  const otherTerms = [];

  for (const t of terms) {
    if (exprContainsVar(t, activeVar)) activeTerms.push(t);
    else otherTerms.push(t);
  }

  if (activeTerms.length === 0) {
    return {
      classification: 'INVARIANT',
      verdict: null,
      domain,
      activeVar,
      expr: cleanExpr,
      strideVar: null,
      alignmentRisk: null
    };
  }

  // Analyze multiplicative coefficient of `activeVar` in its term(s)
  let constCoeff = 1;
  const symCoeffs = [];

  for (const at of activeTerms) {
    const factors = splitTopLevelFactors(at);
    let matchedActiveInTerm = false;
    for (const f of factors) {
      if (f === activeVar || stripOuterParens(f) === activeVar) {
        matchedActiveInTerm = true;
        continue;
      }
      // Handle `(tx + off) * stride` where activeVar is inside a parenthesized sum multiplied by a factor
      if (exprContainsVar(f, activeVar)) {
        matchedActiveInTerm = true;
        const innerTerms = splitTopLevelTerms(f);
        const subAct = innerTerms.find(it => exprContainsVar(it, activeVar));
        if (subAct) {
          for (const sf of splitTopLevelFactors(subAct)) {
            if (sf === activeVar) continue;
            const c = parseIntConst(sf);
            if (c != null) constCoeff *= c;
            else if (IDENT_RE.test(sf)) symCoeffs.push(sf);
          }
        }
        continue;
      }
      const c = parseIntConst(f);
      if (c != null) constCoeff *= c;
      else if (IDENT_RE.test(f)) symCoeffs.push(f);
    }
    if (!matchedActiveInTerm) continue;
  }

  // 2. Active var multiplied by a symbolic runtime variable (`tx * N`, `tx * stride`, `i * s`)
  if (symCoeffs.length > 0) {
    const strideVar = symCoeffs[0];
    // Check if an orthogonal/outer variable has unit coefficient 1 in another term (`tx * N + ty`, `r * cols + c`)
    const outerSet = new Set(outerVars);
    let unitOtherVar = null;
    for (const ot of otherTerms) {
      const f = splitTopLevelFactors(ot);
      if (f.length === 1 && IDENT_RE.test(f[0]) && parseIntConst(f[0]) == null) {
        const cand = f[0];
        if (outerSet.has(cand) || /^(?:ty|tz|threadIdx\.[yz]|col|c|j|y|k|d|lane_y|by|row_y)$/i.test(cand)) {
          unitOtherVar = cand;
          break;
        }
      }
    }

    if (unitOtherVar && !STRIDE_HINT_RE.test(strideVar)) {
      return {
        classification: 'DEFINITE_STRIDED_VAR',
        verdict: 'DEFINITE_NON_COALESCED',
        domain,
        activeVar,
        expr: cleanExpr,
        strideVar,
        unitVar: unitOtherVar,
        alignmentRisk: null,
        evidence: isCpu
          ? `Subscript \`[${cleanExpr}]\` multiplies inner loop var \`${activeVar}\` by runtime pitch \`${strideVar}\` while \`${unitOtherVar}\` has unit stride (strided CPU cache-line access for any \`${strideVar} > 1\`).`
          : `Subscript \`[${cleanExpr}]\` multiplies lane/inner var \`${activeVar}\` by runtime pitch \`${strideVar}\` while \`${unitOtherVar}\` has unit stride (guaranteed strided / uncoalesced for any \`${strideVar} > 1\`).`,
        action: isCpu
          ? `Interchange loop order so \`${activeVar}\` traverses the unit-stride dimension (\`${unitOtherVar} * ${strideVar} + ${activeVar}\`), or use cache-blocked tiling / SoA layout for CPU cache locality and SIMD.`
          : `Swap indexing/loop order so \`${activeVar}\` traverses the unit-stride dimension (\`${unitOtherVar} * ${strideVar} + ${activeVar}\`), or stage a shared-memory transpose tile.`
      };
    }

    return {
      classification: 'PARAMETRIC_RUNTIME_STRIDE',
      verdict: 'RUNTIME_STRIDE_DEPENDENT',
      domain,
      activeVar,
      expr: cleanExpr,
      strideVar,
      alignmentRisk: null,
      evidence: `Subscript \`[${cleanExpr}]\` multiplies \`${activeVar}\` by runtime variable \`${strideVar}\`; ${isCpu ? 'SIMD vectorization/cache locality' : 'coalescing/vectorization'} depends on whether \`${strideVar} == 1\` at runtime.`,
      action: isCpu
        ? `Specialize a unit-stride fast path (\`if (${strideVar} == 1)\`) or verify hotness with a runtime CPU benchmark (\`perf\` / \`mousetrap_probe.h\`).`
        : `Specialize a unit-stride fast path (\`if (${strideVar} == 1)\`) or verify actual runtime coalescing sectors with \`ncu --csv\`.`
    };
  }

  // 3. Active var has coeff 1 in subscript, but the loop induction step itself is a runtime variable (`i += step`)
  if (loopStepVar && IDENT_RE.test(loopStepVar) && parseIntConst(loopStepVar) == null) {
    return {
      classification: 'PARAMETRIC_RUNTIME_STRIDE',
      verdict: 'RUNTIME_STRIDE_DEPENDENT',
      domain,
      activeVar,
      expr: cleanExpr,
      strideVar: loopStepVar,
      alignmentRisk: null,
      evidence: `Loop variable \`${activeVar}\` advances by runtime step \`${loopStepVar}\` in \`[${cleanExpr}]\`; unit-stride SIMD${isCpu ? '' : '/coalescing'} holds only when \`${loopStepVar} == 1\`.`,
      action: `Add a specialized \`if (${loopStepVar} == 1)\` unit-stride fast path so the compiler can emit contiguous SIMD/vector loads.`
    };
  }

  // 4. Constant non-unit stride (`[tx * 4]`, `[i * 8]`)
  if (constCoeff > 1) {
    return {
      classification: 'CONSTANT_STRIDED',
      verdict: constCoeff >= 4 ? 'DEFINITE_NON_COALESCED' : null,
      domain,
      activeVar,
      expr: cleanExpr,
      strideVar: null,
      strideConst: constCoeff,
      alignmentRisk: null,
      evidence: `Subscript \`[${cleanExpr}]\` accesses \`${activeVar}\` with constant non-unit stride ${constCoeff}.`,
      action: isCpu
        ? 'Convert AoS strided layout to contiguous SoA or use cache-blocked tiling for CPU SIMD.'
        : 'Convert AoS strided layout to SoA or stage contiguous loads through shared memory / registers.'
    };
  }

  // 5. UNIT_STRIDE (`[row * lda + tx]`, `[i]`) + check vector cast alignment risk with symbolic pitch
  const alignmentRisk = detectVectorCastAlignment(lineContext, otherTerms);
  return {
    classification: 'UNIT_STRIDE',
    verdict: null,
    domain,
    activeVar,
    expr: cleanExpr,
    strideVar: null,
    alignmentRisk,
    ...(alignmentRisk ? {
      evidence: `Vectorized \`${alignmentRisk.vectorType}\` unit-stride access \`[${cleanExpr}]\` depends on symbolic pitch \`${alignmentRisk.pitchVar}\` maintaining ${alignmentRisk.reqBytes}B alignment.`,
      action: `Guard vectorized cast with runtime \`${alignmentRisk.pitchVar}\` ${alignmentRisk.reqBytes}B alignment check (fallback to scalar path if unaligned).`
    } : {})
  };
}

function findMatchingBrace(text, openIdx) {
  let d = 0;
  for (let i = openIdx; i < text.length; i++) {
    if (text[i] === '{') d++;
    else if (text[i] === '}') {
      d--;
      if (d === 0) return i;
    }
  }
  return -1;
}

function findMatchingBracket(text, openIdx) {
  let d = 0;
  for (let i = openIdx; i < text.length; i++) {
    if (text[i] === '[') d++;
    else if (text[i] === ']') {
      d--;
      if (d === 0) return i;
    }
  }
  return -1;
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
  return hi + 1;
}

function extractSubscriptsInRegion(masked, start, end, lineStarts, rawLines) {
  const subs = [];
  const re = /([A-Za-z_]\w*|\))\s*\[/g;
  re.lastIndex = start;
  let m;
  while ((m = re.exec(masked)) !== null) {
    if (m.index >= end) break;
    const openB = m.index + m[0].length - 1;
    const closeB = findMatchingBracket(masked, openB);
    if (closeB < 0 || closeB > end) continue;
    const expr = masked.slice(openB + 1, closeB).trim();
    const lineNo = offsetToLine(lineStarts, openB);
    const rawLine = (rawLines[lineNo - 1] || '').trim();
    // Skip C++ array declarations like `float buf[256];` or `char name[16]`
    if (/^(?:const\s+)?(?:__shared__\s+)?(?:static\s+)?(?:float|double|int|char|uint\d+_t|int\d+_t|size_t|bool|half)\s+[A-Za-z_]\w*\s*\[/.test(rawLine)) {
      continue;
    }
    // Skip outer capture if this is nested inside another subscript already recorded
    subs.push({
      array: m[1] === ')' ? 'ptr_cast' : m[1],
      expr,
      offset: openB,
      closeOffset: closeB,
      line: lineNo,
      rawLine
    });
    // Advance past closeB so inner `idx[i]` isn't reported separately from `A[idx[i]]`
    re.lastIndex = closeB + 1;
  }
  return subs;
}

/**
 * Scan C++ loops and CUDA `__global__` kernels in a source string for non-trivial
 * affine stride / indirect gather / vector alignment findings.
 */
export function analyzeSourceAffineStrides(sourceText, filePath = 'source.cpp') {
  const raw = String(sourceText || '').replace(/\r\n/g, '\n');
  const rawLines = raw.split('\n');
  const masked = maskCppCommentsAndStrings(raw);
  const lineStarts = buildLineStarts(masked);
  const normFile = String(filePath || 'source.cpp').replace(/\\/g, '/');

  const findings = [];
  const seen = new Set();
  const push = (item) => {
    const k = `${item.line}::${item.classification}::${item.expr}`;
    if (seen.has(k)) return;
    seen.add(k);
    findings.push(item);
  };

  // 1. CUDA `__global__` / `__device__` kernels & device helpers:
  //    analyze lane-affinity inside `__global__` and record ALL GPU body spans so the CPU `for`-loop pass skips them.
  const gpuDeviceSpans = [];
  const gpuFnRe = /\b(__global__|__device__)\b[\s\S]{0,240}?\b([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:const\s*)?\{/g;
  let gm;
  while ((gm = gpuFnRe.exec(masked)) !== null) {
    const qual = gm[1];
    const kName = gm[2];
    const openBrace = gpuFnRe.lastIndex - 1;
    const closeBrace = findMatchingBrace(masked, openBrace);
    if (closeBrace < 0) continue;
    gpuDeviceSpans.push({ start: openBrace, end: closeBrace });

    if (qual === '__global__') {
      const body = masked.slice(openBrace, closeBrace + 1);
      const activeVars = ['threadIdx.x'];
      const outerVars = ['threadIdx.y', 'threadIdx.z', 'blockIdx.x', 'blockIdx.y'];
      const txAssignRe = /\b(?:const\s+)?(?:int|unsigned|uint32_t|size_t|auto)\s+([A-Za-z_]\w*)\s*=\s*[^;\n]*\bthreadIdx\.x\b/g;
      let tm;
      while ((tm = txAssignRe.exec(body)) !== null) {
        if (!activeVars.includes(tm[1])) activeVars.unshift(tm[1]);
      }
      const tyAssignRe = /\b(?:const\s+)?(?:int|unsigned|uint32_t|size_t|auto)\s+([A-Za-z_]\w*)\s*=\s*[^;\n]*\bthreadIdx\.y\b/g;
      while ((tm = tyAssignRe.exec(body)) !== null) {
        if (!outerVars.includes(tm[1])) outerVars.push(tm[1]);
      }

      const subs = extractSubscriptsInRegion(masked, openBrace, closeBrace, lineStarts, rawLines);
      for (const sub of subs) {
        const av = activeVars.find(v => exprContainsVar(sub.expr, v)) || activeVars[0];
        const res = classifySubscriptStride({
          expr: sub.expr,
          activeVar: av,
          outerVars,
          lineContext: sub.rawLine,
          domain: 'gpu'
        });
        if (res.verdict || res.alignmentRisk) {
          push({
            file: normFile,
            line: sub.line,
            func: kName,
            array: sub.array,
            code: sub.rawLine,
            ...res
          });
        }
      }
    }
    gpuFnRe.lastIndex = closeBrace + 1;
  }

  // 2. C++ `for` loops (host code only — skip `__global__` / `__device__` spans):
  //    detect induction variable and optional runtime step (`i += step`)
  const forRe = /\bfor\s*\(\s*([^;]*);([^;]*);([^)]*)\)\s*\{/g;
  let fm;
  const loopStack = [];
  while ((fm = forRe.exec(masked)) !== null) {
    const openBrace = forRe.lastIndex - 1;
    if (gpuDeviceSpans.some(s => openBrace >= s.start && openBrace <= s.end)) continue;
    const closeBrace = findMatchingBrace(masked, openBrace);
    if (closeBrace < 0) continue;

    while (loopStack.length > 0 && openBrace > loopStack[loopStack.length - 1].end) {
      loopStack.pop();
    }

    const initPart = fm[1].trim();
    const stepPart = fm[3].trim();
    const varM = initPart.match(/\b([A-Za-z_]\w*)\s*=/) || stepPart.match(/\b([A-Za-z_]\w*)\b/);
    const loopVar = varM ? varM[1] : null;
    if (!loopVar) continue;

    let loopStepVar = null;
    const stepM = stepPart.match(/\b[A-Za-z_]\w*\s*\+=\s*([A-Za-z_]\w*)\b/) ||
      stepPart.match(/\b[A-Za-z_]\w*\s*=\s*[A-Za-z_]\w*\s*\+\s*([A-Za-z_]\w*)\b/);
    if (stepM && parseIntConst(stepM[1]) == null) {
      loopStepVar = stepM[1];
    }

    const outerVars = loopStack.map(l => l.varName);
    loopStack.push({ varName: loopVar, start: openBrace, end: closeBrace });

    // Skip if this loop contains an inner `for` loop (analyze innermost loops to avoid false outer-var triggers)
    const bodyText = masked.slice(openBrace + 1, closeBrace);
    if (/\bfor\s*\(/.test(bodyText)) continue;

    const subs = extractSubscriptsInRegion(masked, openBrace, closeBrace, lineStarts, rawLines);
    for (const sub of subs) {
      const res = classifySubscriptStride({
        expr: sub.expr,
        activeVar: loopVar,
        outerVars,
        lineContext: sub.rawLine,
        loopStepVar,
        domain: 'cpu'
      });
      if (res.verdict || res.alignmentRisk) {
        push({
          file: normFile,
          line: sub.line,
          func: '<loop>',
          array: sub.array,
          code: sub.rawLine,
          ...res
        });
      }
    }
  }

  findings.sort((a, b) => a.line - b.line);
  return findings;
}
