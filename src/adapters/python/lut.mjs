/**
 * mousetrap · Declarative Python Mechanical Trait LUT Engine (`mousetrap-lut/1`)
 *
 * Contains ZERO hardcoded third-party library rules.
 * Projects supply their own declarative JSON rules via:
 *   1. Explicit `--lut <path/to/rules.json>` (repeatable) / MCP `lutPaths`
 *   2. Auto-discovered `.mousetrap.lut.json` or `mousetrap.lut.json` in the target project
 *
 * Starter templates live outside the engine under `templates/lut/` (see `docs/LUT_GUIDE.md`
 * or run `node src/cli.mjs init-lut`).
 *
 * Mechanical Cost Traits (universal, library-agnostic):
 *   1. IMPLICIT_GPU_SYNC      (implicit device-to-host sync / pipeline bubble)
 *   2. HIDDEN_COPY_LAYOUT     (redundant copy / layout / transfer / unintended state retention)
 *   3. LOOP_ALLOC_DISPATCH    (per-iteration allocation / O(N^2) growth / tiny dispatch flood)
 *   4. GRAPH_BREAK_BLOCKER    (compiler/tracer graph break or recompile blocker)
 *   5. PY_ROW_LOOP            (interpreter-level row/element iteration)
 *   6. SERIAL_HOST_IO_GIL     (synchronous host I/O, serialization, or GIL contention)
 *
 * Static-only hits are ALWAYS emitted as `static-heuristic` until confirmed by a profiler.
 */
import fs from 'node:fs';
import path from 'node:path';

export const LUT_SCHEMA_VERSION = 'mousetrap-lut/1';

export const VALID_TRAITS = [
  'IMPLICIT_GPU_SYNC',
  'HIDDEN_COPY_LAYOUT',
  'LOOP_ALLOC_DISPATCH',
  'GRAPH_BREAK_BLOCKER',
  'PY_ROW_LOOP',
  'SERIAL_HOST_IO_GIL'
];

export const VALID_HOP_KINDS = [
  'direct_write',
  'alloc_copy',
  'handle_share',
  'zero_copy_view',
  'sink_copy'
];

export const VALID_MATCH_KEYS = [
  'nodeType',
  'minLoopDepth',
  'maxLoopDepth',
  'inBranch',
  'inAsyncFunc',
  'isAwaited',
  'inMethodNames',
  'inMethodClassBases',
  'hotContext',
  'notInContexts',
  'resolvedCalleeIn',
  'resolvedCalleeRegex',
  'rawCalleeIn',
  'wildcardCalleeIn',
  'attrIn',
  'attrRegex',
  'argCount',
  'minArgCount',
  'maxArgCount',
  'hasKwargs',
  'missingKwargs',
  'sliceKind',
  'isRangeLen',
  'hasSubscriptArith',
  'kwargRegex',
  'kwargNotEquals',
  'arg0OrKwargRegex',
  'ownerCalledMethodInFunc',
  'funcNotCallingMethod',
  'posArg0CalledMethodInFunc',
  'anyOf'
];

const VALID_TRAIT_SET = new Set(VALID_TRAITS);
const VALID_HOP_KIND_SET = new Set(VALID_HOP_KINDS);
const VALID_MATCH_KEY_SET = new Set(VALID_MATCH_KEYS);
const VALID_HOT_CONTEXT_KEYS = new Set(['minLoopDepth', 'methodNames', 'methodClassBases']);
const VALID_WILDCARD_KEYS = new Set(['lib', 'names']);
const VALID_ARG0_OR_KWARG_KEYS = new Set(['kwarg', 'pattern']);
const PROJECT_LUT_FILENAMES = ['.mousetrap.lut.json', 'mousetrap.lut.json'];

function compileRegex(pattern, flags = '') {
  if (!pattern) return null;
  return new RegExp(pattern, flags);
}

function validateMatchSpec(spec, ruleId, sourceLabel, pathLabel = 'match') {
  if (!spec || typeof spec !== 'object' || Array.isArray(spec)) {
    throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}" must be a non-empty object.`);
  }
  const keys = Object.keys(spec);
  if (keys.length === 0) {
    throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}" must not be empty (would act as a wildcard).`);
  }
  const unknownKeys = keys.filter(k => !VALID_MATCH_KEY_SET.has(k));
  if (unknownKeys.length > 0) {
    throw new Error(
      `Invalid LUT rule "${ruleId}" in ${sourceLabel}: unknown ${pathLabel} key(s) ${unknownKeys.map(k => `"${k}"`).join(', ')} (supported: ${VALID_MATCH_KEYS.join(', ')}).`
    );
  }

  let effectivePredicateCount = 0;
  for (const k of keys) {
    const v = spec[k];
    if (v == null) continue;
    if (k === 'anyOf') {
      if (!Array.isArray(v) || v.length === 0) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}.anyOf" must be a non-empty array of match objects.`);
      }
      for (let j = 0; j < v.length; j++) {
        validateMatchSpec(v[j], ruleId, sourceLabel, `${pathLabel}.anyOf[${j}]`);
      }
      effectivePredicateCount++;
      continue;
    }
    if (k === 'hotContext') {
      if (typeof v !== 'object' || Array.isArray(v)) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}.hotContext" must be an object.`);
      }
      const badHc = Object.keys(v).filter(hk => !VALID_HOT_CONTEXT_KEYS.has(hk));
      if (badHc.length > 0) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: unknown ${pathLabel}.hotContext key(s) ${badHc.map(hk => `"${hk}"`).join(', ')} (supported: minLoopDepth, methodNames, methodClassBases).`);
      }
      if (Object.keys(v).length > 0) effectivePredicateCount++;
      continue;
    }
    if (k === 'wildcardCalleeIn') {
      if (typeof v !== 'object' || Array.isArray(v)) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}.wildcardCalleeIn" must be an object.`);
      }
      const badWc = Object.keys(v).filter(wk => !VALID_WILDCARD_KEYS.has(wk));
      if (badWc.length > 0) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: unknown ${pathLabel}.wildcardCalleeIn key(s) ${badWc.map(wk => `"${wk}"`).join(', ')}.`);
      }
      effectivePredicateCount++;
      continue;
    }
    if (k === 'arg0OrKwargRegex') {
      if (typeof v !== 'object' || Array.isArray(v)) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}.arg0OrKwargRegex" must be an object.`);
      }
      const badArg = Object.keys(v).filter(ak => !VALID_ARG0_OR_KWARG_KEYS.has(ak));
      if (badArg.length > 0) {
        throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: unknown ${pathLabel}.arg0OrKwargRegex key(s) ${badArg.map(ak => `"${ak}"`).join(', ')}.`);
      }
      effectivePredicateCount++;
      continue;
    }
    if (Array.isArray(v)) {
      if (v.length > 0) effectivePredicateCount++;
    } else if (typeof v === 'object') {
      if (Object.keys(v).length > 0) effectivePredicateCount++;
    } else if (typeof v === 'string') {
      if (v.length > 0) effectivePredicateCount++;
    } else {
      effectivePredicateCount++;
    }
  }

  if (effectivePredicateCount === 0) {
    throw new Error(`Invalid LUT rule "${ruleId}" in ${sourceLabel}: "${pathLabel}" contains no effective matcher predicate.`);
  }
}

export function validateLutDocument(doc, sourceLabel = '<inline>') {
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error(`Invalid LUT file (${sourceLabel}): root must be a JSON object.`);
  }
  if (doc.schema !== LUT_SCHEMA_VERSION) {
    throw new Error(`Invalid LUT file (${sourceLabel}): expected "schema": "${LUT_SCHEMA_VERSION}", got "${doc.schema ?? 'missing'}".`);
  }
  if (!Array.isArray(doc.rules)) {
    throw new Error(`Invalid LUT file (${sourceLabel}): "rules" must be an array.`);
  }
  const normalizedRules = [];
  for (let i = 0; i < doc.rules.length; i++) {
    const r = doc.rules[i];
    if (!r || typeof r !== 'object') {
      throw new Error(`Invalid LUT rule #${i} in ${sourceLabel}: rule must be an object.`);
    }
    if (!r.id || typeof r.id !== 'string') {
      throw new Error(`Invalid LUT rule #${i} in ${sourceLabel}: missing string "id".`);
    }
    if (!VALID_TRAIT_SET.has(r.trait)) {
      throw new Error(`Invalid LUT rule "${r.id}" in ${sourceLabel}: unknown trait "${r.trait}" (valid: ${VALID_TRAITS.join(', ')}).`);
    }
    if (!r.match || typeof r.match !== 'object' || Array.isArray(r.match)) {
      throw new Error(`Invalid LUT rule "${r.id}" in ${sourceLabel}: missing "match" object.`);
    }
    validateMatchSpec(r.match, r.id, sourceLabel, 'match');
    if (!r.explanation || typeof r.explanation !== 'string') {
      throw new Error(`Invalid LUT rule "${r.id}" in ${sourceLabel}: missing string "explanation".`);
    }
    if (!r.fixPattern || typeof r.fixPattern !== 'string') {
      throw new Error(`Invalid LUT rule "${r.id}" in ${sourceLabel}: missing string "fixPattern".`);
    }
    if (r.hopKind != null && !VALID_HOP_KIND_SET.has(r.hopKind)) {
      throw new Error(`Invalid LUT rule "${r.id}" in ${sourceLabel}: unknown hopKind "${r.hopKind}" (valid: ${VALID_HOP_KINDS.join(', ')}).`);
    }
    normalizedRules.push({
      id: r.id,
      lib: r.lib || doc.name || 'custom',
      trait: r.trait,
      severity: r.severity || 'medium',
      domain: r.domain || null,
      effect: r.effect || null,
      hopKind: r.hopKind || null,
      domainTransition: r.domainTransition || null,
      channelRole: r.channelRole || null,
      mutatesArg: Number.isInteger(r.mutatesArg) ? r.mutatesArg : null,
      returnsAliasOf: Number.isInteger(r.returnsAliasOf) ? r.returnsAliasOf : null,
      pathLabel: r.pathLabel || null,
      requireLibs: Array.isArray(r.requireLibs) ? r.requireLibs : [],
      requireClassBases: Array.isArray(r.requireClassBases) ? r.requireClassBases : [],
      allowIfNoImports: Boolean(r.allowIfNoImports),
      match: r.match,
      confirmedBy: Array.isArray(r.confirmedBy) ? r.confirmedBy : [],
      explanation: r.explanation,
      fixPattern: r.fixPattern,
      sourceFile: sourceLabel,
      provenance: r.provenance || null
    });
  }
  return {
    schema: LUT_SCHEMA_VERSION,
    name: doc.name || path.basename(sourceLabel),
    description: doc.description || '',
    sourceFile: sourceLabel,
    rules: normalizedRules
  };
}

export function discoverProjectLutFiles(sourcePath) {
  if (!sourcePath) return [];
  let dir = path.dirname(path.resolve(sourcePath));
  for (let depth = 0; depth < 8; depth++) {
    for (const fname of PROJECT_LUT_FILENAMES) {
      const candidate = path.join(dir, fname);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        return [candidate];
      }
    }
    if (fs.existsSync(path.join(dir, '.git'))) break;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return [];
}

export function loadLutRules({ lutPaths = [], sourcePath = null, autoDiscover = true } = {}) {
  const explicit = (Array.isArray(lutPaths) ? lutPaths : [lutPaths])
    .filter(Boolean)
    .map(p => path.resolve(p));
  const isExplicit = explicit.length > 0;
  const filesToLoad = isExplicit
    ? explicit
    : (autoDiscover && sourcePath ? discoverProjectLutFiles(sourcePath) : []);
  const provenance = isExplicit ? 'local-pinned' : 'project-discovered';

  const rules = [];
  const meta = [];
  const seenFiles = new Set();

  for (const filePath of filesToLoad) {
    if (seenFiles.has(filePath)) continue;
    seenFiles.add(filePath);
    if (!fs.existsSync(filePath)) {
      throw new Error(`LUT file not found: ${filePath}`);
    }
    const raw = fs.readFileSync(filePath, 'utf8').replace(/^\uFEFF/, '');
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw new Error(`Failed to parse LUT JSON (${filePath}): ${err.message}`);
    }
    const validated = validateLutDocument(parsed, filePath);
    const taggedRules = validated.rules.map(r => ({ ...r, provenance: r.provenance || provenance }));
    meta.push({
      name: validated.name,
      file: filePath,
      provenance,
      ruleCount: taggedRules.length
    });
    rules.push(...taggedRules);
  }

  return {
    loadedFiles: [...seenFiles],
    meta,
    rules
  };
}

function buildScanContext(scanResult) {
  const imported = new Set(scanResult?.importedLibs || []);
  const wildcards = new Set(scanResult?.wildcardLibs || []);
  const classBases = new Set(scanResult?.classBases || []);
  const fnMap = new Map();
  for (const fn of (scanResult?.functions || [])) {
    fnMap.set(fn.qualname, fn);
  }
  return { imported, wildcards, classBases, fnMap };
}

function passesFileGates(rule, ctx) {
  const hasLibReq = rule.requireLibs.length > 0;
  const hasBaseReq = rule.requireClassBases.length > 0;
  if (!hasLibReq && !hasBaseReq) return true;
  if (rule.allowIfNoImports && ctx.imported.size === 0) return true;
  const libOk = hasLibReq && rule.requireLibs.some(l => ctx.imported.has(l));
  const baseOk = hasBaseReq && rule.requireClassBases.some(b => ctx.classBases.has(b));
  return libOk || baseOk;
}

function matchesMethodScope(site, methodNames, methodClassBases) {
  if (!Array.isArray(methodNames) || methodNames.length === 0) return false;
  const fnName = site.funcName || String(site.func || '').split('.').pop();
  if (!methodNames.includes(fnName)) return false;
  if (Array.isArray(methodClassBases) && methodClassBases.length > 0) {
    const bases = site.classBases || [];
    return bases.some(b => methodClassBases.some(req => b === req || b.endsWith(`.${req}`)));
  }
  return true;
}

function evaluateMatchSpec(spec, site, ctx) {
  if (!spec || typeof spec !== 'object') return false;

  if (spec.nodeType) {
    const allowed = Array.isArray(spec.nodeType) ? spec.nodeType : [spec.nodeType];
    if (!allowed.includes(site.nodeType)) return false;
  }

  if (spec.minLoopDepth != null && (site.loopDepth || 0) < spec.minLoopDepth) return false;
  if (spec.maxLoopDepth != null && (site.loopDepth || 0) > spec.maxLoopDepth) return false;

  if (spec.inBranch != null && Boolean(site.inBranch) !== Boolean(spec.inBranch)) return false;
  if (spec.inAsyncFunc != null && Boolean(site.inAsyncFunc) !== Boolean(spec.inAsyncFunc)) return false;
  if (spec.isAwaited != null && Boolean(site.isAwaited) !== Boolean(spec.isAwaited)) return false;

  if (spec.inMethodNames) {
    if (!matchesMethodScope(site, spec.inMethodNames, spec.inMethodClassBases)) return false;
  }

  if (spec.hotContext) {
    const hc = spec.hotContext;
    const minLoop = hc.minLoopDepth ?? 1;
    const inLoop = (site.loopDepth || 0) >= minLoop;
    const inMethod = matchesMethodScope(site, hc.methodNames, hc.methodClassBases);
    if (!inLoop && !inMethod) return false;
  }

  if (Array.isArray(spec.notInContexts) && spec.notInContexts.length > 0) {
    const active = site.activeContexts || [];
    for (const activeCtx of active) {
      for (const forbidden of spec.notInContexts) {
        if (activeCtx === forbidden || activeCtx.endsWith(`.${forbidden}`)) return false;
      }
    }
  }

  if (Array.isArray(spec.resolvedCalleeIn) && !spec.resolvedCalleeIn.includes(site.resolvedCallee)) return false;
  if (spec.resolvedCalleeRegex) {
    if (!compileRegex(spec.resolvedCalleeRegex).test(site.resolvedCallee || '')) return false;
  }

  if (Array.isArray(spec.rawCalleeIn) && !spec.rawCalleeIn.includes(site.rawCallee)) return false;

  if (spec.wildcardCalleeIn) {
    const { lib, names } = spec.wildcardCalleeIn;
    if (!ctx.wildcards.has(lib) || !Array.isArray(names) || !names.includes(site.rawCallee)) return false;
  }

  if (Array.isArray(spec.attrIn) && !spec.attrIn.includes(site.attr)) return false;
  if (spec.attrRegex) {
    if (!compileRegex(spec.attrRegex).test(site.attr || '')) return false;
  }

  if (spec.argCount != null && site.argCount !== spec.argCount) return false;
  if (spec.minArgCount != null && (site.argCount || 0) < spec.minArgCount) return false;
  if (spec.maxArgCount != null && (site.argCount || 0) > spec.maxArgCount) return false;

  if (Array.isArray(spec.hasKwargs) && spec.hasKwargs.length > 0) {
    const kws = site.keywords || {};
    if (!spec.hasKwargs.every(k => Object.prototype.hasOwnProperty.call(kws, k))) return false;
  }
  if (Array.isArray(spec.missingKwargs) && spec.missingKwargs.length > 0) {
    const kws = site.keywords || {};
    if (spec.missingKwargs.some(k => Object.prototype.hasOwnProperty.call(kws, k))) return false;
  }

  if (spec.sliceKind != null && site.sliceKind !== spec.sliceKind) return false;
  if (spec.isRangeLen != null && Boolean(site.isRangeLen) !== Boolean(spec.isRangeLen)) return false;
  if (spec.hasSubscriptArith != null && Boolean(site.hasSubscriptArith) !== Boolean(spec.hasSubscriptArith)) return false;

  if (spec.kwargRegex && typeof spec.kwargRegex === 'object') {
    for (const [k, pat] of Object.entries(spec.kwargRegex)) {
      const val = String(site.keywords?.[k] ?? '');
      if (!compileRegex(pat, 'i').test(val)) return false;
    }
  }

  if (spec.kwargNotEquals && typeof spec.kwargNotEquals === 'object') {
    for (const [k, forbidden] of Object.entries(spec.kwargNotEquals)) {
      const val = String(site.keywords?.[k] ?? '').toLowerCase();
      if (val === String(forbidden).toLowerCase()) return false;
    }
  }

  if (spec.arg0OrKwargRegex) {
    const { kwarg, pattern } = spec.arg0OrKwargRegex;
    const re = compileRegex(pattern, 'i');
    const a0 = String(site.posArg0 ?? '');
    const kv = kwarg ? String(site.keywords?.[kwarg] ?? '') : '';
    if (!re.test(a0) && !re.test(kv)) return false;
  }

  if (spec.ownerCalledMethodInFunc || spec.funcNotCallingMethod || spec.posArg0CalledMethodInFunc) {
    const fnInfo = ctx.fnMap.get(site.func);
    const recvMap = fnInfo?.receiverMethods || {};
    if (spec.ownerCalledMethodInFunc) {
      const ownerMethods = recvMap[site.owner] || [];
      if (!ownerMethods.includes(spec.ownerCalledMethodInFunc)) return false;
    }
    if (spec.funcNotCallingMethod) {
      const allCalled = Object.values(recvMap).flat();
      if (allCalled.includes(spec.funcNotCallingMethod)) return false;
    }
    if (spec.posArg0CalledMethodInFunc) {
      const argVar = site.posArg0 || '';
      const argMethods = recvMap[argVar] || [];
      if (!argMethods.includes(spec.posArg0CalledMethodInFunc)) return false;
    }
  }

  if (Array.isArray(spec.anyOf) && spec.anyOf.length > 0) {
    if (!spec.anyOf.some(sub => evaluateMatchSpec(sub, site, ctx))) return false;
  }

  return true;
}

export function matchPythonLut(scanResult, rulesInput = []) {
  const sites = Array.isArray(scanResult?.sites) ? scanResult.sites : [];
  let rules = [];
  let loadedFiles = [];

  if (Array.isArray(rulesInput)) {
    rules = rulesInput;
  } else if (rulesInput && rulesInput.schema === LUT_SCHEMA_VERSION) {
    const validated = validateLutDocument(rulesInput, rulesInput.sourceFile || '<inline>');
    rules = validated.rules;
    if (rulesInput.sourceFile) loadedFiles = [rulesInput.sourceFile];
  } else if (rulesInput && Array.isArray(rulesInput.rules)) {
    rules = rulesInput.rules;
    loadedFiles = rulesInput.loadedFiles || [];
  }

  if (rules.length === 0) {
    return { candidates: [], summaryByTrait: {}, loadedFiles, loadedRules: [], ruleCount: 0 };
  }

  const ctx = buildScanContext(scanResult);
  const activeRules = rules.filter(r => passesFileGates(r, ctx));
  const candidates = [];
  const seenKey = new Set();

  for (const site of sites) {
    for (const rule of activeRules) {
      if (!evaluateMatchSpec(rule.match, site, ctx)) continue;
      const dedupKey = `${rule.id}::${site.line}`;
      if (seenKey.has(dedupKey)) continue;
      seenKey.add(dedupKey);
      candidates.push({
        ruleId: rule.id,
        lib: rule.lib,
        ...(rule.provenance ? { provenance: rule.provenance } : {}),
        trait: rule.trait,
        severity: rule.severity,
        domain: rule.domain || null,
        effect: rule.effect || null,
        domainTransition: rule.domainTransition || null,
        channelRole: rule.channelRole || null,
        confidence: 'static-heuristic',
        line: site.line,
        endLine: site.endLine || site.line,
        func: site.func,
        loopDepth: site.loopDepth,
        inForward: site.funcName === 'forward',
        inBranch: Boolean(site.inBranch),
        guardKind: site.guardKind || null,
        isObservabilityCall: Boolean(site.isObservabilityCall),
        inObservabilityArg: Boolean(site.inObservabilityArg),
        writesRetentionState: Boolean(site.writesRetentionState),
        dataflowRole: site.dataflowRole || 'compute-spine',
        callee: site.resolvedCallee || site.rawCallee,
        code: site.code,
        confirmedBy: rule.confirmedBy,
        explanation: rule.explanation,
        fixPattern: rule.fixPattern
      });
    }
  }

  const summaryByTrait = {};
  for (const c of candidates) {
    summaryByTrait[c.trait] = (summaryByTrait[c.trait] || 0) + 1;
  }

  return { candidates, summaryByTrait, loadedFiles, loadedRules: rules, ruleCount: rules.length };
}
