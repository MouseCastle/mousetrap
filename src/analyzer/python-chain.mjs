/**
 * mousetrap · Library-Agnostic Python Op-Chain Fast-Route & Static In-place Safety Analyzer
 *
 * Uses ONLY:
 *   1. Pure AST Def-Use chains + variable alias/liveness/escape facts (`py_ast_scan.py`)
 *   2. Project-supplied declarative LUT metadata (`domain`, `effect`, `domainTransition`, `channelRole`)
 *
 * Detects single-function AND cross-thread / cross-coroutine channel Op-Chain patterns:
 *   - CHAIN_DOMAIN_PINGPONG        : Data bounces between domains within a function (A -> B -> A)
 *   - CHAIN_REDUNDANT_COPY         : >=2 alloc_copy materializations along the same variable lineage
 *   - CHAIN_MULTI_HOP_ROUTE        : >=3 domain/copy/sync hops along one lineage (shortcut candidate)
 *   - CHAIN_CROSS_BOUNDARY_PINGPONG: Producer -> Channel (`channelRole: "send"`) -> Consumer (`"recv"`) bounces domains (e.g. serialize -> queue -> parse, or D2H -> queue -> H2D)
 *   - CHAIN_CROSS_BOUNDARY_COPY    : Producer copies before send AND Consumer copies again after recv
 *
 * Performs Static In-place / Fast-Route Safety Pre-Check (rejects provably unsafe rewrites):
 *   - BLOCK_SHARED_BOUNDARY_ESCAPE : Variable (or alias) is sent across an async/thread channel (`channelRole: "send"`) — in-place mutation causes data race
 *   - BLOCK_LOOP_SLOT_CLOBBER      : Non-indexed pre-loop buffer is mutated in-loop (directly or via intra-module callee / LUT override) and escapes across iterations
 *   - BLOCK_SIDE_EFFECT            : Intermediate step writes external state (`self.*`, subscript, global)
 *   - BLOCK_LIVE_OUT_ALIAS         : Source or bypassed intermediate variable (or its alias) is read later or escapes
 *   - WARN_OPAQUE_LOOP_BUFFER_REUSE: Non-indexed pre-loop buffer is passed to an opaque external call inside a loop and escapes across iterations (verify with `--profile-cpu`)
 *   - WARN_PARAM_ALIAS             : Root input is a function parameter (caller may retain a live reference)
 *   - PASS_LOCAL_ONLY              : Strictly local, dead after chain (still requires runtime Equivalence Gate)
 */
import path from 'node:path';
import { VALID_HOP_KINDS } from '../adapters/python/lut.mjs';

const VALID_HOP_KIND_SET = new Set(VALID_HOP_KINDS);
const ZERO_COPY_HOPS = new Set(['direct_write', 'handle_share', 'zero_copy_view']);

export function resolveHopKind(tag, { retentionProtected = false, dataflowRole = 'compute-spine', runtimeAlias = false } = {}) {
  if (runtimeAlias) return 'direct_write';
  if (tag?.hopKind && VALID_HOP_KIND_SET.has(tag.hopKind)) return tag.hopKind;
  if (retentionProtected || dataflowRole === 'state-retention') {
    if (tag?.effect === 'alloc_copy' || tag?.domainTransition === 'device->host') return 'sink_copy';
  }
  if (tag?.effect && VALID_HOP_KIND_SET.has(tag.effect)) return tag.effect;
  if (tag?.effect === 'inplace_mutate') return 'direct_write';
  if (tag?.effect === 'view') return 'zero_copy_view';
  return null;
}

export function formatLineageSummary(hops = []) {
  return hops
    .filter(h => h && h.hopKind)
    .map(h => (h.hopKind === 'sink_copy' || h.protected) ? `[${h.hopKind} (protected)]` : `[${h.hopKind}]`)
    .join(' -> ');
}

function buildLineagePathEntry({ id, func, target, channel = null, startLine, endLine, hops, pathLabel = null }) {
  const typedHops = hops
    .filter(h => h && h.hopKind)
    .map(h => {
      const isProtected = h.hopKind === 'sink_copy' || Boolean(h.protected);
      const isAvoidable = h.hopKind === 'alloc_copy' && !isProtected;
      return {
        line: h.line || 0,
        callee: h.callee || '',
        ruleId: h.ruleId || null,
        hopKind: h.hopKind,
        protected: isProtected,
        avoidable: isAvoidable,
        ...(h.returnsArgAlias ? { returnsArgAlias: true } : {}),
        ...(h.matchedArgPosition != null ? { matchedArgPosition: h.matchedArgPosition } : {}),
        ...(h.runtimeConfirmed ? { runtimeConfirmed: true } : {})
      };
    });
  if (typedHops.length === 0) return null;
  const avoidableCopies = typedHops.filter(h => h.avoidable);
  const zeroCopyHops = typedHops.filter(h => ZERO_COPY_HOPS.has(h.hopKind));
  const protectedSinks = typedHops.filter(h => h.protected);
  return {
    id,
    func,
    target,
    ...(channel ? { channel } : {}),
    ...(pathLabel ? { pathLabel } : {}),
    startLine,
    endLine,
    hops: typedHops,
    summaryLine: formatLineageSummary(typedHops),
    avoidableCopies,
    zeroCopyHops,
    protectedSinks,
    hasAvoidableCopy: avoidableCopies.length > 0
  };
}

function matchesCallSpec(spec, callObj, wildcards) {
  if (!spec || typeof spec !== 'object') return false;
  if (Array.isArray(spec.resolvedCalleeIn) && !spec.resolvedCalleeIn.includes(callObj.resolvedCallee)) return false;
  if (spec.resolvedCalleeRegex && !new RegExp(spec.resolvedCalleeRegex).test(callObj.resolvedCallee || '')) return false;
  if (Array.isArray(spec.rawCalleeIn) && !spec.rawCalleeIn.includes(callObj.rawCallee)) return false;
  if (spec.wildcardCalleeIn) {
    const { lib, names } = spec.wildcardCalleeIn;
    if (!wildcards.has(lib) || !Array.isArray(names) || !names.includes(callObj.rawCallee)) return false;
  }
  if (Array.isArray(spec.attrIn) && !spec.attrIn.includes(callObj.attr)) return false;
  if (spec.attrRegex && !new RegExp(spec.attrRegex).test(callObj.attr || '')) return false;
  if (spec.isAwaited != null && Boolean(callObj.isAwaited) !== Boolean(spec.isAwaited)) return false;

  // Path/overload-level arity & kwarg presence checks (name-agnostic: driven strictly by external LUT)
  const callArgs = Array.isArray(callObj.callArgs) ? callObj.callArgs : [];
  const posCount = callArgs.filter(a => a.index != null).length;
  const kwNames = new Set(callArgs.filter(a => a.kwName != null).map(a => a.kwName));
  if (spec.argCount != null && posCount !== spec.argCount) return false;
  if (spec.minArgCount != null && posCount < spec.minArgCount) return false;
  if (spec.maxArgCount != null && posCount > spec.maxArgCount) return false;
  if (Array.isArray(spec.hasKwargs) && spec.hasKwargs.length > 0) {
    if (!spec.hasKwargs.every(k => kwNames.has(k))) return false;
  }
  if (Array.isArray(spec.missingKwargs) && spec.missingKwargs.length > 0) {
    if (spec.missingKwargs.some(k => kwNames.has(k))) return false;
  }

  if (Array.isArray(spec.anyOf) && spec.anyOf.length > 0) {
    if (!spec.anyOf.some(sub => matchesCallSpec(sub, callObj, wildcards))) return false;
  }
  const hasCallKey = Boolean(
    spec.resolvedCalleeIn || spec.resolvedCalleeRegex || spec.rawCalleeIn ||
    spec.wildcardCalleeIn || spec.attrIn || spec.attrRegex || spec.anyOf
  );
  return hasCallKey;
}

function matchesChainMethodScope(ctx, methodNames, methodClassBases) {
  if (!Array.isArray(methodNames) || methodNames.length === 0) return false;
  const fnName = ctx?.funcName || String(ctx?.func || '').split('.').pop();
  if (!methodNames.includes(fnName)) return false;
  if (Array.isArray(methodClassBases) && methodClassBases.length > 0) {
    const bases = ctx?.classBases || [];
    return bases.some(b => methodClassBases.some(req => b === req || b.endsWith(`.${req}`)));
  }
  return true;
}

function matchesChainContext(spec, ctx) {
  if (!ctx || !spec) return true;
  const loopDepth = Number(ctx.loopDepth || 0);
  if (spec.minLoopDepth != null && loopDepth < spec.minLoopDepth) return false;
  if (spec.maxLoopDepth != null && loopDepth > spec.maxLoopDepth) return false;
  if (spec.inBranch != null && Boolean(ctx.inBranch) !== Boolean(spec.inBranch)) return false;
  if (spec.inAsyncFunc != null && Boolean(ctx.inAsyncFunc) !== Boolean(spec.inAsyncFunc)) return false;
  if (spec.inMethodNames) {
    if (!matchesChainMethodScope(ctx, spec.inMethodNames, spec.inMethodClassBases)) return false;
  }
  if (spec.hotContext) {
    const hc = spec.hotContext;
    const minLoop = hc.minLoopDepth ?? 1;
    const inLoop = loopDepth >= minLoop;
    const inMethod = matchesChainMethodScope(ctx, hc.methodNames, hc.methodClassBases);
    if (!inLoop && !inMethod) return false;
  }
  return true;
}

function tagCallWithRules(callObj, rules, wildcards, callCtx = null) {
  for (const r of rules) {
    if (!r.domain && !r.effect && !r.domainTransition && !r.channelRole && !r.hopKind && r.mutatesArg == null && r.returnsAliasOf == null) continue;
    const m = r.match || {};
    if (m.nodeType && m.nodeType !== 'call' && !(Array.isArray(m.nodeType) && m.nodeType.includes('call'))) {
      continue;
    }
    if (!matchesChainContext(m, callCtx)) continue;
    if (matchesCallSpec(m, callObj, wildcards)) {
      return {
        ruleId: r.id,
        provenance: r.provenance || null,
        domain: r.domain || null,
        effect: r.effect || null,
        domainTransition: r.domainTransition || null,
        channelRole: r.channelRole || null,
        hopKind: r.hopKind || null,
        mutatesArg: r.mutatesArg ?? null,
        returnsAliasOf: r.returnsAliasOf ?? null,
        pathLabel: r.pathLabel || null,
        fixPattern: r.fixPattern || null
      };
    }
  }
  return null;
}

function normalizeChannelName(owner = '') {
  const s = String(owner || '').trim();
  if (!s) return '<channel>';
  // Strip `self.` / `cls.` prefix so `self.work_q` and `work_q` correlate cleanly across methods/helpers
  return s.replace(/^(?:self|cls)\./, '');
}

function transitionEndpoints(dt) {
  if (!dt || !dt.includes('->')) return null;
  const [from, to] = dt.split('->').map(s => s.trim());
  return from && to ? { from, to } : null;
}

/**
 * Evaluate static in-place / fast-route safety for a lineage of steps inside a function.
 * Never claims Python semantic equivalence is statically proven (`requiresEquivalenceGate` is always true).
 */
export function evaluateStaticChainSafety(dataflow, chainNodes, rootVars, boundaryEscapes = new Map()) {
  const varUses = dataflow?.varUses || {};
  const reasons = [];
  let level = 'PASS_LOCAL_ONLY';
  const severityRank = {
    PASS_LOCAL_ONLY: 0,
    WARN_PARAM_ALIAS: 1,
    WARN_OPAQUE_LOOP_BUFFER_REUSE: 2,
    BLOCK_LIVE_OUT_ALIAS: 3,
    BLOCK_SIDE_EFFECT: 4,
    BLOCK_LOOP_SLOT_CLOBBER: 5,
    BLOCK_SHARED_BOUNDARY_ESCAPE: 5
  };
  const escalate = (next) => {
    if ((severityRank[next] ?? 0) > (severityRank[level] ?? 0)) level = next;
  };

  const startLine = chainNodes[0]?.line || 0;
  const endLine = chainNodes[chainNodes.length - 1]?.line || startLine;

  // 0. Check async/thread channel boundary escapes (highest risk: concurrent data race!)
  const involvedVars = new Set(rootVars);
  for (const n of chainNodes) {
    if (n.targetVar) involvedVars.add(n.targetVar);
  }
  // 0B. Check pre-loop buffer reuse / slot-clobber events involving chain variables
  for (const ev of (dataflow?.loopBufferEvents || [])) {
    if (involvedVars.has(ev.varName) || (ev.aliasVar && involvedVars.has(ev.aliasVar))) {
      if (ev.caseKind === 'direct_mutation_escape' || ev.caseKind === 'callee_mutation_escape') {
        escalate('BLOCK_LOOP_SLOT_CLOBBER');
        reasons.push(`Pre-loop buffer \`${ev.varName}\` is mutated inside loop (L${ev.callLine}) and escapes across iterations (L${ev.escapeLine}) — removing a snapshot copy or writing in-place will clobber retained slots.`);
      } else if (ev.caseKind === 'opaque_arg_reuse') {
        escalate('WARN_OPAQUE_LOOP_BUFFER_REUSE');
        reasons.push(`Pre-loop buffer \`${ev.varName}\` is passed to opaque call \`${ev.callee}\` inside loop (L${ev.callLine}) and escapes (L${ev.escapeLine}) — verify with \`--profile-cpu\` before removing copies.`);
      }
    }
  }
  for (const vn of involvedVars) {
    const esc = boundaryEscapes.get(vn);
    if (esc && esc.length > 0) {
      escalate('BLOCK_SHARED_BOUNDARY_ESCAPE');
      reasons.push(`Variable \`${vn}\` crosses async/thread channel (${esc.join('; ')}) — in-place mutation risks concurrent data race without ownership transfer.`);
    }
    const info = varUses[vn];
    for (const al of (info?.aliases || [])) {
      const alEsc = boundaryEscapes.get(al);
      if (alEsc && alEsc.length > 0) {
        escalate('BLOCK_SHARED_BOUNDARY_ESCAPE');
        reasons.push(`Alias \`${al}\` of \`${vn}\` crosses async/thread channel (${alEsc.join('; ')}) — in-place mutation risks data race.`);
      }
    }
  }

  // 1. Check external side-effects in intermediate steps (all except possibly the final write)
  for (let i = 0; i < chainNodes.length - 1; i++) {
    if (chainNodes[i].writesExternal) {
      escalate('BLOCK_SIDE_EFFECT');
      reasons.push(`Intermediate step at line ${chainNodes[i].line} mutates external state (\`${chainNodes[i].code}\`).`);
    }
  }

  // 2. Check bypassed intermediate variables for live-out reads, aliases, or escapes
  const intermediateTargets = new Set();
  for (let i = 0; i < chainNodes.length - 1; i++) {
    const tv = chainNodes[i].targetVar;
    if (tv && tv !== chainNodes[chainNodes.length - 1].targetVar) {
      intermediateTargets.add(tv);
    }
  }

  const checkVarLiveOut = (varName, roleLabel) => {
    const info = varUses[varName];
    if (!info) return;
    const readsAfter = (info.readLines || []).filter(ln => ln > endLine);
    if (readsAfter.length > 0) {
      escalate('BLOCK_LIVE_OUT_ALIAS');
      reasons.push(`${roleLabel} \`${varName}\` is still read after the chain at line(s) ${readsAfter.join(', ')} (in-place / bypass would alter downstream reads).`);
    }
    if (info.escaped) {
      const extEscapes = (info.escapeReasons || []).filter(r => {
        const m = r.match(/line (\d+)/);
        return !m || Number(m[1]) > endLine || roleLabel === 'Intermediate variable';
      });
      if (extEscapes.length > 0) {
        escalate('BLOCK_LIVE_OUT_ALIAS');
        reasons.push(`${roleLabel} \`${varName}\` escapes scope (${extEscapes.join('; ')}).`);
      }
    }
    for (const al of (info.aliases || [])) {
      const alInfo = varUses[al];
      if (!alInfo) continue;
      const alReadsAfter = (alInfo.readLines || []).filter(ln => ln > startLine);
      if (alReadsAfter.length > 0 || alInfo.escaped) {
        escalate('BLOCK_LIVE_OUT_ALIAS');
        reasons.push(`${roleLabel} \`${varName}\` has live alias \`${al}\` (reads at line(s) ${alReadsAfter.join(', ') || 'escaped'}) — in-place mutation would silently corrupt \`${al}\`.`);
      }
    }
  };

  for (const iv of intermediateTargets) {
    checkVarLiveOut(iv, 'Intermediate variable');
  }

  for (const rv of rootVars) {
    const info = varUses[rv];
    if (!info) continue;
    checkVarLiveOut(rv, 'Input variable');
    if (info.isParam) {
      escalate('WARN_PARAM_ALIAS');
      if (level === 'WARN_PARAM_ALIAS') {
        reasons.push(`Input \`${rv}\` is a function parameter (caller may retain a reference; verify input immutability at runtime before using in-place ops).`);
      }
    }
  }

  if (reasons.length === 0) {
    reasons.push('All source and intermediate variables are function-local and dead after this chain (still verify numerical/contract equivalence at runtime).');
  }

  return {
    staticSafety: level,
    safeForInplace: level === 'PASS_LOCAL_ONLY',
    requiresEquivalenceGate: true,
    reasons
  };
}

function classifyLineage(nodes, { crossBoundary = false, channelName = '' } = {}) {
  const transitions = [];
  const domains = [];
  let copyCount = 0;

  for (const n of nodes) {
    const effHop = n.hopKind || resolveHopKind(n.tag, { retentionProtected: n.retentionProtected, dataflowRole: n.dataflowRole });
    if (effHop === 'alloc_copy' && !n.retentionProtected) copyCount++;
    else if (!effHop && n.tag.effect === 'alloc_copy' && !n.retentionProtected) copyCount++;
    if (n.tag.domainTransition) {
      transitions.push(n.tag.domainTransition);
      const ep = transitionEndpoints(n.tag.domainTransition);
      if (ep) {
        if (domains.length === 0 || domains[domains.length - 1] !== ep.from) domains.push(ep.from);
        if (domains[domains.length - 1] !== ep.to) domains.push(ep.to);
      }
    } else if (n.tag.domain) {
      if (domains.length === 0 || domains[domains.length - 1] !== n.tag.domain) {
        domains.push(n.tag.domain);
      }
    }
  }

  let isPingPong = false;
  if (domains.length >= 3) {
    const seen = new Set();
    for (let i = 0; i < domains.length; i++) {
      if (seen.has(domains[i]) && domains[i] !== domains[i - 1]) {
        isPingPong = true;
        break;
      }
      seen.add(domains[i]);
    }
  }
  if (!isPingPong && transitions.length >= 2) {
    const hasH2D = transitions.includes('host->device');
    const hasD2H = transitions.includes('device->host');
    if (hasH2D && hasD2H) isPingPong = true;
  }
  // Cross-boundary serialize -> channel -> deserialize round-trip (same domain `serialized` on both sides)
  if (crossBoundary && !isPingPong) {
    const hasSerBoth = nodes.filter(n => n.tag.domain === 'serialized').length >= 2;
    if (hasSerBoth) isPingPong = true;
  }

  if (isPingPong) {
    return {
      pattern: crossBoundary ? 'CHAIN_CROSS_BOUNDARY_PINGPONG' : 'CHAIN_DOMAIN_PINGPONG',
      domains,
      transitions,
      copyCount,
      explanation: crossBoundary
        ? `Cross-thread/async channel \`${channelName}\` performs a domain/serialization round-trip (${nodes.map(n => n.callee).join(' -> ')}).`
        : `Data lineage crosses domains and bounces back (${domains.join(' -> ') || transitions.join(' -> ')}) across ${nodes.length} operations.`,
      action: crossBoundary
        ? `Pass immutable views or native handles across \`${channelName}\` instead of round-tripping across domains/serialization, and verify with \`verify_equivalence_async\` / \`repeat_runs\`.`
        : 'Keep data in a single execution domain across the chain (eliminate host<->device or serialize<->parse ping-pong) and verify with `mousetrap_probe.verify_equivalence`.'
    };
  }

  if (copyCount >= 2) {
    return {
      pattern: crossBoundary ? 'CHAIN_CROSS_BOUNDARY_COPY' : 'CHAIN_REDUNDANT_COPY',
      domains,
      transitions,
      copyCount,
      explanation: crossBoundary
        ? `Cross-thread/async channel \`${channelName}\` incurs ${copyCount} copies across producer and consumer (${nodes.map(n => n.callee).join(' -> ')}).`
        : `Data lineage performs ${copyCount} consecutive allocation/copy steps (${nodes.map(n => n.callee).join(' -> ')}).`,
      action: crossBoundary
        ? `Transfer buffer ownership cleanly or pass read-only slices across \`${channelName}\` to avoid double-copying, and gate with \`verify_equivalence(..., check_input_immutability=True, repeat_runs=5)\`.`
        : 'Collapse redundant copies into a single materialization, zero-copy view, or safe in-place operation (gated by `verify_equivalence`).'
    };
  }

  if (!crossBoundary && nodes.length >= 3 && domains.length >= 3) {
    return {
      pattern: 'CHAIN_MULTI_HOP_ROUTE',
      domains,
      transitions,
      copyCount,
      explanation: `Multi-hop data pipeline traverses ${domains.length} domains (${domains.join(' -> ')}) in ${nodes.length} steps.`,
      action: 'Evaluate a direct fast-route shortcut skipping intermediate format/layout conversions, gated by runtime equivalence verification.'
    };
  }

  return null;
}

// Strictly Python stdlib snapshot copy primitives; all third-party copy/transfer/observability
// semantics are driven exclusively by external declarative `.lut.json` metadata.
const STDLIB_COPY_ATTRS = new Set(['copy', 'deepcopy', 'tolist']);
const STDLIB_COPY_CALLEES = new Set(['copy.copy', 'copy.deepcopy']);

function isSnapshotCopyCall(callObj, tag) {
  if (tag && (tag.effect === 'alloc_copy' || tag.domainTransition === 'device->host')) return true;
  if (STDLIB_COPY_ATTRS.has(callObj?.attr || '')) return true;
  if (STDLIB_COPY_CALLEES.has(callObj?.resolvedCallee || callObj?.rawCallee || '')) return true;
  return false;
}

function isRetentionSnapshotProtected(df, step) {
  if (!step || (step.dataflowRole !== 'state-retention' && !step.writesRetentionState)) return false;
  const spineSet = new Set(df?.spineVars || []);
  const varUses = df?.varUses || {};
  for (const iv of (step.inputVars || [])) {
    if (spineSet.has(iv)) return true;
    const info = varUses[iv];
    if (!info) continue;
    if (info.isParam) return true;
    if ((step.loopDepth || 0) >= 1 && (info.definedLines || []).length >= 1) return true;
    if ((info.lastReadLine || 0) > (step.line || 0)) return true;
  }
  return false;
}

export function analyzeOpChains({ scanResult, loadedRules = [], sourcePath = null, includeSinks = false }) {
  const functions = Array.isArray(scanResult?.functions) ? scanResult.functions : [];
  const rules = Array.isArray(loadedRules) ? loadedRules : [];
  const wildcards = new Set(scanResult?.wildcardLibs || []);
  const imported = new Set(scanResult?.importedLibs || []);
  const classBases = new Set(scanResult?.classBases || []);

  const chainRules = rules.filter(r => {
    if (!r.domain && !r.effect && !r.domainTransition && !r.channelRole && !r.hopKind && r.mutatesArg == null && r.returnsAliasOf == null) return false;
    const hasLibReq = (r.requireLibs || []).length > 0;
    const hasBaseReq = (r.requireClassBases || []).length > 0;
    if (!hasLibReq && !hasBaseReq) return true;
    if (r.allowIfNoImports && imported.size === 0) return true;
    return (hasLibReq && r.requireLibs.some(l => imported.has(l))) ||
      (hasBaseReq && r.requireClassBases.some(b => classBases.has(b)));
  });

  const baseName = sourcePath ? path.basename(sourcePath) : 'source.py';
  const findings = [];
  const lineagePaths = [];
  const seenChainKey = new Set();
  const seenLineageKey = new Set();
  const pushLineagePath = (entry) => {
    if (!entry) return;
    if (seenLineageKey.has(entry.id)) return;
    seenLineageKey.add(entry.id);
    lineagePaths.push(entry);
  };

  // Pass 0 (LUT-independent): Name-agnostic static loop-buffer reuse & slot-clobber gate
  for (const fn of functions) {
    const df = fn.dataflow;
    const loopEvents = Array.isArray(df?.loopBufferEvents) ? df.loopBufferEvents : [];
    for (const ev of loopEvents) {
      // Check if an external LUT rule marks the escape wrapper as a snapshot copy (e.g. alloc_copy / sink_copy)
      let copiedOnEscape = Boolean(ev.copiedOnEscape);
      if (!copiedOnEscape && ev.escapeCallCallee && chainRules.length > 0) {
        const escTag = tagCallWithRules(
          { rawCallee: ev.escapeCallCallee, resolvedCallee: ev.escapeCallCallee, attr: ev.escapeCallAttr || '' },
          chainRules,
          wildcards
        );
        if (escTag && (escTag.effect === 'alloc_copy' || escTag.hopKind === 'alloc_copy' || escTag.hopKind === 'sink_copy')) {
          copiedOnEscape = true;
        }
      }
      if (copiedOnEscape) continue;

      // Check optional user LUT override (`mutatesArg` + `returnsAliasOf`) for opaque external calls
      let effectiveCaseKind = ev.caseKind;
      let lutMutationRuleId = null;
      if (effectiveCaseKind === 'opaque_arg_reuse' && ev.callee && chainRules.length > 0) {
        const calleeTag = tagCallWithRules(
          { rawCallee: ev.callee, resolvedCallee: ev.callee, attr: ev.callee.includes('.') ? ev.callee.split('.').pop() : '' },
          chainRules,
          wildcards
        );
        if (calleeTag && calleeTag.mutatesArg != null) {
          const argMatches = ev.argIndex == null || calleeTag.mutatesArg === ev.argIndex;
          if (argMatches) {
            effectiveCaseKind = 'callee_mutation_escape';
            lutMutationRuleId = calleeTag.ruleId;
          }
        }
      }

      // Narrow Case 3: skip read-only pre-loop weights/configs unless a concrete buffer-reuse signal
      // holds (self escapes / live-out, copy-guard, mutable buffer constructor, or LUT-tagged buffer allocator)
      if (effectiveCaseKind === 'opaque_arg_reuse' && ev.hasConcreteReuseSignal === false) {
        let isLutBufAlloc = false;
        if (ev.initCallee && chainRules.length > 0) {
          const initTag = tagCallWithRules(
            { rawCallee: ev.initCallee, resolvedCallee: ev.initCallee, attr: ev.initCallee.includes('.') ? ev.initCallee.split('.').pop() : '' },
            chainRules,
            wildcards
          );
          if (initTag && (initTag.effect === 'alloc_copy' || initTag.effect === 'alloc_buffer' || initTag.hopKind === 'alloc_copy' || initTag.hopKind === 'direct_write')) {
            isLutBufAlloc = true;
          }
        }
        if (!isLutBufAlloc) continue;
      }

      const isConfirmedClobber = effectiveCaseKind === 'direct_mutation_escape' || effectiveCaseKind === 'callee_mutation_escape';
      const pattern = isConfirmedClobber ? 'LOOP_SLOT_CLOBBER' : 'OPAQUE_LOOP_BUFFER_REUSE';
      const staticSafety = isConfirmedClobber ? 'BLOCK_LOOP_SLOT_CLOBBER' : 'WARN_OPAQUE_LOOP_BUFFER_REUSE';
      const startLine = Math.min(ev.callLine || ev.loopLine || 0, ev.escapeLine || ev.callLine || 0);
      const endLine = Math.max(ev.callLine || ev.loopLine || 0, ev.escapeLine || ev.callLine || 0);
      const key = `loopbuf::${fn.qualname}::${pattern}::${ev.varName}::${startLine}-${endLine}`;
      if (seenChainKey.has(key)) continue;
      seenChainKey.add(key);

      const argDesc = ev.kwName != null
        ? `keyword \`${ev.kwName}=\``
        : (ev.argIndex != null ? `arg #${ev.argIndex}` : 'argument');
      const aliasNote = ev.aliasVar ? ` (via alias \`${ev.aliasVar}\`)` : '';
      const explanation = effectiveCaseKind === 'direct_mutation_escape'
        ? `Pre-loop non-indexed buffer \`${ev.varName}\` is mutated in-loop at L${ev.callLine} (\`${ev.mutCode || ''}\`) and escapes across iterations at L${ev.escapeLine}${aliasNote} without a snapshot copy or ring-slot index.`
        : effectiveCaseKind === 'callee_mutation_escape'
          ? `Pre-loop non-indexed buffer \`${ev.varName}\` is passed as ${argDesc} to \`${ev.callee}\` at L${ev.callLine} (confirmed to mutate that parameter${lutMutationRuleId ? ` via LUT \`${lutMutationRuleId}\`` : ' via intra-module summary'}) and escapes across iterations at L${ev.escapeLine}${aliasNote}.`
          : `Pre-loop non-indexed variable \`${ev.varName}\` is passed as ${argDesc} to opaque external call \`${ev.callee}\` inside a loop at L${ev.callLine} and escapes across iterations at L${ev.escapeLine}${aliasNote}; runtime verification is required to confirm whether the callee writes into or aliases \`${ev.varName}\`.`;
      const action = isConfirmedClobber
        ? `Keep a snapshot copy on escape (e.g. \`.copy()\`), allocate per-iteration, or index a pre-allocated ring buffer (\`bufs[i % N]\`) so subsequent iterations do not clobber retained slots.`
        : `Run \`--profile-cpu\` to verify whether \`${ev.callee}\` returns an alias of \`${ev.varName}\` (\`ret_ptr == arg_ptr\`) before removing any copy or assuming cross-iteration slot isolation.`;

      findings.push({
        pattern,
        func: fn.qualname,
        target: `${baseName}:${startLine}-${endLine} (${fn.qualname})`,
        startLine,
        endLine,
        dataflowRole: 'compute-spine',
        loopDepth: 1,
        caseKind: effectiveCaseKind,
        varName: ev.varName,
        aliasVar: ev.aliasVar || null,
        callee: ev.callee || null,
        argIndex: ev.argIndex ?? null,
        kwName: ev.kwName ?? null,
        callLine: ev.callLine,
        escapeLine: ev.escapeLine,
        ...(ev.opaqueLoopArgReuse ? { opaqueLoopArgReuse: ev.opaqueLoopArgReuse } : {}),
        steps: [
          {
            line: ev.callLine,
            callee: ev.callee || `${ev.varName}[...]=`,
            ruleId: lutMutationRuleId || `ast.${effectiveCaseKind}`,
            domain: null,
            effect: isConfirmedClobber ? 'inplace_mutate' : 'opaque_call',
            hopKind: isConfirmedClobber ? 'direct_write' : null,
            domainTransition: null
          },
          {
            line: ev.escapeLine,
            callee: ev.escapeKind || 'escape',
            ruleId: 'ast.loop_escape',
            domain: null,
            effect: 'escape',
            hopKind: null,
            domainTransition: null
          }
        ],
        domains: [],
        transitions: [],
        staticSafety,
        safeForInplace: false,
        requiresEquivalenceGate: true,
        safetyReasons: [explanation],
        explanation,
        action
      });
    }
  }

  if (chainRules.length === 0) {
    findings.lineagePaths = lineagePaths;
    return findings;
  }

  // Cross-function channel maps: channelName -> producers[] / consumers[]
  const producersByChannel = new Map();
  const consumersByChannel = new Map();

  for (const fn of functions) {
    const df = fn.dataflow;
    if (!df || !Array.isArray(df.steps) || df.steps.length === 0) continue;

    // Pre-pass: record variables sent across async/thread channels (`channelRole === "send"`)
    const boundaryEscapes = new Map();
    const recordBoundaryEscape = (varName, desc) => {
      if (!varName) return;
      if (!boundaryEscapes.has(varName)) boundaryEscapes.set(varName, []);
      if (!boundaryEscapes.get(varName).includes(desc)) boundaryEscapes.get(varName).push(desc);
    };
    const makeStepCtx = (step) => ({
      func: fn.qualname,
      funcName: fn.name,
      classBases: fn.classBases || [],
      inAsyncFunc: Boolean(fn.isAsync),
      loopDepth: step.loopDepth || 0,
      inBranch: Boolean(step.inBranch || step.guardKind)
    });

    for (const step of df.steps) {
      const stepCtx = makeStepCtx(step);
      for (const c of (step.calls || [])) {
        const tag = tagCallWithRules(c, chainRules, wildcards, stepCtx);
        if (tag && tag.channelRole === 'send') {
          const chName = normalizeChannelName(c.owner || c.resolvedCallee);
          for (const av of (c.argVars || [])) {
            recordBoundaryEscape(av, `sent to \`${chName}\` at line ${step.line}`);
          }
        }
      }
    }

    const lineageByVar = new Map();
    // Track consumer variables that originated from `channelRole === "recv"`
    const recvOriginByVar = new Map();

    for (const step of df.steps) {
      if (!includeSinks && step.dataflowRole === 'observability-guarded') {
        continue;
      }
      if (step.isAliasAssign && step.targetVar && step.inputVars.length === 1) {
        const srcLineage = lineageByVar.get(step.inputVars[0]);
        if (srcLineage) {
          lineageByVar.set(step.targetVar, {
            rootVars: new Set(srcLineage.rootVars),
            nodes: [...srcLineage.nodes]
          });
        }
        const recvOrig = recvOriginByVar.get(step.inputVars[0]);
        if (recvOrig) recvOriginByVar.set(step.targetVar, recvOrig);
        continue;
      }

      const retentionProtected = isRetentionSnapshotProtected(df, step);
      const stepCtx = makeStepCtx(step);
      const stepTaggedNodes = [];
      let hasLutObsSink = false;
      for (const c of (step.calls || [])) {
        const tag = tagCallWithRules(c, chainRules, wildcards, stepCtx);
        if (!tag) continue;
        if (tag.effect === 'observability_sink') {
          hasLutObsSink = true;
          continue;
        }

        if (tag.channelRole === 'send') {
          // If this send step is a protected retention snapshot (`save_q.put(frame.copy())`
          // where `frame` stays live on compute-spine / overwritten in loop), exempt from copy warnings
          if (retentionProtected && stepTaggedNodes.some(n => isSnapshotCopyCall(c, n.tag) || n.tag.effect === 'alloc_copy')) {
            continue;
          }
          const chName = normalizeChannelName(c.owner || c.resolvedCallee);
          let preNodes = [];
          for (const av of (c.argVars || [])) {
            const up = lineageByVar.get(av);
            if (up && up.nodes.length > preNodes.length) preNodes = up.nodes;
          }
          const sendHopKind = resolveHopKind(tag, { retentionProtected, dataflowRole: step.dataflowRole });
          const sendNode = sendHopKind ? [{
            line: step.line,
            callee: c.resolvedCallee || c.rawCallee,
            attr: c.attr,
            targetVar: step.targetVar,
            writesExternal: Boolean(step.writesExternal),
            writesRetentionState: Boolean(step.writesRetentionState),
            dataflowRole: step.dataflowRole || 'compute-spine',
            retentionProtected: false,
            hopKind: sendHopKind,
            loopDepth: step.loopDepth || 0,
            code: step.code,
            tag
          }] : [];
          // Include any tagged calls evaluated inline as arguments on the same step
          const combinedPre = [...preNodes, ...stepTaggedNodes, ...sendNode];
          if (combinedPre.length > 0) {
            if (!producersByChannel.has(chName)) producersByChannel.set(chName, []);
            producersByChannel.get(chName).push({
              func: fn.qualname,
              isAsync: Boolean(fn.isAsync),
              sendLine: step.line,
              channel: chName,
              pathLabel: tag.pathLabel || null,
              sendHopKind,
              retentionProtected,
              nodes: combinedPre
            });
          }
          continue;
        }

        if (tag.channelRole === 'recv') {
          const chName = normalizeChannelName(c.owner || c.resolvedCallee);
          const recvHopKind = resolveHopKind(tag, { retentionProtected, dataflowRole: step.dataflowRole });
          if (step.targetVar) {
            const rec = {
              func: fn.qualname,
              isAsync: Boolean(fn.isAsync),
              recvLine: step.line,
              channel: chName,
              recvHopKind,
              nodes: []
            };
            recvOriginByVar.set(step.targetVar, rec);
            if (!consumersByChannel.has(chName)) consumersByChannel.set(chName, []);
            consumersByChannel.get(chName).push(rec);
          }
          continue;
        }

        const isRetCopy = retentionProtected && isSnapshotCopyCall(c, tag);
        const hopKind = resolveHopKind(tag, {
          retentionProtected: isRetCopy,
          dataflowRole: step.dataflowRole || 'compute-spine'
        });
        stepTaggedNodes.push({
          line: step.line,
          callee: c.resolvedCallee || c.rawCallee,
          attr: c.attr,
          targetVar: step.targetVar,
          writesExternal: Boolean(step.writesExternal),
          writesRetentionState: Boolean(step.writesRetentionState),
          dataflowRole: step.dataflowRole || 'compute-spine',
          retentionProtected: isRetCopy || hopKind === 'sink_copy',
          hopKind,
          loopDepth: step.loopDepth || 0,
          code: step.code,
          tag
        });
      }

      if (!includeSinks && hasLutObsSink && stepTaggedNodes.length === 0) {
        continue;
      }

      // Propagate recvOrigin downstream into consumer steps
      let stepRecvOrigin = null;
      for (const iv of (step.inputVars || [])) {
        if (recvOriginByVar.has(iv)) {
          stepRecvOrigin = recvOriginByVar.get(iv);
          break;
        }
      }
      if (stepRecvOrigin) {
        if (stepTaggedNodes.length > 0) {
          stepRecvOrigin.nodes.push(...stepTaggedNodes);
        }
        if (step.targetVar) recvOriginByVar.set(step.targetVar, stepRecvOrigin);
      }

      let bestUpstream = null;
      for (const iv of (step.inputVars || [])) {
        const up = lineageByVar.get(iv);
        if (up && (!bestUpstream || up.nodes.length > bestUpstream.nodes.length)) {
          bestUpstream = up;
        }
      }

      if (stepTaggedNodes.length === 0) {
        if (bestUpstream && step.targetVar) {
          lineageByVar.set(step.targetVar, {
            rootVars: new Set(bestUpstream.rootVars),
            nodes: [...bestUpstream.nodes]
          });
        }
        continue;
      }

      const rootVars = bestUpstream
        ? new Set(bestUpstream.rootVars)
        : new Set((step.inputVars || []).filter(v => df.varUses && df.varUses[v]));
      const combinedNodes = bestUpstream
        ? [...bestUpstream.nodes, ...stepTaggedNodes]
        : [...stepTaggedNodes];

      if (step.targetVar) {
        lineageByVar.set(step.targetVar, { rootVars, nodes: combinedNodes });
      }

      // Emit typed end-to-end lineage path whenever a lineage accumulates >= 2 typed hops
      // (or terminates in a sink_copy / retention step)
      const typedCombined = combinedNodes.filter(n => n.hopKind);
      if (typedCombined.length >= 2) {
        const lStart = typedCombined[0].line;
        const lEnd = typedCombined[typedCombined.length - 1].line;
        // Replace any shorter prefix lineage with the same func+startLine so we keep the full end-to-end chain
        const prefixIdx = lineagePaths.findIndex(lp =>
          !lp.channel && lp.func === fn.qualname && lp.startLine === lStart && lp.endLine <= lEnd && lp.hops.length < typedCombined.length
        );
        const lpEntry = buildLineagePathEntry({
          id: `fn::${fn.qualname}::${lStart}-${lEnd}`,
          func: fn.qualname,
          target: `${baseName}:${lStart}-${lEnd} (${fn.qualname})`,
          startLine: lStart,
          endLine: lEnd,
          hops: typedCombined.map(n => ({
            line: n.line,
            callee: n.callee,
            ruleId: n.tag.ruleId,
            hopKind: n.hopKind,
            protected: Boolean(n.retentionProtected || n.hopKind === 'sink_copy')
          }))
        });
        if (lpEntry) {
          if (prefixIdx >= 0) {
            seenLineageKey.delete(lineagePaths[prefixIdx].id);
            lineagePaths.splice(prefixIdx, 1);
          }
          pushLineagePath(lpEntry);
        }
      }

      if (combinedNodes.length >= 2) {
        const cls = classifyLineage(combinedNodes);
        const endsInProtectedRetention = retentionProtected &&
          stepTaggedNodes.some(n => n.retentionProtected);
        const isRetentionExemptPattern = cls && (
          cls.pattern === 'CHAIN_REDUNDANT_COPY' ||
          cls.pattern === 'CHAIN_CROSS_BOUNDARY_COPY' ||
          cls.pattern === 'CHAIN_DOMAIN_PINGPONG'
        );
        if (cls && !(endsInProtectedRetention && isRetentionExemptPattern)) {
          const startLine = combinedNodes[0].line;
          const endLine = combinedNodes[combinedNodes.length - 1].line;
          const key = `${fn.qualname}::${cls.pattern}::${startLine}-${endLine}`;
          if (!seenChainKey.has(key)) {
            seenChainKey.add(key);
            const safety = evaluateStaticChainSafety(df, combinedNodes, [...rootVars], boundaryEscapes);
            findings.push({
              pattern: cls.pattern,
              func: fn.qualname,
              target: `${baseName}:${startLine}-${endLine} (${fn.qualname})`,
              startLine,
              endLine,
              dataflowRole: step.dataflowRole || 'compute-spine',
              loopDepth: Math.max(...combinedNodes.map(n => n.loopDepth || 0)),
              steps: combinedNodes.map(n => ({
                line: n.line,
                callee: n.callee,
                ruleId: n.tag.ruleId,
                domain: n.tag.domain,
                effect: n.tag.effect,
                hopKind: n.hopKind || null,
                domainTransition: n.tag.domainTransition,
                ...(n.retentionProtected ? { retentionSafety: 'RETENTION_SNAPSHOT_PROTECTED' } : {})
              })),
              domains: cls.domains,
              transitions: cls.transitions,
              staticSafety: endsInProtectedRetention ? 'RETENTION_SNAPSHOT_PROTECTED' : safety.staticSafety,
              safeForInplace: endsInProtectedRetention ? false : safety.safeForInplace,
              requiresEquivalenceGate: safety.requiresEquivalenceGate,
              safetyReasons: safety.reasons,
              explanation: cls.explanation,
              action: cls.action
            });
          }
        }
      }
    }
  }

  // Cross-function & path-level Producer -> Channel -> Consumer analysis
  for (const [chName, producers] of producersByChannel.entries()) {
    const consumers = consumersByChannel.get(chName) || [];
    for (const prod of producers) {
      // Path-level (not transport-level) emission: each distinct producer callsite/overload
      // on `chName` emits its own typed lineage edge even if no consumer exists in this file
      if (consumers.length === 0) {
        const prodTyped = prod.nodes.filter(n => n.hopKind);
        if (prodTyped.length > 0) {
          const sLine = prodTyped[0].line || prod.sendLine;
          const eLine = prodTyped[prodTyped.length - 1].line || prod.sendLine;
          pushLineagePath(buildLineagePathEntry({
            id: `chan::${chName}::${prod.func}:L${prod.sendLine}`,
            func: prod.func,
            target: `${baseName}:${sLine}${eLine !== sLine ? `-${eLine}` : ''} (${prod.func} -[${chName}]->)`,
            channel: chName,
            pathLabel: prod.pathLabel || null,
            startLine: sLine,
            endLine: eLine,
            hops: prodTyped.map(n => ({
              line: n.line,
              callee: n.callee,
              ruleId: n.tag.ruleId,
              hopKind: n.hopKind,
              protected: Boolean(n.retentionProtected || n.hopKind === 'sink_copy')
            }))
          }));
        }
        continue;
      }
      for (const cons of consumers) {
        const combined = [...prod.nodes, ...cons.nodes];
        const typedCross = combined.filter(n => n.hopKind);
        if (typedCross.length > 0) {
          const sLine = typedCross[0].line || prod.sendLine;
          const eLine = typedCross[typedCross.length - 1].line || cons.recvLine;
          pushLineagePath(buildLineagePathEntry({
            id: `cross::${chName}::${prod.func}:L${prod.sendLine}->${cons.func}:L${cons.recvLine}`,
            func: `${prod.func} -> ${cons.func}`,
            target: `${baseName}:${prod.sendLine}->${cons.recvLine} (${prod.func} -[${chName}]-> ${cons.func})`,
            channel: chName,
            pathLabel: prod.pathLabel || null,
            startLine: sLine,
            endLine: eLine,
            hops: typedCross.map(n => ({
              line: n.line,
              callee: n.callee,
              ruleId: n.tag.ruleId,
              hopKind: n.hopKind,
              protected: Boolean(n.retentionProtected || n.hopKind === 'sink_copy')
            }))
          }));
        }
        if (cons.nodes.length === 0) continue;
        const cls = classifyLineage(combined, { crossBoundary: true, channelName: chName });
        if (!cls) continue;
        if (prod.retentionProtected && cls.pattern === 'CHAIN_CROSS_BOUNDARY_COPY') continue;
        const key = `cross::${chName}::${prod.func}:${prod.sendLine}->${cons.func}:${cons.recvLine}::${cls.pattern}`;
        if (seenChainKey.has(key)) continue;
        seenChainKey.add(key);
        findings.push({
          pattern: cls.pattern,
          channel: chName,
          func: `${prod.func} -> ${cons.func}`,
          target: `${baseName}:${prod.sendLine}->${cons.recvLine} (${prod.func} -[${chName}]-> ${cons.func})`,
          startLine: prod.nodes[0]?.line || prod.sendLine,
          endLine: cons.nodes[cons.nodes.length - 1]?.line || cons.recvLine,
          loopDepth: Math.max(...combined.map(n => n.loopDepth || 0)),
          steps: combined.map(n => ({
            line: n.line,
            callee: n.callee,
            ruleId: n.tag.ruleId,
            domain: n.tag.domain,
            effect: n.tag.effect,
            hopKind: n.hopKind || null,
            domainTransition: n.tag.domainTransition
          })),
          domains: cls.domains,
          transitions: cls.transitions,
          staticSafety: 'BLOCK_SHARED_BOUNDARY_ESCAPE',
          safeForInplace: false,
          requiresEquivalenceGate: true,
          safetyReasons: [
            `Data crosses async/thread channel \`${chName}\` from \`${prod.func}\` (L${prod.sendLine}) to \`${cons.func}\` (L${cons.recvLine}); shared mutable buffers risk data races unless ownership is transferred and verified with \`verify_equivalence_async\` / \`repeat_runs\`.`
          ],
          explanation: cls.explanation,
          action: cls.action
        });
      }
    }
  }

  findings.lineagePaths = lineagePaths;
  return findings;
}
