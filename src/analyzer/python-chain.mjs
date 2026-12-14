/**
 * mousetrap · Library-Agnostic Python Op-Chain Fast-Route & Static In-place Safety Analyzer
 *
 * Uses ONLY:
 *   1. Pure AST Def-Use chains + variable alias/liveness/escape facts (`py_ast_scan.py`)
 *   2. Project-supplied declarative LUT metadata (`domain`, `effect`, `domainTransition`)
 *
 * Detects 3 universal fast-route chain patterns:
 *   - CHAIN_DOMAIN_PINGPONG : Data bounces between domains (e.g. A -> B -> A, or host->device -> device->host)
 *   - CHAIN_REDUNDANT_COPY  : >=2 alloc_copy materializations along the same variable lineage
 *   - CHAIN_MULTI_HOP_ROUTE : >=3 domain/copy/sync hops along one lineage (shortcut candidate)
 *
 * Performs Static In-place / Fast-Route Safety Pre-Check (rejects provably unsafe rewrites):
 *   - BLOCK_SIDE_EFFECT     : Intermediate step writes external state (`self.*`, subscript, global)
 *   - BLOCK_LIVE_OUT_ALIAS  : Source or bypassed intermediate variable (or its alias) is read later or escapes
 *   - WARN_PARAM_ALIAS      : Root input is a function parameter (caller may retain a live reference)
 *   - PASS_LOCAL_ONLY       : Strictly local, dead after chain (still requires runtime Equivalence Gate)
 */
import path from 'node:path';

function tagCallWithRules(callObj, rules, wildcards) {
  for (const r of rules) {
    if (!r.domain && !r.effect && !r.domainTransition) continue;
    const m = r.match || {};
    if (m.nodeType && m.nodeType !== 'call' && !(Array.isArray(m.nodeType) && m.nodeType.includes('call'))) {
      continue;
    }
    const matchesCallSpec = (spec) => {
      if (Array.isArray(spec.resolvedCalleeIn) && !spec.resolvedCalleeIn.includes(callObj.resolvedCallee)) return false;
      if (spec.resolvedCalleeRegex && !new RegExp(spec.resolvedCalleeRegex).test(callObj.resolvedCallee || '')) return false;
      if (Array.isArray(spec.rawCalleeIn) && !spec.rawCalleeIn.includes(callObj.rawCallee)) return false;
      if (spec.wildcardCalleeIn) {
        const { lib, names } = spec.wildcardCalleeIn;
        if (!wildcards.has(lib) || !Array.isArray(names) || !names.includes(callObj.rawCallee)) return false;
      }
      if (Array.isArray(spec.attrIn) && !spec.attrIn.includes(callObj.attr)) return false;
      if (spec.attrRegex && !new RegExp(spec.attrRegex).test(callObj.attr || '')) return false;
      if (Array.isArray(spec.anyOf) && spec.anyOf.length > 0) {
        if (!spec.anyOf.some(sub => matchesCallSpec(sub))) return false;
      }
      const hasCallKey = Boolean(
        spec.resolvedCalleeIn || spec.resolvedCalleeRegex || spec.rawCalleeIn ||
        spec.wildcardCalleeIn || spec.attrIn || spec.attrRegex || spec.anyOf
      );
      return hasCallKey;
    };
    if (matchesCallSpec(m)) {
      return {
        ruleId: r.id,
        domain: r.domain || null,
        effect: r.effect || null,
        domainTransition: r.domainTransition || null,
        fixPattern: r.fixPattern || null
      };
    }
  }
  return null;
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
export function evaluateStaticChainSafety(dataflow, chainNodes, rootVars) {
  const varUses = dataflow?.varUses || {};
  const reasons = [];
  let level = 'PASS_LOCAL_ONLY';

  const startLine = chainNodes[0]?.line || 0;
  const endLine = chainNodes[chainNodes.length - 1]?.line || startLine;

  // 1. Check external side-effects in intermediate steps (all except possibly the final write)
  for (let i = 0; i < chainNodes.length - 1; i++) {
    if (chainNodes[i].writesExternal) {
      level = 'BLOCK_SIDE_EFFECT';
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
      if (level !== 'BLOCK_SIDE_EFFECT') level = 'BLOCK_LIVE_OUT_ALIAS';
      reasons.push(`${roleLabel} \`${varName}\` is still read after the chain at line(s) ${readsAfter.join(', ')} (in-place / bypass would alter downstream reads).`);
    }
    if (info.escaped) {
      const extEscapes = (info.escapeReasons || []).filter(r => {
        const m = r.match(/line (\d+)/);
        return !m || Number(m[1]) > endLine || roleLabel === 'Intermediate variable';
      });
      if (extEscapes.length > 0) {
        if (level !== 'BLOCK_SIDE_EFFECT') level = 'BLOCK_LIVE_OUT_ALIAS';
        reasons.push(`${roleLabel} \`${varName}\` escapes scope (${extEscapes.join('; ')}).`);
      }
    }
    for (const al of (info.aliases || [])) {
      const alInfo = varUses[al];
      if (!alInfo) continue;
      const alReadsAfter = (alInfo.readLines || []).filter(ln => ln > startLine);
      if (alReadsAfter.length > 0 || alInfo.escaped) {
        if (level !== 'BLOCK_SIDE_EFFECT') level = 'BLOCK_LIVE_OUT_ALIAS';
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
    if (info.isParam && level === 'PASS_LOCAL_ONLY') {
      level = 'WARN_PARAM_ALIAS';
      reasons.push(`Input \`${rv}\` is a function parameter (caller may retain a reference; verify input immutability at runtime before using in-place ops).`);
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

function classifyLineage(nodes) {
  // Collect ordered sequence of domain states and transitions
  const transitions = [];
  const domains = [];
  let copyCount = 0;

  for (const n of nodes) {
    if (n.tag.effect === 'alloc_copy') copyCount++;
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

  // 1. Domain Ping-Pong: domain revisits an earlier domain after leaving it (A -> B -> A)
  //    or explicit transition reverses (host->device followed by device->host or vice versa)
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

  if (isPingPong) {
    return {
      pattern: 'CHAIN_DOMAIN_PINGPONG',
      domains,
      transitions,
      copyCount,
      explanation: `Data lineage crosses domains and bounces back (${domains.join(' -> ') || transitions.join(' -> ')}) across ${nodes.length} operations.`,
      action: 'Keep data in a single execution domain across the chain (eliminate host<->device or serialize<->parse ping-pong) and verify with `mousetrap_probe.verify_equivalence`.'
    };
  }

  // 2. Redundant Copy Chain: >=2 alloc_copy steps on same lineage
  if (copyCount >= 2) {
    return {
      pattern: 'CHAIN_REDUNDANT_COPY',
      domains,
      transitions,
      copyCount,
      explanation: `Data lineage performs ${copyCount} consecutive allocation/copy steps (${nodes.map(n => n.callee).join(' -> ')}).`,
      action: 'Collapse redundant copies into a single materialization, zero-copy view, or safe in-place operation (gated by `verify_equivalence`).'
    };
  }

  // 3. Multi-hop route (>=3 tagged hops with >=2 domain shifts)
  if (nodes.length >= 3 && domains.length >= 3) {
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

export function analyzeOpChains({ scanResult, loadedRules = [], sourcePath = null }) {
  const functions = Array.isArray(scanResult?.functions) ? scanResult.functions : [];
  const rules = Array.isArray(loadedRules) ? loadedRules : [];
  const wildcards = new Set(scanResult?.wildcardLibs || []);
  const imported = new Set(scanResult?.importedLibs || []);
  const classBases = new Set(scanResult?.classBases || []);

  // Filter rules to those passing file gates AND having chain metadata
  const chainRules = rules.filter(r => {
    if (!r.domain && !r.effect && !r.domainTransition) return false;
    const hasLibReq = (r.requireLibs || []).length > 0;
    const hasBaseReq = (r.requireClassBases || []).length > 0;
    if (!hasLibReq && !hasBaseReq) return true;
    if (r.allowIfNoImports && imported.size === 0) return true;
    return (hasLibReq && r.requireLibs.some(l => imported.has(l))) ||
      (hasBaseReq && r.requireClassBases.some(b => classBases.has(b)));
  });

  if (chainRules.length === 0) return [];

  const baseName = sourcePath ? path.basename(sourcePath) : 'source.py';
  const findings = [];
  const seenChainKey = new Set();

  for (const fn of functions) {
    const df = fn.dataflow;
    if (!df || !Array.isArray(df.steps) || df.steps.length === 0) continue;

    // Map variable name -> current active lineage { rootVars: Set<string>, nodes: [] }
    const lineageByVar = new Map();

    for (const step of df.steps) {
      // Handle bare alias assignment `y = x`: propagate lineage
      if (step.isAliasAssign && step.targetVar && step.inputVars.length === 1) {
        const srcLineage = lineageByVar.get(step.inputVars[0]);
        if (srcLineage) {
          lineageByVar.set(step.targetVar, {
            rootVars: new Set(srcLineage.rootVars),
            nodes: [...srcLineage.nodes]
          });
        }
        continue;
      }

      // Collect tagged calls executed in this step (inner-to-outer order)
      const stepTaggedNodes = [];
      for (const c of (step.calls || [])) {
        const tag = tagCallWithRules(c, chainRules, wildcards);
        if (!tag) continue;
        stepTaggedNodes.push({
          line: step.line,
          callee: c.resolvedCallee || c.rawCallee,
          attr: c.attr,
          targetVar: step.targetVar,
          writesExternal: Boolean(step.writesExternal),
          loopDepth: step.loopDepth || 0,
          code: step.code,
          tag
        });
      }

      // Find any upstream lineage feeding into this step's inputVars
      let bestUpstream = null;
      for (const iv of (step.inputVars || [])) {
        const up = lineageByVar.get(iv);
        if (up && (!bestUpstream || up.nodes.length > bestUpstream.nodes.length)) {
          bestUpstream = up;
        }
      }

      if (stepTaggedNodes.length === 0) {
        // Untapped intermediate transform on a tracked variable: preserve lineage through targetVar if single-input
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

      if (combinedNodes.length >= 2) {
        const cls = classifyLineage(combinedNodes);
        if (cls) {
          const startLine = combinedNodes[0].line;
          const endLine = combinedNodes[combinedNodes.length - 1].line;
          const key = `${fn.qualname}::${cls.pattern}::${startLine}`;
          if (!seenChainKey.has(key)) {
            seenChainKey.add(key);
            const safety = evaluateStaticChainSafety(df, combinedNodes, [...rootVars]);
            findings.push({
              pattern: cls.pattern,
              func: fn.qualname,
              target: `${baseName}:${startLine}-${endLine} (${fn.qualname})`,
              startLine,
              endLine,
              loopDepth: Math.max(...combinedNodes.map(n => n.loopDepth || 0)),
              steps: combinedNodes.map(n => ({
                line: n.line,
                callee: n.callee,
                ruleId: n.tag.ruleId,
                domain: n.tag.domain,
                effect: n.tag.effect,
                domainTransition: n.tag.domainTransition
              })),
              domains: cls.domains,
              transitions: cls.transitions,
              staticSafety: safety.staticSafety,
              safeForInplace: safety.safeForInplace,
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

  return findings;
}
