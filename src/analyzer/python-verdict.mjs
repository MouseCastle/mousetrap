/**
 * mousetrap · Python Bottleneck Verdict Engine (IR v0.3)
 * Enforces the core ordering invariant:
 *   1. Profiler Critical Path FIRST (wall share >= 5%, GPU busy/idle gap, corr-linked CUDA runtime)
 *   2. Python AST Context + 6-Trait Mechanical LUT SECOND (explains WHY + concrete 1-line fix)
 *   3. Static-only (`--static`) emits `static-heuristic` + explicit `uncertainty` (never claims confirmed hotness)
 *
 * Verdicts:
 *   - PY_NON_CRITICAL_COLD       (<5% wall time — Wasted-Effort Guard: do NOT optimize even if LUT matched)
 *   - PY_IMPLICIT_GPU_SYNC       (.item()/.cpu()/nonzero/mask causing cudaStreamSynchronize bubble)
 *   - PY_LAUNCH_OVERHEAD         (CPU dispatch > GPU kernel time / tiny kernel flood)
 *   - PY_PAGEABLE_OR_HIDDEN_COPY (pageable H2D, blocking .to('cuda'), redundant aten::copy_/.contiguous())
 *   - PY_GRAPH_BREAK             (torch.compile graph break in forward())
 *   - PY_DYNAMIC_RECOMPILE       (torch.compile dynamic shape recompile thrash)
 *   - PY_CPU_STARVATION          (high GPU idle gap while Python host CPU/IO/GIL holds critical path)
 *   - PY_INTERPRETER_LOOP_BOUND  (pure-Python row/element loop dominating CPU time)
 *   - PY_NATIVE_KERNEL_HANDOFF   (>=80% time in native GPU/C++ kernel — hand off to .cu/.ptx/ncu analysis)
 */
import fs from 'node:fs';
import path from 'node:path';
import { normalizePyFilePath } from '../adapters/python/kineto.mjs';
import { analyzeOpChains, formatLineageSummary } from './python-chain.mjs';

const HOT_SHARE_THRESHOLD_PCT = 5.0;

const SCHEMA_STATUS_RANK = { ok: 0, partial: 1, mismatch: 2 };

export function mergeSchemaHealth(list = []) {
  const valid = list.filter(x => x && typeof x === 'object' && x.status);
  if (valid.length === 0) return null;
  if (valid.length === 1) return valid[0];
  let worst = 'ok';
  for (const h of valid) {
    if ((SCHEMA_STATUS_RANK[h.status] ?? 0) > (SCHEMA_STATUS_RANK[worst] ?? 0)) {
      worst = h.status;
    }
  }
  return {
    status: worst,
    profiler: [...new Set(valid.map(h => h.profiler).filter(Boolean))].join('+'),
    matchedFields: [...new Set(valid.flatMap(h => h.matchedFields || []))],
    missingCoreFields: [...new Set(valid.flatMap(h => h.missingCoreFields || []))],
    warnings: [...new Set(valid.flatMap(h => h.warnings || []))]
  };
}

function isPosixAbs(p) {
  return p.startsWith('/');
}

function isWinAbs(p) {
  return /^[a-z]:\//i.test(p);
}

const GENERIC_ROOT_DIRS = new Set([
  'home', 'users', 'tmp', 'temp', 'var', 'opt', 'srv', 'mnt', 'media',
  'workspace', 'workspaces', 'work', 'a', 'runner', 'private', 'volumes'
]);

function splitNormalizedDir(normPath) {
  const dir = path.posix.dirname(normPath);
  if (isWinAbs(normPath)) {
    const root = normPath.slice(0, 2);
    const rest = dir.slice(2).replace(/^\/+/, '');
    return { root, segments: rest ? rest.split('/').filter(Boolean) : [] };
  }
  if (isPosixAbs(normPath)) {
    const rest = dir.replace(/^\/+/, '');
    return { root: '/', segments: rest ? rest.split('/').filter(Boolean) : [] };
  }
  return { root: '', segments: dir === '.' ? [] : dir.split('/').filter(Boolean) };
}

function isExternalPyPackagePath(normPath) {
  return /(?:^|\/)(?:site-packages|dist-packages|lib\/python\d|python\d+\/lib)(?:\/|$)/i.test(normPath);
}

function sameSourceFile(locFile, locBase, targetPath) {
  if (!targetPath) return true;
  const normTarget = normalizePyFilePath(targetPath).toLowerCase();
  const normLoc = normalizePyFilePath(locFile).toLowerCase();
  const targetBase = path.posix.basename(normTarget);
  if (!normLoc) {
    return Boolean(locBase && String(locBase).toLowerCase() === targetBase);
  }
  if (normLoc === normTarget) return true;
  const locFileBase = path.posix.basename(normLoc);
  if (locFileBase !== targetBase) return false;
  // Never alias a site-packages / stdlib file to a user target file (or vice versa)
  if (isExternalPyPackagePath(normLoc) !== isExternalPyPackagePath(normTarget)) return false;

  // Relative path suffix match (e.g. `examples/app.py` vs `/repo/examples/app.py`) or bare basename
  if (normTarget.endsWith(`/${normLoc}`) || normLoc.endsWith(`/${normTarget}`)) return true;
  if (!normLoc.includes('/')) return true;

  // Same-OS absolute paths: distinguish same-workspace distinct files from relocated offline traces
  if ((isPosixAbs(normTarget) && isPosixAbs(normLoc)) || (isWinAbs(normTarget) && isWinAbs(normLoc))) {
    const targetDir = path.posix.dirname(normTarget);
    const locDir = path.posix.dirname(normLoc);
    // Strict ancestor/descendant (e.g. `<tmp>/filters.py` vs `<tmp>/other_pkg/filters.py`) -> distinct file
    if (locDir.startsWith(`${targetDir}/`) || targetDir.startsWith(`${locDir}/`)) return false;

    // If locFile actually exists locally at a different path from targetPath, it is provably another file
    if (locFile && fs.existsSync(locFile) && fs.existsSync(targetPath)) {
      if (path.resolve(locFile).toLowerCase() !== path.resolve(targetPath).toLowerCase()) return false;
    }

    const tParts = splitNormalizedDir(normTarget);
    const lParts = splitNormalizedDir(normLoc);
    const tParent = tParts.segments[tParts.segments.length - 1] || '';
    const lParent = lParts.segments[lParts.segments.length - 1] || '';

    // Same root + shared non-generic project/workspace prefix with differing parent dirs -> distinct sibling package
    if (tParts.root === lParts.root && tParent !== lParent) {
      let commonLen = 0;
      while (
        commonLen < tParts.segments.length &&
        commonLen < lParts.segments.length &&
        tParts.segments[commonLen] === lParts.segments[commonLen]
      ) {
        commonLen++;
      }
      if (commonLen > 0) {
        const deepestCommon = tParts.segments[commonLen - 1];
        const isJustUserHome = commonLen === 2 && (tParts.segments[0] === 'home' || tParts.segments[0] === 'users');
        if (!GENERIC_ROOT_DIRS.has(deepestCommon) && !isJustUserHome) {
          return false;
        }
      }
    }
    // Relocated offline trace from another directory/machine/drive (e.g. `D:\work\etl_job.py` vs `D:\a\mousetrap\...\etl_job.py`)
    return true;
  }

  // Cross-OS offline trace fixture (e.g. Windows trace replayed on Linux or vice versa)
  if ((isPosixAbs(normTarget) && isWinAbs(normLoc)) || (isWinAbs(normTarget) && isPosixAbs(normLoc))) {
    return true;
  }
  return false;
}

function traitToVerdict(trait) {
  switch (trait) {
    case 'IMPLICIT_GPU_SYNC': return 'PY_IMPLICIT_GPU_SYNC';
    case 'HIDDEN_COPY_LAYOUT': return 'PY_PAGEABLE_OR_HIDDEN_COPY';
    case 'LOOP_ALLOC_DISPATCH': return 'PY_LAUNCH_OVERHEAD';
    case 'GRAPH_BREAK_BLOCKER': return 'PY_GRAPH_BREAK';
    case 'PY_ROW_LOOP': return 'PY_INTERPRETER_LOOP_BOUND';
    case 'SERIAL_HOST_IO_GIL': return 'PY_CPU_STARVATION';
    default: return 'PY_HOT_FUNCTION';
  }
}

function classifyHotLocation(loc, traceSummary, matchedLut) {
  const wallUs = traceSummary.traceWallUs || 1;
  const syncSharePct = +((loc.syncUs / wallUs) * 100).toFixed(1);
  const launchSharePct = +((loc.launchUs / wallUs) * 100).toFixed(1);
  const memcpySharePct = +((loc.memcpyUs / wallUs) * 100).toFixed(1);
  const pageableSharePct = +((loc.pageableMemcpyUs / wallUs) * 100).toFixed(1);
  const copySharePct = +((loc.atenCopyUs / wallUs) * 100).toFixed(1);
  const gpuSharePct = +((loc.gpuKernelUs / wallUs) * 100).toFixed(1);

  const lutHint = matchedLut[0] || null;

  // 1. Implicit or explicit GPU sync stall
  if (
    syncSharePct >= 15 ||
    (loc.syncCalls > 0 && loc.gpuKernelUs > 0 && loc.syncUs > loc.gpuKernelUs * 0.45) ||
    (loc.syncCalls > 0 && lutHint?.trait === 'IMPLICIT_GPU_SYNC')
  ) {
    return {
      verdict: 'PY_IMPLICIT_GPU_SYNC',
      causeConfirmed: true,
      evidence: `cuda*Synchronize spent ${loc.syncUs} us (${syncSharePct}% of trace, ${loc.syncCalls} calls)` +
        (lutHint ? ` matching LUT \`${lutHint.ruleId}\` (\`${lutHint.callee}\`)` : ' (confirmed via Kineto corr/stack even without LUT match)'),
      action: lutHint?.fixPattern || 'Remove implicit host-device synchronization (`.item()`, `.cpu()`, `nonzero()`, mask indexing) from the hot loop.'
    };
  }

  // 2. Tiny-kernel CPU launch overhead bound
  if (
    (loc.launchCount >= 5 && loc.avgKernelUs != null && loc.avgKernelUs < 25 && launchSharePct >= 10) ||
    (loc.gpuKernelUs > 0 && loc.launchUs > loc.gpuKernelUs * 0.5 && loc.launchUs >= 20)
  ) {
    return {
      verdict: 'PY_LAUNCH_OVERHEAD',
      causeConfirmed: true,
      evidence: `CPU launch dispatch ${loc.launchUs} us (${loc.launchCount} launches) vs GPU kernel ${loc.gpuKernelUs} us (avg ${loc.avgKernelUs ?? '?'} us/kernel)` +
        (lutHint ? ` + LUT \`${lutHint.ruleId}\`` : ''),
      action: lutHint?.fixPattern || 'Fuse tiny ops with `torch.compile`, capture steady-state step in a CUDA Graph, or hoist loop allocations.'
    };
  }

  // 3A. Tensor Core misaligned GEMM shape/stride or align1/align2 fallback kernel
  if (Array.isArray(loc.misalignedGemmOps) && loc.misalignedGemmOps.length > 0) {
    const mg = loc.misalignedGemmOps[0];
    return {
      verdict: 'PY_TENSORCORE_MISALIGNED_SHAPE',
      causeConfirmed: true,
      evidence: `Hot op \`${mg.op}\` (${loc.wallSharePct}% wall) triggered Tensor Core alignment degradation: ${mg.reason}.`,
      action: 'Pad K/N dimensions or leading stride to a multiple of 8/16 elements (16B alignment) so cuBLAS/CUTLASS uses aligned Tensor Core MMA kernels instead of align1/align2 fallbacks.'
    };
  }

  // 3B. Non-contiguous runtime view (`Input Strides` innerStride > 1) or paired hidden aten::contiguous copy
  if (Array.isArray(loc.nonContiguousOps) && loc.nonContiguousOps.length > 0) {
    const nc = loc.nonContiguousOps[0];
    const hiddenNote = (loc.hiddenCopyOps && loc.hiddenCopyOps.length > 0)
      ? ` + hidden materialization copy \`${loc.hiddenCopyOps[0].op}\` (${loc.atenCopyUs} us)`
      : '';
    return {
      verdict: 'PY_RUNTIME_NON_CONTIGUOUS_VIEW',
      causeConfirmed: true,
      evidence: `Hot op \`${nc.op}\` (${loc.wallSharePct}% wall) received non-contiguous input dims=[${nc.dims.join(', ')}] strides=[${nc.strides.join(', ')}] (innerStride=${nc.innerStride})${hiddenNote}.`,
      action: 'Fuse transpose into GEMM (`transpose_b`) or `permute` at the producer boundary, or materialize `.contiguous()` once outside the hot loop.'
    };
  }

  // 3. Pageable H2D / hidden copy / layout copy
  const isContiguousRule = Boolean(lutHint && /contiguous/i.test(`${lutHint.ruleId || ''} ${lutHint.callee || ''}`));
  if (
    pageableSharePct >= 8 ||
    memcpySharePct >= 18 ||
    copySharePct >= 15 ||
    (lutHint?.trait === 'HIDDEN_COPY_LAYOUT' && (copySharePct >= 5 || memcpySharePct >= 5 || pageableSharePct >= 5))
  ) {
    return {
      verdict: 'PY_PAGEABLE_OR_HIDDEN_COPY',
      causeConfirmed: true,
      evidence: `Transfer/copy overhead: memcpy ${loc.memcpyUs} us (pageable ${loc.pageableMemcpyUs} us, H2D ${loc.h2dUs} us, D2H ${loc.d2hUs} us), aten copy ${loc.atenCopyUs} us` +
        (lutHint ? ` + LUT \`${lutHint.ruleId}\`` : ''),
      action: lutHint?.fixPattern || 'Use pinned host memory + `.to(device, non_blocking=True)` and eliminate redundant `.contiguous()` / `.clone()` copies.'
    };
  }

  // 4. Native GPU kernel handoff (>=80% of wall or dominant GPU execution with low Python overhead)
  if (
    gpuSharePct >= 55 &&
    syncSharePct < 10 &&
    launchSharePct < 15 &&
    traceSummary.gpuUtilizationPct >= 75
  ) {
    const topK = loc.topKernels?.[0]?.name || 'top CUDA kernel';
    return {
      verdict: 'PY_NATIVE_KERNEL_HANDOFF',
      causeConfirmed: true,
      evidence: `GPU kernels account for ${loc.gpuKernelUs} us (${gpuSharePct}% of trace, overall GPU util ${traceSummary.gpuUtilizationPct}%) with low Python sync/launch overhead (top kernel: \`${topK}\`).`,
      action: `Tuning Python code will yield ~0% gain; hand off \`${topK}\` to \`mousetrap analyze <.cu|.ptx|ncu.csv>\` for kernel-level optimization.`
    };
  }

  // 5. Pure Python row loop (requires LUT PY_ROW_LOOP) vs GPU CPU starvation
  if (lutHint?.trait === 'PY_ROW_LOOP') {
    return {
      verdict: 'PY_INTERPRETER_LOOP_BOUND',
      causeConfirmed: true,
      evidence: `Python frame spent ${loc.pyWallUs} us (${loc.wallSharePct}% of trace) matching LUT \`${lutHint.ruleId}\`.`,
      action: lutHint.fixPattern || 'Vectorize inner Python loop into array/tensor ops or move hot loop to native code.'
    };
  }

  if (traceSummary.gpuBusyUs > 0 && traceSummary.gpuUtilizationPct < 60 && loc.pyWallUs > loc.gpuKernelUs * 1.2) {
    return {
      verdict: 'PY_CPU_STARVATION',
      causeConfirmed: true,
      evidence: `GPU idle gap is ${traceSummary.gpuIdleGapUs} us (GPU util ${traceSummary.gpuUtilizationPct}%) while Python host frame spent ${loc.pyWallUs} us (${loc.wallSharePct}% of trace)` +
        (lutHint ? ` + LUT \`${lutHint.ruleId}\`` : ''),
      action: lutHint?.fixPattern || 'GPU is starved by host Python CPU/IO work; offload preprocessing to async DataLoader workers or vectorize host code before tuning GPU kernels.'
    };
  }

  const hasObservedGpu = (traceSummary.gpuBusyUs || 0) > 0 || (traceSummary.totalSyncUs || 0) > 0 || (loc.gpuKernelUs || 0) > 0 || (loc.syncCalls || 0) > 0;

  if (lutHint) {
    if (lutHint.trait === 'IMPLICIT_GPU_SYNC' && !hasObservedGpu) {
      return {
        verdict: 'PY_HOT_FUNCTION',
        causeConfirmed: false,
        evidence: `Hot frame (${loc.wallSharePct}% of trace) matched \`${lutHint.ruleId}\`, but Kineto observed 0 GPU work and 0 CUDA sync calls (CPU-only execution); refusing false PY_IMPLICIT_GPU_SYNC.`,
        action: 'Workload ran on CPU only (no GPU sync observed); capture line-level CPU profile (`scalene --json` or `py-spy --native`) to identify the actual CPU bottleneck.'
      };
    }
    if (isContiguousRule && copySharePct < 5 && memcpySharePct < 5) {
      return {
        verdict: 'PY_HOT_FUNCTION',
        causeConfirmed: false,
        evidence: `Hot frame (${loc.wallSharePct}% of trace) matched \`${lutHint.ruleId}\`, but measured copy share is negligible (${copySharePct}% aten copy / ${memcpySharePct}% memcpy — likely no-op contiguous input); refusing false PY_PAGEABLE_OR_HIDDEN_COPY.`,
        action: 'Verify input contiguity and profile actual hot ops (`scalene --json` or Kineto op breakdown) before editing `.contiguous()`.'
      };
    }
    return {
      verdict: traitToVerdict(lutHint.trait),
      causeConfirmed: true,
      evidence: `Hot frame (${loc.wallSharePct}% of trace, ${loc.pyWallUs} us) matched LUT \`${lutHint.ruleId}\` (\`${lutHint.callee}\`).`,
      action: lutHint.fixPattern
    };
  }

  if (traceSummary.gpuBusyUs > 0 && traceSummary.gpuUtilizationPct >= 75) {
    return {
      verdict: 'PY_NATIVE_KERNEL_HANDOFF',
      causeConfirmed: true,
      evidence: `Hot frame spent ${loc.pyWallUs} us (${loc.wallSharePct}% of trace; GPU util ${traceSummary.gpuUtilizationPct}%, GPU kernel ${loc.gpuKernelUs} us).`,
      action: 'Inspect underlying native GPU kernels via `mousetrap analyze <.cu|.ptx|ncu.csv>`.'
    };
  }

  return {
    verdict: 'PY_HOT_FUNCTION',
    causeConfirmed: false,
    evidence: `Hot frame spent ${loc.pyWallUs} us (${loc.wallSharePct}% of trace; native CPU ops ${loc.cpuOpUs} us, GPU kernel ${loc.gpuKernelUs} us) without a confirmed Python-loop or LUT root cause.`,
    action: 'Location is confirmed hot, but root cause is unresolved; capture line-level Python vs native C time with `scalene --json` or `py-spy record --format speedscope --native` before editing.'
  };
}

export function diagnosePython({
  sourcePath = null,
  scanResult = null,
  lutResult = null,
  kineto = null,
  dynamo = null,
  cpuProf = null,
  probeRuns = null,
  includeSinks = false
}) {
  const rawCandidates = lutResult?.candidates || [];
  const loadedRules = lutResult?.loadedRules || [];
  const lutFiles = lutResult?.loadedFiles || [];
  const lutRuleCount = lutResult?.ruleCount ?? 0;
  const opChains = scanResult ? analyzeOpChains({ scanResult, loadedRules, sourcePath, includeSinks }) : [];
  const lineagePaths = Array.isArray(opChains?.lineagePaths) ? [...opChains.lineagePaths] : [];
  const uncertainty = [];

  // Drive observability-sync and snapshot-copy classification exclusively via declarative LUT
  // metadata (`effect`, `trait`, `domainTransition`) + Python stdlib (`copy.copy`, `copy.deepcopy`,
  // `.copy()`, `.tolist()`) — ZERO hardcoded third-party identifiers in core JS.
  const STDLIB_COPY_CALLEE_RE = /^(?:copy\.(?:copy|deepcopy)|.*\.copy|.*\.tolist)$/;
  const obsSyncFindings = [];
  const obsSyncLines = new Set();
  const guardedSiteLines = new Set();
  const retentionSiteLines = new Set();

  for (const s of (scanResult?.sites || [])) {
    if (s.dataflowRole === 'observability-guarded') guardedSiteLines.add(s.line);
    if (s.dataflowRole === 'state-retention') retentionSiteLines.add(s.line);
  }

  let suppressedSinksCount = 0;
  let retentionProtectedCount = 0;
  const candidates = [];
  for (const c of rawCandidates) {
    // External LUT rules tagged `effect: "observability_sink"` are suppressed unless `--include-sinks`
    if (c.effect === 'observability_sink') {
      if (!includeSinks) {
        suppressedSinksCount++;
        continue;
      }
    }

    if (!includeSinks && c.dataflowRole === 'observability-guarded') {
      suppressedSinksCount++;
      continue;
    }

    // Unguarded sync call (declared by external LUT `trait === 'IMPLICIT_GPU_SYNC'` / `effect === 'sync'`)
    // executed inside an observability/logging argument -> separate as PY_UNGUARDED_OBSERVABILITY_SYNC
    if (
      c.inObservabilityArg &&
      !c.guardKind &&
      (c.trait === 'IMPLICIT_GPU_SYNC' || c.effect === 'sync')
    ) {
      if (!obsSyncLines.has(c.line)) {
        obsSyncLines.add(c.line);
        const baseName = sourcePath ? path.basename(sourcePath) : 'source.py';
        obsSyncFindings.push({
          ruleId: c.ruleId || 'py.unguarded_observability_sync',
          trait: 'IMPLICIT_GPU_SYNC',
          verdict: 'PY_UNGUARDED_OBSERVABILITY_SYNC',
          severity: 'medium',
          confidence: 'static-heuristic',
          dataflowRole: 'observability-unguarded',
          target: `${baseName}:${c.line} (${c.func})`,
          file: sourcePath,
          line: c.line,
          func: c.func,
          loopDepth: c.loopDepth || 0,
          inForward: Boolean(c.inForward),
          callee: c.callee,
          code: c.code,
          wallSharePct: null,
          wastedEffort: false,
          evidence: `Unguarded sync call \`${c.callee}\` (LUT \`${c.ruleId}\`) executes inside an observability/logging argument (\`${c.code}\`) even when log level is disabled.`,
          action: 'Gate with `if logger.isEnabledFor(logging.DEBUG):` or periodic sampling (`if step % N == 0:`) so disabled logging does not stall execution.'
        });
      }
      continue;
    }

    const isSnapshotCopyOrD2h = Boolean(
      c.domainTransition === 'device->host' ||
      c.effect === 'alloc_copy' ||
      STDLIB_COPY_CALLEE_RE.test(c.callee || '')
    );
    if (c.dataflowRole === 'state-retention' && isSnapshotCopyOrD2h) {
      retentionProtectedCount++;
      if (!includeSinks) {
        suppressedSinksCount++;
        continue;
      }
    }

    // DEF-B3-03: AST parameter-mutation & live-out safety gate for standalone defensive/snapshot copy rules
    const isStandaloneCopy = Boolean(
      c.trait !== 'LOOP_ALLOC_DISPATCH' &&
      (
        /\.(?:clone|copy|deepcopy)$/.test(c.callee || '') ||
        /^(?:copy\.copy|copy\.deepcopy)$/.test(c.callee || '') ||
        (c.effect === 'alloc_copy' && /clone|copy/i.test(`${c.ruleId || ''} ${c.callee || ''}`))
      ) &&
      c.domainTransition !== 'host->device' &&
      c.domainTransition !== 'device->host'
    );
    if (isStandaloneCopy && Array.isArray(scanResult?.functions)) {
      const fnObj = scanResult.functions.find(f => f.qualname === c.func) ||
        scanResult.functions.find(f => f.startLine <= c.line && c.line <= f.endLine);
      const df = fnObj?.dataflow;
      const step = df?.steps?.find(s => s.line === c.line);
      if (df && step) {
        const STDLIB_MUTATORS = new Set(['append', 'extend', 'insert', 'pop', 'clear', 'sort', 'reverse', 'update', 'setdefault', 'remove']);
        const isInPlaceMutCall = (call) => {
          const a = String(call?.attr || '');
          return (a.length > 1 && a.endsWith('_') && !a.startsWith('__')) || STDLIB_MUTATORS.has(a);
        };
        const isVarMutatedAfter = (vn, afterLine, stepLoopDepth = 0) => {
          if (!vn) return false;
          const escVn = vn.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
          const augAssignRe = new RegExp(`^\\s*${escVn}\\s*(?:\\+=|-=|\\*=|\\/=|\\/\\/=|%=|&=|\\|=|\\^=|<<=|>>=|@=)`);
          const subWriteRe = new RegExp(`\\b${escVn}\\s*\\[`);
          for (const s of (df.steps || [])) {
            // Inside a loop (stepLoopDepth >= 1), an earlier loop-body mutation executes on the next iteration!
            const reachableAfter = s.line > afterLine || (stepLoopDepth >= 1 && (s.loopDepth || 0) >= 1 && s.line !== afterLine);
            if (!reachableAfter) continue;
            if ((s.calls || []).some(call => (call.owner === vn || (call.owner && call.owner.startsWith(`${vn}.`))) && isInPlaceMutCall(call))) return true;
            if (s.writesExternal && subWriteRe.test(s.code || '')) return true;
            if (s.targetVar === vn && augAssignRe.test(s.code || '')) return true;
          }
          return false;
        };
        const varUses = df.varUses || {};
        const targetVar = step.targetVar;
        const inputVars = Array.isArray(step.inputVars) ? step.inputVars : [];
        const stepLoopDepth = Number(step.loopDepth || c.loopDepth || 0);
        let blockReason = null;

        // Case 1: Target is mutated in-place later while source is a function parameter, read later, or escapes
        if (targetVar && isVarMutatedAfter(targetVar, c.line, stepLoopDepth)) {
          for (const iv of inputVars) {
            const ivInfo = varUses[iv];
            if (!ivInfo) continue;
            const liveAfter = (ivInfo.readLines || []).some(ln => ln > c.line);
            if (ivInfo.isParam || liveAfter || ivInfo.escaped) {
              blockReason = `Defensive copy \`${targetVar} = ${c.callee}()\` at L${c.line} protects ${ivInfo.isParam ? `caller input parameter \`${iv}\`` : `live variable \`${iv}\``} from subsequent in-place mutation on \`${targetVar}\`; removing it risks INPUT_MUTATION_VIOLATION / semantic drift.`;
              break;
            }
          }
        }
        // Case 2: Source (parameter OR local var) is mutated in-place later (or on next loop iter / AugAssign)
        // while snapshot target is read later or escapes (returned, stored on self, appended)
        if (!blockReason && targetVar) {
          const tvInfo = varUses[targetVar];
          const tvLiveOrEscapes = Boolean(tvInfo && (tvInfo.escaped || (tvInfo.readLines || []).some(ln => ln > c.line)));
          if (tvLiveOrEscapes) {
            for (const iv of inputVars) {
              if (isVarMutatedAfter(iv, c.line, stepLoopDepth)) {
                blockReason = `Live-out snapshot copy \`${targetVar} = ${c.callee}()\` at L${c.line} preserves pre-mutation state of \`${iv}\` before later in-place mutation; removing it would corrupt \`${targetVar}\`.`;
                break;
              }
            }
          }
        }
        // Case 3: Escaping copy of a caller parameter (returned, stored on self, appended) —
        // removing it breaks caller-to-output aliasing isolation unless interprocedural non-aliasing/immutability is proven
        if (!blockReason && targetVar) {
          const tvInfo = varUses[targetVar];
          if (tvInfo?.escaped) {
            for (const iv of inputVars) {
              const ivInfo = varUses[iv];
              if (ivInfo?.isParam) {
                blockReason = `Escaping defensive copy \`${targetVar} = ${c.callee}()\` at L${c.line} isolates caller parameter \`${iv}\` from aliasing with escaping output \`${targetVar}\`; removing it breaks aliasing isolation unless interprocedural non-aliasing/immutability is proven.`;
                break;
              }
            }
          }
        }

        if (blockReason) {
          const baseName = sourcePath ? path.basename(sourcePath) : 'source.py';
          opChains.push({
            pattern: 'DEFENSIVE_COPY_PROTECTED',
            func: c.func,
            target: `${baseName}:L${c.line} (${c.func})`,
            startLine: c.line,
            endLine: c.line,
            steps: [{ line: c.line, callee: c.callee || c.ruleId || 'copy', ruleId: c.ruleId || null }],
            domains: c.domain ? [c.domain] : [],
            dataflowRole: 'state-retention',
            staticSafety: 'BLOCK_DEFENSIVE_COPY',
            safeForInplace: false,
            requiresEquivalenceGate: true,
            ruleId: c.ruleId,
            ...(c.provenance ? { provenance: c.provenance } : {}),
            safetyReasons: [blockReason],
            explanation: blockReason,
            action: 'Do NOT remove this defensive/snapshot copy; preserve input immutability and live-out snapshot semantics.'
          });
          retentionProtectedCount++;
          continue;
        }
      }
    }

    candidates.push(c);
  }

  if (scanResult?.parser === 'js-fallback') {
    uncertainty.push('Python interpreter was not found on PATH; used lightweight JS fallback scanner (pass --python <path> for full Python AST precision).');
  }
  if (sourcePath && lutRuleCount === 0) {
    uncertainty.push('No project LUT file loaded (checked `--lut` and `.mousetrap.lut.json`). Core engine has zero hardcoded library rules; run `node src/cli.mjs init-lut` (see `docs/LUT_GUIDE.md`) to configure project-specific rules.');
  }
  if (cpuProf?.profiler === 'cprofile') {
    uncertainty.push('Stdlib `cProfile` adds deterministic per-call overhead on tight pure-Python loops; use `--scalene` or `--pyspy` for low-overhead production sampling.');
    if (cpuProf.summary?.sniffLayoutsEnabled === false) {
      uncertainty.push('Runtime layout/pointer-alias sniffing was disabled (`sniff_layouts=False`); non-contiguous views, return aliases, and runtime slot clobbers were not observed.');
    }
    if (cpuProf.summary?.importDiluted) {
      const impPct = Math.max(Number(cpuProf.summary.importBootstrapSharePct || 0), Number(cpuProf.summary.importBootstrapCumPct || 0));
      uncertainty.push(`Import/module bootstrap accounted for ${impPct}% of profiled wall time (self ${cpuProf.summary.importBootstrapSharePct}% / inclusive ${cpuProf.summary.importBootstrapCumPct ?? cpuProf.summary.importBootstrapSharePct}%); steady-state shares were normalized excluding import bootstrap frames — increase benchmark iterations or warm up imports before profiling.`);
    }
  }

  const hasProbeRuns = Array.isArray(probeRuns) && probeRuns.length > 0;
  const hasProfiler = Boolean(kineto || dynamo || cpuProf || hasProbeRuns);

  // Case 1: Static-only scan (no profiler attached) -> static-heuristic only, NEVER claim confirmed hotness
  if (!hasProfiler) {
    uncertainty.push('Static Python AST + LUT scan only: actual wall-time share and GPU idle gaps are unmeasured. Attach `--kineto <trace.json>`, `--dynamo-log <log>`, or `--scalene/--pyspy <prof.json>` (or run with `mousetrap_probe.py`) to confirm hot paths and filter <5% cold lines.');
    const STATIC_SEV_RANK = { high: 3, medium: 2, low: 1 };
    const staticFindings = [
      ...candidates.map(c => ({
        ...c,
        verdict: traitToVerdict(c.trait),
        confidence: 'static-heuristic',
        causeConfirmed: false,
        wallSharePct: null,
        wastedEffort: false,
        evidence: `${c.explanation} (loopDepth=${c.loopDepth}, inForward=${c.inForward})`,
        action: c.fixPattern
      })),
      ...obsSyncFindings
    ].sort((a, b) => {
      const sevDiff = (STATIC_SEV_RANK[b.severity] || 0) - (STATIC_SEV_RANK[a.severity] || 0);
      if (sevDiff !== 0) return sevDiff;
      const hotA = ((a.loopDepth || 0) > 0 || a.inForward) ? 1 : 0;
      const hotB = ((b.loopDepth || 0) > 0 || b.inForward) ? 1 : 0;
      if (hotB !== hotA) return hotB - hotA;
      const depthDiff = (b.loopDepth || 0) - (a.loopDepth || 0);
      if (depthDiff !== 0) return depthDiff;
      return (a.line || 0) - (b.line || 0);
    });

    const hasObsSyncOnly = staticFindings.length > 0 && staticFindings.every(f => f.verdict === 'PY_UNGUARDED_OBSERVABILITY_SYNC') && opChains.length === 0;
    const staticVerdict = hasObsSyncOnly
      ? 'PY_UNGUARDED_OBSERVABILITY_SYNC'
      : ((staticFindings.length > 0 || opChains.length > 0) ? 'PY_STATIC_CANDIDATES' : 'PY_STATIC_CLEAN');

    return {
      ok: true,
      confidence: 'static-heuristic',
      verdict: staticVerdict,
      action: hasObsSyncOnly
        ? obsSyncFindings[0].action
        : ((staticFindings.length > 0 || opChains.length > 0)
          ? 'Confirm which static candidates / fast-route op chains sit on the critical path (>=5% wall time) using a profiler before editing, and gate rewrites with `verify_equivalence`.'
          : 'No static LUT anti-patterns detected; attach a runtime profiler (`--profile-cpu`, `--kineto`, `--scalene`, `--pyspy`, or `--dynamo-log`) to measure actual hot functions.'),
      summary: {
        parser: scanResult?.parser || 'none',
        pythonVersion: scanResult?.pythonVersion || null,
        importedLibs: scanResult?.importedLibs || [],
        functionCount: scanResult?.functions?.length || 0,
        lutFiles,
        lutRuleCount,
        staticCandidateCount: staticFindings.length,
        opChainCount: opChains.length,
        lineagePathCount: lineagePaths.length,
        suppressedSinksCount,
        retentionProtectedCount,
        confirmedHotCount: 0,
        coldGuardedCount: 0
      },
      priorities: staticFindings,
      opChains,
      lineagePaths,
      wastedEffortWarnings: [],
      uncertainty
    };
  }

  // Case 2: Profiler-first fusion (Kineto / Dynamo / Scalene / py-spy -> AST + LUT explanation)
  const matchedCandidateKeys = new Set();
  const priorities = [];
  const wastedEffortWarnings = [];
  const fnSpans = scanResult?.functions || [];
  const profilersUsed = [];

  const matchAstFunction = (loc) => {
    if (!fnSpans.length) return null;
    if (sourcePath && loc?.file && !sameSourceFile(loc.file, loc.basename, sourcePath)) {
      return null;
    }
    const line = Number(loc?.line || 0);
    const func = String(loc?.func || '').trim();
    if (line > 0) {
      const containing = fnSpans.filter(f => line >= f.startLine && line <= f.endLine);
      if (containing.length > 0) {
        const exactQual = containing.find(f => f.qualname === func);
        if (exactQual) return exactQual;
        const leafMatches = containing.filter(f => f.name === func || f.qualname.endsWith(`.${func}`));
        if (leafMatches.length === 1) return leafMatches[0];
        if (leafMatches.length > 1) {
          return leafMatches.sort((a, b) => (a.endLine - a.startLine) - (b.endLine - b.startLine))[0];
        }
        // Only fall back to innermost containing span when profiler emitted anonymous line marker `<line>`
        if (!func || func === '<line>') {
          return containing.sort((a, b) => (a.endLine - a.startLine) - (b.endLine - b.startLine))[0];
        }
        return null;
      }
    }
    if (!func || func === '<line>' || func === '<module>') return null;
    const exactQual = fnSpans.filter(f => f.qualname === func);
    if (exactQual.length === 1) return exactQual[0];
    const leafOnly = fnSpans.filter(f => f.name === func || f.qualname.endsWith(`.${func}`));
    if (leafOnly.length === 1) return leafOnly[0];
    return null;
  };

  const findLoopEvidence = (matchedFn, loc, profilerName, cpuSummary = null) => {
    const empty = { hasAnyLoop: false, hasConfirmedHotLoop: false, hasColdGuardedOnly: false, loopKind: null };
    if (!matchedFn || !Array.isArray(scanResult?.sites)) return empty;
    const loopTypes = new Set(['for_loop', 'while_loop', 'comprehension']);
    const fnLoops = scanResult.sites.filter(s =>
      loopTypes.has(s.nodeType) &&
      s.func === matchedFn.qualname &&
      s.line >= matchedFn.startLine &&
      s.line <= matchedFn.endLine
    );
    if (fnLoops.length === 0) return empty;
    const unguardedLoops = fnLoops.filter(s => !s.guardKind && !s.inBranch);
    const line = Number(loc?.line || 0);
    const pyPct = Number(loc?.pythonPct || 0);
    const natPct = Number(loc?.nativePct || 0);
    const selfPct = loc?.selfPct != null ? Number(loc.selfPct) : pyPct;
    const incPct = loc?.inclusivePct != null ? Number(loc.inclusivePct) : Number(loc?.wallSharePct || 0);

    // Line-level profiler (Scalene): hot line must fall inside a loop/comprehension span AND spend Python CPU time
    if (profilerName === 'scalene') {
      const hitLoop = fnLoops.find(s => line >= s.line && line <= (s.endLine || s.line));
      const confirmed = Boolean(hitLoop && pyPct >= HOT_SHARE_THRESHOLD_PCT && pyPct > natPct);
      return {
        hasAnyLoop: true,
        hasConfirmedHotLoop: confirmed,
        hasColdGuardedOnly: unguardedLoops.length === 0,
        loopKind: hitLoop?.nodeType || unguardedLoops[0]?.nodeType || fnLoops[0].nodeType
      };
    }

    // Function/stack profiler (cProfile / py-spy):
    // Require substantial Python SELF time (not inclusive time delegated to callees or native C ops),
    // OR high-fanout micro-dispatch inside an unguarded Python loop (e.g. 63k pixel iterations calling
    // a tiny <20 us/call dispatcher 190k times where Python share dominates >=45% and selfPct >= 10%).
    const selfDominatesOwnFrame = selfPct >= 15 && (incPct <= 0 || selfPct >= incPct * 0.35);
    const pyShareOfCpu = Number(cpuSummary?.pythonShareOfCpuPct || 0);
    const natShareOfCpu = Number(cpuSummary?.nativeShareOfCpuPct || 0);
    const maxMicroCalls = Number(cpuSummary?.maxMicroDispatchCalls || 0);
    const highFanoutPyLoop = Boolean(
      unguardedLoops.length > 0 &&
      pyShareOfCpu >= 45 &&
      natShareOfCpu < 75 &&
      selfPct >= 10 &&
      maxMicroCalls >= 1000
    );
    const hasSpecificInnerLine = line > matchedFn.startLine && line <= matchedFn.endLine;
    if (hasSpecificInnerLine) {
      const hitLoop = unguardedLoops.find(s => line >= s.line && line <= (s.endLine || s.line)) ||
        fnLoops.find(s => line >= s.line && line <= (s.endLine || s.line));
      return {
        hasAnyLoop: true,
        hasConfirmedHotLoop: Boolean(hitLoop && ((selfDominatesOwnFrame && pyPct >= natPct) || highFanoutPyLoop)),
        hasColdGuardedOnly: unguardedLoops.length === 0,
        loopKind: hitLoop?.nodeType || fnLoops[0].nodeType
      };
    }

    const confirmed = Boolean(
      unguardedLoops.length > 0 && (
        (selfDominatesOwnFrame && selfPct >= (Number(loc?.nativePct || 0) * 0.5)) ||
        highFanoutPyLoop
      )
    );
    return {
      hasAnyLoop: true,
      hasConfirmedHotLoop: confirmed,
      hasColdGuardedOnly: unguardedLoops.length === 0,
      loopKind: unguardedLoops[0]?.nodeType || fnLoops[0].nodeType
    };
  };

  const findLutForLocation = (line, func, events = [], siblingExactLines = null, locFile = null, locBase = null) => {
    if (sourcePath && locFile && !sameSourceFile(locFile, locBase, sourcePath)) {
      return [];
    }
    const exact = candidates.filter(c => c.line === line);
    if (exact.length > 0) return exact;
    const fn = matchAstFunction({ file: locFile, basename: locBase, line, func });
    if (!fn) return [];
    let inFn = candidates.filter(c => c.line >= fn.startLine && c.line <= fn.endLine);
    // Avoid duplicating a specific child line's LUT hit onto unrelated sibling lines in the same function
    if (siblingExactLines && siblingExactLines.size > 0) {
      inFn = inFn.filter(c => !siblingExactLines.has(c.line));
    }
    // Never attribute enclosing inner-loop wall time onto a 1-shot pre-loop alloc_copy line
    const fnHasInnerLoop = Array.isArray(scanResult?.sites) && scanResult.sites.some(s =>
      (s.nodeType === 'for_loop' || s.nodeType === 'while_loop' || s.nodeType === 'comprehension') &&
      s.func === fn.qualname &&
      s.line >= fn.startLine && s.line <= fn.endLine
    );
    if (fnHasInnerLoop && line === fn.startLine) {
      inFn = inFn.filter(c => !((c.loopDepth || 0) === 0 && c.effect === 'alloc_copy'));
    }
    if (events.length > 0) {
      const evSet = new Set(events);
      const evMatched = inFn.filter(c => (c.confirmedBy || []).some(k => [...evSet].some(ev => ev.includes(k))));
      if (evMatched.length > 0) return evMatched;
    }
    return inFn;
  };

  // 2A. Kineto GPU + Python timeline
  if (kineto) {
    profilersUsed.push('kineto');
    const s = kineto.summary;
    const relevantLocs = sourcePath
      ? kineto.hotLocations.filter(loc => sameSourceFile(loc.file, loc.basename, sourcePath))
      : kineto.hotLocations;
    const locsToJudge = relevantLocs.length > 0 ? relevantLocs : kineto.hotLocations;
    const kinetoExactLines = new Set(
      locsToJudge.filter(l => candidates.some(c => c.line === l.line)).map(l => l.line)
    );

    for (const loc of locsToJudge) {
      const matchedLut = findLutForLocation(loc.line, loc.func, loc.events || [], kinetoExactLines, loc.file, loc.basename);
      for (const c of matchedLut) matchedCandidateKeys.add(`${c.ruleId}::${c.line}`);

      const isHot = loc.wallSharePct >= HOT_SHARE_THRESHOLD_PCT ||
        (s.traceWallUs > 0 && ((loc.syncUs + loc.launchUs + loc.pageableMemcpyUs) / s.traceWallUs) * 100 >= HOT_SHARE_THRESHOLD_PCT);

      if (!isHot) {
        if (matchedLut.length > 0) {
          wastedEffortWarnings.push({
            verdict: 'PY_NON_CRITICAL_COLD',
            target: `${loc.basename}:${loc.line} (${loc.func})`,
            line: loc.line,
            wallSharePct: loc.wallSharePct,
            ruleId: matchedLut[0].ruleId,
            reason: `Matched LUT \`${matchedLut[0].ruleId}\`, but Kineto measured only ${loc.wallSharePct}% of wall time (<${HOT_SHARE_THRESHOLD_PCT}% threshold) — do NOT waste effort optimizing this cold site.`
          });
        }
        continue;
      }

      if (!includeSinks && guardedSiteLines.has(loc.line)) {
        suppressedSinksCount++;
        continue;
      }

      // State-retention transfers (`frames.append(gpu_frame.cpu())`): never recommend deleting
      // the snapshot copy; only flag if synchronous pageable D2H exceeds >= 15% of wall time.
      if (retentionSiteLines.has(loc.line)) {
        const wallUs = s.traceWallUs || 1;
        const d2hPct = +(((loc.pageableMemcpyUs || loc.d2hUs || 0) / wallUs) * 100).toFixed(1);
        if (d2hPct < 15) {
          suppressedSinksCount++;
          continue;
        }
        priorities.push({
          verdict: 'PY_PAGEABLE_OR_HIDDEN_COPY',
          causeConfirmed: true,
          confidence: 'profiler-confirmed',
          source: 'kineto',
          dataflowRole: 'state-retention',
          retentionSafety: 'RETENTION_SNAPSHOT_PROTECTED',
          target: `${loc.basename}:${loc.line} (${loc.func})`,
          file: loc.file,
          line: loc.line,
          frameLine: loc.line,
          func: loc.func,
          wallSharePct: loc.wallSharePct,
          pyWallUs: loc.pyWallUs,
          d2hUs: loc.d2hUs,
          pageableMemcpyUs: loc.pageableMemcpyUs,
          evidence: `State-retention D2H snapshot transfer spent ${d2hPct}% of wall time (${loc.pageableMemcpyUs || loc.d2hUs} us) on \`${loc.basename}:${loc.line}\`.`,
          action: 'Preserve the snapshot copy (do NOT delete `.clone()`/`.cpu()`); stage into pre-allocated pinned host ring slots via `.to("cpu", non_blocking=True)` on a dedicated stream.'
        });
        continue;
      }

      // Unguarded observability sync site confirmed on hot Kineto timeline
      if (obsSyncLines.has(loc.line)) {
        const obs = obsSyncFindings.find(f => f.line === loc.line);
        priorities.push({
          ...obs,
          causeConfirmed: true,
          confidence: 'profiler-confirmed',
          source: 'kineto',
          wallSharePct: loc.wallSharePct,
          syncUs: loc.syncUs
        });
        continue;
      }

      const diag = classifyHotLocation(loc, s, matchedLut);
      const lutFirst = matchedLut[0] || null;
      priorities.push({
        verdict: diag.verdict,
        causeConfirmed: diag.causeConfirmed !== false,
        confidence: 'profiler-confirmed',
        source: 'kineto',
        dataflowRole: lutFirst?.dataflowRole || 'compute-spine',
        target: `${loc.basename}:${lutFirst ? lutFirst.line : loc.line} (${loc.func})`,
        file: loc.file,
        line: lutFirst ? lutFirst.line : loc.line,
        frameLine: loc.line,
        func: loc.func,
        wallSharePct: loc.wallSharePct,
        pyWallUs: loc.pyWallUs,
        syncUs: loc.syncUs,
        launchUs: loc.launchUs,
        gpuKernelUs: loc.gpuKernelUs,
        memcpyUs: loc.memcpyUs,
        pageableMemcpyUs: loc.pageableMemcpyUs,
        ruleId: lutFirst?.ruleId || null,
        ...(lutFirst?.provenance ? { provenance: lutFirst.provenance } : {}),
        trait: lutFirst?.trait || null,
        code: lutFirst?.code || null,
        topKernels: loc.topKernels || [],
        evidence: diag.evidence,
        action: diag.action
      });
    }

    if (Array.isArray(kineto.launchGeometryFindings) && kineto.launchGeometryFindings.length > 0) {
      for (const lg of kineto.launchGeometryFindings) {
        priorities.push({
          verdict: lg.verdict,
          confidence: 'profiler-confirmed',
          source: 'kineto',
          target: lg.line > 0 ? `${lg.basename}:${lg.line} (${lg.kernelName})` : lg.kernelName,
          file: lg.file,
          line: lg.line || 0,
          func: lg.func,
          kernelName: lg.kernelName,
          wallSharePct: lg.gpuSharePct,
          gpuKernelUs: lg.totalUs,
          launchGeometry: lg.launchGeometry,
          evidence: lg.evidence,
          action: lg.action
        });
      }
    }

    if (kineto.hotLocations.length === 0 && (!kineto.launchGeometryFindings || kineto.launchGeometryFindings.length === 0)) {
      uncertainty.push('Kineto trace contained no `python_function` stack frames; re-capture with `torch.profiler.profile(..., with_stack=True)` to pinpoint exact Python `file:line` sites.');
    }
  }

  // 2B. torch._dynamo graph-break & recompile compiler profiler
  if (dynamo) {
    profilersUsed.push('dynamo');
    const relevantBreaks = sourcePath
      ? dynamo.breaks.filter(b => sameSourceFile(b.file, b.basename, sourcePath))
      : dynamo.breaks;
    const breaksToJudge = relevantBreaks.length > 0 ? relevantBreaks : dynamo.breaks;

    for (const b of breaksToJudge) {
      const matchedLut = findLutForLocation(b.line, b.func, ['graph_break']);
      for (const c of matchedLut) matchedCandidateKeys.add(`${c.ruleId}::${c.line}`);
      const lutFirst = matchedLut[0] || null;
      priorities.push({
        verdict: 'PY_GRAPH_BREAK',
        confidence: 'profiler-confirmed',
        source: 'dynamo',
        target: `${b.basename}:${b.line} (${b.func})`,
        file: b.file,
        line: b.line,
        func: b.func,
        wallSharePct: null,
        count: b.count,
        ruleId: lutFirst?.ruleId || null,
        trait: lutFirst?.trait || 'GRAPH_BREAK_BLOCKER',
        code: lutFirst?.code || null,
        evidence: `torch._dynamo graph break (${b.count}x, ${b.sourceFormat}): ${b.reason}` +
          (lutFirst ? ` + LUT \`${lutFirst.ruleId}\`` : ''),
        action: b.fixPattern || lutFirst?.fixPattern
      });
    }

    const relevantRecomp = sourcePath
      ? dynamo.recompiles.filter(r => sameSourceFile(r.file, r.basename, sourcePath))
      : dynamo.recompiles;
    const recompToJudge = relevantRecomp.length > 0 ? relevantRecomp : dynamo.recompiles;

    for (const r of recompToJudge) {
      priorities.push({
        verdict: 'PY_DYNAMIC_RECOMPILE',
        confidence: 'profiler-confirmed',
        source: 'dynamo',
        target: `${r.basename}:${r.line} (${r.func})`,
        file: r.file,
        line: r.line,
        func: r.func,
        wallSharePct: null,
        count: r.count,
        ruleId: null,
        trait: 'GRAPH_BREAK_BLOCKER',
        code: null,
        evidence: `torch._dynamo recompiled \`${r.func}\` ${r.count}x${dynamo.summary.cacheLimitHit ? ' (hit cache_size_limit -> eager fallback!)' : ''}: ${r.guardReasons.join('; ')}`,
        action: r.fixPattern
      });
    }
  }

  // 2C. CPU-only Python sampling profiler (scalene / py-spy speedscope)
  if (cpuProf) {
    profilersUsed.push(cpuProf.profiler);
    const cs = cpuProf.summary;
    const relevantLocs = sourcePath
      ? cpuProf.hotLocations.filter(loc => sameSourceFile(loc.file, loc.basename, sourcePath))
      : cpuProf.hotLocations;
    const locsToJudge = relevantLocs.length > 0 ? relevantLocs : cpuProf.hotLocations;
    const cpuExactLines = new Set(
      locsToJudge.filter(l => candidates.some(c => c.line === l.line)).map(l => l.line)
    );

    for (const loc of locsToJudge) {
      const matchedLut = findLutForLocation(loc.line, loc.func, ['python_self_time'], cpuExactLines, loc.file, loc.basename);
      for (const c of matchedLut) matchedCandidateKeys.add(`${c.ruleId}::${c.line}`);
      const lutFirst = matchedLut[0] || null;
      const isHot = loc.wallSharePct >= HOT_SHARE_THRESHOLD_PCT || loc.copyMbS >= 200 || loc.gpuPct >= HOT_SHARE_THRESHOLD_PCT;

      if (!isHot) {
        if (matchedLut.length > 0) {
          wastedEffortWarnings.push({
            verdict: 'PY_NON_CRITICAL_COLD',
            target: `${loc.basename}:${loc.line} (${loc.func})`,
            line: loc.line,
            wallSharePct: loc.wallSharePct,
            ruleId: matchedLut[0].ruleId,
            reason: `Matched LUT \`${matchedLut[0].ruleId}\`, but ${cpuProf.profiler} measured only ${loc.wallSharePct}% CPU share (<${HOT_SHARE_THRESHOLD_PCT}%) — do NOT optimize this cold line.`
          });
        }
        continue;
      }

      const lineTotal = Math.max(0.1, (loc.pythonPct || 0) + (loc.nativePct || 0) + (loc.gpuPct || 0));
      const lineNativeRatio = ((loc.nativePct || 0) + (loc.gpuPct || 0)) / lineTotal;

      let verdict;
      let evidence;
      let action;
      let causeConfirmed = true;
      let nextProbe = null;

      const matchedFn = matchAstFunction(loc);
      const loopEv = findLoopEvidence(matchedFn, loc, cpuProf.profiler, cs);

      const matchedLayouts = (cpuProf.tensorLayouts || []).filter(tl =>
        tl.func === loc.func && sameSourceFile(tl.file, tl.basename, loc.file)
      );
      const nonContigLayout = matchedLayouts.find(tl => !tl.isContiguous && tl.innerStride > 1) || null;
      const misalignedLayout = matchedLayouts.find(tl =>
        /float16|half|bfloat16|bf16|<f2|f16/i.test(tl.dtype || '') &&
        tl.shape.length >= 2 &&
        ((tl.shape[tl.shape.length - 1] % 8 !== 0) || (tl.ptrMod128 != null && tl.ptrMod128 % 16 !== 0))
      ) || null;

      const cpuProfHasGpu = (cpuProf.hotLocations || []).some(l => (l.gpuPct || 0) > 0) ||
        (cpuProf.tensorLayouts || []).some(tl => /cuda|gpu|mps|xpu/i.test(String(tl.device || '')));
      const isContiguousLut = Boolean(lutFirst && /contiguous/i.test(`${lutFirst.ruleId || ''} ${lutFirst.callee || ''}`));
      let effectiveWallSharePct = loc.wallSharePct;

      if (nonContigLayout) {
        verdict = 'PY_RUNTIME_NON_CONTIGUOUS_VIEW';
        evidence = `${cpuProf.profiler} hot function (${loc.wallSharePct}% CPU share) received non-contiguous \`${nonContigLayout.argName}\` (shape=[${nonContigLayout.shape.join(', ')}], strides=[${nonContigLayout.strides.join(', ')}], innerStride=${nonContigLayout.innerStride}, is_contiguous=false, device=${nonContigLayout.device}${nonContigLayout.dynamicShape ? ', dynamic_shape=true' : ''}).`;
        action = 'Fuse transpose into GEMM `transpose_b` / `permute` at the producer boundary, or convert to a C-contiguous layout (`np.ascontiguousarray` / `.contiguous()`) once outside the hot loop.';
      } else if (misalignedLayout) {
        verdict = 'PY_TENSORCORE_MISALIGNED_SHAPE';
        evidence = `${cpuProf.profiler} hot function (${loc.wallSharePct}% CPU share) received misaligned low-precision \`${misalignedLayout.argName}\` (dtype=${misalignedLayout.dtype}, shape=[${misalignedLayout.shape.join(', ')}], ptr_mod_128=${misalignedLayout.ptrMod128 ?? 'n/a'}).`;
        action = 'Pad channel/innermost dimension to a multiple of 8/16 elements (16B alignment) for aligned SIMD / Tensor Core loads.';
      } else if (loc.copyMbS >= 200 || (lutFirst?.trait === 'HIDDEN_COPY_LAYOUT' && loc.copyMbS >= 50)) {
        verdict = 'PY_PAGEABLE_OR_HIDDEN_COPY';
        evidence = `${cpuProf.profiler} measured ${loc.copyMbS} MB/s memory copy traffic (${loc.wallSharePct}% CPU share)` +
          (lutFirst ? ` matching LUT \`${lutFirst.ruleId}\`` : '');
        action = lutFirst?.fixPattern || 'Eliminate repeated array/tensor copies (`np.asarray`, `torch.as_tensor`, in-place buffer reuse).';
      } else if (
        (lineNativeRatio >= 0.80 && (loc.pythonPct || 0) < 15) ||
        (cpuProf.profiler === 'cprofile' && (!lutFirst || (lutFirst.trait === 'IMPLICIT_GPU_SYNC' && !cpuProfHasGpu)) && (
          (cs.nativeShareOfCpuPct >= 75 && (loc.selfPct || 0) < 35) ||
          (cs.nativeShareOfCpuPct >= 60 && !loopEv.hasAnyLoop && (loc.selfPct || 0) < 25)
        ))
      ) {
        verdict = 'PY_NATIVE_KERNEL_HANDOFF';
        const topNat = cpuProf.topNativeFrames?.[0]?.name || 'native C/C++/CUDA extension';
        evidence = `${cpuProf.profiler} shows dominant native C/C++/CUDA execution (overall ${cs.nativeShareOfCpuPct}% native vs ${cs.pythonShareOfCpuPct}% Python; line ${loc.nativePct}% native / ${loc.pythonPct}% Python, top native: \`${topNat}\`).`;
        action = `Python overhead is minimal; hand off the underlying native kernel (\`${topNat}\`) to \`mousetrap analyze <.cpp|.cu|.ptx|ncu.csv>\`.`;
      } else if (lutFirst?.trait === 'SERIAL_HOST_IO_GIL') {
        verdict = 'PY_CPU_STARVATION';
        evidence = `${cpuProf.profiler} measured ${loc.wallSharePct}% CPU time (${loc.pythonPct}% Python / ${loc.nativePct}% C) at LUT \`${lutFirst.ruleId}\` (\`${lutFirst.callee}\`).`;
        action = lutFirst.fixPattern;
      } else if (lutFirst?.trait === 'PY_ROW_LOOP' || loopEv.hasConfirmedHotLoop) {
        verdict = 'PY_INTERPRETER_LOOP_BOUND';
        const loopNote = loopEv.loopKind ? ` (${loopEv.loopKind} confirmed in \`${matchedFn.qualname}\`)` : '';
        evidence = `${cpuProf.profiler} measured ${loc.wallSharePct}% CPU time (${loc.selfPct ?? loc.pythonPct}% Python self vs ${loc.nativePct}% native C)${loopNote}` +
          (lutFirst ? ` matching LUT \`${lutFirst.ruleId}\`` : '');
        action = lutFirst?.fixPattern || 'Vectorize confirmed pure-Python loop/comprehension into contiguous array/tensor ops or move the hot loop to C++/Cython/Rust.';
      } else if (lutFirst && lutFirst.trait === 'IMPLICIT_GPU_SYNC' && !cpuProfHasGpu) {
        verdict = 'PY_HOT_FUNCTION';
        causeConfirmed = false;
        nextProbe = 'Workload ran on CPU only (0 GPU time / no GPU tensor layouts observed); re-profile on GPU with `--kineto` if GPU sync is suspected, or use `scalene --json` / `py-spy --native` to isolate CPU bottlenecks.';
        evidence = `${cpuProf.profiler} matched \`${lutFirst.ruleId}\` (${loc.wallSharePct}% CPU share), but no GPU execution was observed (CPU-only run); refusing false PY_IMPLICIT_GPU_SYNC.`;
        action = `Do NOT apply GPU sync advice to a CPU-only run — ${nextProbe}`;
      } else if (lutFirst && isContiguousLut && (loc.copyMbS || 0) < 50) {
        verdict = 'PY_HOT_FUNCTION';
        causeConfirmed = false;
        nextProbe = 'Run `--kineto` or `scalene --json` to confirm whether `.contiguous()` triggers actual memory copies or is a zero-copy no-op on already-contiguous inputs.';
        evidence = `${cpuProf.profiler} matched \`${lutFirst.ruleId}\`, but neither non-contiguous layout nor significant copy traffic was observed; refusing false PY_PAGEABLE_OR_HIDDEN_COPY.`;
        action = `Verify actual copy cost before refactoring — ${nextProbe}`;
      } else if (lutFirst && cpuProf.profiler === 'cprofile' && lutFirst.trait === 'HIDDEN_COPY_LAYOUT' && (loc.copyMbS || 0) < 50) {
        const calleeLeaf = String(lutFirst.callee || '').split('.').pop();
        const copyTokenRe = calleeLeaf && /^(?:clone|copy|copy_|contiguous|deepcopy|ascontiguousarray|tensor|array)$/i.test(calleeLeaf)
          ? new RegExp(`(?:^|[^a-z0-9_])${calleeLeaf.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:$|[^a-z0-9_])`, 'i')
          : /clone|copy_|contiguous/i;
        const matchedCopyFrames = (cpuProf.topNativeFrames || []).filter(nf => copyTokenRe.test(nf.name || ''));
        const copySelfPct = matchedCopyFrames.length > 0
          ? +matchedCopyFrames.reduce((s, nf) => s + Number(nf.selfPct || 0), 0).toFixed(1)
          : null;
        if (copySelfPct != null && copySelfPct >= HOT_SHARE_THRESHOLD_PCT) {
          verdict = 'PY_PAGEABLE_OR_HIDDEN_COPY';
          effectiveWallSharePct = Math.min(loc.wallSharePct, copySelfPct);
          evidence = `${cpuProf.profiler} matched LUT \`${lutFirst.ruleId}\` (\`${lutFirst.callee}\`) with native copy frame \`${matchedCopyFrames[0].name}\` at ${copySelfPct}% CPU share (bounded from enclosing ${loc.wallSharePct}% frame).`;
          action = lutFirst.fixPattern;
        } else {
          verdict = 'PY_HOT_FUNCTION';
          causeConfirmed = false;
          nextProbe = 'Run `--kineto` or `scalene --json` (line-level copy traffic) to measure actual copy/clone share before refactoring.';
          evidence = `${cpuProf.profiler} matched \`${lutFirst.ruleId}\` inside \`${loc.func}\` (${loc.wallSharePct}% inclusive), but native copy frame share is ${copySelfPct != null ? `${copySelfPct}% (<${HOT_SHARE_THRESHOLD_PCT}%)` : 'unobserved'}; refusing to attribute full enclosing frame share to copy overhead.`;
          action = `Do NOT assume copy overhead dominates enclosing frame — ${nextProbe}`;
        }
      } else if (lutFirst) {
        verdict = traitToVerdict(lutFirst.trait);
        causeConfirmed = verdict !== 'PY_HOT_FUNCTION';
        evidence = `${cpuProf.profiler} measured ${loc.wallSharePct}% CPU time at LUT \`${lutFirst.ruleId}\` (\`${lutFirst.callee}\`).`;
        action = lutFirst.fixPattern;
      } else {
        verdict = 'PY_HOT_FUNCTION';
        causeConfirmed = false;
        const whyUnresolved = !matchedFn
          ? 'no matching AST function in target source file'
          : (!loopEv.hasAnyLoop
            ? 'function contains no Python loop/comprehension'
            : (loopEv.hasColdGuardedOnly
              ? 'only guarded/cold loop(s) found in function'
              : `low Python self-time (${loc.selfPct ?? loc.pythonPct}% self vs ${loc.wallSharePct}% inclusive) — time may sit in callees or native C ops`));
        nextProbe = cpuProf.profiler === 'cprofile'
          ? 'Run `scalene --json` (line-level Python vs C split) or `py-spy record --format speedscope --native` on this workload to isolate Python bytecode vs native call time.'
          : 'Attach `--lut` or inspect line-level native vs Python split (`scalene --json` / `py-spy --native`) for this hot function before editing.';
        evidence = `${cpuProf.profiler} confirmed hot location (${loc.wallSharePct}% CPU share; ${loc.selfPct ?? loc.pythonPct}% Python self vs ${loc.nativePct}% native C), but cause is unresolved (${whyUnresolved}).`;
        action = `Do NOT assume an interpreter loop yet — ${nextProbe}`;
      }

      const reportLine = lutFirst ? lutFirst.line : loc.line;
      priorities.push({
        verdict,
        causeConfirmed,
        confidence: 'profiler-confirmed',
        source: cpuProf.profiler,
        target: `${loc.basename}:${reportLine} (${loc.func})`,
        file: loc.file,
        line: reportLine,
        func: loc.func,
        ...(matchedFn ? { qualname: matchedFn.qualname } : {}),
        wallSharePct: effectiveWallSharePct,
        ...(loc.selfPct != null ? { selfPct: loc.selfPct } : {}),
        pythonPct: loc.pythonPct,
        nativePct: loc.nativePct,
        copyMbS: loc.copyMbS,
        ruleId: lutFirst?.ruleId || null,
        ...(lutFirst?.provenance ? { provenance: lutFirst.provenance } : {}),
        trait: lutFirst?.trait || null,
        code: loc.code || lutFirst?.code || null,
        ...(nextProbe ? { nextProbe } : {}),
        evidence,
        action
      });
    }

    // 2C-bis. Zero-probe runtime pointer-alias (`ret_ptr == arg_ptr`), pointer-stability & slot-clobber fusion
    const returnAliases = Array.isArray(cpuProf.returnAliases) ? cpuProf.returnAliases : [];
    const runtimeSlotClobbers = Array.isArray(cpuProf.runtimeSlotClobbers) ? cpuProf.runtimeSlotClobbers : [];
    const runtimePtrMoves = Array.isArray(cpuProf.runtimePtrMoves) ? cpuProf.runtimePtrMoves : [];
    const runtimeAttrRebindWarnings = Array.isArray(cpuProf.runtimeAttrRebindWarnings) ? cpuProf.runtimeAttrRebindWarnings : [];
    const aliasByCallee = new Map();
    for (const ra of returnAliases) {
      if (ra.isInPlaceAlias) {
        aliasByCallee.set(ra.callee, ra);
      }
    }

    // Automatically tag matching opChains and lineagePaths with runtime-confirmed `direct_write` + `returns_arg_alias`
    for (const ch of opChains) {
      if (Array.isArray(ch.steps)) {
        for (const st of ch.steps) {
          const leaf = String(st.callee || '').split('.').pop();
          const matchedAlias = aliasByCallee.get(st.callee) || aliasByCallee.get(leaf);
          if (matchedAlias) {
            st.hopKind = 'direct_write';
            st.returnsArgAlias = true;
            st.matchedArgPosition = matchedAlias.matchedArgPosition;
            st.isInPlaceAlias = true;
          }
        }
      }
    }
    for (const ra of returnAliases) {
      if (!ra.isInPlaceAlias) continue;
      let matchedExisting = false;
      for (const lp of lineagePaths) {
        for (const h of (lp.hops || [])) {
          const leaf = String(h.callee || '').split('.').pop();
          if (h.callee === ra.callee || leaf === ra.callee) {
            h.hopKind = 'direct_write';
            h.avoidable = false;
            h.returnsArgAlias = true;
            h.matchedArgPosition = ra.matchedArgPosition;
            h.runtimeConfirmed = true;
            matchedExisting = true;
          }
        }
        if (matchedExisting) {
          lp.summaryLine = formatLineageSummary(lp.hops);
          lp.avoidableCopies = lp.hops.filter(h => h.avoidable);
          lp.zeroCopyHops = lp.hops.filter(h => h.hopKind === 'direct_write' || h.hopKind === 'handle_share' || h.hopKind === 'zero_copy_view');
          lp.hasAvoidableCopy = lp.avoidableCopies.length > 0;
        }
      }
      if (!matchedExisting) {
        const hop = {
          line: ra.line,
          callee: ra.callee,
          ruleId: 'runtime.return_arg_alias',
          hopKind: 'direct_write',
          protected: false,
          avoidable: false,
          returnsArgAlias: true,
          matchedArgPosition: ra.matchedArgPosition,
          runtimeConfirmed: true
        };
        lineagePaths.push({
          id: `rt-alias::${ra.callee}:L${ra.line}:arg${ra.matchedArgPosition}`,
          func: ra.callee,
          target: `${ra.basename || path.basename(sourcePath || 'source.py')}:${ra.line} (${ra.callee})`,
          startLine: ra.line,
          endLine: ra.line,
          hops: [hop],
          summaryLine: '[direct_write]',
          avoidableCopies: [],
          zeroCopyHops: [hop],
          protectedSinks: [],
          hasAvoidableCopy: false,
          runtimeConfirmed: true
        });
      }
    }

    // Upgrade matching WARN_OPAQUE_LOOP_BUFFER_REUSE / LOOP_SLOT_CLOBBER to hard RUNTIME_LOOP_SLOT_CLOBBER
    for (const sc of runtimeSlotClobbers) {
      const sameFile = !sourcePath || sameSourceFile(sc.file, sc.basename, sourcePath);
      if (!sameFile) continue;
      for (const ch of opChains) {
        const fnMatches = ch.func === sc.func || ch.func.endsWith(`.${sc.func}`) ||
          (sc.repeatedReturnCallees || []).includes(ch.callee);
        if (fnMatches && (ch.pattern === 'OPAQUE_LOOP_BUFFER_REUSE' || ch.pattern === 'LOOP_SLOT_CLOBBER')) {
          ch.pattern = 'RUNTIME_LOOP_SLOT_CLOBBER';
          ch.staticSafety = 'BLOCK_LOOP_SLOT_CLOBBER';
          ch.safetyBlock = 'BLOCK';
          ch.severity = 'high';
          ch.runtimeConfirmed = true;
          ch.clobberEvidence = {
            container: sc.container,
            dataPtr: sc.dataPtr,
            collidingIndices: sc.collidingIndices,
            repeatedReturnCallees: sc.repeatedReturnCallees
          };
          ch.explanation = `Runtime physical address collision confirmed in \`${sc.func}\`: container \`${sc.container}\` elements [${sc.collidingIndices.join(', ')}] share identical buffer address ${sc.dataPtr}${sc.repeatedReturnCallees.length ? ` (aliased via ${sc.repeatedReturnCallees.join(', ')})` : ''}.`;
        }
      }
      const calleeNote = sc.repeatedReturnCallees.length > 0
        ? ` (ret_ptr == arg_ptr confirmed on \`${sc.repeatedReturnCallees.join('`, `')}\`)`
        : '';
      priorities.push({
        verdict: 'RUNTIME_LOOP_SLOT_CLOBBER',
        severity: 'high',
        safetyBlock: 'BLOCK',
        confidence: 'profiler-confirmed',
        source: cpuProf.profiler,
        dataflowRole: 'compute-spine',
        target: `${sc.basename || path.basename(sourcePath || 'source.py')}:${sc.line} (${sc.func})`,
        file: sc.file,
        line: sc.line,
        func: sc.func,
        wallSharePct: null,
        container: sc.container,
        dataPtr: sc.dataPtr,
        collidingIndices: sc.collidingIndices,
        repeatedReturnCallees: sc.repeatedReturnCallees,
        evidence: `Zero-probe runtime sniffer detected physical buffer-slot clobber in \`${sc.func}\`: retained sequence \`${sc.container}\` indices [${sc.collidingIndices.join(', ')}] share identical non-zero address ${sc.dataPtr}${calleeNote}.`,
        action: 'Do NOT remove snapshot copies; copy each retained slot (`.copy()` / `bytearray(...)`) or double-buffer with per-slot isolation (`bufs[i % N]` sized >= retention window) and verify via `verify_equivalence`.'
      });
    }

    // Emit RUNTIME_PTR_STABILITY_VIOLATION whenever backing storage moves in-place or persistent attr rebinds (`entryPtr -> exitPtr`)
    for (const pm of runtimePtrMoves) {
      const sameFile = !sourcePath || sameSourceFile(pm.file, pm.basename, sourcePath);
      if (!sameFile) continue;
      const isAttrRebind = pm.kind === 'attr_ptr_rebind_after_stable';
      const argLabel = isAttrRebind
        ? `persistent attribute \`${pm.argName}\` (stable for ${pm.stableHits ?? 2}+ calls)`
        : (pm.argName ? `\`${pm.argName}\` (arg #${pm.argPosition})` : `arg #${pm.argPosition}`);
      priorities.push({
        verdict: 'RUNTIME_PTR_STABILITY_VIOLATION',
        severity: 'high',
        safetyBlock: 'BLOCK',
        kind: pm.kind || 'arg_inplace_realloc',
        confidence: 'profiler-confirmed',
        source: cpuProf.profiler,
        dataflowRole: 'compute-spine',
        target: `${pm.basename || path.basename(sourcePath || 'source.py')}:${pm.line} (${pm.callee})`,
        file: pm.file,
        line: pm.line,
        func: pm.callee,
        wallSharePct: null,
        argPosition: pm.argPosition,
        argName: pm.argName,
        ...(pm.attrName ? { attrName: pm.attrName } : {}),
        ...(pm.stableHits != null ? { stableHits: pm.stableHits } : {}),
        entryPtr: pm.entryPtr,
        exitPtr: pm.exitPtr,
        evidence: isAttrRebind
          ? `Zero-probe runtime sniffer detected persistent-attribute pointer rebind inside \`${pm.callee}\` on ${argLabel}: backing address moved (${pm.entryPtr} -> ${pm.exitPtr}), invalidating captured CUDA Graphs or borrowed zero-copy views.`
          : `Zero-probe runtime sniffer detected backing-storage relocation inside \`${pm.callee}\` on ${argLabel}: physical address moved in-place (${pm.entryPtr} -> ${pm.exitPtr}), invalidating any captured CUDA Graph or borrowed zero-copy view.`,
        action: isAttrRebind
          ? `Copy data in-place into the existing buffer (\`${pm.argName}[:] = ...\` / \`.copy_(...)\`) instead of rebinding \`${pm.argName}\` to a newly allocated buffer, or re-capture/re-bind downstream views.`
          : 'Pre-allocate fixed-capacity buffers outside the hot path (never `.resize_()`/`.extend()` backing storage in-place during steady-state or CUDA Graph replay), or re-capture/re-bind views after reallocation.'
      });
    }

    // Emit advisory WARN_ATTR_PTR_REBIND when a single call rebinds one buffer attribute while sibling buffer(s) stay pinned
    for (const rw of runtimeAttrRebindWarnings) {
      const sameFile = !sourcePath || sameSourceFile(rw.file, rw.basename, sourcePath);
      if (!sameFile) continue;
      const sibNote = rw.pinnedSiblings?.length ? ` while sibling buffer(s) [${rw.pinnedSiblings.join(', ')}] remained pinned` : '';
      priorities.push({
        verdict: 'WARN_ATTR_PTR_REBIND',
        severity: 'medium',
        kind: rw.kind || 'partial_sibling_attr_rebind',
        confidence: 'profiler-confirmed',
        source: cpuProf.profiler,
        dataflowRole: 'compute-spine',
        target: `${rw.basename || path.basename(sourcePath || 'source.py')}:${rw.line} (${rw.callee})`,
        file: rw.file,
        line: rw.line,
        func: rw.callee,
        wallSharePct: null,
        argPosition: rw.argPosition,
        argName: rw.argName,
        attrName: rw.attrName,
        pinnedSiblings: rw.pinnedSiblings,
        entryPtr: rw.entryPtr,
        exitPtr: rw.exitPtr,
        evidence: `Zero-probe runtime sniffer detected partial sibling attribute rebind inside \`${rw.callee}\`: \`${rw.argName}\` moved (${rw.entryPtr} -> ${rw.exitPtr})${sibNote}.`,
        action: `Verify whether \`${rw.argName}\` should be updated in-place (\`${rw.argName}[:] = ...\` / \`.copy_(...)\`) to preserve pointer stability alongside pinned sibling buffers.`
      });
    }

    // If py-spy / scalene shows >=80% global native self-time and no Python hot line took ownership, emit handoff
    if (priorities.length === 0 && cs.nativeShareOfCpuPct >= 80) {
      const topNat = cpuProf.topNativeFrames?.[0]?.name || 'native C/C++/CUDA library';
      priorities.push({
        verdict: 'PY_NATIVE_KERNEL_HANDOFF',
        confidence: 'profiler-confirmed',
        source: cpuProf.profiler,
        target: topNat,
        file: cpuProf.topNativeFrames?.[0]?.file || null,
        line: 0,
        func: topNat,
        wallSharePct: cs.nativeShareOfCpuPct,
        evidence: `${cpuProf.profiler} measured ${cs.nativeShareOfCpuPct}% of CPU time inside native C/C++/CUDA code vs ${cs.pythonShareOfCpuPct}% in Python (top native frame: \`${topNat}\`).`,
        action: `Tuning Python code will yield ~0% gain; hand off native code (\`${topNat}\`) to \`mousetrap analyze <.cpp|.cu|.ptx|ncu.csv>\`.`
      });
    }
  }

  // 2D. mousetrap_probe.py stage wall-time fusion (no C++ AVX2 assumptions)
  if (hasProbeRuns) {
      profilersUsed.push('mousetrap-probe');
      const activeRun = probeRuns[probeRuns.length - 1];
      const stages = activeRun?.stages || [];
      const baseName = path.basename(sourcePath || 'source.py');
      for (const st of stages) {
        const sharePct = Number(st.pctOfCompute || 0);
        const fnMatched = candidates.filter(c => c.func === st.id || c.func.endsWith(`.${st.id}`));
        for (const c of fnMatched) matchedCandidateKeys.add(`${c.ruleId}::${c.line}`);

        if (sharePct < HOT_SHARE_THRESHOLD_PCT || !st.isCriticalThread) {
          if (fnMatched.length > 0) {
            wastedEffortWarnings.push({
              verdict: 'PY_NON_CRITICAL_COLD',
              target: `${baseName}:${fnMatched[0].line} (${st.id})`,
              line: fnMatched[0].line,
              wallSharePct: sharePct,
              ruleId: fnMatched[0].ruleId,
              reason: `Stage \`${st.role}\` (\`${st.id}\`) accounted for ${sharePct}% of critical-thread time${!st.isCriticalThread ? ' (off critical thread)' : ` (<${HOT_SHARE_THRESHOLD_PCT}%)`} — Wasted-Effort Guard suppressed LUT \`${fnMatched[0].ruleId}\`.`
            });
          }
          continue;
        }

        if (fnMatched.length > 0) {
          for (const c of fnMatched) {
            priorities.push({
              verdict: traitToVerdict(c.trait),
              confidence: 'probe-confirmed',
              source: 'mousetrap-probe',
              target: `${baseName}:${c.line} (${c.func})`,
              file: sourcePath,
              line: c.line,
              func: c.func,
              wallSharePct: sharePct,
              stageUs: st.us,
              ruleId: c.ruleId,
              trait: c.trait,
              code: c.code,
              evidence: `Stage \`${st.role}\` (\`${st.id}\`) spent ${st.us} us (${sharePct}% of compute) matching LUT \`${c.ruleId}\` (\`${c.callee}\`): ${c.explanation}`,
              action: c.fixPattern
            });
          }
        } else {
          const nextProbe = 'Re-run with `--profile-cpu`, `--scalene`, `--pyspy`, or `--kineto` to separate Python bytecode time from native C/BLAS/CUDA kernel execution.';
          priorities.push({
            verdict: 'PY_HOT_FUNCTION',
            causeConfirmed: false,
            confidence: 'probe-confirmed',
            source: 'mousetrap-probe',
            target: `${baseName} (${st.id})`,
            file: sourcePath,
            line: fnSpans.find(f => f.name === st.id || f.qualname.endsWith(`.${st.id}`))?.startLine || 0,
            func: st.id,
            wallSharePct: sharePct,
            stageUs: st.us,
            ruleId: null,
            trait: null,
            code: null,
            nextProbe,
            evidence: `Stage \`${st.role}\` (\`${st.id}\`) spent ${st.us} us (${sharePct}% of compute) with no static LUT anti-patterns detected; hot location confirmed, cause unresolved.`,
            action: nextProbe
          });
        }
      }
  }

  // Demote any static LUT candidates that were NOT confirmed on a wall-time profiler critical path
  // (only when a wall-time profiler — Kineto, Scalene/py-spy/cProfile, or mousetrap-probe — actually ran)
  if (kineto || cpuProf || hasProbeRuns) {
    for (const c of candidates) {
      const key = `${c.ruleId}::${c.line}`;
      if (matchedCandidateKeys.has(key)) continue;
      wastedEffortWarnings.push({
        verdict: 'PY_NON_CRITICAL_COLD',
        target: `${path.basename(sourcePath || 'source.py')}:${c.line} (${c.func})`,
        line: c.line,
        wallSharePct: 0,
        ruleId: c.ruleId,
        reason: `Static LUT hit \`${c.ruleId}\` (\`${c.callee}\`) did not appear on the profiler critical path (<${HOT_SHARE_THRESHOLD_PCT}% wall time) — Wasted-Effort Guard suppressed it.`
      });
    }
  }

  // Prioritize hard runtime safety blocks (`RUNTIME_LOOP_SLOT_CLOBBER`, `RUNTIME_PTR_STABILITY_VIOLATION`)
  // first, then confirmed specific causes over unresolved `PY_HOT_FUNCTION`, concrete callee data-layout
  // verdicts over generic `PY_INTERPRETER_LOOP_BOUND`, and launch-geometry cliffs over generic handoff.
  const isHardRuntimeSafety = (v) =>
    v === 'RUNTIME_LOOP_SLOT_CLOBBER' || v === 'RUNTIME_PTR_STABILITY_VIOLATION';
  if (priorities.length > 1 && !isHardRuntimeSafety(priorities[0]?.verdict)) {
    const safetyIdx = priorities.findIndex(p => isHardRuntimeSafety(p.verdict));
    if (safetyIdx > 0) {
      const [safetyItem] = priorities.splice(safetyIdx, 1);
      priorities.unshift(safetyItem);
    }
  }
  if (priorities.length > 1 && (priorities[0]?.verdict === 'PY_HOT_FUNCTION' || priorities[0]?.causeConfirmed === false)) {
    const topShare = Number(priorities[0]?.wallSharePct || 0);
    const confirmedIdx = priorities.findIndex((p, idx) =>
      idx > 0 &&
      p.verdict !== 'PY_HOT_FUNCTION' &&
      p.causeConfirmed !== false &&
      (topShare <= 0 || Number(p.wallSharePct || 0) >= topShare * 0.5)
    );
    if (confirmedIdx > 0) {
      const [confirmedItem] = priorities.splice(confirmedIdx, 1);
      priorities.unshift(confirmedItem);
    }
  }
  if (priorities.length > 1 && priorities[0]?.verdict === 'PY_INTERPRETER_LOOP_BOUND') {
    const layoutIdx = priorities.findIndex(p =>
      p.verdict === 'PY_RUNTIME_NON_CONTIGUOUS_VIEW' ||
      p.verdict === 'PY_TENSORCORE_MISALIGNED_SHAPE' ||
      p.verdict === 'WARN_ATTR_PTR_REBIND'
    );
    if (layoutIdx > 0) {
      const [layoutItem] = priorities.splice(layoutIdx, 1);
      priorities.unshift(layoutItem);
    }
  }
  if (priorities.length > 1 && priorities[0]?.verdict === 'PY_NATIVE_KERNEL_HANDOFF') {
    const lgIdx = priorities.findIndex(p =>
      p.verdict === 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF' ||
      p.verdict === 'GPU_TINY_GRID_UNDERUTILIZED' ||
      p.verdict === 'GPU_WAVE_QUANTIZATION_TAIL'
    );
    if (lgIdx > 0) {
      const [lgItem] = priorities.splice(lgIdx, 1);
      priorities.unshift(lgItem);
    }
  }

  // DEF-A2-03 / DEF-B3-04: If import bootstrap diluted >50% of profiled wall time and no confirmed
  // steady-state hotspot survived, mark cause unresolved (VERIFY_CAUSE) instead of PY_NON_CRITICAL_COLD/STATIC_CLEAN.
  if (cpuProf?.summary?.importDiluted && priorities.length === 0) {
    const impPct = Math.max(
      Number(cpuProf.summary.importBootstrapSharePct || 0),
      Number(cpuProf.summary.importBootstrapCumPct || 0)
    );
    const nextProbe = 'Re-run benchmark with warmup iterations (or isolate imports outside `cprofile_capture`) so steady-state workload dominates >50% of profiled wall time.';
    priorities.push({
      verdict: 'PY_HOT_FUNCTION',
      causeConfirmed: false,
      confidence: 'profiler-confirmed',
      source: cpuProf.profiler,
      target: `${path.basename(sourcePath || 'source.py')}:0 (<import-bootstrap>)`,
      file: sourcePath,
      line: 0,
      func: '<import-bootstrap>',
      wallSharePct: impPct,
      nextProbe,
      evidence: `Import/module bootstrap consumed ${impPct}% of profiled wall time (self ${cpuProf.summary.importBootstrapSharePct}% / inclusive ${cpuProf.summary.importBootstrapCumPct ?? cpuProf.summary.importBootstrapSharePct}%), diluting steady-state hot-path attribution.`,
      action: nextProbe
    });
  }

  // Determine overall top-level verdict
  let topVerdict = priorities[0]?.verdict || null;
  let topAction = priorities[0]?.action || null;

  if (!topVerdict && kineto) {
    const s = kineto.summary;
    const wall = s.traceWallUs || 1;
    if ((s.totalSyncUs / wall) * 100 >= 20) {
      topVerdict = 'PY_IMPLICIT_GPU_SYNC';
      topAction = 'Eliminate host-GPU `cuda*Synchronize` stalls (`.item()`, `.cpu()`, `nonzero()`) in the hot loop.';
    } else if (s.totalLaunchCount >= 10 && s.avgKernelUs != null && s.avgKernelUs < 25 && (s.totalLaunchUs / wall) * 100 >= 15) {
      topVerdict = 'PY_LAUNCH_OVERHEAD';
      topAction = 'Fuse small ops with `torch.compile` or capture decode/inference step in a CUDA Graph.';
    } else if ((s.totalPageableMemcpyUs / wall) * 100 >= 10 || (s.totalAtenCopyUs / wall) * 100 >= 20) {
      topVerdict = 'PY_PAGEABLE_OR_HIDDEN_COPY';
      topAction = 'Switch host buffers to pinned memory with `.to(device, non_blocking=True)` and remove redundant copies.';
    } else if (s.gpuUtilizationPct >= 80) {
      topVerdict = 'PY_NATIVE_KERNEL_HANDOFF';
      const topK = kineto.topKernels?.[0]?.shortName || 'top GPU kernel';
      topAction = `GPU is ${s.gpuUtilizationPct}% active with low Python overhead; hand off \`${topK}\` to \`mousetrap analyze <.cu|.ptx|ncu.csv>\`.`;
    } else if (s.gpuBusyUs > 0 && s.gpuUtilizationPct < 55) {
      topVerdict = 'PY_CPU_STARVATION';
      topAction = `GPU is idle ${(100 - s.gpuUtilizationPct).toFixed(1)}% of trace wall time; profile and optimize host Python preprocessing/dispatch.`;
    }
  }
  if (!topVerdict) {
    topVerdict = 'PY_NON_CRITICAL_COLD';
    topAction = 'No Python site exceeded the 5% critical threshold or triggered compiler graph breaks.';
  }

  const schemaHealth = mergeSchemaHealth([
    kineto?.schemaHealth,
    dynamo?.schemaHealth,
    cpuProf?.schemaHealth
  ]);

  return {
    ok: true,
    confidence: 'profiler-confirmed',
    verdict: topVerdict,
    action: topAction,
    ...(schemaHealth ? { schemaHealth } : {}),
    summary: {
      parser: scanResult?.parser || `${profilersUsed.join('+')}-only`,
      profilers: profilersUsed,
      pythonVersion: scanResult?.pythonVersion || null,
      importedLibs: scanResult?.importedLibs || [],
      functionCount: scanResult?.functions?.length || 0,
      lutFiles,
      lutRuleCount,
      staticCandidateCount: candidates.length,
      opChainCount: opChains.length,
      lineagePathCount: lineagePaths.length,
      suppressedSinksCount,
      retentionProtectedCount,
      confirmedHotCount: priorities.length,
      coldGuardedCount: wastedEffortWarnings.length,
      ...(kineto ? kineto.summary : {}),
      ...(dynamo ? { dynamo: dynamo.summary } : {}),
      ...(cpuProf ? { cpuProf: cpuProf.summary } : {})
    },
    priorities,
    opChains,
    lineagePaths,
    wastedEffortWarnings,
    topKernels: kineto?.topKernels || [],
    topNativeFrames: cpuProf?.topNativeFrames || [],
    tensorLayouts: cpuProf?.tensorLayouts || [],
    returnAliases: cpuProf?.returnAliases || [],
    runtimeSlotClobbers: cpuProf?.runtimeSlotClobbers || [],
    runtimePtrMoves: cpuProf?.runtimePtrMoves || [],
    runtimeAttrRebindWarnings: cpuProf?.runtimeAttrRebindWarnings || [],
    uncertainty
  };
}
