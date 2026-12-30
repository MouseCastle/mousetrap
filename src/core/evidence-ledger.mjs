/**
 * mousetrap · Time-Axis System Evidence Ledger (`mousetrap-ledger/1`)
 *
 * Opt-in, append-only NDJSON ledger storing compact 6-block evidence records (~1.5-3 KB/line)
 * with zero raw trace bloat, zero external dependencies, and zero vendor/middleware hardcoding.
 *
 * Tracks provenance (file SHA-256, workload fingerprint, parent chain), measurement envelope,
 * metrics & tradeoff deltas, machine receipts (gate exit code, equivalence, safety blocks,
 * ordering/SLO contracts), outcome, and human/agent judgment.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';

export const LEDGER_SCHEMA_VERSION = 'mousetrap-ledger/1';
export const DEFAULT_LEDGER_PATH = '.mousetrap/evidence-ledger.jsonl';

export const VALID_OUTCOMES = new Set([
  'baseline',
  'accepted',
  'rejected_by_gate',
  'rejected_by_tradeoff'
]);

export const VALID_DECIDERS = new Set([
  'machine',
  'human',
  'agent'
]);

const TRACKABLE_SOURCE_EXTS = new Set([
  '.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.hh', '.cu', '.cuh', '.ptx', '.py'
]);

function sha256Text(text) {
  return crypto.createHash('sha256').update(String(text)).digest('hex');
}

function sha256File(absPath) {
  try {
    if (!fs.existsSync(absPath) || fs.statSync(absPath).isDirectory()) return null;
    const buf = fs.readFileSync(absPath);
    return crypto.createHash('sha256').update(buf).digest('hex');
  } catch {
    return null;
  }
}

function getShortGitHead(cwd) {
  try {
    const out = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
      cwd: cwd || process.cwd(),
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 1500
    });
    const sha = out.trim();
    return sha || null;
  } catch {
    return null;
  }
}

function makeEntryId(nowDate = new Date()) {
  const isoCompact = nowDate.toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  const rand = crypto.randomBytes(3).toString('hex');
  return `ev-${isoCompact}-${rand}`;
}

function normalizePathForLedger(filePath, cwd) {
  const abs = path.resolve(cwd || process.cwd(), filePath);
  const rel = path.relative(cwd || process.cwd(), abs);
  if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
    return rel.replace(/\\/g, '/');
  }
  return abs.replace(/\\/g, '/');
}

function collectTargetFiles(report, explicitFiles, cwd) {
  const candidates = [];
  if (Array.isArray(explicitFiles) && explicitFiles.length > 0) {
    for (const f of explicitFiles) {
      if (typeof f === 'string' && f.trim()) candidates.push(f.trim());
    }
  } else if (report && typeof report === 'object') {
    if (report.sourcePath) {
      const ext = path.extname(report.sourcePath).toLowerCase();
      if (TRACKABLE_SOURCE_EXTS.has(ext)) {
        candidates.push(report.sourcePath);
      }
    }
    if (report.systemProfilePath) candidates.push(report.systemProfilePath);
    if (report.accelProfilePath) candidates.push(report.accelProfilePath);
  }

  const seen = new Set();
  const out = [];
  for (const fp of candidates) {
    const abs = path.resolve(cwd || process.cwd(), fp);
    if (seen.has(abs)) continue;
    seen.add(abs);
    const hash = sha256File(abs);
    if (!hash) continue;
    out.push({
      path: normalizePathForLedger(abs, cwd),
      sha256: hash
    });
  }
  return out;
}

function computeWorkloadFingerprint({ report, diff, workloadId }) {
  if (workloadId && String(workloadId).trim()) {
    return sha256Text(JSON.stringify({ workloadId: String(workloadId).trim() }));
  }
  const sys = report?.systemHarmony || null;
  const accel = report?.accelAnalysis || null;
  const sig = {
    mode: report?.mode || (diff ? 'diff' : 'unknown'),
    profileName: sys?.profileName || accel?.profileName || null,
    stages: sys?.evidence?.stageBreakdown?.map(s => `${s.id}:${s.kind}:${s.outputCritical ? 1 : 0}`) || null,
    orderingIds: Array.isArray(sys?.orderingContracts) ? sys.orderingContracts.map(c => `${c.id}:${c.kind}`).sort() : null,
    accelTarget: accel?.target?.kind || null,
    sourceFile: (!sys && !accel) ? (report?.sourceFile || diff?.headId || null) : null
  };
  return sha256Text(JSON.stringify(sig));
}

function extractOrderingReceipt(sys) {
  const summary = Array.isArray(sys?.evidence?.orderingSummary) ? sys.evidence.orderingSummary : [];
  const declared = Array.isArray(sys?.orderingContracts) ? sys.orderingContracts : [];
  if (summary.length === 0 && declared.length === 0) return null;
  let violated = 0;
  let fragile = 0;
  let unverified = 0;
  let minMarginUs = null;
  for (const o of summary) {
    if (o.status === 'violated') violated += 1;
    else if (o.status === 'fragile') fragile += 1;
    else if (o.status === 'unverified') unverified += 1;
    if (typeof o.minMarginUs === 'number' && Number.isFinite(o.minMarginUs)) {
      minMarginUs = minMarginUs == null ? o.minMarginUs : Math.min(minMarginUs, o.minMarginUs);
    }
  }
  return {
    total: Math.max(summary.length, declared.length),
    violated,
    fragile,
    unverified,
    minMarginUs
  };
}

function extractEquivalenceReceipt(report, diff) {
  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;
  const eq = diff?.equivalence || activeRun?.equivalence || report?.equivalence || null;
  const contractWeakened = Boolean(diff?.contractWeakened || diff?.systemHarmonyDiff?.contractWeakened);
  if (!eq && !contractWeakened) return null;
  return {
    pass: eq ? Boolean(eq.pass) : !contractWeakened,
    casesTested: eq?.casesTested ?? null,
    rtol: eq?.rtol ?? null,
    atol: eq?.atol ?? null,
    maxAbsDiff: eq?.maxAbsDiff ?? null,
    inputImmutabilityChecked: eq?.inputImmutabilityChecked ?? null,
    repeatRuns: eq?.repeatRuns ?? null,
    contractWeakened
  };
}

function extractSafetyBlockRules(report) {
  const blocks = Array.isArray(report?.agentPlan?.safetyBlocks) ? report.agentPlan.safetyBlocks : [];
  const rules = new Set();
  for (const b of blocks) {
    if (b.rule) {
      rules.add(String(b.rule));
    } else if (typeof b.reason === 'string') {
      const m = b.reason.match(/\b(BLOCK_[A-Z0-9_]+|RUNTIME_[A-Z0-9_]+|ORDERING_CONTRACT_MARKER)\b/);
      if (m) rules.add(m[1]);
    }
  }
  return { count: blocks.length, rules: [...rules] };
}

/**
 * Build a compact, 6-block `mousetrap-ledger/1` NDJSON entry from any MouseTrap report/diff/check result.
 */
export function buildLedgerEntry({
  report = null,
  diff = null,
  gateExitCode = 0,
  reasons = [],
  outcome = null,
  decidedBy = null,
  decisionNote = null,
  workloadId = null,
  targetFiles = null,
  cwd = process.cwd()
} = {}) {
  if (outcome != null && !VALID_OUTCOMES.has(outcome)) {
    throw new Error(`Invalid ledger --outcome "${outcome}". Expected one of: ${[...VALID_OUTCOMES].join(', ')}.`);
  }
  if (decidedBy != null && !VALID_DECIDERS.has(decidedBy)) {
    throw new Error(`Invalid ledger --decided-by "${decidedBy}". Expected one of: ${[...VALID_DECIDERS].join(', ')}.`);
  }

  const now = new Date();
  const sys = report?.systemHarmony || null;
  const accel = report?.accelAnalysis || null;
  const runs = Array.isArray(report?.runs) ? report.runs : [];
  const activeRun = runs.length > 0 ? runs[runs.length - 1] : null;
  const sysDiff = diff?.systemHarmonyDiff || null;
  const accelDiff = diff?.accelMetricDiff || null;

  const mode = report?.mode || (diff ? 'diff' : 'unknown');
  const resolvedOutcome = outcome || (
    (gateExitCode === 1 || gateExitCode === 2)
      ? 'rejected_by_gate'
      : (diff ? 'accepted' : 'baseline')
  );
  const resolvedDecider = decidedBy || (
    (resolvedOutcome === 'rejected_by_tradeoff' || Boolean(decisionNote)) ? 'human' : 'machine'
  );

  // 1. Provenance
  const provenance = {
    entryId: makeEntryId(now),
    parentEntryId: null,
    timestamp: now.toISOString(),
    gitHead: getShortGitHead(cwd),
    targetFiles: collectTargetFiles(report, targetFiles, cwd),
    workloadFingerprint: computeWorkloadFingerprint({ report, diff, workloadId })
  };

  // 2. Envelope
  const hardware = report?.gpuPreset?.name ||
    accel?.target?.name ||
    (sys?.evidence?.contentionAndHeadroom?.physicalCores
      ? `${sys.evidence.contentionAndHeadroom.physicalCores}-core host`
      : (report?.toolchain?.arch || null));
  const envelope = {
    mode,
    hardware,
    collectionMethod: sys?.evidence?.observerBias?.collectionMethod || (accel ? 'chrome_trace' : 'unknown'),
    observerBiasRisk: sys?.evidence?.observerBias?.observerBiasRisk || 'unknown',
    sampleCount: sys?.evidence?.e2eSummary?.count ?? activeRun?.iters ?? null,
    p99Reliable: sys?.evidence?.e2eSummary?.p99Reliable ?? null,
    coldInitSeparated: accel ? (accel.summary?.coldInitCompileUs != null) : null
  };

  // 3. Metrics & Delta
  const bn = sys?.evidence?.bottleneckStage || null;
  const e2e = sys?.evidence?.e2eSummary || null;
  const ch = sys?.evidence?.contentionAndHeadroom || null;
  const stageBreakdown = Array.isArray(sys?.evidence?.stageBreakdown) ? sys.evidence.stageBreakdown : [];
  const droppedItems = stageBreakdown.reduce((a, s) => a + Number(s.droppedItems || 0), 0);
  const maxStageMem = stageBreakdown.reduce((m, s) => (s.memBytes != null ? Math.max(m, s.memBytes) : m), 0);

  const gains = [
    ...(Array.isArray(sysDiff?.tradeoffLedger?.gains) ? sysDiff.tradeoffLedger.gains : []),
    ...(Array.isArray(diff?.improvements) ? diff.improvements : [])
  ];
  const uniqueGains = [...new Set(gains)].slice(0, 8);

  const costs = [
    ...(Array.isArray(sysDiff?.tradeoffLedger?.costs) ? sysDiff.tradeoffLedger.costs : []),
    ...(Array.isArray(diff?.regressions) ? diff.regressions : []),
    ...(Array.isArray(reasons) ? reasons : [])
  ];
  const uniqueCosts = [...new Set(costs)].slice(0, 8);

  const metricsDelta = {
    wallUs: sys?.wallUs ?? accel?.summary?.steadyWallUs ?? accel?.summary?.traceWallUs ?? activeRun?.wallUs ?? diff?.headWallUs ?? null,
    wallRatio: sysDiff?.wallRatio ?? accelDiff?.steadyWallRatio ?? diff?.speedup ?? null,
    p50Us: e2e?.p50Us ?? bn?.p50Us ?? null,
    p99Us: e2e?.p99Us ?? bn?.p99Us ?? null,
    throughputOpsPerSec: sys?.throughputOpsPerSec ?? null,
    bottleneckUtilPct: bn?.utilPct ?? accel?.summary?.deviceUtilPct ?? null,
    headroomPct: bn?.headroomPct ?? null,
    peakMemBytes: maxStageMem > 0 ? maxStageMem : (accel?.summary?.maxWorkingSetBytes ?? null),
    peakConcurrentCpuThreads: ch?.peakConcurrentCpuThreads ?? null,
    droppedItems: sys ? droppedItems : null,
    gains: uniqueGains,
    costs: uniqueCosts,
    marginalElasticity: sysDiff?.marginalElasticity?.summary ?? null
  };

  // 4. Receipts
  const safety = extractSafetyBlockRules(report);
  const status = report?.agentPlan?.status ||
    sys?.status ||
    accel?.verdict ||
    (diff ? (diff.regressions?.length > 0 ? 'CONTRACT_FAILED' : 'NO_ACTIONABLE_FINDINGS') : 'UNKNOWN');
  const verdict = sys?.status ||
    accel?.verdict ||
    report?.agentPlan?.primaryTarget?.verdict ||
    null;

  const receipts = {
    gateExitCode: Number(gateExitCode || 0),
    status,
    verdict,
    equivalence: extractEquivalenceReceipt(report, diff),
    safetyBlocksCount: safety.count,
    safetyBlockRules: safety.rules,
    orderingContracts: extractOrderingReceipt(sys),
    sloContract: sys?.sloContract || null
  };

  // 5 & 6. Outcome + Judgment
  const uncertaintyRaw = [
    ...(Array.isArray(sys?.uncertainty) ? sys.uncertainty : []),
    ...(Array.isArray(accel?.uncertainty) ? accel.uncertainty : []),
    ...(Array.isArray(report?.uncertainty) ? report.uncertainty : [])
  ];
  const uncertainty = [...new Set(uncertaintyRaw.filter(Boolean))].slice(0, 8);

  return {
    schemaVersion: LEDGER_SCHEMA_VERSION,
    provenance,
    envelope,
    metricsDelta,
    receipts,
    outcome: resolvedOutcome,
    judgment: {
      decidedBy: resolvedDecider,
      decisionNote: decisionNote != null && String(decisionNote).trim() ? String(decisionNote).trim() : null,
      uncertainty
    }
  };
}

/**
 * Append a `mousetrap-ledger/1` entry to an NDJSON file, auto-chaining `parentEntryId`
 * from the last valid entry. Creates parent directories if needed.
 */
export function appendLedgerEntry(ledgerPath = DEFAULT_LEDGER_PATH, entry) {
  const absPath = path.resolve(ledgerPath || DEFAULT_LEDGER_PATH);
  let lastValidId = null;

  if (fs.existsSync(absPath)) {
    const raw = fs.readFileSync(absPath, 'utf8');
    const lines = raw.split(/\r?\n/);
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i].trim();
      if (!line) continue;
      try {
        const parsed = JSON.parse(line);
        if (parsed?.provenance?.entryId) {
          lastValidId = parsed.provenance.entryId;
          break;
        }
      } catch {
        // skip corrupted trailing line when finding parent
      }
    }
  }

  const chained = {
    ...entry,
    provenance: {
      ...entry.provenance,
      parentEntryId: entry.provenance?.parentEntryId ?? lastValidId
    }
  };

  fs.mkdirSync(path.dirname(absPath), { recursive: true });
  fs.appendFileSync(absPath, `${JSON.stringify(chained)}\n`, 'utf8');
  return { path: absPath, entry: chained };
}

function evaluateFreshness(targetFiles, cwd) {
  if (!Array.isArray(targetFiles) || targetFiles.length === 0) {
    return { freshness: 'untracked', staleFiles: [] };
  }
  const staleFiles = [];
  for (const tf of targetFiles) {
    if (!tf?.path || !tf?.sha256) continue;
    const abs = path.resolve(cwd || process.cwd(), tf.path);
    const curHash = sha256File(abs);
    if (!curHash || curHash !== tf.sha256) {
      staleFiles.push(tf.path);
    }
  }
  return {
    freshness: staleFiles.length === 0 ? 'current' : 'historical',
    staleFiles
  };
}

/**
 * Inspect an append-only `mousetrap-ledger/1` NDJSON file, computing:
 *   - Per-entry freshness (`current` | `historical` | `untracked`) via SHA-256
 *   - Comparability (`comparableWithPrev`) via `workloadFingerprint`
 *   - Active invariants, rejected dead-ends (negative evidence), residual uncertainty, and timeline.
 */
export function inspectLedger(ledgerPath = DEFAULT_LEDGER_PATH, { cwd = process.cwd() } = {}) {
  const absPath = path.resolve(cwd || process.cwd(), ledgerPath || DEFAULT_LEDGER_PATH);
  const warnings = [];

  if (!fs.existsSync(absPath)) {
    return {
      schemaVersion: LEDGER_SCHEMA_VERSION,
      exists: false,
      ledgerPath: absPath,
      totalEntries: 0,
      warnings: [`Ledger file not found: ${absPath}`],
      latestEntry: null,
      latestAccepted: null,
      activeInvariants: null,
      rejectedPaths: [],
      residualUncertainty: [],
      timeline: []
    };
  }

  const raw = fs.readFileSync(absPath, 'utf8');
  const lines = raw.split(/\r?\n/);
  const parsedEntries = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    try {
      const obj = JSON.parse(line);
      if (!obj || typeof obj !== 'object' || obj.schemaVersion !== LEDGER_SCHEMA_VERSION) {
        warnings.push(`Line ${i + 1}: unexpected schemaVersion "${obj?.schemaVersion}" (expected "${LEDGER_SCHEMA_VERSION}").`);
        continue;
      }
      parsedEntries.push(obj);
    } catch (err) {
      warnings.push(`Line ${i + 1}: malformed JSONL entry skipped (${err.message}).`);
    }
  }

  const byId = new Map();
  const timeline = [];

  for (let i = 0; i < parsedEntries.length; i++) {
    const e = parsedEntries[i];
    const { freshness, staleFiles } = evaluateFreshness(e.provenance?.targetFiles, cwd);
    const parent = e.provenance?.parentEntryId ? byId.get(e.provenance.parentEntryId) : (i > 0 ? parsedEntries[i - 1] : null);

    let comparableWithPrev = true;
    let nonComparableReason = null;
    if (parent) {
      if (parent.provenance?.workloadFingerprint !== e.provenance?.workloadFingerprint) {
        comparableWithPrev = false;
        nonComparableReason = `workloadFingerprint changed vs parent ${parent.provenance?.entryId || 'prev'} (mode/profile/stages/workloadId differed).`;
      }
    }

    const enriched = {
      ...e,
      freshness,
      ...(staleFiles.length > 0 ? { staleFiles } : {}),
      comparableWithPrev,
      ...(nonComparableReason ? { nonComparableReason } : {})
    };
    if (e.provenance?.entryId) byId.set(e.provenance.entryId, e);
    timeline.push(enriched);
  }

  const latestEntry = timeline.length > 0 ? timeline[timeline.length - 1] : null;
  let latestAccepted = null;
  for (let i = timeline.length - 1; i >= 0; i--) {
    if (timeline[i].outcome === 'accepted' || timeline[i].outcome === 'baseline') {
      latestAccepted = timeline[i];
      break;
    }
  }

  const refForInvariants = latestAccepted || latestEntry;
  const activeInvariants = refForInvariants
    ? {
        fromEntryId: refForInvariants.provenance?.entryId || null,
        freshness: refForInvariants.freshness,
        safetyBlockRules: refForInvariants.receipts?.safetyBlockRules || [],
        orderingContracts: refForInvariants.receipts?.orderingContracts || null,
        sloContract: refForInvariants.receipts?.sloContract || null,
        equivalence: refForInvariants.receipts?.equivalence || null
      }
    : null;

  const rejectedPaths = timeline
    .filter(e => e.outcome === 'rejected_by_gate' || e.outcome === 'rejected_by_tradeoff')
    .map(e => ({
      entryId: e.provenance?.entryId || null,
      timestamp: e.provenance?.timestamp || null,
      outcome: e.outcome,
      gateExitCode: e.receipts?.gateExitCode ?? null,
      status: e.receipts?.status || null,
      verdict: e.receipts?.verdict || null,
      costs: e.metricsDelta?.costs || [],
      gains: e.metricsDelta?.gains || [],
      decidedBy: e.judgment?.decidedBy || 'machine',
      decisionNote: e.judgment?.decisionNote || null,
      freshness: e.freshness
    }));

  const residualUncertainty = Array.isArray(latestEntry?.judgment?.uncertainty)
    ? latestEntry.judgment.uncertainty
    : [];

  return {
    schemaVersion: LEDGER_SCHEMA_VERSION,
    exists: true,
    ledgerPath: absPath,
    totalEntries: timeline.length,
    warnings,
    latestEntry,
    latestAccepted,
    activeInvariants,
    rejectedPaths,
    residualUncertainty,
    timeline
  };
}

/**
 * Format an `inspectLedger()` view as concise Markdown.
 */
export function formatLedgerMarkdown(view) {
  const out = [];
  out.push(`# MouseTrap System Evidence Ledger`);
  out.push(`- **Path**: \`${view.ledgerPath}\` | **Entries**: ${view.totalEntries} | **Exists**: ${view.exists ? 'yes' : 'no'}`);
  if (view.warnings?.length > 0) {
    for (const w of view.warnings) out.push(`- **Warning**: ${w}`);
  }
  out.push('');

  if (view.activeInvariants) {
    const inv = view.activeInvariants;
    out.push('## Active Invariants');
    out.push(`- **Reference Entry**: \`${inv.fromEntryId}\` (freshness: \`${inv.freshness}\`)`);
    if (inv.safetyBlockRules?.length > 0) {
      out.push(`- **Safety Block Rules**: ${inv.safetyBlockRules.map(r => `\`${r}\``).join(', ')}`);
    }
    if (inv.orderingContracts) {
      const oc = inv.orderingContracts;
      out.push(`- **Ordering Contracts**: total=${oc.total}, violated=${oc.violated}, fragile=${oc.fragile}, unverified=${oc.unverified}${oc.minMarginUs != null ? `, minMargin=${oc.minMarginUs} us` : ''}`);
    }
    if (inv.sloContract) {
      out.push(`- **SLO Contract**: \`${JSON.stringify(inv.sloContract)}\``);
    }
    if (inv.equivalence) {
      const eq = inv.equivalence;
      out.push(`- **Equivalence Boundary**: pass=${eq.pass}, cases=${eq.casesTested ?? '-'}, rtol=${eq.rtol ?? '-'}, atol=${eq.atol ?? '-'}, contractWeakened=${eq.contractWeakened}`);
    }
    out.push('');
  }

  if (view.rejectedPaths?.length > 0) {
    out.push(`## Rejected Paths (Negative Evidence · ${view.rejectedPaths.length})`);
    for (const r of view.rejectedPaths) {
      const costStr = r.costs?.length > 0 ? r.costs.join('; ') : (r.status || '-');
      const noteStr = r.decisionNote ? ` — **Note**: "${r.decisionNote}"` : '';
      out.push(`- \`${r.entryId}\` (${r.timestamp}) **[${r.outcome}]** (exit=${r.gateExitCode}, freshness=\`${r.freshness}\`, by=${r.decidedBy}): ${costStr}${noteStr}`);
    }
    out.push('');
  }

  if (view.timeline?.length > 0) {
    out.push('## Time-Axis Timeline');
    out.push('| Entry | Outcome | Status | Exit | Freshness | Comparable | Wall (us) | p50 / p99 (us) | Gains / Costs |');
    out.push('|---|---|---|---:|---|---|---:|---|---|');
    for (const e of view.timeline) {
      const gc = [
        ...(e.metricsDelta?.gains || []).slice(0, 1).map(g => `+ ${g}`),
        ...(e.metricsDelta?.costs || []).slice(0, 1).map(c => `- ${c}`)
      ].join(' / ') || '-';
      out.push(
        `| \`${e.provenance?.entryId}\` | \`${e.outcome}\` | \`${e.receipts?.status}\` | ${e.receipts?.gateExitCode ?? 0} | \`${e.freshness}\` | ${e.comparableWithPrev ? 'yes' : 'no'} | ${e.metricsDelta?.wallUs ?? '-'} | ${e.metricsDelta?.p50Us ?? '-'} / ${e.metricsDelta?.p99Us ?? '-'} | ${gc} |`
      );
    }
    out.push('');
  }

  if (view.residualUncertainty?.length > 0) {
    out.push('## Residual Uncertainty');
    for (const u of view.residualUncertainty) out.push(`- ${u}`);
    out.push('');
  }

  return out.join('\n');
}

function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Render a standalone single-file HTML view of the Time-Axis System Evidence Ledger.
 */
export function exportLedgerHtml(view) {
  const inv = view.activeInvariants;
  const invHtml = inv
    ? `<section class="card"><h2>Active Invariants</h2>
        <p><strong>Reference:</strong> <code>${escHtml(inv.fromEntryId)}</code> · freshness: <span class="badge">${escHtml(inv.freshness)}</span></p>
        ${inv.safetyBlockRules?.length ? `<p><strong>Safety Block Rules:</strong> ${inv.safetyBlockRules.map(r => `<code>${escHtml(r)}</code>`).join(', ')}</p>` : ''}
        ${inv.orderingContracts ? `<p><strong>Ordering Contracts:</strong> total=${escHtml(inv.orderingContracts.total)}, violated=${escHtml(inv.orderingContracts.violated)}, fragile=${escHtml(inv.orderingContracts.fragile)}, unverified=${escHtml(inv.orderingContracts.unverified)}</p>` : ''}
        ${inv.sloContract ? `<p><strong>SLO Contract:</strong> <code>${escHtml(JSON.stringify(inv.sloContract))}</code></p>` : ''}
      </section>`
    : '';

  const rejRows = (view.rejectedPaths || []).map(r =>
    `<li><code>${escHtml(r.entryId)}</code> <strong>[${escHtml(r.outcome)}]</strong> (exit=${escHtml(r.gateExitCode)}, freshness=${escHtml(r.freshness)}, by=${escHtml(r.decidedBy)}): ${escHtml((r.costs || []).join('; ') || r.status)}${r.decisionNote ? ` — <em>"${escHtml(r.decisionNote)}"</em>` : ''}</li>`
  ).join('\n');

  const tlRows = (view.timeline || []).map(e =>
    `<tr><td class="mono">${escHtml(e.provenance?.entryId)}</td><td>${escHtml(e.outcome)}</td><td>${escHtml(e.receipts?.status)}</td><td class="num">${escHtml(e.receipts?.gateExitCode ?? 0)}</td><td>${escHtml(e.freshness)}</td><td>${e.comparableWithPrev ? 'yes' : 'no'}</td><td class="num">${escHtml(e.metricsDelta?.wallUs ?? '-')}</td><td class="num">${escHtml(e.metricsDelta?.p50Us ?? '-')} / ${escHtml(e.metricsDelta?.p99Us ?? '-')}</td></tr>`
  ).join('\n');

  const uncHtml = (view.residualUncertainty || []).map(u => `<li>${escHtml(u)}</li>`).join('\n');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MouseTrap System Evidence Ledger</title>
<style>
  body { margin:0; padding:24px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f1419; color:#e6edf3; }
  .wrap { max-width:1180px; margin:0 auto; }
  .card { background:#161d26; border:1px solid #273240; border-radius:10px; padding:16px 20px; margin-bottom:16px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #273240; }
  .num { text-align:right; }
  .mono { font-family:ui-monospace,Consolas,monospace; font-size:12px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; background:#1b3554; color:#79c0ff; font-size:11px; font-weight:700; }
  .rej { border-color:#7f1d1d; }
</style>
</head>
<body>
<div class="wrap">
  <h1>MouseTrap · Time-Axis System Evidence Ledger</h1>
  <p class="mono">${escHtml(view.ledgerPath)} · ${escHtml(view.totalEntries)} entries</p>
  ${invHtml}
  ${rejRows ? `<section class="card rej"><h2>Rejected Paths (Negative Evidence)</h2><ul>${rejRows}</ul></section>` : ''}
  <section class="card">
    <h2>Time-Axis Timeline</h2>
    <table><thead><tr><th>Entry</th><th>Outcome</th><th>Status</th><th class="num">Exit</th><th>Freshness</th><th>Comparable</th><th class="num">Wall (us)</th><th class="num">p50 / p99</th></tr></thead><tbody>${tlRows}</tbody></table>
  </section>
  ${uncHtml ? `<section class="card"><h2>Residual Uncertainty</h2><ul>${uncHtml}</ul></section>` : ''}
</div>
</body>
</html>`;
}
