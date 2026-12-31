import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  LEDGER_SCHEMA_VERSION,
  buildLedgerEntry,
  appendLedgerEntry,
  inspectLedger,
  formatLedgerMarkdown,
  exportLedgerHtml
} from '../src/core/evidence-ledger.mjs';
import { runAnalysis, runCheck } from '../src/core/engine.mjs';
import { validateSystemProfile, parseSystemChromeTrace } from '../src/adapters/index.mjs';
import { analyzeSystemHarmony } from '../src/analyzer/system-harmony.mjs';
import { formatFullReportMarkdown } from '../src/report/markdown.mjs';
import { renderExportHtml } from '../src/report/export-html.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const CLI_PATH = path.join(REPO_ROOT, 'src', 'cli.mjs');

function withTmpDir(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mousetrap-ledger-'));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('1. 6-Block NDJSON chaining (parentEntryId) & workloadFingerprint comparability (true when unchanged, false when profile/workload changes)', () => {
  withTmpDir(dir => {
    const ledgerPath = path.join(dir, '.mousetrap', 'evidence-ledger.jsonl');
    const profA = {
      schemaVersion: 'mousetrap-system/1',
      name: 'pipe-v1',
      stages: [{ id: 'worker', kind: 'cpu', outputCritical: true }],
      traceMapping: [{ stageId: 'worker', subRole: 'service', nameRegex: '^work$' }]
    };
    const profB = {
      ...profA,
      name: 'pipe-v2',
      stages: [
        { id: 'worker', kind: 'cpu', outputCritical: true },
        { id: 'post', kind: 'cpu', outputCritical: true, dependsOn: ['worker'] }
      ]
    };
    const profAPath = path.join(dir, 'a.system.json');
    const profBPath = path.join(dir, 'b.system.json');
    const tracePath = path.join(dir, 'trace.json');
    fs.writeFileSync(profAPath, JSON.stringify(profA));
    fs.writeFileSync(profBPath, JSON.stringify(profB));
    fs.writeFileSync(tracePath, JSON.stringify({
      traceEvents: Array.from({ length: 12 }, (_, i) => ({ ph: 'X', name: 'work', pid: 1, tid: 1, ts: i * 1000, dur: 100 }))
    }));

    const r1 = runCheck({ systemTracePath: tracePath, systemProfilePath: profAPath, recordLedgerPath: ledgerPath });
    const r2 = runCheck({ systemTracePath: tracePath, systemProfilePath: profAPath, recordLedgerPath: ledgerPath });
    const r3 = runCheck({ systemTracePath: tracePath, systemProfilePath: profBPath, recordLedgerPath: ledgerPath });

    assert.equal(r1.ledgerEntry.schemaVersion, LEDGER_SCHEMA_VERSION);
    assert.equal(r1.ledgerEntry.provenance.parentEntryId, null);
    assert.equal(r2.ledgerEntry.provenance.parentEntryId, r1.ledgerEntry.provenance.entryId);
    assert.equal(r3.ledgerEntry.provenance.parentEntryId, r2.ledgerEntry.provenance.entryId);

    const view = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(view.totalEntries, 3);
    assert.equal(view.timeline[0].comparableWithPrev, true);
    assert.equal(view.timeline[1].comparableWithPrev, true);
    assert.equal(view.timeline[2].comparableWithPrev, false);
    assert.ok(view.timeline[2].nonComparableReason);
  });
});

test('2. Evidence Rot prevention: freshness is "current" while tracked file is unmodified, flips to "historical" after edit', () => {
  withTmpDir(dir => {
    const ledgerPath = path.join(dir, 'ledger.jsonl');
    const pyPath = path.join(dir, 'app.py');
    fs.writeFileSync(pyPath, [
      '# @mousetrap:order(kind=happens_before, before=load, after=run)',
      'def run(x):',
      '    return x + 1',
      ''
    ].join('\n'));

    const res = runAnalysis({ sourcePath: pyPath, staticOnly: true });
    const entry = buildLedgerEntry({ report: res.report, gateExitCode: 0, cwd: dir });
    appendLedgerEntry(ledgerPath, entry);

    const freshView = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(freshView.totalEntries, 1);
    assert.equal(freshView.timeline[0].freshness, 'current');
    assert.ok(freshView.activeInvariants.safetyBlockRules.includes('ORDERING_CONTRACT_MARKER'));

    // Modify tracked file -> Evidence Rot flips freshness to 'historical'
    fs.appendFileSync(pyPath, '# edited after measurement\n');
    const staleView = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(staleView.timeline[0].freshness, 'historical');
    assert.ok(staleView.timeline[0].staleFiles.length === 1);
  });
});

test('3. Negative Evidence (Anti-Amnesia): ORDERING_CONTRACT_VIOLATED (rejected_by_gate) and explicit rejected_by_tradeoff surface in rejectedPaths[]', () => {
  withTmpDir(dir => {
    const ledgerPath = path.join(dir, 'neg.jsonl');
    const profile = {
      schemaVersion: 'mousetrap-system/1',
      name: 'order-guard',
      stages: [
        { id: 'pre', kind: 'cpu', outputCritical: true },
        { id: 'inf', kind: 'gpu', outputCritical: true, dependsOn: ['pre'] }
      ],
      orderingContracts: [
        { id: 'pre_before_inf', kind: 'happens_before', beforeStage: 'pre', afterStage: 'inf', mechanism: 'spsc_ring' }
      ],
      traceMapping: [
        { stageId: 'pre', subRole: 'service', nameRegex: '^pre$' },
        { stageId: 'inf', subRole: 'service', nameRegex: '^inf$' }
      ]
    };
    const profPath = path.join(dir, 'p.system.json');
    const badTracePath = path.join(dir, 'bad.json');
    const okTracePath = path.join(dir, 'ok.json');
    fs.writeFileSync(profPath, JSON.stringify(profile));
    fs.writeFileSync(badTracePath, JSON.stringify({
      traceEvents: [
        { ph: 'X', name: 'pre', pid: 1, tid: 1, ts: 100, dur: 200, args: { seq_id: 1 } },
        { ph: 'X', name: 'inf', pid: 1, tid: 2, ts: 250, dur: 200, args: { seq_id: 1 } }
      ]
    }));
    fs.writeFileSync(okTracePath, JSON.stringify({
      traceEvents: [
        { ph: 'X', name: 'pre', pid: 1, tid: 1, ts: 100, dur: 200, args: { seq_id: 1 } },
        { ph: 'X', name: 'inf', pid: 1, tid: 2, ts: 600, dur: 200, args: { seq_id: 1 } }
      ]
    }));

    // 1) Gate-rejected attempt (exit 2)
    const gateFail = runCheck({
      systemTracePath: badTracePath,
      systemProfilePath: profPath,
      recordLedgerPath: ledgerPath
    });
    assert.equal(gateFail.exitCode, 2);
    assert.equal(gateFail.ledgerEntry.outcome, 'rejected_by_gate');

    // 2) Human/agent-rejected tradeoff attempt
    const tradeRej = runCheck({
      systemTracePath: okTracePath,
      systemProfilePath: profPath,
      recordLedgerPath: ledgerPath,
      outcome: 'rejected_by_tradeoff',
      decidedBy: 'human',
      decisionNote: 'Skipped batching=8 because p99 tail exceeded real-time camera budget'
    });
    assert.equal(tradeRej.exitCode, 0);
    assert.equal(tradeRej.ledgerEntry.outcome, 'rejected_by_tradeoff');

    const view = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(view.rejectedPaths.length, 2);
    assert.equal(view.rejectedPaths[0].outcome, 'rejected_by_gate');
    assert.equal(view.rejectedPaths[0].gateExitCode, 2);
    assert.equal(view.rejectedPaths[1].outcome, 'rejected_by_tradeoff');
    assert.equal(view.rejectedPaths[1].decidedBy, 'human');
    assert.match(view.rejectedPaths[1].decisionNote, /batching=8/);

    // 3) Regression: `analyze --record-ledger` (not just `check`) also records exitCode=2 & outcome='rejected_by_gate' on violation
    const analyzeLedgerPath = path.join(dir, 'analyze-neg.jsonl');
    runAnalysis({
      systemTracePath: badTracePath,
      systemProfilePath: profPath,
      recordLedgerPath: analyzeLedgerPath
    });
    const analyzeView = inspectLedger(analyzeLedgerPath, { cwd: dir });
    assert.equal(analyzeView.totalEntries, 1);
    assert.equal(analyzeView.timeline[0].receipts.gateExitCode, 2);
    assert.equal(analyzeView.timeline[0].outcome, 'rejected_by_gate');
    assert.equal(analyzeView.rejectedPaths.length, 1);
  });
});

test('4. Phase 2 audit fixes regression: Queue%/Lock% non-zero in Markdown & HTML + mutual_exclusion 0-side is unverified', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    name: 'audit-p2',
    stages: [
      { id: 'worker', kind: 'cpu', outputCritical: true },
      { id: 'teardown', kind: 'cpu', outputCritical: true }
    ],
    orderingContracts: [
      { id: 'work_vs_td', kind: 'mutual_exclusion', stageA: 'worker', stageB: 'teardown', mechanism: 'mutex' }
    ],
    traceMapping: [
      { stageId: 'worker', subRole: 'service', nameRegex: '^work$' },
      { stageId: 'worker', subRole: 'queue_wait', nameRegex: '^qwait$' },
      { stageId: 'worker', subRole: 'lock_wait', nameRegex: '^lwait$' },
      { stageId: 'teardown', subRole: 'service', nameRegex: '^td$' }
    ]
  });

  // Notice: zero `td` events -> mutual_exclusion must be `unverified`, NOT `ok`
  const norm = parseSystemChromeTrace({
    metadata: { collectionMethod: 'kernel_ebpf' },
    traceEvents: [
      { ph: 'X', name: 'work', pid: 1, tid: 1, ts: 0, dur: 400 },
      { ph: 'X', name: 'qwait', pid: 1, tid: 1, ts: 400, dur: 300 },
      { ph: 'X', name: 'lwait', pid: 1, tid: 1, ts: 700, dur: 300 }
    ]
  }, profile);

  const sys = analyzeSystemHarmony({ normalized: norm, profile });
  const mutexEval = sys.evidence.orderingSummary.find(o => o.id === 'work_vs_td');
  assert.equal(mutexEval.status, 'unverified');
  assert.ok(sys.uncertainty.some(u => /work_vs_td/.test(u) && /unverified/i.test(u)));

  const fakeReport = {
    schema: 'mousetrap-ir/0.4',
    mode: 'system-harmony',
    generatedAt: new Date().toISOString(),
    sourceFile: 'trace.json',
    systemHarmony: sys
  };
  const md = formatFullReportMarkdown(fakeReport);
  const html = renderExportHtml(fakeReport);
  // Queue% = 30%, Lock% = 30% (must NOT be 0%!)
  assert.ok(md.includes('| 30% | 30% |'), `expected 30% Queue% and Lock% in Markdown, got:\n${md}`);
  assert.ok(html.includes('>30%<'), 'expected 30% Queue%/Lock% in HTML export');
});

test('5. CLI E2E (check --record-ledger, ledger --json --export-html) and MCP mousetrap_ledger_status', () => {
  withTmpDir(dir => {
    const ledgerPath = path.join(dir, 'cli-ledger.jsonl');
    const htmlPath = path.join(dir, 'ledger.html');
    const profPath = path.join(dir, 'p.system.json');
    const tracePath = path.join(dir, 't.json');

    fs.writeFileSync(profPath, JSON.stringify({
      schemaVersion: 'mousetrap-system/1',
      name: 'cli-e2e',
      stages: [{ id: 'serve', kind: 'cpu', outputCritical: true }],
      traceMapping: [{ stageId: 'serve', subRole: 'service', nameRegex: '^serve$' }]
    }));
    fs.writeFileSync(tracePath, JSON.stringify({
      traceEvents: Array.from({ length: 10 }, (_, i) => ({ ph: 'X', name: 'serve', pid: 1, tid: 1, ts: i * 1000, dur: 100 }))
    }));

    const chk = spawnSync(process.execPath, [
      CLI_PATH, 'check',
      '--system-trace', tracePath,
      '--system-profile', profPath,
      '--record-ledger', ledgerPath,
      '--decision-note', 'Initial clean baseline',
      '--decided-by', 'agent',
      '--json'
    ], { encoding: 'utf8' });
    assert.equal(chk.status, 0, `check failed: ${chk.stderr} ${chk.stdout}`);
    assert.ok(fs.existsSync(ledgerPath));

    const led = spawnSync(process.execPath, [
      CLI_PATH, 'ledger', ledgerPath, '--json', '--export-html', htmlPath
    ], { encoding: 'utf8' });
    assert.equal(led.status, 0, `ledger cmd failed: ${led.stderr}`);
    const ledJson = JSON.parse(led.stdout);
    assert.equal(ledJson.totalEntries, 1);
    assert.equal(ledJson.timeline[0].judgment.decisionNote, 'Initial clean baseline');
    assert.equal(ledJson.timeline[0].judgment.decidedBy, 'agent');
    assert.ok(fs.existsSync(htmlPath));
    assert.ok(fs.readFileSync(htmlPath, 'utf8').includes('Time-Axis System Evidence Ledger'));

    // MCP mousetrap_ledger_status over stdio NDJSON
    const mcpReq = [
      JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
      JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'mousetrap_ledger_status', arguments: { ledgerPath, cwd: dir } } })
    ].join('\n') + '\n';
    const mcp = spawnSync(process.execPath, [CLI_PATH, 'mcp'], { input: mcpReq, encoding: 'utf8' });
    assert.equal(mcp.status, 0, `mcp failed: ${mcp.stderr}`);
    const respLines = mcp.stdout.trim().split('\n').map(l => JSON.parse(l));
    const toolResp = respLines.find(r => r.id === 2);
    assert.ok(toolResp && !toolResp.result?.isError);
    const payload = JSON.parse(toolResp.result.content[0].text);
    assert.equal(payload.totalEntries, 1);
    assert.ok(payload.markdown.includes('MouseTrap System Evidence Ledger'));
  });
});

test('6. Zero-vendor/middleware-hardcoding mechanical audit on src/core/evidence-ledger.mjs', () => {
  const fp = path.join(REPO_ROOT, 'src', 'core', 'evidence-ledger.mjs');
  const text = fs.readFileSync(fp, 'utf8');
  const forbidden = /\b(ros2|zenoh|dds|grpc|protobuf|zeromq|kafka|redis|rabbitmq|pytorch|tensorrt|opencv|ray|vllm)\b/i;
  const match = text.match(forbidden);
  assert.equal(match, null, `Forbidden middleware/vendor token "${match?.[0]}" found in src/core/evidence-ledger.mjs`);
});

test('7. v0.11.1: Fused source + --system-trace + --system-profile + --record-ledger hashes both source and profile (editing profile flips freshness to historical)', () => {
  withTmpDir(dir => {
    const ledgerPath = path.join(dir, 'fused.jsonl');
    const pyPath = path.join(dir, 'pipeline.py');
    const profPath = path.join(dir, 'pipe.system.json');
    const tracePath = path.join(dir, 'trace.json');

    fs.writeFileSync(pyPath, [
      '# @mousetrap:order(happens_before: pre -> run, mechanism: spsc_ring)',
      'def run(x):',
      '    return x',
      ''
    ].join('\n'));
    fs.writeFileSync(profPath, JSON.stringify({
      schemaVersion: 'mousetrap-system/1',
      name: 'fused-pipe',
      stages: [{ id: 'run', kind: 'cpu', outputCritical: true }],
      traceMapping: [{ stageId: 'run', subRole: 'service', nameRegex: '^run$' }]
    }, null, 2));
    fs.writeFileSync(tracePath, JSON.stringify({
      traceEvents: Array.from({ length: 10 }, (_, i) => ({ ph: 'X', name: 'run', pid: 1, tid: 1, ts: i * 1000, dur: 100 }))
    }));

    const res = runCheck({
      sourcePath: pyPath,
      staticOnly: true,
      systemTracePath: tracePath,
      systemProfilePath: profPath,
      recordLedgerPath: ledgerPath
    });
    assert.equal(res.exitCode, 0);
    assert.equal(res.ledgerEntry.provenance.targetFiles.length, 2, 'must track both source file and .system.json profile');

    const beforeEdit = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(beforeEdit.timeline[0].freshness, 'current');

    // Edit ONLY the .system.json profile -> freshness must flip to historical
    const updatedProf = JSON.parse(fs.readFileSync(profPath, 'utf8'));
    updatedProf.sloContract = { maxP99Us: 5000 };
    fs.writeFileSync(profPath, JSON.stringify(updatedProf, null, 2));

    const afterEdit = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(afterEdit.timeline[0].freshness, 'historical');
    assert.ok(afterEdit.timeline[0].staleFiles.some(f => f.endsWith('pipe.system.json')));
  });
});

test('8. v0.11.1: .cu file with --static --system-trace falls back gracefully when nvcc is missing (markers + systemHarmony + ledger intact)', () => {
  withTmpDir(dir => {
    const cuPath = path.join(dir, 'kernel_host.cu');
    const profPath = path.join(dir, 'gpu.system.json');
    const tracePath = path.join(dir, 'trace.json');
    const ledgerPath = path.join(dir, 'cu-ledger.jsonl');

    fs.writeFileSync(cuPath, [
      '// @mousetrap:order(happens_before: preproc -> infer, mechanism: spsc_ring)',
      '__global__ void scale_kernel(float* x, int n) {',
      '  int i = blockIdx.x * blockDim.x + threadIdx.x;',
      '  if (i < n) x[i] *= 2.0f;',
      '}',
      ''
    ].join('\n'));
    fs.writeFileSync(profPath, JSON.stringify({
      schemaVersion: 'mousetrap-system/1',
      name: 'cu-fallback',
      stages: [{ id: 'infer', kind: 'gpu', outputCritical: true }],
      traceMapping: [{ stageId: 'infer', subRole: 'service', nameRegex: '^scale_kernel$' }]
    }));
    fs.writeFileSync(tracePath, JSON.stringify({
      traceEvents: Array.from({ length: 10 }, (_, i) => ({ ph: 'X', name: 'scale_kernel', pid: 1, tid: 1, ts: i * 1000, dur: 120 }))
    }));

    const res = runCheck({
      sourcePath: cuPath,
      staticOnly: true,
      compilerPath: '/nonexistent/nvcc',
      systemTracePath: tracePath,
      systemProfilePath: profPath,
      recordLedgerPath: ledgerPath
    });
    assert.equal(res.exitCode, 0);
    assert.equal(res.report.ptxStatus, 'skipped-no-nvcc');
    assert.ok((res.report.warnings || []).some(w => /nvcc unavailable/i.test(w)));
    assert.equal(res.report.orderingMarkers.length, 1);
    assert.equal(res.report.orderingMarkers[0].before, 'preproc');
    assert.equal(res.report.systemHarmony.status, 'HARMONY_OBSERVED_CLEAN');
    assert.ok(res.report.agentPlan.safetyBlocks.some(b => b.rule === 'ORDERING_CONTRACT_MARKER'));

    const view = inspectLedger(ledgerPath, { cwd: dir });
    assert.equal(view.totalEntries, 1);
    assert.equal(view.timeline[0].provenance.targetFiles.length, 2);
  });
});

