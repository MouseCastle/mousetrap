import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  validateSystemProfile,
  loadSystemProfile,
  parseSystemChromeTrace,
  parseSystemMetricsJson
} from '../src/adapters/index.mjs';
import { analyzeSystemHarmony, diffSystemHarmony } from '../src/analyzer/system-harmony.mjs';
import { runAnalysis, runCheck, runDiffFiles } from '../src/core/engine.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const CLI_PATH = path.join(REPO_ROOT, 'src', 'cli.mjs');
const TEMPLATES_DIR = path.join(REPO_ROOT, 'templates', 'system');

function withTmpDir(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mousetrap-sys-'));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('1. mousetrap-system/1 strict validation rejects DAG cycles, duplicate stage.id, empty matchers, bad regex; all 3 templates pass', () => {
  // All 3 starter templates must validate cleanly
  const templateFiles = [
    'realtime-vision-pipeline.system.json',
    'multiprocess-ipc-serving.system.json',
    'multithreaded-worker-pool.system.json'
  ];
  for (const tf of templateFiles) {
    const loaded = loadSystemProfile(path.join(TEMPLATES_DIR, tf));
    assert.equal(loaded.schemaVersion, 'mousetrap-system/1');
    assert.ok(loaded.stages.length >= 3, `${tf} should declare >= 3 stages`);
  }

  // Reject DAG cycle
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      stages: [
        { id: 'a', kind: 'cpu', dependsOn: ['b'] },
        { id: 'b', kind: 'cpu', dependsOn: ['a'] }
      ]
    }),
    /cycle/i
  );

  // Reject duplicate stage.id
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      stages: [
        { id: 'dup', kind: 'cpu' },
        { id: 'dup', kind: 'ipc' }
      ]
    }),
    /duplicate/i
  );

  // Reject unknown dependsOn target
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      stages: [{ id: 'a', kind: 'cpu', dependsOn: ['missing'] }]
    }),
    /unknown stage/i
  );

  // Reject empty matcher in traceMapping
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      stages: [{ id: 'a', kind: 'cpu' }],
      traceMapping: [{ stageId: 'a', subRole: 'service' }]
    }),
    /at least one positive matcher/i
  );

  // Reject invalid regex in traceMapping
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      stages: [{ id: 'a', kind: 'cpu' }],
      traceMapping: [{ stageId: 'a', subRole: 'service', nameRegex: '[unclosed' }]
    }),
    /invalid regex/i
  );

  // Reject unknown top-level key
  assert.throws(
    () => validateSystemProfile({
      schemaVersion: 'mousetrap-system/1',
      mysteryKey: true,
      stages: [{ id: 'a', kind: 'cpu' }]
    }),
    /unknown key/i
  );
});

test('2. Objective-agnostic SLO contrast: high util (95%) + tail amplification -> exit 0 without sloContract, exit 2 with declared sloContract.maxP99Us', () => {
  withTmpDir(dir => {
    const metricsDoc = {
      schemaVersion: 'mousetrap-system-metrics/1',
      collectionMethod: 'kernel_ebpf',
      wallUs: 100000,
      throughputOpsPerSec: 1200,
      peakConcurrentCpuThreads: 6,
      e2eSamplesUs: [3000, 3100, 3200, 3050, 3150, 3100, 3200, 3100, 3150, 3250, 3100, 13400],
      stages: [
        {
          id: 'worker',
          serviceUs: 95000,
          queueWaitUs: 4000,
          lockWaitUs: 500,
          serviceSamplesUs: [3000, 3100, 3200, 3050, 3150, 3100, 3200, 3100, 3150, 3250, 3100, 13400],
          droppedItems: 0
        }
      ]
    };

    const profileNoSlo = {
      schemaVersion: 'mousetrap-system/1',
      name: 'worker-no-slo',
      host: { physicalCores: 8 },
      stages: [{ id: 'worker', kind: 'cpu', outputCritical: true }]
    };
    const profileWithSlo = {
      ...profileNoSlo,
      name: 'worker-with-slo',
      sloContract: { maxP99Us: 10000, minHeadroomPct: 15, dropPolicy: 'none' }
    };

    const metricsPath = path.join(dir, 'metrics.json');
    const noSloPath = path.join(dir, 'no_slo.system.json');
    const withSloPath = path.join(dir, 'with_slo.system.json');
    const htmlPath = path.join(dir, 'report.html');
    fs.writeFileSync(metricsPath, JSON.stringify(metricsDoc, null, 2));
    fs.writeFileSync(noSloPath, JSON.stringify(profileNoSlo, null, 2));
    fs.writeFileSync(withSloPath, JSON.stringify(profileWithSlo, null, 2));

    // Without sloContract: DECISION_REQUIRED, zero contractViolations, decisionPoints populated, CLI check exits 0
    const resNoSlo = runAnalysis({
      systemMetricsPath: metricsPath,
      systemProfilePath: noSloPath,
      exportHtmlPath: htmlPath
    });
    assert.equal(resNoSlo.report.systemHarmony.status, 'DECISION_REQUIRED');
    assert.equal(resNoSlo.report.systemHarmony.contractViolations.length, 0);
    assert.ok(resNoSlo.report.systemHarmony.observations.some(o => o.code === 'HIGH_UTIL_TAIL_AMPLIFICATION'));
    assert.ok(resNoSlo.report.systemHarmony.decisionPoints.length > 0);
    assert.ok(fs.existsSync(htmlPath));
    assert.ok(fs.readFileSync(htmlPath, 'utf8').includes('System Harmony Evidence'));

    const cliNoSlo = spawnSync(process.execPath, [
      CLI_PATH, 'check', '--system-metrics', metricsPath, '--system-profile', noSloPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(cliNoSlo.status, 0, `expected exit 0 without sloContract, got ${cliNoSlo.status}: ${cliNoSlo.stdout} ${cliNoSlo.stderr}`);
    const cliNoSloJson = JSON.parse(cliNoSlo.stdout);
    assert.equal(cliNoSloJson.pass, true);
    assert.ok(Array.isArray(cliNoSloJson.agentPlan.decisionPoints) && cliNoSloJson.agentPlan.decisionPoints.length > 0);

    // With declared sloContract: SLO_CONTRACT_VIOLATED, CLI check exits 2
    const cliWithSlo = spawnSync(process.execPath, [
      CLI_PATH, 'check', '--system-metrics', metricsPath, '--system-profile', withSloPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(cliWithSlo.status, 2, `expected exit 2 with violated sloContract, got ${cliWithSlo.status}`);
    const cliWithSloJson = JSON.parse(cliWithSlo.stdout);
    assert.equal(cliWithSloJson.pass, false);
    assert.equal(cliWithSloJson.agentPlan.status, 'CONTRACT_FAILED');
    assert.ok(cliWithSloJson.reasons.some(r => r.includes('SYS_SLO_CONTRACT_VIOLATION')));
  });
});

test('3. System Harmony diff tradeoff ledger & marginal elasticity: tradeoff exits 0 without SLO, exits 2 with SLO or pure dominated regression', () => {
  withTmpDir(dir => {
    const baseMetrics = {
      schemaVersion: 'mousetrap-system-metrics/1',
      collectionMethod: 'lockfree_ring',
      wallUs: 100000,
      throughputOpsPerSec: 1000,
      peakConcurrentCpuThreads: 8,
      e2eSamplesUs: [3900, 4000, 4000, 4050, 4000, 4100, 4000, 4000, 4050, 6000],
      stages: [{ id: 'serve', serviceUs: 70000, serviceSamplesUs: [3900, 4000, 4000, 4050, 4000, 4100, 4000, 4000, 4050, 6000] }]
    };
    const tradeoffHeadMetrics = {
      schemaVersion: 'mousetrap-system-metrics/1',
      collectionMethod: 'lockfree_ring',
      wallUs: 85000,
      throughputOpsPerSec: 1250,
      peakConcurrentCpuThreads: 12,
      e2eSamplesUs: [3400, 3500, 3500, 3500, 3550, 3500, 3500, 3500, 3550, 18000],
      stages: [{ id: 'serve', serviceUs: 78000, serviceSamplesUs: [3400, 3500, 3500, 3500, 3550, 3500, 3500, 3500, 3550, 18000] }]
    };
    const dominatedHeadMetrics = {
      schemaVersion: 'mousetrap-system-metrics/1',
      collectionMethod: 'lockfree_ring',
      wallUs: 130000,
      throughputOpsPerSec: 750,
      peakConcurrentCpuThreads: 8,
      e2eSamplesUs: [5400, 5500, 5500, 5500, 5550, 5500, 5500, 5500, 5550, 22000],
      stages: [{ id: 'serve', serviceUs: 115000, serviceSamplesUs: [5400, 5500, 5500, 5500, 5550, 5500, 5500, 5500, 5550, 22000] }]
    };

    const profileNoSlo = {
      schemaVersion: 'mousetrap-system/1',
      name: 'serve-no-slo',
      host: { physicalCores: 8 },
      stages: [{ id: 'serve', kind: 'cpu', outputCritical: true }]
    };
    const profileWithSlo = {
      ...profileNoSlo,
      name: 'serve-with-slo',
      sloContract: { maxP99Us: 10000 }
    };

    const baseMPath = path.join(dir, 'base_m.json');
    const tradeMPath = path.join(dir, 'trade_m.json');
    const domMPath = path.join(dir, 'dom_m.json');
    const noSloPath = path.join(dir, 'no_slo.json');
    const withSloPath = path.join(dir, 'with_slo.json');
    const baseIrPath = path.join(dir, 'base_ir.json');
    const tradeIrPath = path.join(dir, 'trade_ir.json');
    const domIrPath = path.join(dir, 'dom_ir.json');

    fs.writeFileSync(baseMPath, JSON.stringify(baseMetrics));
    fs.writeFileSync(tradeMPath, JSON.stringify(tradeoffHeadMetrics));
    fs.writeFileSync(domMPath, JSON.stringify(dominatedHeadMetrics));
    fs.writeFileSync(noSloPath, JSON.stringify(profileNoSlo));
    fs.writeFileSync(withSloPath, JSON.stringify(profileWithSlo));

    runAnalysis({ systemMetricsPath: baseMPath, systemProfilePath: noSloPath, outJsonPath: baseIrPath });
    runAnalysis({ systemMetricsPath: tradeMPath, systemProfilePath: noSloPath, outJsonPath: tradeIrPath });
    runAnalysis({ systemMetricsPath: domMPath, systemProfilePath: noSloPath, outJsonPath: domIrPath });

    // Tradeoff without SLO: tradeoffDetected === true, gains & costs both non-empty, regressions empty, exit 0
    const tradeDiff = runDiffFiles(baseIrPath, tradeIrPath);
    assert.equal(tradeDiff.diff.regressions.length, 0);
    assert.equal(tradeDiff.diff.systemHarmonyDiff.tradeoffDetected, true);
    assert.ok(tradeDiff.diff.systemHarmonyDiff.tradeoffLedger.gains.length > 0);
    assert.ok(tradeDiff.diff.systemHarmonyDiff.tradeoffLedger.costs.length > 0);
    assert.ok(tradeDiff.diff.systemHarmonyDiff.marginalElasticity != null);
    assert.ok(tradeDiff.diff.systemHarmonyDiff.decisionPoints.length > 0);
    assert.ok(tradeDiff.markdown.includes('Tradeoff Ledger'));

    const tradeCheck = runCheck({
      systemMetricsPath: tradeMPath,
      systemProfilePath: noSloPath,
      baselinePath: baseIrPath
    });
    assert.equal(tradeCheck.exitCode, 0);
    assert.equal(tradeCheck.pass, true);

    // Same tradeoff WITH sloContract.maxP99Us = 10000 -> exit 2 (SYS_SLO_CONTRACT_VIOLATION)
    const sloCheck = runCheck({
      systemMetricsPath: tradeMPath,
      systemProfilePath: withSloPath,
      baselinePath: baseIrPath
    });
    assert.equal(sloCheck.exitCode, 2);
    assert.ok(sloCheck.reasons.some(r => r.includes('SYS_SLO_CONTRACT_VIOLATION')));

    // Pure dominated regression (p50, p99, throughput all worse) -> exit 2 (SYS_DOMINATED_REGRESSION)
    const domDiff = runDiffFiles(baseIrPath, domIrPath);
    assert.ok(domDiff.diff.regressions.some(r => r.includes('SYS_DOMINATED_REGRESSION')));
    const domCheck = runCheck({
      systemMetricsPath: domMPath,
      systemProfilePath: noSloPath,
      baselinePath: baseIrPath
    });
    assert.equal(domCheck.exitCode, 2);
  });
});

test('4. Case A/B decision material: cross-lane non-critical contention, sweep-line CPU oversubscription, and copy-based vs zero-copy IPC', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    name: 'case-ab-pipeline',
    host: { physicalCores: 8 },
    stages: [
      {
        id: 'critical_infer',
        kind: 'cpu',
        outputCritical: true,
        channelOut: { transport: 'socket', zeroCopy: false }
      },
      {
        id: 'shm_stage',
        kind: 'ipc',
        outputCritical: true,
        dependsOn: ['critical_infer'],
        channelOut: { transport: 'shm', zeroCopy: true }
      },
      {
        id: 'bg_viz',
        kind: 'cpu',
        outputCritical: false
      }
    ],
    traceMapping: [
      { stageId: 'critical_infer', subRole: 'service', nameRegex: '^infer_step$' },
      { stageId: 'critical_infer', subRole: 'ipc_serialize', nameRegex: '^sock_marshal$' },
      { stageId: 'shm_stage', subRole: 'ipc_transfer', nameRegex: '^shm_handoff$' },
      { stageId: 'bg_viz', subRole: 'noise_worker', nameRegex: '^viz_render$' }
    ]
  });

  const traceEvents = [];
  // 6 quiet critical_infer iterations (100 us each) + sock_marshal (400 us each)
  for (let i = 0; i < 6; i++) {
    traceEvents.push({ ph: 'X', name: 'infer_step', cat: 'app', pid: 1, tid: 10, ts: i * 1000, dur: 100 });
    traceEvents.push({ ph: 'X', name: 'sock_marshal', cat: 'ipc', pid: 1, tid: 10, ts: i * 1000 + 120, dur: 400 });
  }
  // 6 contended critical_infer iterations (250 us each) overlapping bg_viz noise_worker + sock_marshal (450 us each)
  for (let i = 0; i < 6; i++) {
    const baseTs = 6500 + i * 1000;
    traceEvents.push({ ph: 'X', name: 'infer_step', cat: 'app', pid: 1, tid: 10, ts: baseTs, dur: 250 });
    traceEvents.push({ ph: 'X', name: 'viz_render', cat: 'app', pid: 2, tid: 20, ts: baseTs - 20, dur: 300 });
    traceEvents.push({ ph: 'X', name: 'sock_marshal', cat: 'ipc', pid: 1, tid: 10, ts: baseTs + 260, dur: 450 });
    traceEvents.push({ ph: 'X', name: 'shm_handoff', cat: 'ipc', pid: 1, tid: 11, ts: baseTs + 720, dur: 250 });
  }
  // 12 concurrent CPU threads at ts=13000 (exceeds physicalCores=8)
  for (let t = 0; t < 12; t++) {
    traceEvents.push({ ph: 'X', name: 'infer_step', cat: 'app', pid: 3, tid: 100 + t, ts: 13000, dur: 50 });
  }

  const normalized = parseSystemChromeTrace({ metadata: { collectionMethod: 'kernel_ebpf' }, traceEvents }, profile);
  const res = analyzeSystemHarmony({ normalized, profile });

  assert.equal(res.evidence.contentionAndHeadroom.peakConcurrentCpuThreads, 12);
  assert.equal(res.evidence.contentionAndHeadroom.coreHeadroom, -4);
  assert.ok(res.observations.some(o => o.code === 'THREAD_OVERSUBSCRIPTION_OBSERVED'));

  const cross = res.evidence.contentionAndHeadroom.crossLaneContention.find(c => c.stageId === 'critical_infer');
  assert.ok(cross && cross.slowdownRatio >= 2.0, `expected >= 2.0x cross-lane slowdown, got ${cross?.slowdownRatio}`);
  assert.ok(res.observations.some(o => o.code === 'CROSS_LANE_SLOWDOWN_OBSERVED'));
  assert.ok(res.evidence.contentionAndHeadroom.nonCriticalFootprint.some(n => n.id === 'bg_viz'));

  // Copy-based socket stage flagged, zero-copy shm stage NOT flagged
  assert.ok(res.observations.some(o => o.code === 'COPY_BASED_IPC_OVERHEAD' && o.stageId === 'critical_infer'));
  assert.ok(!res.observations.some(o => o.code === 'COPY_BASED_IPC_OVERHEAD' && o.stageId === 'shm_stage'));

  // Verify < 5 sample cross-lane abstention (slowdownRatio === null)
  const smallTrace = {
    metadata: { collectionMethod: 'kernel_ebpf' },
    traceEvents: [
      { ph: 'X', name: 'infer_step', cat: 'app', pid: 1, tid: 10, ts: 0, dur: 100 },
      { ph: 'X', name: 'infer_step', cat: 'app', pid: 1, tid: 10, ts: 1000, dur: 300 },
      { ph: 'X', name: 'viz_render', cat: 'app', pid: 2, tid: 20, ts: 980, dur: 350 }
    ]
  };
  const smallNorm = parseSystemChromeTrace(smallTrace, profile);
  const smallCross = smallNorm.crossLaneContention.find(c => c.stageId === 'critical_infer');
  assert.equal(smallCross.slowdownRatio, null, 'must abstain (null) when < 5 samples per bucket');
});

test('5. Observer bias & sample reliability: userspace_probe + high event density emit observerBiasRisk=elevated; < 10 samples sets p99Reliable=false', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    stages: [{ id: 'fast', kind: 'cpu', outputCritical: true }],
    traceMapping: [{ stageId: 'fast', subRole: 'service', nameRegex: '^op$' }]
  });

  // 600 events in 0.5 ms on 1 thread -> 1200 events/ms/thread (> 500) + userspace_probe
  const denseEvents = [];
  for (let i = 0; i < 600; i++) {
    denseEvents.push({ ph: 'X', name: 'op', cat: 'app', pid: 1, tid: 1, ts: i * 0.8, dur: 0.4 });
  }
  const denseNorm = parseSystemChromeTrace({ metadata: { collectionMethod: 'userspace_probe' }, traceEvents: denseEvents }, profile);
  const denseRes = analyzeSystemHarmony({ normalized: denseNorm, profile });
  assert.equal(denseRes.evidence.observerBias.observerBiasRisk, 'elevated');
  assert.ok(denseRes.uncertainty.some(u => /userspace_probe/i.test(u)));
  assert.ok(denseRes.uncertainty.some(u => /event density/i.test(u)));

  // Low sample count (< 10) -> p99Reliable === false
  const lowSampleNorm = parseSystemMetricsJson({
    schemaVersion: 'mousetrap-system-metrics/1',
    collectionMethod: 'kernel_ebpf',
    wallUs: 10000,
    e2eSamplesUs: [100, 110, 120, 130, 140],
    stages: [{ id: 'fast', serviceUs: 5000, serviceSamplesUs: [100, 110, 120, 130, 140] }]
  }, profile);
  const lowSampleRes = analyzeSystemHarmony({ normalized: lowSampleNorm, profile });
  assert.equal(lowSampleRes.evidence.e2eSummary.p99Reliable, false);
  assert.ok(lowSampleRes.uncertainty.some(u => /<\s*10|p99Reliable=false/i.test(u)));
});

test('6. Zero-vendor/middleware-hardcoding audit on src/adapters/system/* and src/analyzer/system-harmony.mjs', () => {
  const coreFiles = [
    path.join(REPO_ROOT, 'src', 'adapters', 'system', 'profile.mjs'),
    path.join(REPO_ROOT, 'src', 'adapters', 'system', 'harmony-trace.mjs'),
    path.join(REPO_ROOT, 'src', 'analyzer', 'system-harmony.mjs')
  ];
  const forbidden = /\b(ros2|zenoh|dds|grpc|protobuf|zeromq|kafka|redis|rabbitmq|pytorch|tensorrt|opencv|ray|vllm)\b/i;
  for (const fp of coreFiles) {
    const text = fs.readFileSync(fp, 'utf8');
    const match = text.match(forbidden);
    assert.equal(match, null, `Forbidden middleware/vendor token "${match?.[0]}" found in ${path.relative(REPO_ROOT, fp)}`);
  }
});
