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
    path.join(REPO_ROOT, 'src', 'adapters', 'system', 'order-markers.mjs'),
    path.join(REPO_ROOT, 'src', 'analyzer', 'system-harmony.mjs')
  ];
  const forbidden = /\b(ros2|zenoh|dds|grpc|protobuf|zeromq|kafka|redis|rabbitmq|pytorch|tensorrt|opencv|ray|vllm)\b/i;
  for (const fp of coreFiles) {
    const text = fs.readFileSync(fp, 'utf8');
    const match = text.match(forbidden);
    assert.equal(match, null, `Forbidden middleware/vendor token "${match?.[0]}" found in ${path.relative(REPO_ROOT, fp)}`);
  }
});

test('7. Phase 1 audit fixes: per-non-critical-stage slowdown attribution, seqId real E2E vs proxy uncertainty, and sink-stage throughput', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    name: 'audit-fix-pipeline',
    host: { physicalCores: 8 },
    stages: [
      { id: 'ingest', kind: 'cpu', outputCritical: true, dependsOn: [] },
      { id: 'sink', kind: 'cpu', outputCritical: true, dependsOn: ['ingest'] },
      { id: 'heavy_bg', kind: 'cpu', outputCritical: false },
      { id: 'harmless_bg', kind: 'cpu', outputCritical: false }
    ],
    traceMapping: [
      { stageId: 'ingest', subRole: 'service', nameRegex: '^ingest_op$' },
      { stageId: 'sink', subRole: 'service', nameRegex: '^sink_op$' },
      { stageId: 'heavy_bg', subRole: 'noise_worker', nameRegex: '^heavy_bg_op$' },
      { stageId: 'harmless_bg', subRole: 'noise_worker', nameRegex: '^harmless_bg_op$' }
    ]
  });

  // Trace WITH seq_id: 18 pipeline frames total (6 quiet, 6 overlapping heavy_bg -> 2.5x slower, 6 overlapping harmless_bg -> 1.0x)
  // Plus 200 high-frequency harmless_bg ticks (must NOT inflate throughputOpsPerSec!)
  const eventsWithSeq = [];
  for (let i = 0; i < 6; i++) {
    const t0 = i * 2000;
    eventsWithSeq.push({ ph: 'X', name: 'ingest_op', pid: 1, tid: 1, ts: t0, dur: 100, args: { seq_id: i } });
    eventsWithSeq.push({ ph: 'X', name: 'sink_op', pid: 1, tid: 2, ts: t0 + 150, dur: 100, args: { seq_id: i } });
  }
  for (let i = 6; i < 12; i++) {
    const t0 = i * 2000;
    eventsWithSeq.push({ ph: 'X', name: 'ingest_op', pid: 1, tid: 1, ts: t0, dur: 250, args: { seq_id: i } });
    eventsWithSeq.push({ ph: 'X', name: 'heavy_bg_op', pid: 2, tid: 10, ts: t0 - 10, dur: 280 });
    eventsWithSeq.push({ ph: 'X', name: 'sink_op', pid: 1, tid: 2, ts: t0 + 300, dur: 100, args: { seq_id: i } });
  }
  for (let i = 12; i < 18; i++) {
    const t0 = i * 2000;
    eventsWithSeq.push({ ph: 'X', name: 'ingest_op', pid: 1, tid: 1, ts: t0, dur: 100, args: { seq_id: i } });
    eventsWithSeq.push({ ph: 'X', name: 'harmless_bg_op', pid: 3, tid: 20, ts: t0 - 10, dur: 120 });
    eventsWithSeq.push({ ph: 'X', name: 'sink_op', pid: 1, tid: 2, ts: t0 + 150, dur: 100, args: { seq_id: i } });
  }
  // 200 extra high-frequency harmless_bg ticks in idle gap
  for (let k = 0; k < 200; k++) {
    eventsWithSeq.push({ ph: 'X', name: 'harmless_bg_op', pid: 3, tid: 20, ts: 36000 + k * 20, dur: 5 });
  }

  const normSeq = parseSystemChromeTrace({ metadata: { collectionMethod: 'kernel_ebpf' }, traceEvents: eventsWithSeq }, profile);
  const resSeq = analyzeSystemHarmony({ normalized: normSeq, profile });

  // Individual non-critical stage attribution: heavy_bg ~2.5x, harmless_bg ~1.0x
  const heavyFp = resSeq.evidence.contentionAndHeadroom.nonCriticalFootprint.find(n => n.id === 'heavy_bg');
  const harmlessFp = resSeq.evidence.contentionAndHeadroom.nonCriticalFootprint.find(n => n.id === 'harmless_bg');
  assert.ok(heavyFp.contentionSlowdownRatio >= 2.0, `expected heavy_bg >= 2.0x, got ${heavyFp.contentionSlowdownRatio}`);
  assert.ok(harmlessFp.contentionSlowdownRatio <= 1.1, `expected harmless_bg <= 1.1x, got ${harmlessFp.contentionSlowdownRatio}`);

  // Real seqId E2E: isProxySum === false, and p50 ~ 250 us (150 + 100)
  assert.equal(resSeq.evidence.e2eSummary.isProxySum, false);
  assert.equal(resSeq.evidence.e2eSummary.source, 'seqId');
  assert.ok(resSeq.evidence.e2eSummary.p50Us >= 240 && resSeq.evidence.e2eSummary.p50Us <= 260);

  // Sink throughput: 18 sink calls / ~0.04s = ~450 ops/s (NOT inflated by 206 harmless_bg ticks -> would be >5000 ops/s!)
  assert.ok(resSeq.throughputOpsPerSec < 1000, `throughput should reflect 18 sink ops, not 206 bg ticks; got ${resSeq.throughputOpsPerSec}`);

  // Trace WITHOUT seq_id: falls back to proxy sum with isProxySum === true + explicit uncertainty note
  const eventsNoSeq = eventsWithSeq.map(e => ({ ...e, args: undefined }));
  const normNoSeq = parseSystemChromeTrace({ metadata: { collectionMethod: 'kernel_ebpf' }, traceEvents: eventsNoSeq }, profile);
  const resNoSeq = analyzeSystemHarmony({ normalized: normNoSeq, profile });
  assert.equal(resNoSeq.evidence.e2eSummary.isProxySum, true);
  assert.ok(resNoSeq.uncertainty.some(u => /conservative sum proxy/i.test(u)));
});

test('8. orderingContracts (happens_before): clean -> exit 0, inversion -> ORDERING_CONTRACT_VIOLATED (exit 2), narrow margin + mechanism=none -> ORDERING_TIMING_FRAGILE (exit 0)', () => {
  withTmpDir(dir => {
    const profile = {
      schemaVersion: 'mousetrap-system/1',
      name: 'hb-pipeline',
      stages: [
        { id: 'preprocess', kind: 'cpu', outputCritical: true },
        { id: 'infer', kind: 'gpu', outputCritical: true, dependsOn: ['preprocess'] }
      ],
      orderingContracts: [
        {
          id: 'preprocess_before_infer',
          kind: 'happens_before',
          beforeStage: 'preprocess',
          afterStage: 'infer',
          mechanism: 'none',
          fragileMarginUs: 200
        }
      ],
      traceMapping: [
        { stageId: 'preprocess', subRole: 'service', nameRegex: '^pre$' },
        { stageId: 'infer', subRole: 'service', nameRegex: '^inf$' }
      ]
    };

    const profPath = path.join(dir, 'hb.system.json');
    fs.writeFileSync(profPath, JSON.stringify(profile, null, 2));

    // (a) Clean margin (500 us >= 200 us) -> HARMONY_OBSERVED_CLEAN, exit 0
    const cleanTracePath = path.join(dir, 'clean.json');
    const cleanEvents = [];
    for (let i = 0; i < 10; i++) {
      const t0 = i * 2000;
      cleanEvents.push({ ph: 'X', name: 'pre', pid: 1, tid: 1, ts: t0, dur: 200, args: { seq_id: i } });
      cleanEvents.push({ ph: 'X', name: 'inf', pid: 1, tid: 2, ts: t0 + 700, dur: 300, args: { seq_id: i } });
    }
    fs.writeFileSync(cleanTracePath, JSON.stringify({ traceEvents: cleanEvents }));
    const cleanCheck = runCheck({ systemTracePath: cleanTracePath, systemProfilePath: profPath });
    assert.equal(cleanCheck.exitCode, 0);
    assert.equal(cleanCheck.report.systemHarmony.status, 'HARMONY_OBSERVED_CLEAN');

    // (b) Inversion (infer starts 50 us before preprocess ends on seq_id=3) -> ORDERING_CONTRACT_VIOLATED, exit 2
    const invTracePath = path.join(dir, 'inv.json');
    const invEvents = cleanEvents.map(e => ({ ...e, args: { ...e.args } }));
    const targetInf = invEvents.find(e => e.name === 'inf' && e.args.seq_id === 3);
    targetInf.ts = 3 * 2000 + 150; // preprocess ends at 3*2000 + 200 -> 50 us inversion
    fs.writeFileSync(invTracePath, JSON.stringify({ traceEvents: invEvents }));
    const invCheck = runCheck({ systemTracePath: invTracePath, systemProfilePath: profPath });
    assert.equal(invCheck.exitCode, 2);
    assert.equal(invCheck.report.systemHarmony.status, 'ORDERING_CONTRACT_VIOLATED');
    assert.ok(invCheck.report.systemHarmony.contractViolations.some(v => v.code === 'ORDERING_CONTRACT_VIOLATED'));
    assert.ok(invCheck.reasons.some(r => r.includes('ORDERING_CONTRACT_VIOLATED')));

    // (c) Narrow margin (30 us < 200 us) with mechanism="none" -> ORDERING_TIMING_FRAGILE, exit 0 + sync options in decisionPoints
    const fragileTracePath = path.join(dir, 'fragile.json');
    const fragileEvents = cleanEvents.map(e => ({ ...e, args: { ...e.args } }));
    const fragInf = fragileEvents.find(e => e.name === 'inf' && e.args.seq_id === 4);
    fragInf.ts = 4 * 2000 + 230; // 30 us margin
    fs.writeFileSync(fragileTracePath, JSON.stringify({ traceEvents: fragileEvents }));
    const fragCheck = runCheck({ systemTracePath: fragileTracePath, systemProfilePath: profPath });
    assert.equal(fragCheck.exitCode, 0);
    assert.equal(fragCheck.report.systemHarmony.status, 'DECISION_REQUIRED');
    assert.ok(fragCheck.report.systemHarmony.observations.some(o => o.code === 'ORDERING_TIMING_FRAGILE'));
    assert.ok(fragCheck.report.systemHarmony.decisionPoints.some(d => /mutex|condition_variable|SPSC ring/i.test(d)));
  });
});

test('9. orderingContracts: monotonic_seq output inversion (exit 2) and mutual_exclusion concurrent overlap (exit 2)', () => {
  withTmpDir(dir => {
    const profile = {
      schemaVersion: 'mousetrap-system/1',
      name: 'mono-mutex',
      stages: [
        { id: 'postprocess', kind: 'cpu', outputCritical: true },
        { id: 'timer_tick', kind: 'cpu', outputCritical: true },
        { id: 'dialog_destroy', kind: 'cpu', outputCritical: true }
      ],
      orderingContracts: [
        { id: 'post_mono', kind: 'monotonic_seq', stage: 'postprocess', mechanism: 'none' },
        { id: 'timer_vs_destroy', kind: 'mutual_exclusion', stageA: 'timer_tick', stageB: 'dialog_destroy', mechanism: 'mutex' }
      ],
      traceMapping: [
        { stageId: 'postprocess', subRole: 'service', nameRegex: '^post$' },
        { stageId: 'timer_tick', subRole: 'service', nameRegex: '^tick$' },
        { stageId: 'dialog_destroy', subRole: 'service', nameRegex: '^destroy$' }
      ]
    };
    const profPath = path.join(dir, 'mm.system.json');
    fs.writeFileSync(profPath, JSON.stringify(profile));

    // Monotonic inversion: seq 2 finishes at ts=500 before seq 1 finishes at ts=800
    const monoTracePath = path.join(dir, 'mono_inv.json');
    fs.writeFileSync(monoTracePath, JSON.stringify({
      traceEvents: [
        { ph: 'X', name: 'post', pid: 1, tid: 1, ts: 100, dur: 700, args: { seq_id: 1 } },
        { ph: 'X', name: 'post', pid: 1, tid: 2, ts: 200, dur: 300, args: { seq_id: 2 } },
        { ph: 'X', name: 'post', pid: 1, tid: 1, ts: 900, dur: 100, args: { seq_id: 3 } }
      ]
    }));
    const monoCheck = runCheck({ systemTracePath: monoTracePath, systemProfilePath: profPath });
    assert.equal(monoCheck.exitCode, 2);
    assert.ok(monoCheck.report.systemHarmony.contractViolations.some(v => v.contractId === 'post_mono' && v.code === 'ORDERING_CONTRACT_VIOLATED'));

    // Mutual exclusion overlap: timer_tick [1000..1200] overlaps dialog_destroy [1150..1300]
    const mutexTracePath = path.join(dir, 'mutex_ov.json');
    fs.writeFileSync(mutexTracePath, JSON.stringify({
      traceEvents: [
        { ph: 'X', name: 'post', pid: 1, tid: 1, ts: 100, dur: 100, args: { seq_id: 1 } },
        { ph: 'X', name: 'post', pid: 1, tid: 1, ts: 300, dur: 100, args: { seq_id: 2 } },
        { ph: 'X', name: 'tick', pid: 1, tid: 1, ts: 1000, dur: 200 },
        { ph: 'X', name: 'destroy', pid: 1, tid: 2, ts: 1150, dur: 150 }
      ]
    }));
    const mutexCheck = runCheck({ systemTracePath: mutexTracePath, systemProfilePath: profPath });
    assert.equal(mutexCheck.exitCode, 2);
    assert.ok(mutexCheck.report.systemHarmony.contractViolations.some(v => v.contractId === 'timer_vs_destroy' && v.code === 'ORDERING_CONTRACT_VIOLATED'));
  });
});

test('10. diffSystemHarmony detects CONTRACT_WEAKENED when orderingContracts removed or sloContract.maxP99Us relaxed (exit 2)', () => {
  withTmpDir(dir => {
    const baseProfile = {
      schemaVersion: 'mousetrap-system/1',
      name: 'strict-base',
      sloContract: { maxP99Us: 5000, dropPolicy: 'none' },
      orderingContracts: [
        { id: 'hb_1', kind: 'happens_before', beforeStage: 'a', afterStage: 'b', mechanism: 'spsc_ring' }
      ],
      stages: [
        { id: 'a', kind: 'cpu', outputCritical: true },
        { id: 'b', kind: 'cpu', outputCritical: true, dependsOn: ['a'] }
      ],
      traceMapping: [
        { stageId: 'a', subRole: 'service', nameRegex: '^a_op$' },
        { stageId: 'b', subRole: 'service', nameRegex: '^b_op$' }
      ]
    };
    const weakenedProfile = {
      ...baseProfile,
      name: 'weakened-head',
      sloContract: { maxP99Us: 15000, dropPolicy: 'drop-oldest' },
      orderingContracts: []
    };

    const traceEvents = [];
    for (let i = 0; i < 12; i++) {
      const t0 = i * 2000;
      traceEvents.push({ ph: 'X', name: 'a_op', pid: 1, tid: 1, ts: t0, dur: 100, args: { seq_id: i } });
      traceEvents.push({ ph: 'X', name: 'b_op', pid: 1, tid: 2, ts: t0 + 400, dur: 100, args: { seq_id: i } });
    }

    const baseProfPath = path.join(dir, 'base.system.json');
    const weakProfPath = path.join(dir, 'weak.system.json');
    const tracePath = path.join(dir, 'trace.json');
    const baseIrPath = path.join(dir, 'base_ir.json');
    const weakIrPath = path.join(dir, 'weak_ir.json');
    fs.writeFileSync(baseProfPath, JSON.stringify(baseProfile));
    fs.writeFileSync(weakProfPath, JSON.stringify(weakenedProfile));
    fs.writeFileSync(tracePath, JSON.stringify({ traceEvents }));

    runAnalysis({ systemTracePath: tracePath, systemProfilePath: baseProfPath, outJsonPath: baseIrPath });
    runAnalysis({ systemTracePath: tracePath, systemProfilePath: weakProfPath, outJsonPath: weakIrPath });

    const diffRes = runDiffFiles(baseIrPath, weakIrPath);
    assert.equal(diffRes.diff.contractWeakened, true);
    assert.equal(diffRes.diff.systemHarmonyDiff.contractWeakened, true);
    assert.ok(diffRes.diff.regressions.some(r => r.startsWith('CONTRACT_WEAKENED:')));
    assert.ok(diffRes.diff.systemHarmonyDiff.contractWeakeningReasons.some(r => /orderingContract "hb_1"/i.test(r)));
    assert.ok(diffRes.diff.systemHarmonyDiff.contractWeakeningReasons.some(r => /maxP99Us 5000 -> 15000/i.test(r)));

    const checkRes = runCheck({
      systemTracePath: tracePath,
      systemProfilePath: weakProfPath,
      baselinePath: baseIrPath
    });
    assert.equal(checkRes.exitCode, 2);
    assert.equal(checkRes.agentPlan.status, 'CONTRACT_FAILED');
    assert.ok(checkRes.reasons.some(r => r.startsWith('CONTRACT_WEAKENED:')));
  });
});

test('11. Static inline @mousetrap:order(...) markers in C++ and Python surface in agentPlan.safetyBlocks (ORDERING_CONTRACT_MARKER)', () => {
  withTmpDir(dir => {
    const cppPath = path.join(dir, 'pipeline.cpp');
    fs.writeFileSync(cppPath, [
      '#include <vector>',
      '// @mousetrap:order(kind=happens_before, before=preprocess, after=infer, mechanism=none)',
      'void step(std::vector<float>& buf) {',
      '  for (size_t i = 0; i < buf.size(); ++i) buf[i] *= 2.0f;',
      '}',
      ''
    ].join('\n'));

    const pyPath = path.join(dir, 'worker.py');
    fs.writeFileSync(pyPath, [
      '# @mousetrap:order(kind=mutual_exclusion, a=on_timer, b=destroy, note="teardown race guard")',
      'def on_timer(state):',
      '    return state',
      ''
    ].join('\n'));

    const cppRes = runAnalysis({ sourcePath: cppPath, staticOnly: true });
    assert.equal(cppRes.report.orderingMarkers.length, 1);
    assert.equal(cppRes.report.orderingMarkers[0].kind, 'happens_before');
    assert.ok(
      cppRes.report.agentPlan.safetyBlocks.some(b => b.rule === 'ORDERING_CONTRACT_MARKER' && /preprocess -> infer/.test(b.reason)),
      'C++ @mousetrap:order marker must appear in agentPlan.safetyBlocks'
    );

    const pyRes = runAnalysis({ sourcePath: pyPath, staticOnly: true });
    assert.equal(pyRes.report.orderingMarkers.length, 1);
    assert.equal(pyRes.report.orderingMarkers[0].kind, 'mutual_exclusion');
    assert.ok(
      pyRes.report.agentPlan.safetyBlocks.some(b => b.rule === 'ORDERING_CONTRACT_MARKER' && /teardown race guard/.test(b.reason)),
      'Python @mousetrap:order marker must appear in agentPlan.safetyBlocks'
    );
  });
});

test('12. Lifecycle teardown boundary In-Flight Near-Miss emits TEARDOWN_INFLIGHT_NEAR_MISS (exit 0 + TSan/Jitter recommendation)', () => {
  withTmpDir(dir => {
    const profile = {
      schemaVersion: 'mousetrap-system/1',
      name: 'teardown-near-miss',
      stages: [
        { id: 'worker_step', kind: 'cpu', outputCritical: true }
      ],
      traceMapping: [
        { stageId: 'worker_step', subRole: 'service', nameRegex: '^work$' },
        { stageId: 'ctx_teardown', subRole: 'lifecycle_teardown', nameRegex: '^ctx_destroy$' }
      ]
    };

    const traceEvents = [];
    for (let i = 0; i < 10; i++) {
      traceEvents.push({ ph: 'X', name: 'work', pid: 1, tid: 1, ts: i * 1000, dur: 100 });
    }
    // Last work finishes at 9100; ctx_destroy begins at 9220 -> 120 us gap (within +/-500 us near-miss window)
    traceEvents.push({ ph: 'X', name: 'ctx_destroy', pid: 1, tid: 2, ts: 9220, dur: 200 });

    const profPath = path.join(dir, 'td.system.json');
    const tracePath = path.join(dir, 'td_trace.json');
    const htmlPath = path.join(dir, 'td.html');
    fs.writeFileSync(profPath, JSON.stringify(profile));
    fs.writeFileSync(tracePath, JSON.stringify({ traceEvents }));

    const checkRes = runCheck({
      systemTracePath: tracePath,
      systemProfilePath: profPath,
      exportHtmlPath: htmlPath
    });
    assert.equal(checkRes.exitCode, 0);
    assert.equal(checkRes.pass, true);
    assert.equal(checkRes.report.systemHarmony.status, 'DECISION_REQUIRED');
    const nmObs = checkRes.report.systemHarmony.observations.find(o => o.code === 'TEARDOWN_INFLIGHT_NEAR_MISS');
    assert.ok(nmObs, 'expected TEARDOWN_INFLIGHT_NEAR_MISS observation');
    assert.equal(nmObs.minGapUs, 120);
    assert.ok(checkRes.report.systemHarmony.decisionPoints.some(d => /TSan|Jitter/i.test(d)));
    assert.ok(checkRes.markdown.includes('TEARDOWN_INFLIGHT_NEAR_MISS'));
    assert.ok(fs.readFileSync(htmlPath, 'utf8').includes('TEARDOWN_INFLIGHT_NEAR_MISS'));
  });
});

test('13. v0.11.1: @mousetrap:order colon/arrow shorthand syntax & parseWarning on malformed marker', () => {
  withTmpDir(dir => {
    const pyPath = path.join(dir, 'shorthand.py');
    fs.writeFileSync(pyPath, [
      '# @mousetrap:order(happens_before: preproc -> infer, mechanism: spsc_ring)',
      '# @mousetrap:order(mutual_exclusion: worker_step <-> session_close, mechanism=mutex)',
      '# @mousetrap:order(monotonic_seq: control, mechanism: reorder_buffer)',
      '# @mousetrap:order(not valid syntax here)',
      'def step(x):',
      '    return x',
      ''
    ].join('\n'));

    const res = runAnalysis({ sourcePath: pyPath, staticOnly: true });
    assert.equal(res.report.orderingMarkers.length, 4);

    const [hb, mx, ms, bad] = res.report.orderingMarkers;
    assert.equal(hb.kind, 'happens_before');
    assert.equal(hb.before, 'preproc');
    assert.equal(hb.after, 'infer');
    assert.equal(hb.mechanism, 'spsc_ring');
    assert.equal(hb.parseWarning, undefined);

    assert.equal(mx.kind, 'mutual_exclusion');
    assert.equal(mx.a, 'worker_step');
    assert.equal(mx.b, 'session_close');
    assert.equal(mx.mechanism, 'mutex');

    assert.equal(ms.kind, 'monotonic_seq');
    assert.equal(ms.stage, 'control');
    assert.equal(ms.mechanism, 'reorder_buffer');

    assert.equal(bad.kind, 'unspecified');
    assert.ok(bad.parseWarning && /Unrecognized @mousetrap:order/i.test(bad.parseWarning));
    assert.ok(
      res.report.agentPlan.safetyBlocks.some(b => b.rule === 'ORDERING_CONTRACT_MARKER' && b.parseWarning && /Warning:/i.test(b.reason)),
      'malformed @mousetrap:order marker must surface parseWarning in agentPlan.safetyBlocks'
    );
  });
});

test('14. v0.11.1: crossLaneContention sub-microsecond quantization floor suppresses 0.02us vs 0.01us spurious slowdown', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    name: 'sub-us-stub',
    stages: [
      { id: 'tiny_stub', kind: 'cpu', outputCritical: true },
      { id: 'bg_noise', kind: 'cpu', outputCritical: false }
    ],
    traceMapping: [
      { stageId: 'tiny_stub', subRole: 'service', nameRegex: '^stub$' },
      { stageId: 'bg_noise', subRole: 'noise_worker', nameRegex: '^noise$' }
    ]
  });

  const traceEvents = [];
  // 6 quiet stubs at 0.01 us
  for (let i = 0; i < 6; i++) {
    traceEvents.push({ ph: 'X', name: 'stub', pid: 1, tid: 1, ts: i * 100, dur: 0.01 });
  }
  // 6 contended stubs at 0.02 us (2.0x ratio purely from timer quantization!)
  for (let i = 6; i < 12; i++) {
    const t0 = i * 100;
    traceEvents.push({ ph: 'X', name: 'stub', pid: 1, tid: 1, ts: t0, dur: 0.02 });
    traceEvents.push({ ph: 'X', name: 'noise', pid: 2, tid: 2, ts: t0 - 1, dur: 5 });
  }

  const norm = parseSystemChromeTrace({ metadata: { collectionMethod: 'kernel_ebpf' }, traceEvents }, profile);
  const res = analyzeSystemHarmony({ normalized: norm, profile });

  const cl = res.evidence.contentionAndHeadroom.crossLaneContention.find(c => c.stageId === 'tiny_stub');
  assert.equal(cl.slowdownRatio, null, 'sub-microsecond quantization noise must abstain (slowdownRatio === null)');
  assert.ok(!res.observations.some(o => o.code === 'CROSS_LANE_SLOWDOWN_OBSERVED'));
  assert.equal(res.decisionPoints.length, 0);
  assert.ok(res.uncertainty.some(u => /quantization floor/i.test(u)));
});

test('15. v0.11.1: IPC-only stage (ipc_serialize + ipc_transfer, zero service events) reports non-zero count, p50Us, p99Us', () => {
  const profile = validateSystemProfile({
    schemaVersion: 'mousetrap-system/1',
    name: 'ipc-only-stage',
    stages: [
      { id: 'ipc_bridge', kind: 'ipc', outputCritical: true, channelOut: { transport: 'socket', zeroCopy: false } }
    ],
    traceMapping: [
      { stageId: 'ipc_bridge', subRole: 'ipc_serialize', nameRegex: '^ser$' },
      { stageId: 'ipc_bridge', subRole: 'ipc_transfer', nameRegex: '^xfer$' }
    ]
  });

  const traceEvents = [];
  for (let i = 0; i < 10; i++) {
    const t0 = i * 1000;
    traceEvents.push({ ph: 'X', name: 'ser', pid: 1, tid: 1, ts: t0, dur: 300 });
    traceEvents.push({ ph: 'X', name: 'xfer', pid: 1, tid: 1, ts: t0 + 300, dur: 500 });
  }

  const norm = parseSystemChromeTrace({ metadata: { collectionMethod: 'kernel_ebpf' }, traceEvents }, profile);
  const res = analyzeSystemHarmony({ normalized: norm, profile });
  const st = res.evidence.stageBreakdown.find(s => s.id === 'ipc_bridge');
  assert.equal(st.count, 20);
  assert.ok(st.p50Us >= 300, `expected p50Us >= 300, got ${st.p50Us}`);
  assert.ok(st.p99Us >= 500, `expected p99Us >= 500, got ${st.p99Us}`);
  assert.equal(st.p99Reliable, true);
});


