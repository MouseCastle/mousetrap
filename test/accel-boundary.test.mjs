/**
 * mousetrap · Accelerator-Agnostic Boundary Regression Suite (Phase 1 Vertical Slice)
 * Offline, zero-dependency tests covering declarative profiles (mousetrap-accel/1),
 * Chrome Trace O(N log N) sweep-line intervals, 8-verdict + negative-control matrix,
 * neutral IR facts, CLI analyze/diff/check end-to-end, and zero-vendor-hardcoding audit.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  validateAccelProfile,
  loadAccelProfile,
  normalizeAccelIrFacts,
  registerAccelIrAdapter,
  findAccelIrAdapter,
  listAccelIrAdapters,
  parseAccelChromeTrace
} from '../src/adapters/index.mjs';
import { diagnoseAccelerator, diffAccelReports } from '../src/analyzer/accel-verdict.mjs';
import { runAnalysis, runDiffFiles } from '../src/core/engine.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const ACCEL_TPL_DIR = path.join(ROOT, 'templates', 'accel');
const CLI = path.join(ROOT, 'src', 'cli.mjs');

function withTmpDir(prefix, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('accel-1: mousetrap-accel/1 strict validation rejects unknown keys, empty matchers, bad regex; all 4 starter templates pass', () => {
  const validDoc = {
    schemaVersion: 'mousetrap-accel/1',
    target: { kind: 'npu', sramBytes: 1048576, tileAlignDims: [16, 16], dmaAlignBytes: 64, dmaBoundaryBytes: 4096 },
    traceMapping: {
      matrix_compute: { nameRegex: 'matmul|gemm' }
    }
  };
  const compiled = validateAccelProfile(validDoc);
  assert.equal(compiled.schemaVersion, 'mousetrap-accel/1');
  assert.equal(compiled.target.kind, 'npu');

  // Reject unknown top-level key
  assert.throws(() => validateAccelProfile({ ...validDoc, extraKey: true }), /unknown top-level key/i);
  // Reject unknown target key
  assert.throws(() => validateAccelProfile({ ...validDoc, target: { ...validDoc.target, mysteryField: 1 } }), /unknown target key/i);
  // Reject unknown lane
  assert.throws(() => validateAccelProfile({ ...validDoc, traceMapping: { fake_lane: { nameRegex: 'x' } } }), /unknown lane/i);
  // Reject empty matcher {}
  assert.throws(() => validateAccelProfile({ ...validDoc, traceMapping: { matrix_compute: {} } }), /must not be empty/i);
  // Reject unknown matcher key
  assert.throws(() => validateAccelProfile({ ...validDoc, traceMapping: { matrix_compute: { method: 'matmul' } } }), /unknown matcher key/i);
  // Reject invalid regex
  assert.throws(() => validateAccelProfile({ ...validDoc, traceMapping: { matrix_compute: { nameRegex: '[unclosed' } } }), /invalid regex/i);
  // Reject negative sramBytes
  assert.throws(() => validateAccelProfile({ ...validDoc, target: { kind: 'npu', sramBytes: -1 } }), /positive finite number/i);

  // All 4 shipped starter templates must load & validate cleanly
  const expectedTemplates = [
    'generic-transformer-gpu.accel.json',
    'generic-systolic-npu.accel.json',
    'generic-static-lpu.accel.json',
    'generic-ort-ep.accel.json'
  ];
  for (const fname of expectedTemplates) {
    const loaded = loadAccelProfile(path.join(ACCEL_TPL_DIR, fname));
    assert.equal(loaded.schemaVersion, 'mousetrap-accel/1', `Template ${fname} failed schemaVersion check`);
    assert.ok(Object.keys(loaded.compiledMapping).length >= 1);
  }
});

test('accel-2: parses Chrome Trace { traceEvents } (X + B/E pairs) and top-level array [...] (provider/op_name) with union-merged <=100% bounds', () => {
  const gpuProfile = loadAccelProfile(path.join(ACCEL_TPL_DIR, 'generic-transformer-gpu.accel.json'));
  const objTrace = {
    traceEvents: [
      // Two overlapping matrix_compute streams (0..100 and 20..120 -> union = 120, not 200)
      { name: 'gemm_stream0', cat: 'kernel', ph: 'X', ts: 0, dur: 100, pid: 1, tid: 1 },
      { name: 'gemm_stream1', cat: 'kernel', ph: 'X', ts: 20, dur: 100, pid: 1, tid: 2 },
      // B/E duration pair for special_fn (120..160 -> 40 us)
      { name: 'softmax_op', cat: 'kernel', ph: 'B', ts: 120, pid: 1, tid: 1 },
      { name: 'softmax_op', cat: 'kernel', ph: 'E', ts: 160, pid: 1, tid: 1 }
    ]
  };
  const parsedObj = parseAccelChromeTrace(objTrace, gpuProfile);
  assert.equal(parsedObj.ok, true);
  assert.equal(parsedObj.schemaHealth.status, 'ok');
  assert.equal(parsedObj.summary.traceWallUs, 160);
  assert.equal(parsedObj.summary.matrixBusyUs, 120);
  assert.equal(parsedObj.summary.sfuBusyUs, 40);
  assert.ok(parsedObj.summary.deviceUtilPct <= 100);
  assert.equal(parsedObj.summary.deviceUtilPct, 100);

  // Top-level JSON array [...] style with args.provider & args.op_name
  const epProfile = loadAccelProfile(path.join(ACCEL_TPL_DIR, 'generic-ort-ep.accel.json'));
  const arrTrace = [
    { name: 'MatMul_0', cat: 'Node', ph: 'X', ts: 0, dur: 400, pid: 1, tid: 1, args: { provider: 'CoreMLExecutionProvider', op_name: 'MatMul' } },
    { name: 'MemcpyToHost_0', cat: 'Node', ph: 'X', ts: 400, dur: 40, pid: 1, tid: 1, args: { provider: 'CPUExecutionProvider', op_name: 'MemcpyToHost' } },
    { name: 'TopK_cpu', cat: 'Node', ph: 'X', ts: 440, dur: 120, pid: 1, tid: 1, args: { provider: 'CPUExecutionProvider', op_name: 'TopK' } },
    { name: 'MemcpyFromHost_0', cat: 'Node', ph: 'X', ts: 560, dur: 40, pid: 1, tid: 1, args: { provider: 'CPUExecutionProvider', op_name: 'MemcpyFromHost' } },
    { name: 'MatMul_1', cat: 'Node', ph: 'X', ts: 600, dur: 400, pid: 1, tid: 1, args: { provider: 'CoreMLExecutionProvider', op_name: 'MatMul' } }
  ];
  const parsedArr = parseAccelChromeTrace(arrTrace, epProfile);
  assert.equal(parsedArr.ok, true);
  assert.equal(parsedArr.summary.matrixBusyUs, 800);
  assert.equal(parsedArr.summary.hostFallbackBusyUs, 120);
  assert.equal(parsedArr.summary.dmaD2hBusyUs, 40);
  assert.equal(parsedArr.summary.dmaH2dBusyUs, 40);
  assert.equal(parsedArr.summary.fallbackSplits, 1);
});

test('accel-3: 8-verdict matrix + negative controls (cold 1-shot compile 0 FP, double-buffered DMA 0 FP, VERIFY_SCHEMA & VERIFY_CAUSE abstention)', () => {
  const npuProfile = loadAccelProfile(path.join(ACCEL_TPL_DIR, 'generic-systolic-npu.accel.json'));

  // 3a. ACCEL_CPU_FALLBACK_SPLIT
  const fbTrace = [
    { name: 'systolic_0', ph: 'X', ts: 0, dur: 300 },
    { name: 'dma_d2h_0', ph: 'X', ts: 300, dur: 50 },
    { name: 'cpu_fallback_0', ph: 'X', ts: 350, dur: 100 },
    { name: 'dma_h2d_0', ph: 'X', ts: 450, dur: 50 },
    { name: 'systolic_1', ph: 'X', ts: 500, dur: 300 },
    { name: 'dma_d2h_1', ph: 'X', ts: 800, dur: 50 },
    { name: 'cpu_fallback_1', ph: 'X', ts: 850, dur: 100 },
    { name: 'dma_h2d_1', ph: 'X', ts: 950, dur: 50 },
    { name: 'systolic_2', ph: 'X', ts: 1000, dur: 300 }
  ];
  const fbRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(fbTrace, npuProfile), profile: npuProfile });
  assert.equal(fbRes.verdict, 'ACCEL_CPU_FALLBACK_SPLIT');
  assert.equal(fbRes.summary.fallbackSplits, 2);

  // 3b. ACCEL_RECOMPILE_STORM vs Negative Control (initial 1-shot cold compile -> 0 FP)
  const stormTrace = [
    { name: 'systolic_0', ph: 'X', ts: 0, dur: 200 },
    { name: 'recompile_1', ph: 'X', ts: 200, dur: 150 },
    { name: 'systolic_1', ph: 'X', ts: 350, dur: 200 },
    { name: 'recompile_2', ph: 'X', ts: 550, dur: 150 },
    { name: 'systolic_2', ph: 'X', ts: 700, dur: 300 }
  ];
  const stormRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(stormTrace, npuProfile), profile: npuProfile });
  assert.equal(stormRes.verdict, 'ACCEL_RECOMPILE_STORM');
  assert.equal(stormRes.summary.steadyStateCompileCount, 2);

  const coldInitOnlyTrace = [
    { name: 'graph_compile_init', ph: 'X', ts: 0, dur: 400 },
    { name: 'systolic_0', ph: 'X', ts: 400, dur: 300 },
    { name: 'systolic_1', ph: 'X', ts: 700, dur: 300 }
  ];
  const coldInitRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(coldInitOnlyTrace, npuProfile), profile: npuProfile });
  assert.equal(coldInitRes.verdict, 'ACCEL_BALANCED_OK', `Cold 1-shot compile must NOT trigger ACCEL_RECOMPILE_STORM; got ${coldInitRes.verdict}`);
  assert.equal(coldInitRes.summary.coldInitCompileCount, 1);
  assert.equal(coldInitRes.summary.steadyStateCompileCount, 0);

  // 3c. ACCEL_UNFUSED_DRAM_ROUNDTRIP (GEMM -> DRAM -> Softmax -> DRAM -> GEMM x2)
  const unfusedTrace = [
    { name: 'matmul_qk_0', ph: 'X', ts: 0, dur: 200 },
    { name: 'dma_store_0', ph: 'X', ts: 200, dur: 80 },
    { name: 'softmax_0', ph: 'X', ts: 280, dur: 90 },
    { name: 'dma_load_0', ph: 'X', ts: 370, dur: 80 },
    { name: 'matmul_pv_0', ph: 'X', ts: 450, dur: 200 },
    { name: 'dma_store_1', ph: 'X', ts: 650, dur: 80 },
    { name: 'softmax_1', ph: 'X', ts: 730, dur: 90 },
    { name: 'dma_load_1', ph: 'X', ts: 820, dur: 80 },
    { name: 'matmul_pv_1', ph: 'X', ts: 900, dur: 200 }
  ];
  const unfusedRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(unfusedTrace, npuProfile), profile: npuProfile });
  assert.equal(unfusedRes.verdict, 'ACCEL_UNFUSED_DRAM_ROUNDTRIP');
  assert.equal(unfusedRes.summary.unfusedDramRoundtrips, 2);

  // 3d. ACCEL_SFU_DOMINATED (high SFU share, non-overlapping with matrix)
  const sfuTrace = [
    { name: 'matmul_0', ph: 'X', ts: 0, dur: 400 },
    { name: 'softmax_0', ph: 'X', ts: 400, dur: 300 },
    { name: 'layernorm_0', ph: 'X', ts: 700, dur: 200 }
  ];
  const sfuRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(sfuTrace, npuProfile), profile: npuProfile });
  assert.equal(sfuRes.verdict, 'ACCEL_SFU_DOMINATED');

  // 3e. ACCEL_SRAM_WORKING_SET_SPILL (workingSetBytes > target.sramBytes)
  const spillTrace = [
    { name: 'systolic_big_tile', ph: 'X', ts: 0, dur: 500, args: { working_set_bytes: 67108864 } } // 64MB > 32MB sramBytes
  ];
  const spillRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(spillTrace, npuProfile), profile: npuProfile });
  assert.equal(spillRes.verdict, 'ACCEL_SRAM_WORKING_SET_SPILL');
  assert.equal(spillRes.summary.maxWorkingSetBytes, 67108864);

  // 3f. ACCEL_DMA_SERIALIZED vs Negative Control (double-buffered overlap >= 60% -> ACCEL_BALANCED_OK)
  const serialDmaTrace = [
    { name: 'dma_load_0', ph: 'X', ts: 0, dur: 300 },
    { name: 'systolic_0', ph: 'X', ts: 300, dur: 700 }
  ];
  const serialRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(serialDmaTrace, npuProfile), profile: npuProfile });
  assert.equal(serialRes.verdict, 'ACCEL_DMA_SERIALIZED');

  const doubleBufTrace = [
    { name: 'systolic_0', ph: 'X', ts: 0, dur: 500, tid: 1 },
    { name: 'dma_load_1', ph: 'X', ts: 50, dur: 350, tid: 2 }, // 100% overlapped with systolic_0!
    { name: 'systolic_1', ph: 'X', ts: 500, dur: 500, tid: 1 },
    { name: 'dma_load_2', ph: 'X', ts: 550, dur: 350, tid: 2 } // 100% overlapped with systolic_1!
  ];
  const dbRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace(doubleBufTrace, npuProfile), profile: npuProfile });
  assert.equal(dbRes.verdict, 'ACCEL_BALANCED_OK', `Double-buffered overlapped DMA must stay ACCEL_BALANCED_OK; got ${dbRes.verdict}`);
  assert.ok(dbRes.summary.dmaComputeOverlapPct >= 60);

  // 3g. VERIFY_SCHEMA (unmatched/empty) & VERIFY_CAUSE (DMA only, zero compute lanes)
  const emptyRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace([{ name: 'unrelated_op', ph: 'X', ts: 0, dur: 100 }], npuProfile), profile: npuProfile });
  assert.equal(emptyRes.verdict, 'VERIFY_SCHEMA');
  assert.equal(emptyRes.causeConfirmed, false);

  const dmaOnlyRes = diagnoseAccelerator({ timeline: parseAccelChromeTrace([{ name: 'dma_load_0', ph: 'X', ts: 0, dur: 500 }], npuProfile), profile: npuProfile });
  assert.equal(dmaOnlyRes.verdict, 'ACCEL_VERIFY_OVERLAP');
  assert.equal(dmaOnlyRes.causeConfirmed, false);
  assert.ok(dmaOnlyRes.uncertainty.length > 0);
});

test('accel-4: AccelIrFact normalization, adapter registry, and IR-driven SRAM spill verdict', () => {
  const facts = normalizeAccelIrFacts([
    { opKind: 'matrix', memSpace: 'sram', bytes: 16384, workingSetBytes: 65536, durationUs: 120, name: 'tile_mm', sourceLoc: 'attn.ir:12' },
    { opKind: 'spill', memSpace: 'dram', bytes: 4096, name: 'evict_acc', sourceLoc: 'attn.ir:18' }
  ]);
  assert.equal(facts.length, 2);
  assert.equal(facts[1].opKind, 'spill');
  assert.equal(facts[1].memSpace, 'dram');

  assert.throws(() => normalizeAccelIrFacts([{ opKind: 'invalid_op' }]), /not supported/i);

  registerAccelIrAdapter({
    id: 'test-dummy-ir',
    match: (fp) => fp.endsWith('.dummyir'),
    parse: () => facts
  });
  assert.ok(listAccelIrAdapters().includes('test-dummy-ir'));
  assert.equal(findAccelIrAdapter('kernel.dummyir')?.id, 'test-dummy-ir');

  const gpuProfile = loadAccelProfile(path.join(ACCEL_TPL_DIR, 'generic-transformer-gpu.accel.json'));
  const cleanTimeline = parseAccelChromeTrace([{ name: 'gemm_0', ph: 'X', ts: 0, dur: 500 }], gpuProfile);
  const res = diagnoseAccelerator({ timeline: cleanTimeline, irFacts: facts, profile: gpuProfile });
  assert.equal(res.verdict, 'ACCEL_SRAM_WORKING_SET_SPILL');
  assert.equal(res.irFactCount, 2);
});

test('accel-5: CLI end-to-end (analyze --accel-trace --accel-profile --json, diff improvement/regression, check exit codes)', () => {
  withTmpDir('mt-accel-cli-', (dir) => {
    const profilePath = path.join(ACCEL_TPL_DIR, 'generic-systolic-npu.accel.json');
    const badTracePath = path.join(dir, 'bad.json');
    const goodTracePath = path.join(dir, 'good.json');
    const baseIrPath = path.join(dir, 'base.ir.json');
    const headIrPath = path.join(dir, 'head.ir.json');
    const htmlPath = path.join(dir, 'report.html');

    fs.writeFileSync(badTracePath, JSON.stringify([
      { name: 'dma_load_0', ph: 'X', ts: 0, dur: 400 },
      { name: 'systolic_0', ph: 'X', ts: 400, dur: 600 }
    ]), 'utf8');
    fs.writeFileSync(goodTracePath, JSON.stringify([
      { name: 'systolic_0', ph: 'X', ts: 0, dur: 600, tid: 1 },
      { name: 'dma_load_0', ph: 'X', ts: 50, dur: 400, tid: 2 }
    ]), 'utf8');

    // 1. Standalone CLI analyze --accel-trace --accel-profile --json --out --export-html
    const rBad = spawnSync(process.execPath, [
      CLI, 'analyze', '--accel-trace', badTracePath, '--accel-profile', profilePath,
      '--out', baseIrPath, '--export-html', htmlPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(rBad.status, 0, `CLI analyze bad failed: ${rBad.stderr}`);
    const badReport = JSON.parse(rBad.stdout);
    assert.equal(badReport.mode, 'accel');
    assert.equal(badReport.accelAnalysis.verdict, 'ACCEL_DMA_SERIALIZED');
    assert.equal(badReport.agentPlan.status, 'ACTION_REQUIRED');
    assert.ok(fs.existsSync(htmlPath));
    assert.match(fs.readFileSync(htmlPath, 'utf8'), /ACCEL_DMA_SERIALIZED/);

    const rGood = spawnSync(process.execPath, [
      CLI, 'analyze', '--accel-trace', goodTracePath, '--accel-profile', profilePath,
      '--out', headIrPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(rGood.status, 0, `CLI analyze good failed: ${rGood.stderr}`);
    const goodReport = JSON.parse(rGood.stdout);
    assert.equal(goodReport.accelAnalysis.verdict, 'ACCEL_BALANCED_OK');
    assert.equal(goodReport.agentPlan.status, 'NO_ACTIONABLE_FINDINGS');

    // 2. CLI diff (improvement: exit 0)
    const rDiffGood = spawnSync(process.execPath, [CLI, 'diff', baseIrPath, headIrPath, '--json'], { encoding: 'utf8' });
    assert.equal(rDiffGood.status, 0, `CLI diff improvement should exit 0: ${rDiffGood.stderr}`);
    const diffGood = JSON.parse(rDiffGood.stdout);
    assert.ok(diffGood.accelMetricDiff);
    assert.equal(diffGood.accelMetricDiff.verdictShift, 'ACCEL_DMA_SERIALIZED -> ACCEL_BALANCED_OK');
    assert.equal(diffGood.regressions.length, 0);

    // 3. CLI diff (regression: good -> bad must exit 2 with ACCEL_REGRESSION)
    const rDiffReg = spawnSync(process.execPath, [CLI, 'diff', headIrPath, baseIrPath, '--json'], { encoding: 'utf8' });
    assert.equal(rDiffReg.status, 2, `CLI diff regression must exit 2; got ${rDiffReg.status}`);
    const diffReg = JSON.parse(rDiffReg.stdout);
    assert.ok(diffReg.regressions.some(r => r.startsWith('ACCEL_REGRESSION:')));

    // 4. CLI check against clean baseline (good -> good: exit 0; good -> bad: exit 2)
    const rCheckPass = spawnSync(process.execPath, [
      CLI, 'check', '--accel-trace', goodTracePath, '--accel-profile', profilePath, '--baseline', headIrPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(rCheckPass.status, 0, `CLI check clean should exit 0; got ${rCheckPass.status}: ${rCheckPass.stdout}`);

    const rCheckFail = spawnSync(process.execPath, [
      CLI, 'check', '--accel-trace', badTracePath, '--accel-profile', profilePath, '--baseline', headIrPath, '--json'
    ], { encoding: 'utf8' });
    assert.equal(rCheckFail.status, 2, `CLI check regression should exit 2; got ${rCheckFail.status}: ${rCheckFail.stdout}`);
  });
});

test('accel-6: Zero-Vendor-Hardcoding mechanical audit on src/adapters/accel/* and src/analyzer/accel-verdict.mjs', () => {
  const targetFiles = [
    path.join(ROOT, 'src', 'adapters', 'accel', 'profile.mjs'),
    path.join(ROOT, 'src', 'adapters', 'accel', 'ir-contract.mjs'),
    path.join(ROOT, 'src', 'adapters', 'accel', 'chrome-trace.mjs'),
    path.join(ROOT, 'src', 'analyzer', 'accel-verdict.mjs')
  ];
  const forbiddenVendorRe = /\b(?:xla|furiosa|mobilint|rebellions|groq|coreml|onnxruntime|ort|openvino|tensorrt|pytorch|ane|metal|qualcomm|hexagon|xilinx|vitis|CPUExecutionProvider|CoreMLExecutionProvider|CUDAExecutionProvider|TensorrtExecutionProvider|nvidia|apple|google)\b/i;

  for (const fp of targetFiles) {
    const content = fs.readFileSync(fp, 'utf8');
    const match = content.match(forbiddenVendorRe);
    assert.equal(
      match,
      null,
      `Core accelerator module ${path.relative(ROOT, fp)} must contain ZERO hardcoded vendor/chip/runtime/SDK names; found: "${match?.[0]}"`
    );
  }
});
