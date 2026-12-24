/**
 * mousetrap · Deterministic CPU-Only Regression Suite for Evidence & Decision Pipeline
 * Covers Phase 1 (stale PTX, kernel joins, coalescing physics, launch geometry,
 * CPU serial dependencies, Python cause gate) and Tier 2 hardening (PTX kill,
 * Nsight Systems summary honesty, NCU parser resilience, Python sniffer opt-out).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  compileCuda,
  estimateSmOccupancy,
  analyzePtxText,
  analyzePtxRuntimeStride
} from '../src/adapters/native/cuda.mjs';
import {
  classifyNcuKernel,
  computeIdealSectorsPerReq,
  fusePtxAndNcu,
  parseNcuCsvDetailed,
  analyzeNcuCsvFile
} from '../src/adapters/native/ncu.mjs';
import { parseNsysStatsCsv } from '../src/adapters/native/nsys.mjs';
import { analyzeRun } from '../src/analyzer/critical-path.mjs';
import { diagnosePython } from '../src/analyzer/python-verdict.mjs';
import { buildAgentPlan, evaluateCheckGate } from '../src/analyzer/agent-plan.mjs';
import { parseCProfileJson, parseScaleneJson } from '../src/adapters/python/cpu-prof.mjs';
import { scanPythonFile } from '../src/adapters/python/ast-scan.mjs';
import { runAnalysis } from '../src/core/engine.mjs';
import { compileMsvc } from '../src/adapters/native/msvc.mjs';
import { formatFullReportMarkdown } from '../src/report/markdown.mjs';
import { renderExportHtml } from '../src/report/export-html.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

function withTmpDir(prefix, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function makeCrossPlatformFakeNvcc(dir) {
  if (process.platform === 'win32') {
    const cppPath = path.join(dir, 'fake_nvcc.cpp');
    fs.writeFileSync(cppPath, [
      '#include <fstream>',
      '#include <iostream>',
      '#include <string>',
      'int main(int argc, char** argv) {',
      '  std::string mode, fake_case, out_path;',
      '  for (int i = 1; i < argc; ++i) {',
      '    std::string a = argv[i];',
      '    if (a == "-cubin") mode = "cubin";',
      '    else if (a == "-ptx") mode = "ptx";',
      '    else if (a == "-o" && i + 1 < argc) out_path = argv[++i];',
      '    else if (a.rfind("--mt-fake=", 0) == 0) fake_case = a.substr(10);',
      '  }',
      '  if (fake_case == "fail") {',
      '    if (mode == "cubin") return 0;',
      '    std::cerr << "ptx generation failed\\n";',
      '    return 1;',
      '  }',
      '  if (fake_case == "cubin_only") {',
      '    if (mode == "cubin") {',
      '      std::cerr << "ptxas info    : Compiling entry function \'new_kernel\' for \'sm_86\'\\n";',
      '      std::cerr << "ptxas info    : Used 32 registers, 0 bytes smem\\n";',
      '      return 0;',
      '    }',
      '    std::cerr << "simulated ptx error\\n";',
      '    return 1;',
      '  }',
      '  if (fake_case == "malformed") {',
      '    if (mode == "cubin") return 0;',
      '    std::ofstream ofs(out_path);',
      '    ofs << "NOT VALID PTX GARBAGE\\n";',
      '    return 0;',
      '  }',
      '  return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');
    const built = compileMsvc({
      sourcePath: cppPath,
      buildDir: path.join(dir, 'fake_nvcc_build'),
      linkExe: true
    });
    assert.equal(built.ok, true, `Failed to build fake_nvcc.exe on Windows: ${built.error || ''}`);
    return built.exePath;
  }

  const shimPath = path.join(dir, 'fake-nvcc.sh');
  fs.writeFileSync(shimPath, [
    '#!/usr/bin/env bash',
    'set -euo pipefail',
    'mode=""',
    'fake_case=""',
    'out=""',
    'prev=""',
    'for arg in "$@"; do',
    '  if [[ "$prev" == "-o" ]]; then out="$arg"; fi',
    '  if [[ "$arg" == "-cubin" ]]; then mode="cubin"; fi',
    '  if [[ "$arg" == "-ptx" ]]; then mode="ptx"; fi',
    '  if [[ "$arg" == --mt-fake=* ]]; then fake_case="${arg#--mt-fake=}"; fi',
    '  prev="$arg"',
    'done',
    'if [[ "$fake_case" == "fail" ]]; then',
    '  if [[ "$mode" == "cubin" ]]; then exit 0; fi',
    '  echo "ptx generation failed" >&2',
    '  exit 1',
    'elif [[ "$fake_case" == "cubin_only" ]]; then',
    '  if [[ "$mode" == "cubin" ]]; then',
    '    echo "ptxas info    : Compiling entry function \'new_kernel\' for \'sm_86\'" >&2',
    '    echo "ptxas info    : Used 32 registers, 0 bytes smem" >&2',
    '    exit 0',
    '  fi',
    '  echo "simulated ptx error" >&2',
    '  exit 1',
    'elif [[ "$fake_case" == "malformed" ]]; then',
    '  if [[ "$mode" == "cubin" ]]; then exit 0; fi',
    '  echo "NOT VALID PTX GARBAGE" > "$out"',
    '  exit 0',
    'fi',
    'exit 0',
    ''
  ].join('\n'), { mode: 0o755 });
  return shimPath;
}

// =========================================================================
// 1. Stale PTX isolation, status/signal checks, and cubin-only fallback
// =========================================================================
test('1. compileCuda: never parses pre-existing stale PTX when -ptx fails and preserves unrelated build artifacts', () => {
  withTmpDir('mt-stale-ptx-', (tmp) => {
    const buildDir = path.join(tmp, 'build');
    fs.mkdirSync(buildDir, { recursive: true });
    const srcCu = path.join(tmp, 'foo.cu');
    fs.writeFileSync(srcCu, '__global__ void new_kernel() {}\n', 'utf8');

    // Pre-existing stale PTX and unrelated build artifact in shared buildDir
    const stalePtx = path.join(buildDir, 'foo.ptx');
    const unrelatedObj = path.join(buildDir, 'unrelated.o');
    fs.writeFileSync(stalePtx, '.version 8.0\n.target sm_86\n.visible .entry old_kernel() { ret; }\n', 'utf8');
    fs.writeFileSync(unrelatedObj, 'KEEP_ME', 'utf8');

    const fakeNvcc = makeCrossPlatformFakeNvcc(tmp);

    // Case A: -cubin succeeds with ZERO ptxas output, -ptx exits 1 -> must fail (never return stale old_kernel!)
    const resFail = compileCuda({
      sourcePath: srcCu, buildDir, compilerPath: fakeNvcc, arch: 'sm_86', nvccFlags: ['--mt-fake=fail']
    });
    assert.equal(resFail.ok, false);
    assert.equal(resFail.ptxStatus, 'failed');
    assert.equal(resFail.kernels.length, 0);
    assert.ok(resFail.diagnostics.some(d => /nvcc -ptx failed/i.test(d)));
    assert.equal(fs.readFileSync(unrelatedObj, 'utf8'), 'KEEP_ME');
    assert.ok(fs.existsSync(stalePtx), 'Unrelated pre-existing buildDir files must not be erased');

    // Case B: -cubin emits fresh ptxas facts for new_kernel, -ptx exits 1 -> cubin-only partial facts, NEVER old_kernel
    const resPartial = compileCuda({
      sourcePath: srcCu, buildDir, compilerPath: fakeNvcc, arch: 'sm_86', nvccFlags: ['--mt-fake=cubin_only']
    });
    assert.equal(resPartial.ok, true);
    assert.equal(resPartial.partial, true);
    assert.equal(resPartial.ptxStatus, 'failed');
    assert.equal(resPartial.kernels.length, 1);
    assert.equal(resPartial.kernels[0].kernelName, 'new_kernel');
    assert.equal(resPartial.kernels[0].registers, 32);
    assert.equal(resPartial.kernels[0].hasPtx, false);
    assert.equal(resPartial.kernels[0].hasPtxas, true);
    assert.ok(resPartial.kernels[0].uncertainty.some(u => /PTX emission failed/i.test(u)));

    // Case C: -ptx emits malformed garbage -> rejected as malformed
    const resMal = compileCuda({
      sourcePath: srcCu, buildDir, compilerPath: fakeNvcc, arch: 'sm_86', nvccFlags: ['--mt-fake=malformed']
    });
    assert.equal(resMal.ok, false);
    assert.equal(resMal.ptxStatus, 'malformed');

    // Case D: Scratch directories are cleaned up
    const leftovers = fs.readdirSync(buildDir).filter(f => f.startsWith('.mt-cuda-'));
    assert.equal(leftovers.length, 0, `Expected 0 scratch dirs left in buildDir, found: ${leftovers.join(', ')}`);
  });
});

// =========================================================================
// 2. Order-invariant PTX+NCU kernel joins and ambiguity preservation
// =========================================================================
test('2. fusePtxAndNcu: order-invariant candidate sets, ambiguity uncertainty without invented registers, exact & unmatched joins', () => {
  const ptxInt = {
    kernelName: '_Z6filterIiEvPT_',
    shortName: 'filter',
    arch: 'sm_89',
    kernelProfile: 'simt-fp32',
    registers: 16,
    spillStores: 0,
    spillLoads: 0,
    limitingFactor: 'none',
    compute: {},
    memory: { ldGlobalAccessBytes: [4] },
    syncControl: {}
  };
  const ptxFloat = {
    kernelName: '_Z6filterIfEvPT_',
    shortName: 'filter',
    arch: 'sm_89',
    kernelProfile: 'simt-fp32',
    registers: 88,
    spillStores: 64,
    spillLoads: 64,
    limitingFactor: 'registers',
    compute: {},
    memory: { ldGlobalAccessBytes: [4] },
    syncControl: {}
  };
  const ncuRow = {
    id: '0',
    kernelName: 'filter<int>(int*)',
    shortName: 'filter',
    durationUs: 10,
    smThroughputPct: 40,
    dramThroughputPct: 50
  };

  const fwd = fusePtxAndNcu([ptxInt, ptxFloat], [ncuRow]);
  const rev = fusePtxAndNcu([ptxFloat, ptxInt], [ncuRow]);

  // Order-invariant: neither direction may invent registers=16 or registers=88!
  assert.equal(fwd[0].staticPtx, null);
  assert.equal(rev[0].staticPtx, null);
  assert.equal(fwd[0].staticPtxJoin.status, 'ambiguous');
  assert.deepEqual(fwd[0].staticPtxJoin.candidates, rev[0].staticPtxJoin.candidates);
  assert.equal(fwd[0].staticPtxJoin.candidates.length, 2);
  assert.equal(fwd[0].durationUs, 10);
  assert.ok(fwd[0].uncertainty.some(u => /Ambiguous PTX-to-NCU kernel join/i.test(u)));

  // Exact match succeeds cleanly regardless of order
  const exactNcu = { ...ncuRow, kernelName: '_Z6filterIiEvPT_' };
  const exactFwd = fusePtxAndNcu([ptxInt, ptxFloat], [exactNcu]);
  const exactRev = fusePtxAndNcu([ptxFloat, ptxInt], [exactNcu]);
  assert.equal(exactFwd[0].staticPtxJoin.status, 'matched');
  assert.equal(exactFwd[0].staticPtxJoin.matchTier, 'exact');
  assert.equal(exactFwd[0].staticPtx.registers, 16);
  assert.equal(exactRev[0].staticPtx.registers, 16);

  // Unmatched kernel retains runtime row cleanly
  const unmatched = fusePtxAndNcu([ptxInt], [{ ...ncuRow, kernelName: 'other_kernel(float*)', shortName: 'other_kernel' }]);
  assert.equal(unmatched[0].staticPtxJoin.status, 'unmatched');
  assert.equal(unmatched[0].staticPtx, undefined);
  assert.equal(unmatched[0].durationUs, 10);
});

// =========================================================================
// 3. Coalescing physics (4/8/16 sectors/req, loads & stores, mixed/unknown widths)
// =========================================================================
test('3. classifyNcuKernel: aligned 64-bit (8) and 128-bit (16) loads/stores are NOT false-flagged; ideal formula and mixed/unknown width handling', () => {
  // Ideal formula verification
  assert.equal(computeIdealSectorsPerReq({ accessBytes: 4, activeLanes: 32 }), 4);
  assert.equal(computeIdealSectorsPerReq({ accessBytes: 8, activeLanes: 32 }), 8);
  assert.equal(computeIdealSectorsPerReq({ accessBytes: 16, activeLanes: 32 }), 16);
  assert.equal(computeIdealSectorsPerReq({ accessBytes: 4, activeLanes: 16 }), 2); // masked tail
  assert.equal(computeIdealSectorsPerReq({ accessBytes: 4, activeLanes: 32, pattern: 'broadcast' }), 1);

  // Synthetic full-warp records at 8 and 16 sectors/req with dramThroughputPct 65 and durationUs 100
  for (const sec of [4, 8, 16]) {
    const ldRes = classifyNcuKernel({
      kernelName: `vec_fp16_load_${sec}(half*)`,
      shortName: `vec_fp16_load_${sec}`,
      durationUs: 100,
      dramThroughputPct: 65,
      smThroughputPct: 30,
      globalLdSectorsPerReq: sec
    });
    assert.notEqual(ldRes.verdict, 'NCU_UNCOALESCED_GLOBAL', `Load at ${sec} sectors/req must not be falsely flagged uncoalesced`);
    assert.equal(ldRes.verdict, 'NCU_DRAM_BW_BOUND');

    const stRes = classifyNcuKernel({
      kernelName: `vec_store_${sec}(float4*)`,
      shortName: `vec_store_${sec}`,
      durationUs: 100,
      dramThroughputPct: 65,
      smThroughputPct: 30,
      globalStSectorsPerReq: sec
    });
    assert.notEqual(stRes.verdict, 'NCU_UNCOALESCED_GLOBAL', `Store at ${sec} sectors/req must not be falsely flagged uncoalesced`);
  }

  // Known uniform width from PTX (4B/lane -> ideal 4): 4 is clean, 12 is genuinely uncoalesced
  const ptx4B = { memory: { ldGlobalAccessBytes: [4], stGlobalAccessBytes: [4] } };
  const clean4 = classifyNcuKernel({
    kernelName: 'f32_copy', durationUs: 100, dramThroughputPct: 50, smThroughputPct: 40,
    globalLdSectorsPerReq: 4, staticPtx: ptx4B
  });
  assert.equal(clean4.verdict, 'NCU_BALANCED_OK');
  assert.equal(clean4.coalescing.ldIdealSectorsPerReq, 4);

  const strided4 = classifyNcuKernel({
    kernelName: 'f32_strided', durationUs: 100, dramThroughputPct: 50, smThroughputPct: 40,
    globalLdSectorsPerReq: 12, staticPtx: ptx4B
  });
  assert.equal(strided4.verdict, 'NCU_UNCOALESCED_GLOBAL');

  // Vectorized half4 (8B/lane) at 8 sectors/req is ideal even though name contains "fp16"
  const ptxHalf4 = { memory: { ldGlobalAccessBytes: [8], stGlobalAccessBytes: [8] } };
  const cleanHalf4 = classifyNcuKernel({
    kernelName: 'fp16_half4_kernel(half*)', durationUs: 100, dramThroughputPct: 50, smThroughputPct: 40,
    globalLdSectorsPerReq: 8, staticPtx: ptxHalf4
  });
  assert.equal(cleanHalf4.verdict, 'NCU_BALANCED_OK');
  assert.equal(cleanHalf4.coalescing.ldIdealSectorsPerReq, 8);

  // Mixed widths ([4, 16]) at 10 sectors/req without L2 excessive counter -> verify-coalescing, NOT false uncoalesced
  const mixedRes = classifyNcuKernel({
    kernelName: 'mixed_loads', durationUs: 100, dramThroughputPct: 45, smThroughputPct: 40,
    globalLdSectorsPerReq: 10, staticPtx: { memory: { ldGlobalAccessBytes: [4, 16] } }
  });
  assert.notEqual(mixedRes.verdict, 'NCU_UNCOALESCED_GLOBAL');
  assert.equal(mixedRes.coalescing.status, 'verify-coalescing');
  const plan = buildAgentPlan({ mode: 'ncu', sourceFile: 'mixed.csv', kernels: [mixedRes], schemaHealth: { status: 'ok' } });
  assert.equal(plan.status, 'VERIFY_CAUSE');

  // Measured L2 excessive counter overrides cleanly (both bad >=35% and clean <20%)
  const l2Bad = classifyNcuKernel({
    kernelName: 'bad_l2', durationUs: 100, dramThroughputPct: 50, smThroughputPct: 40,
    totalGlobalSectors: 1000, idealGlobalSectors: 500
  });
  assert.equal(l2Bad.verdict, 'NCU_UNCOALESCED_GLOBAL');
  assert.equal(l2Bad.excessiveSectorsPct, 50);

  const l2Clean = classifyNcuKernel({
    kernelName: 'clean_l2', durationUs: 100, dramThroughputPct: 50, smThroughputPct: 40,
    globalLdSectorsPerReq: 16, totalGlobalSectors: 1000, excessiveGlobalSectors: 20
  });
  assert.equal(l2Clean.verdict, 'NCU_BALANCED_OK');
});

// =========================================================================
// 4. Launch geometry (.maxntid upper bound, conflicts, multidim, zero residency)
// =========================================================================
test('4. estimateSmOccupancy: .maxntid yields assumed-scenario uncertainty; detects conflicts, multidim blocks, zero residency & unsupported arch', () => {
  const maxOnly = estimateSmOccupancy({
    arch: 'sm_89',
    registers: 32,
    launchBounds: { maxntid: 512, reqntid: null, minnctapersm: null }
  });
  assert.equal(maxOnly.blockDim, 512);
  assert.equal(maxOnly.blockDimSource, 'maxntid');
  assert.equal(maxOnly.blockDimIsUpperBound, true);
  assert.equal(maxOnly.isAssumedScenario, true);
  assert.ok(maxOnly.uncertainty.some(u => /upper bound/i.test(u)));

  const reqOnly = estimateSmOccupancy({
    arch: 'sm_89',
    registers: 32,
    launchBounds: { reqntid: 256, maxntid: null, minnctapersm: null }
  });
  assert.equal(reqOnly.blockDimSource, 'reqntid');
  assert.equal(reqOnly.isAssumedScenario, false);
  assert.equal(reqOnly.uncertainty.length, 0);

  const multidim = estimateSmOccupancy({ arch: 'sm_89', registers: 32, blockDim: [16, 16, 1] });
  assert.equal(multidim.blockDim, 256);
  assert.deepEqual(multidim.blockDimDims, [16, 16, 1]);

  const conflict = estimateSmOccupancy({
    arch: 'sm_89',
    registers: 32,
    blockDim: 512,
    launchBounds: { reqntid: 256, maxntid: 256 }
  });
  assert.ok(conflict.conflicts.length >= 2);

  const zeroResSmem = estimateSmOccupancy({ arch: 'sm_89', registers: 32, blockDim: 256, dynamicSmemBytes: 250000 });
  assert.equal(zeroResSmem.activeBlocksPerSm, 0);
  assert.equal(zeroResSmem.zeroResidency, true);
  assert.equal(zeroResSmem.occupancyPct, 0);

  const zeroResThreads = estimateSmOccupancy({ arch: 'sm_89', registers: 32, blockDim: 2048 });
  assert.equal(zeroResThreads.zeroResidency, true);
  assert.equal(zeroResThreads.limitingFactor, 'invalid_block_dim');

  const unsupported = estimateSmOccupancy({ arch: 'sm_50', registers: 32, blockDim: 256 });
  assert.equal(unsupported.specExact, false);
  assert.ok(unsupported.uncertainty.some(u => /fell back/i.test(u)));
});

// =========================================================================
// 5. CPU serial dependencies, DAG fan-in, uncertain legacy & incompatible measurements
// =========================================================================
test('5. analyzeRun: serial-chain contract (A=600 -> B=350, wall=1000) gives 17.5% saving & 50us unattributed; rejects incompatible overlap; guards uncertain legacy', () => {
  // 5A. Explicit serial-chain (QOI encode -> decode -> join)
  const serialRes = analyzeRun({
    run: {
      id: 'QoiSerial',
      topology: 'serial-chain',
      wallUs: 1000,
      stages: [
        { id: 'encode', role: 'A · Encode', thread: 'T1', us: 600 },
        { id: 'decode', role: 'B · Decode', thread: 'T2', us: 350, dependsOn: ['encode'] }
      ]
    },
    fnFactsMap: new Map(),
    structsMap: new Map()
  });
  const stA = serialRes.stages.find(s => s.id === 'encode');
  const stB = serialRes.stages.find(s => s.id === 'decode');
  assert.equal(stB.diagnosis.verdict !== 'NON_CRITICAL_IDLE', true, 'Serial stage B must NOT be NON_CRITICAL_IDLE');
  assert.equal(stB.diagnosis.maxWallSavingIfHalvedPct, 17.5);
  assert.equal(stA.diagnosis.maxWallSavingIfHalvedPct, 30.0);
  assert.equal(serialRes.unattributedOverheadUs, 50);
  assert.equal(serialRes.syncOverheadUs, 0);
  assert.equal(serialRes.fpsCeiling, null, 'Serial-chain latency must not silently convert into throughput');
  assert.equal(serialRes.wastedEffortWarnings.length, 0);
  assert.equal(serialRes.priorities.some(p => p.verdict === 'SYNC_OVERHEAD'), false);

  const serialPlan = buildAgentPlan({ mode: 'runtime', sourceFile: 'qoi.cpp', runs: [serialRes] });
  assert.equal(serialPlan.doNotTouch.some(d => d.target.includes('decode')), false);

  // 5B. Legacy multi-thread run without topology (sum 950 <= wall 1000): uncertain, no false doNotTouch or SYNC_OVERHEAD
  const legacyUnc = analyzeRun({
    run: {
      id: 'LegacyUncertain',
      wallUs: 1000,
      stages: [
        { id: 'encode', role: 'A · Encode', thread: 'T1', us: 600 },
        { id: 'decode', role: 'B · Decode', thread: 'T2', us: 350 }
      ]
    },
    fnFactsMap: new Map(),
    structsMap: new Map()
  });
  assert.equal(legacyUnc.topology, 'uncertain-legacy');
  assert.equal(legacyUnc.topologyStatus, 'uncertain');
  assert.equal(legacyUnc.stages[1].diagnosis.verdict !== 'NON_CRITICAL_IDLE', true);
  assert.equal(legacyUnc.priorities.some(p => p.verdict === 'SYNC_OVERHEAD'), false);
  assert.equal(legacyUnc.wastedEffortWarnings.length, 0);

  // 5C. Independent parallel control (sum 950 > wall 620 -> proven overlap -> B is genuinely NON_CRITICAL_IDLE)
  const parallelCtrl = analyzeRun({
    run: {
      id: 'ParallelControl',
      wallUs: 620,
      stages: [
        { id: 'worker_a', role: 'T1 · Heavy', thread: 'T1', us: 600 },
        { id: 'worker_b', role: 'T2 · Light', thread: 'T2', us: 350, waitUs: 250 }
      ]
    },
    fnFactsMap: new Map(),
    structsMap: new Map()
  });
  assert.equal(parallelCtrl.topology, 'parallel-pipeline');
  assert.equal(parallelCtrl.stages[1].diagnosis.verdict, 'NON_CRITICAL_IDLE');

  // 5D. Fan-in DAG: A(600) and B(200) -> C(100), wall=750
  const fanIn = analyzeRun({
    run: {
      id: 'FanInDag',
      wallUs: 750,
      stages: [
        { id: 'A', role: 'BranchA', thread: 'T1', us: 600 },
        { id: 'B', role: 'BranchB', thread: 'T2', us: 200 },
        { id: 'C', role: 'JoinC', thread: 'T3', us: 100, dependsOn: ['A', 'B'] }
      ]
    },
    fnFactsMap: new Map(),
    structsMap: new Map()
  });
  assert.equal(fanIn.stages.find(s => s.id === 'A').isCriticalThread, true);
  assert.equal(fanIn.stages.find(s => s.id === 'C').isCriticalThread, true);
  assert.equal(fanIn.stages.find(s => s.id === 'B').diagnosis.verdict, 'NON_CRITICAL_IDLE');
  assert.equal(fanIn.stages.find(s => s.id === 'B').slackUs, 400);

  // 5E. Incompatible nested/overlapping measurements rejected
  const incompat = analyzeRun({
    run: {
      id: 'NestedBad',
      topology: 'serial-chain',
      wallUs: 800,
      stages: [
        { id: 'outer', role: 'Outer', thread: 'T1', us: 700 },
        { id: 'inner', role: 'Inner', thread: 'T1', us: 400 }
      ]
    },
    fnFactsMap: new Map(),
    structsMap: new Map()
  });
  assert.equal(incompat.measurementValid, false);
  const incompatPlan = buildAgentPlan({ mode: 'runtime', sourceFile: 'bad.cpp', runs: [incompat] });
  assert.equal(incompatPlan.status, 'VERIFY_CAUSE');
  const gate = evaluateCheckGate({ report: { mode: 'runtime', runs: [incompat], agentPlan: incompatPlan } });
  assert.equal(gate.pass, false);
  assert.equal(gate.exitCode, 1);
});

// =========================================================================
// 6. Python cause gate (PY_HOT_FUNCTION / VERIFY_CAUSE vs confirmed loops)
// =========================================================================
test('6. Python cause gate: vectorized no-loop, hot loop, comprehension, driver loop, cold guarded loop, native-heavy & same-name other file', () => {
  withTmpDir('mt-py-cause-', (tmp) => {
    const srcPy = path.join(tmp, 'filters.py');
    fs.writeFileSync(srcPy, [
      'def gaussian_vectorized(img):',
      '    # No Python loop here; vectorized array op',
      '    out = img + 1.0',
      '    return out * 0.5',
      '',
      'def hot_pixel_loop(img):',
      '    acc = 0.0',
      '    for y in range(len(img)):',
      '        acc += img[y]',
      '    return acc',
      '',
      'def hot_comp(vals):',
      '    return [v * v for v in vals]',
      '',
      'def driver_loop(img):',
      '    res = None',
      '    for _ in range(10):',
      '        res = gaussian_vectorized(img)',
      '    return res',
      '',
      'def cold_guarded_loop(img, debug=False):',
      '    out = img * 2.0',
      '    if debug:',
      '        for x in img:',
      '            pass',
      '    return out',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });

    // 6A. Vectorized function without loop (even with moderate 50% native share in cProfile) -> PY_HOT_FUNCTION + VERIFY_CAUSE
    const vecProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 1, func: 'gaussian_vectorized', calls: 10, selfUs: 45000, cumUs: 95000, isNative: false },
        { file: '~', line: 0, func: '{built-in method _vec_op}', calls: 10, selfUs: 50000, cumUs: 50000, isNative: true }
      ]
    });
    const vecDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: vecProf });
    assert.equal(vecDiag.verdict, 'PY_HOT_FUNCTION');
    assert.equal(vecDiag.priorities[0].causeConfirmed, false);
    const vecReport = { schema: 'mousetrap-ir/0.3', mode: 'python', sourceFile: 'filters.py', ...vecDiag };
    vecReport.agentPlan = buildAgentPlan(vecReport);
    assert.equal(vecReport.agentPlan.status, 'VERIFY_CAUSE');
    assert.equal(vecReport.agentPlan.primaryTarget.expectedMaxWallGainPct, null);
    assert.equal(vecReport.agentPlan.verificationSteps.length, 1);
    assert.doesNotMatch(vecReport.agentPlan.verificationSteps[0], /Apply ONE atomic edit/i);
    // Survives Markdown & HTML rendering
    const md = formatFullReportMarkdown(vecReport);
    const html = renderExportHtml(vecReport);
    assert.match(md, /VERIFY_CAUSE/);
    assert.match(md, /PY_HOT_FUNCTION/);
    assert.match(html, /PY_HOT_FUNCTION/);

    // 6B. Actual hot pixel loop (high Python self-time + unguarded for_loop) -> PY_INTERPRETER_LOOP_BOUND + ACTION_REQUIRED
    const loopProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 6, func: 'hot_pixel_loop', calls: 5, selfUs: 92000, cumUs: 96000, isNative: false },
        { file: '~', line: 0, func: '{built-in method builtins.len}', calls: 5, selfUs: 4000, cumUs: 4000, isNative: true }
      ]
    });
    const loopDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: loopProf });
    assert.equal(loopDiag.verdict, 'PY_INTERPRETER_LOOP_BOUND');
    const loopPlan = buildAgentPlan({ mode: 'python', sourceFile: 'filters.py', ...loopDiag });
    assert.equal(loopPlan.status, 'ACTION_REQUIRED');

    // 6C. Hot comprehension -> PY_INTERPRETER_LOOP_BOUND
    const compProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 12, func: 'hot_comp', calls: 5, selfUs: 90000, cumUs: 92000, isNative: false }
      ]
    });
    const compDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: compProf });
    assert.equal(compDiag.verdict, 'PY_INTERPRETER_LOOP_BOUND');

    // 6D. Top-level driver loop (inclusive 95%, self 2%) calling hot pixel loop -> driver is NOT PY_INTERPRETER_LOOP_BOUND, callee wins!
    const driverProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 15, func: 'driver_loop', calls: 1, selfUs: 2000, cumUs: 98000, isNative: false },
        { file: srcPy, line: 6, func: 'hot_pixel_loop', calls: 10, selfUs: 94000, cumUs: 96000, isNative: false }
      ]
    });
    const driverDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: driverProf });
    assert.equal(driverDiag.verdict, 'PY_INTERPRETER_LOOP_BOUND');
    assert.equal(driverDiag.priorities[0].func, 'hot_pixel_loop');
    const driverEntry = driverDiag.priorities.find(p => p.func === 'driver_loop');
    assert.equal(driverEntry.verdict, 'PY_HOT_FUNCTION');

    // 6E. Cold guarded loop (`if debug:`) in same function -> NOT PY_INTERPRETER_LOOP_BOUND
    const coldLoopProf = parseScaleneJson({
      elapsed_time_sec: 1.0,
      files: {
        [srcPy]: {
          lines: [
            { lineno: 22, func: 'cold_guarded_loop', line: 'out = img * 2.0', n_cpu_percent_python: 45, n_cpu_percent_c: 40, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 0 }
          ]
        }
      }
    });
    const coldDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: coldLoopProf });
    assert.equal(coldDiag.verdict, 'PY_HOT_FUNCTION');

    // 6F. Unrelated same-name function in another directory -> does NOT inherit AST loop from srcPy!
    const otherFile = path.join(tmp, 'other_pkg', 'filters.py');
    const otherProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: otherFile, line: 6, func: 'hot_pixel_loop', calls: 5, selfUs: 90000, cumUs: 92000, isNative: false }
      ]
    });
    const otherDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: otherProf });
    assert.equal(otherDiag.verdict, 'PY_HOT_FUNCTION');

    // 6G. Windows-on-Windows relocated offline trace (`D:\a\mousetrap\...\filters.py` vs `D:\work\filters.py`) -> matches AST loop!
    const winRelocatedProf = parseScaleneJson({
      elapsed_time_sec: 1.0,
      files: {
        'D:\\work\\filters.py': {
          lines: [
            { lineno: 8, line: 'for y in range(len(img)):', n_cpu_percent_python: 75, n_cpu_percent_c: 5, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 0 }
          ]
        }
      }
    });
    const winRelocDiag = diagnosePython({
      sourcePath: 'D:\\a\\mousetrap\\mousetrap\\build_test\\filters.py',
      scanResult,
      cpuProf: winRelocatedProf
    });
    assert.equal(winRelocDiag.verdict, 'PY_INTERPRETER_LOOP_BOUND');

    // 6H. Windows nested subdir & site-packages collisions -> rejected (does NOT inherit AST loop)
    const winNestedProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: 'C:\\Users\\runner\\Temp\\mt-1\\other_pkg\\filters.py', line: 6, func: 'hot_pixel_loop', calls: 5, selfUs: 90000, cumUs: 92000, isNative: false }
      ]
    });
    const winNestedDiag = diagnosePython({
      sourcePath: 'C:\\Users\\runner\\Temp\\mt-1\\filters.py',
      scanResult,
      cpuProf: winNestedProf
    });
    assert.equal(winNestedDiag.verdict, 'PY_HOT_FUNCTION');

    const sitePkgProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: '/usr/lib/python3.12/site-packages/thirdparty/filters.py', line: 6, func: 'hot_pixel_loop', calls: 5, selfUs: 90000, cumUs: 92000, isNative: false }
      ]
    });
    const sitePkgDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: sitePkgProf });
    assert.equal(sitePkgDiag.verdict, 'PY_HOT_FUNCTION');
  });
});

// =========================================================================
// 7. Tier 2 Hardening: PTX kill, Nsight Systems summary honesty, NCU parser, sniff_layouts=False
// =========================================================================
test('7. Tier 2 hardening: PTX register overwrite kill, NSYS summary overlap honesty, NCU missing-ID/multi-device parser, Python sniff_layouts=False', () => {
  // 7A. PTX provenance invalidates overwritten registers & predicated writes
  const ptxOverwritten = [
    '.visible .entry overwrite_safe(.param .u64 p_in, .param .u32 p_s) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  mov.u32 %r4, %r1;', // overwrites %r4 with unit-stride tid!
    '  mul.wide.u32 %rd2, %r4, 4;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxOverwritten), null);

  // 7B. Nsight Systems summary CSV keeps interval union & exposed wait null, catches recurring allocs, guards low-call host sync covering GPU work
  const nsysOverlappedWait = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '50.0,10000000,2,5000000,cudaStreamSynchronize',
    '45.0,9000000,200,45000,cudaMalloc',
    '5.0,1000000,100,10000,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,10000000,100,100000,gemm_f16',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Operation',
    '100.0,1000000,10,100000,[CUDA memcpy Host to Device (Pinned)]'
  ].join('\n');
  const nsysRes = parseNsysStatsCsv(nsysOverlappedWait);
  assert.equal(nsysRes.verdict, 'GPU_VERIFY_OVERLAP');
  assert.equal(nsysRes.causeConfirmed, false);
  assert.equal(nsysRes.timelineMetrics.elapsedIntervalUnionUs, null);
  assert.equal(nsysRes.timelineMetrics.exposedWaitUs, null);
  assert.equal(nsysRes.apiSummary.recurringAllocCalls, 200);
  assert.equal(nsysRes.apiSummary.allocInitUs, 0);
  assert.equal(nsysRes.memSummary.h2dUs, 1000);
  assert.equal(nsysRes.memSummary.pinnedTransferUs, 1000);
  const nsysPlan = buildAgentPlan({ mode: 'nsys', sourceFile: 'trace.csv', ...nsysRes });
  assert.equal(nsysPlan.status, 'VERIFY_CAUSE');

  // 7C. NCU long-format CSV without ID column groups metrics cleanly and separates repeated launches + multi-device
  const ncuNoIdCsv = [
    '"Device","Kernel Name","Metric Name","Metric Unit","Metric Value"',
    '"0","void k_repeat(float*)","gpu__time_duration.sum","us","50.0"',
    '"0","void k_repeat(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"',
    '"0","void k_repeat(float*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","70.0"',
    '"0","void k_repeat(float*)","gpu__time_duration.sum","us","60.0"',
    '"0","void k_repeat(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","45.0"',
    '"0","void k_repeat(float*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","72.0"',
    '"1","void k_repeat(float*)","gpu__time_duration.sum","us","55.0"',
    '"1","void k_repeat(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","42.0"',
    '"1","void k_repeat(float*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","68.0"'
  ].join('\n');
  const ncuDet = parseNcuCsvDetailed(ncuNoIdCsv);
  assert.equal(ncuDet.kernels.length, 3);
  assert.equal(ncuDet.schemaHealth.status, 'ok');
  assert.equal(ncuDet.kernels.filter(k => k.device === '0').length, 2);
  assert.equal(ncuDet.kernels.filter(k => k.device === '1').length, 1);

  // 7D. Python sniff_layouts=False explicitly surfaces disabled-evidence uncertainty
  const profDisabled = parseCProfileJson({
    schema: 'mousetrap-cprofile/1',
    sniffLayoutsEnabled: false,
    totalWallUs: 50000,
    entries: [{ file: '/app/x.py', line: 1, func: 'work', calls: 1, selfUs: 45000, cumUs: 45000, isNative: false }]
  });
  assert.equal(profDisabled.summary.sniffLayoutsEnabled, false);
  const diagDisabled = diagnosePython({ cpuProf: profDisabled });
  assert.ok(diagDisabled.uncertainty.some(u => /sniff_layouts=False/i.test(u)));
});

// =========================================================================
// 8. Live C++17 probe serial-chain end-to-end test (set_topology + depends_on)
// =========================================================================
test('8. Live C++17 mousetrap_probe.h serial-chain contract (set_topology + depends_on) survives CLI/engine analysis', () => {
  withTmpDir('mt-cpp-serial-', (tmp) => {
    const cppPath = path.join(tmp, 'serial_handoff.cpp');
    fs.writeFileSync(cppPath, [
      '#include <thread>',
      '#include <vector>',
      '#include "mousetrap_probe.h"',
      '',
      'MT_NOINLINE float encode_stage(const std::vector<float>& in, std::vector<float>& mid) {',
      '    float s = 0.0f;',
      '    for (size_t i = 0; i < in.size(); ++i) { mid[i] = in[i] * 1.5f; s += mid[i]; }',
      '    return s;',
      '}',
      'MT_NOINLINE float decode_stage(const std::vector<float>& mid, std::vector<float>& out) {',
      '    float s = 0.0f;',
      '    for (size_t i = 0; i < mid.size(); ++i) { out[i] = mid[i] + 0.5f; s += out[i]; }',
      '    return s;',
      '}',
      'int main() {',
      '    std::vector<float> in(32768, 1.0f), mid(32768, 0.0f), out(32768, 0.0f);',
      '    mousetrap::Run run("SerialHandoff", 2, 6);',
      '    run.set_topology("serial-chain");',
      '    auto& s1 = run.stage("A · Encode", "encode_stage", "T1");',
      '    auto& s2 = run.stage("B · Decode", "decode_stage", "T2").depends_on("encode_stage");',
      '    volatile float sink = 0.0f;',
      '    for (int it = 0; it < 8; ++it) {',
      '        if (it == 2) run.mark_measure_start();',
      '        bool meas = (it >= 2);',
      '        { auto w = s1.work_scope(meas, in.size() * sizeof(float)); sink = encode_stage(in, mid); }',
      '        std::thread t2([&]() {',
      '            auto w = s2.work_scope(meas, mid.size() * sizeof(float));',
      '            sink = decode_stage(mid, out);',
      '        });',
      '        t2.join();',
      '    }',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return sink > 0.0f ? 0 : 1;',
      '}',
      ''
    ].join('\n'), 'utf8');

    const { report, markdown } = runAnalysis({ sourcePath: cppPath, buildDir: path.join(tmp, 'build') });
    assert.equal(report.runs.length, 1);
    const run = report.runs[0];
    assert.equal(run.topology, 'dag');
    assert.equal(run.measurementValid, true);
    const stB = run.stages.find(s => s.id === 'decode_stage');
    assert.notEqual(stB.diagnosis.verdict, 'NON_CRITICAL_IDLE');
    assert.equal(run.wastedEffortWarnings.length, 0);
    assert.match(markdown, /Unattributed/);
  });
});
