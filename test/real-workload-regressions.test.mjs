/**
 * mousetrap · Real-Workload CPU & Live L4 GPU Regression Suite (Prompt 1B)
 * Offline, CPU-only, zero-dependency tests reproducing every verified defect from
 * real Nsight Compute 2025.2.1.0, Nsight Systems 2025.1.3.140, PyTorch 2.16, NumPy,
 * OpenCV, and ncnn workloads, plus agreed D03/D04/D06 hardening.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  parseNcuCsvDetailed,
  parseNcuSourceCsv,
  isNcuSourceCsv,
  fusePtxAndNcu,
  analyzeNcuCsvFile
} from '../src/adapters/native/ncu.mjs';
import { parseNsysStatsCsv } from '../src/adapters/native/nsys.mjs';
import { analyzePtxRuntimeStride } from '../src/adapters/native/cuda.mjs';
import { analyzeSourceAffineStrides } from '../src/analyzer/affine-stride.mjs';
import { analyzeRun, diffRuns } from '../src/analyzer/critical-path.mjs';
import { classifyStage } from '../src/analyzer/roofline.mjs';
import { buildAgentPlan, evaluateCheckGate } from '../src/analyzer/agent-plan.mjs';
import { parseCProfileJson, parseScaleneJson } from '../src/adapters/python/cpu-prof.mjs';
import { parseKinetoTrace } from '../src/adapters/python/kineto.mjs';
import { scanPythonFile, resolvePythonInterpreter } from '../src/adapters/python/ast-scan.mjs';
import { loadLutRules, matchPythonLut, validateLutDocument } from '../src/adapters/python/lut.mjs';
import { analyzeOpChains } from '../src/analyzer/python-chain.mjs';
import { diagnosePython } from '../src/analyzer/python-verdict.mjs';
import { runAnalysis, runDiffFiles } from '../src/core/engine.mjs';
import { formatFullReportMarkdown, formatDiffMarkdown } from '../src/report/markdown.mjs';
import { renderExportHtml } from '../src/report/export-html.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const TPL_PYTORCH = path.join(ROOT, 'templates', 'lut', 'pytorch.lut.json');

function withTmpDir(prefix, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  try {
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// =========================================================================
// Batch 1 (P0): G1-G8 — Real Nsight Compute 2025.2 & Nsight Systems 2025.1
// =========================================================================

test('G1: NCU 2025.2 raw CSV SI unit scaling (Mbyte vs sectors) & missing .ratio derivation from .sum', () => {
  // Real NCU 2025.2.1 --csv --set full --page raw omits .ratio, scales excessive sectors in Mbyte (1e6),
  // and keeps total sectors in raw "sectors".
  const rawCsv = [
    '"ID","Kernel Name","CC","Block Size","Grid Size","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","derived__memory_l2_theoretical_sectors_global_excessive","memory_l2_theoretical_sectors_global","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum","l1tex__t_requests_pipe_lsu_mem_global_op_st.sum"',
    '"","","","","","us","%","%","Mbyte","sectors","sector","request","sector","request"',
    // stride=4: 3.670016 M (= 3,670,016 excessive) / 4,718,592 total = 77.8% excessive; 16.0 ld sectors/req
    '"0","void strided_copy_s4(const float*, float*, int)","8.9","(256,1,1)","(1024,1,1)","412.5","18.2","44.1","3.670016","4718592","4194304","262144","524288","131072"',
    // transpose_naive: 2.359296 M / 3,145,728 total = 75.0% excessive; 32.0 st sectors/req
    '"1","void transpose_naive(const float*, float*, int, int)","8.9","(16,16,1)","(64,64,1)","530.0","14.5","39.0","2.359296","3145728","524288","131072","4194304","131072"',
    // contiguous double (8B/lane -> 8.0 sectors/req, 0 excessive) -> must stay clean (DRAM bound)
    '"2","void copy_f64_contig(const double*, double*, int)","8.9","(256,1,1)","(1024,1,1)","180.0","22.0","82.5","0","2097152","1048576","131072","1048576","131072"',
    // contiguous float4 (16B/lane -> 16.0 sectors/req, 0 excessive) -> must stay clean (DRAM bound)
    '"3","void copy_f32x4_contig(const float4*, float4*, int)","8.9","(256,1,1)","(512,1,1)","165.0","24.0","86.0","0","2097152","1048576","65536","1048576","65536"'
  ].join('\n');

  const { kernels, schemaHealth } = parseNcuCsvDetailed(rawCsv);
  assert.equal(schemaHealth.status, 'ok');
  const byShort = new Map(kernels.map(k => [k.shortName, k]));

  const s4 = byShort.get('strided_copy_s4');
  assert.ok(s4.excessiveSectorsPct > 70, `Expected ~77.8% excessive sectors, got ${s4.excessiveSectorsPct}`);
  assert.equal(s4.globalLdSectorsPerReq, 16);
  assert.equal(s4.verdict, 'NCU_UNCOALESCED_GLOBAL');

  const tr = byShort.get('transpose_naive');
  assert.ok(tr.excessiveSectorsPct >= 74, `Expected ~75% excessive sectors, got ${tr.excessiveSectorsPct}`);
  assert.equal(tr.globalStSectorsPerReq, 32);
  assert.equal(tr.verdict, 'NCU_UNCOALESCED_GLOBAL');

  const f64 = byShort.get('copy_f64_contig');
  assert.equal(f64.globalLdSectorsPerReq, 8);
  assert.equal(f64.excessiveSectorsPct, 0);
  assert.equal(f64.verdict, 'NCU_DRAM_BW_BOUND');

  const f4 = byShort.get('copy_f32x4_contig');
  assert.equal(f4.globalLdSectorsPerReq, 16);
  assert.equal(f4.excessiveSectorsPct, 0);
  assert.equal(f4.verdict, 'NCU_DRAM_BW_BOUND');
});

test('G2: NSYS 2025.1 cudaGraphLaunch_v10000 suffix matching & 1-call build-once graph guard', () => {
  // Real L4 trace: 1-call build-once CUDA Graph (`tiny_graph_once`) with cudaGraphLaunch_v10000
  const buildOnceCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '52.0,11390000,550,20709,20000,15000,30000,1000,cudaGraphLaunch_v10000',
    '47.5,10400000,2,5200000,5200000,5000000,5400000,200000,cudaStreamSynchronize',
    '0.5,110000,1,110000,110000,110000,110000,0,cudaGraphInstantiateWithFlags_v11040',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,32000000,5500,5818,5800,5000,8000,200,tiny_op_kernel'
  ].join('\n');
  const onceRes = parseNsysStatsCsv(buildOnceCsv);
  assert.ok(onceRes.apiSummary.launchApiUs > 11000, `Expected cudaGraphLaunch_v10000 counted in launchApiUs, got ${onceRes.apiSummary.launchApiUs}`);
  assert.notEqual(onceRes.verdict, 'CUDA_GRAPH_REINSTANTIATE', '1-call build-once graph must not trigger CUDA_GRAPH_REINSTANTIATE');

  // Per-iteration graph rebuild (repeated instantiation) MUST still trigger CUDA_GRAPH_REINSTANTIATE
  const rebuildCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '72.0,18000000,50,360000,cudaGraphInstantiate_v12000',
    '28.0,7000000,50,140000,cudaGraphLaunch_v10000'
  ].join('\n');
  const rebRes = parseNsysStatsCsv(rebuildCsv);
  assert.equal(rebRes.verdict, 'CUDA_GRAPH_REINSTANTIATE');
});

test('G3: NCU details CSV rejects Gbyte/s unit on Pct metrics and prevents Memory Throughput overwriting DRAM %', () => {
  const detailsCsv = [
    '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
    '"0","void amp_fp16_gemm(const half*, const half*, half*)","Duration","us","120.0"',
    '"0","void amp_fp16_gemm(const half*, const half*, half*)","Compute (SM) Throughput","%","68.4"',
    '"0","void amp_fp16_gemm(const half*, const half*, half*)","DRAM Throughput","%","55.38"',
    '"0","void amp_fp16_gemm(const half*, const half*, half*)","Memory Throughput","Gbyte/s","164.62"',
    '"0","void amp_fp16_gemm(const half*, const half*, half*)","Memory Throughput","%","62.1"'
  ].join('\n');
  const { kernels } = parseNcuCsvDetailed(detailsCsv);
  assert.equal(kernels.length, 1);
  assert.equal(kernels[0].dramThroughputPct, 55.38, `Expected explicit DRAM Throughput 55.38%, got ${kernels[0].dramThroughputPct}`);
  assert.ok(kernels[0].dramThroughputPct <= 100);
});

test('G4: NCU raw Tensor Core pipe aggregates via Math.max instead of last-write-wins zeroing', () => {
  const rawTcCsv = [
    '"ID","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active","sm__pipe_tensor_op_imma_cycles_active_v2.avg.pct_of_peak_sustained_active","sm__pipe_tensor_op_dmma_cycles_active_v2.avg.pct_of_peak_sustained_active"',
    '"","","us","%","%","%","%","%"',
    '"0","ampere_fp16_s16816gemm_fp16_128x128","95.2","76.1","41.3","73.83","0","0"'
  ].join('\n');
  const { kernels } = parseNcuCsvDetailed(rawTcCsv);
  assert.equal(kernels.length, 1);
  assert.equal(kernels[0].tensorPipePct, 73.83);
  assert.equal(kernels[0].verdict, 'NCU_TENSOR_COMPUTE_BOUND');
});

test('G5: NCU 2025.2 --page source --print-source cuda two-row header ("File Name" + "Line No","Source") parses cleanly', () => {
  const realSourceCsv = [
    '"File Name","/workspace/kernels/stride_bench.cu"',
    '"Line No","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
    '"18","  float v = in[idx * stride];","4718592","3670016"',
    '"19","  out[idx] = v * 2.0f;","524288","0"',
    '"File Name","/workspace/kernels/transpose.cu"',
    '"Line No","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
    '"42","  out[col * M + row] = in[row * N + col];","3145728","2359296"'
  ].join('\n');

  assert.equal(isNcuSourceCsv(realSourceCsv), true);
  const parsed = parseNcuSourceCsv(realSourceCsv);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.schemaHealth.status, 'ok');
  assert.equal(parsed.uncoalescedLines.length, 3);
  assert.equal(parsed.uncoalescedLines[0].file, '/workspace/kernels/stride_bench.cu');
  assert.equal(parsed.uncoalescedLines[0].line, 18);
  assert.equal(parsed.uncoalescedLines[0].excessiveSectors, 3670016);
  assert.ok(parsed.uncoalescedLines.some(l => l.file === '/workspace/kernels/transpose.cu' && l.line === 42));
});

test('G6: fusePtxAndNcu enforces arch compatibility even for single candidate and abstains with arch_mismatch', () => {
  const ptxSm80 = [{
    kernelName: '_Z11vec_add_f32PKfPfi',
    shortName: 'vec_add_f32',
    arch: 'sm_80',
    registers: 24,
    spillStores: 0,
    spillLoads: 0,
    limitingFactor: 'none',
    compute: {},
    memory: { ldGlobalAccessBytes: [4] },
    syncControl: {}
  }];
  const ncuSm89 = [{
    kernelName: 'void vec_add_f32(const float*, float*, int)',
    shortName: 'vec_add_f32',
    cc: '8.9',
    durationUs: 50,
    smThroughputPct: 30,
    dramThroughputPct: 80,
    verdict: 'NCU_DRAM_BW_BOUND'
  }];

  const fused = fusePtxAndNcu(ptxSm80, ncuSm89);
  assert.equal(fused.length, 1);
  assert.equal(fused[0].staticPtx, null);
  assert.equal(fused[0].staticPtxJoin.status, 'arch_mismatch');
  assert.ok((fused[0].uncertainty || []).some(u => /sm_80/i.test(u) && /sm_89/i.test(u)));
});

test('G7 & G8: NSYS summary guards (launch count/avg, sync vs kernel+transfer, API-only unconfirmed) & NCU bank-conflict dedup + 25% stride=2 threshold', () => {
  // G7a: 11 launches of 261 us kernels must NOT be misclassified as GPU_LAUNCH_BOUND
  const fewLongKernelsCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '80.0,1600000,11,145454,cudaLaunchKernel',
    '20.0,400000,2,200000,cudaStreamSynchronize',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,2871000,11,261000,medium_gemm_kernel'
  ].join('\n');
  const g7a = parseNsysStatsCsv(fewLongKernelsCsv);
  assert.notEqual(g7a.verdict, 'GPU_LAUNCH_BOUND');

  // G7b: syncApiUs covering GPU kernels + transfers (not kernel sum alone) -> GPU_VERIFY_OVERLAP (not confirmed GPU_SYNC_STALL)
  const syncCoversTransferCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '90.0,9000000,4,2250000,cudaStreamSynchronize',
    '10.0,1000000,20,50000,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,4000000,20,200000,compute_kernel',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Operation',
    '100.0,6000000,4,1500000,[CUDA memcpy Host-to-Device]'
  ].join('\n');
  const g7b = parseNsysStatsCsv(syncCoversTransferCsv);
  assert.equal(g7b.verdict, 'GPU_VERIFY_OVERLAP');
  assert.equal(g7b.causeConfirmed, false);

  // G7c: API-only CSV (missing kernel & mem sections) -> causeConfirmed = false
  const apiOnlyCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '85.0,8500000,50,170000,cudaStreamSynchronize',
    '15.0,1500000,50,30000,cudaLaunchKernel'
  ].join('\n');
  const g7c = parseNsysStatsCsv(apiOnlyCsv);
  assert.equal(g7c.causeConfirmed, false);
  const g7cPlan = buildAgentPlan({ mode: 'nsys', sourceFile: 'api_only.csv', ...g7c });
  assert.equal(g7cPlan.status, 'VERIFY_CAUSE');

  // G8a: Bank conflicts must NOT double-count total .sum + _op_ld.sum + _op_st.sum
  const bankCsv = [
    '"ID","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"',
    '"","","us","%","%","","",""',
    '"0","void smem_tile(float*)","40.0","50.0","30.0","10000","6000","4000"'
  ].join('\n');
  const { kernels: bankK } = parseNcuCsvDetailed(bankCsv);
  assert.equal(bankK[0].smemBankConflicts, 10000, `Expected 10000 (no double count), got ${bankK[0].smemBankConflicts}`);

  // G8b: stride=2 at 33.3% L2 excessive sectors triggers NCU_UNCOALESCED_GLOBAL, while offset+1 at 11.1% stays clean
  const stride2Csv = [
    '"ID","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","derived__memory_l2_theoretical_sectors_global_excessive","memory_l2_theoretical_sectors_global"',
    '"","","us","%","%","sectors","sectors"',
    '"0","void copy_stride2(float*, float*)","100.0","20.0","55.0","100000","300000"',
    '"1","void copy_offset1(float*, float*)","80.0","25.0","75.0","11100","100000"'
  ].join('\n');
  const { kernels: s2K } = parseNcuCsvDetailed(stride2Csv);
  const byName = new Map(s2K.map(k => [k.shortName, k]));
  assert.equal(byName.get('copy_stride2').verdict, 'NCU_UNCOALESCED_GLOBAL');
  assert.equal(byName.get('copy_offset1').verdict, 'NCU_DRAM_BW_BOUND');
});

// =========================================================================
// Batch 2 (Critical/High): DEF-B3-01, DEF-B3-03, DEF-B1-01, DEF-B3-02, DEF-B3-05
// =========================================================================

test('DEF-B3-01: CPU-only PyTorch Kineto & cProfile never emit PY_IMPLICIT_GPU_SYNC', () => {
  withTmpDir('mt-b3-01-', (tmp) => {
    const srcPy = path.join(tmp, 'cpu_train.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'def train_cpu(x):',
      '    total = 0.0',
      '    for _ in range(10):',
      '        y = x * 2.0',
      '        total += y.sum().item()',
      '    return total',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);

    // 100% CPU-only Kineto trace (gpuBusyUs = 0, syncUs = 0)
    const cpuKineto = parseKinetoTrace({
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: `${srcPy}(2): train_cpu`, ts: 0, dur: 100000, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::mul', ts: 100, dur: 90000, tid: 1 }
      ]
    });
    const diagK = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, kineto: cpuKineto });
    assert.notEqual(diagK.verdict, 'PY_IMPLICIT_GPU_SYNC');
    assert.ok(!diagK.priorities.some(p => p.verdict === 'PY_IMPLICIT_GPU_SYNC'));

    // CPU-only cProfile with device='cpu' tensor layout
    const cpuProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 2, func: 'train_cpu', calls: 1, selfUs: 15000, cumUs: 98000, isNative: false },
        { file: '~', line: 0, func: '{built-in method torch.mul}', calls: 10, selfUs: 83000, cumUs: 83000, isNative: true }
      ],
      tensorLayouts: [
        { file: srcPy, line: 2, func: 'train_cpu', argName: 'x', shape: [1024], strides: [1], innerStride: 1, is_contiguous: true, device: 'cpu', dtype: 'float32' }
      ]
    });
    const diagC = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, cpuProf });
    assert.notEqual(diagC.verdict, 'PY_IMPLICIT_GPU_SYNC');
    assert.ok(!diagC.priorities.some(p => p.verdict === 'PY_IMPLICIT_GPU_SYNC'));
  });
});

test('DEF-B3-03: Defensive .clone() protecting parameter/live-out from in-place mutation is placed in safetyBlocks, not ACTION_REQUIRED', () => {
  withTmpDir('mt-b3-03-', (tmp) => {
    const srcPy = path.join(tmp, 'defensive_clone.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'class Stepper(nn.Module):',
      '    def forward(self, init_state):',
      '        state = init_state.clone()',
      '        for _ in range(50):',
      '            state.mul_(0.95)',
      '        saved_mid = state.clone()',
      '        state.add_(1.0)',
      '        return state, saved_mid',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);
    const cpuProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 4, func: 'forward', calls: 1, selfUs: 5000, cumUs: 98000, isNative: false },
        { file: '~', line: 0, func: '{method mul_}', calls: 50, selfUs: 93000, cumUs: 93000, isNative: true }
      ]
    });
    const diag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, cpuProf });
    const report = { schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'defensive_clone.py', ...diag };
    const plan = buildAgentPlan(report);

    assert.ok(
      !diag.priorities.some(p => p.ruleId === 'torch.clone_in_hot' && p.verdict === 'PY_PAGEABLE_OR_HIDDEN_COPY'),
      'Defensive/snapshot .clone() must not be emitted as actionable PY_PAGEABLE_OR_HIDDEN_COPY removal'
    );
    assert.notEqual(plan.primaryTarget?.verdict, 'PY_PAGEABLE_OR_HIDDEN_COPY');
    assert.ok(
      plan.safetyBlocks.some(b => /:L5\b/.test(b.target) && /defensive copy/i.test(b.reason)),
      `Expected L5 defensive clone in plan.safetyBlocks, got: ${JSON.stringify(plan.safetyBlocks)}`
    );
    assert.ok(
      plan.safetyBlocks.some(b => /:L8\b/.test(b.target) && /snapshot copy/i.test(b.reason)),
      `Expected L8 snapshot clone in plan.safetyBlocks, got: ${JSON.stringify(plan.safetyBlocks)}`
    );
  });
});

test('DEF-B1-01: Pure CPU .cpp static scan never emits CUDA ncu/shared-memory advice or kind=kernel ACTION_REQUIRED', () => {
  const cpuSrc = [
    'void run_scalar_reference(const float* in, float* out, int M, int N) {',
    '  for (int i = 0; i < M; ++i) {',
    '    for (int j = 0; j < N; ++j) {',
    '      out[j * M + i] = in[i * N + j];',
    '    }',
    '  }',
    '}',
    ''
  ].join('\n');

  const affine = analyzeSourceAffineStrides(cpuSrc, 'ncnn_bench.cpp');
  assert.ok(affine.length > 0);
  for (const f of affine) {
    assert.equal(f.domain, 'cpu');
    assert.doesNotMatch(f.action || '', /\bncu\b|shared-memory/i);
  }

  const staticReport = {
    schema: 'mousetrap-ir/0.4',
    mode: 'static',
    sourceFile: 'ncnn_bench.cpp',
    functions: [{ fnName: 'run_scalar_reference', vectorized: true, lines: [1, 7] }],
    hostFindings: [],
    affineStrideFindings: affine
  };
  const plan = buildAgentPlan(staticReport);
  assert.notEqual(plan.status, 'ACTION_REQUIRED');
  assert.notEqual(plan.primaryTarget?.kind, 'kernel');
});

test('DEF-B3-02 & DEF-B3-05: No-op .contiguous() not false-promoted; opChains enforces LUT context predicates (loopDepth/inMethodNames)', () => {
  withTmpDir('mt-b3-02-05-', (tmp) => {
    const srcPy = path.join(tmp, 'noop_contig_and_main.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'class Model(nn.Module):',
      '    def forward(self, x):',
      '        y = x.contiguous()',
      '        return y * 2.0',
      'def main():',
      '    x = torch.randn(64).to("cuda")',
      '    out = x * 2.0',
      '    val = out.sum().item()',
      '    return val',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);

    // DEF-B3-05: Top-level main() (loopDepth=0, not forward) must NOT emit CHAIN_DOMAIN_PINGPONG
    const chains = analyzeOpChains({ scanResult, loadedRules: loaded.rules, sourcePath: srcPy });
    assert.ok(
      !chains.some(c => c.func === 'main' && c.pattern === 'CHAIN_DOMAIN_PINGPONG'),
      `Expected no CHAIN_DOMAIN_PINGPONG in main() at loopDepth=0, got: ${JSON.stringify(chains)}`
    );

    // DEF-B3-02: Kineto shows forward() hot (90% wall) with negligible aten::contiguous (0.1% wall) -> NOT PY_PAGEABLE_OR_HIDDEN_COPY
    const kinetoNoop = parseKinetoTrace({
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: `${srcPy}(4): forward`, ts: 0, dur: 90000, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 10, dur: 50, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::mul', ts: 100, dur: 89000, tid: 1 }
      ]
    });
    const diagNoop = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, kineto: kinetoNoop });
    assert.notEqual(diagNoop.verdict, 'PY_PAGEABLE_OR_HIDDEN_COPY');
  });
});

// =========================================================================
// Batch 3 (High): DEF-A2-01, DEF-A2-02, DEF-D04-01, DEF-A1-01, DEF-A2-03, DEF-B2-01, D03, D06
// =========================================================================

test('DEF-A2-01: PEP 669 attributes non-builtin C callable (functools.partial / C dispatcher) time to native, not Python selfUs', () => {
  withTmpDir('mt-a2-01-', (tmp) => {
    const outJson = path.join(tmp, 'pep669_c_callable.json');
    const script = path.join(tmp, 'workload.py');
    fs.writeFileSync(script, [
      'import functools, hashlib, sys',
      `sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'include'))})`,
      'import mousetrap_probe as mt',
      'c_dispatcher = functools.partial(hashlib.pbkdf2_hmac, "sha256", b"password", b"salt", 25000)',
      'def run_work():',
      '    # Tiny cold loop + heavy non-builtin C callable',
      '    acc = 0',
      '    for i in range(5):',
      '        acc += i',
      '    digest = c_dispatcher()',
      '    return acc, len(digest)',
      `with mt.cprofile_capture(${JSON.stringify(outJson)}, target_files=[__file__], sniff_layouts=False):`,
      '    run_work()',
      ''
    ].join('\n'), 'utf8');

    const py = resolvePythonInterpreter();
    assert.ok(py, 'Expected a Python 3 interpreter to be available');
    const pyRes = spawnSync(py.bin, [...py.prefixArgs, script], { encoding: 'utf8' });
    assert.equal(pyRes.status, 0, `Python workload failed:\n${pyRes.stderr}`);
    const profRaw = JSON.parse(fs.readFileSync(outJson, 'utf8'));
    const prof = parseCProfileJson(profRaw);
    assert.ok(
      prof.summary.nativeShareOfCpuPct >= 75,
      `Expected >=75% native share for heavy C callable, got native=${prof.summary.nativeShareOfCpuPct}% / py=${prof.summary.pythonShareOfCpuPct}%`
    );
    const scanResult = scanPythonFile({ sourcePath: script });
    const diag = diagnosePython({ sourcePath: script, scanResult, cpuProf: prof });
    assert.notEqual(diag.verdict, 'PY_INTERPRETER_LOOP_BOUND');
  });
});

test('DEF-A2-02: Low-share confirmed helper (5.3%) never overtakes dominant unresolved hotspot (99.3%)', () => {
  withTmpDir('mt-a2-02-', (tmp) => {
    const srcPy = path.join(tmp, 'filters.py');
    fs.writeFileSync(srcPy, [
      'def gaussian_filter(img):',
      '    # Dominant hotspot without Python loop',
      '    return img * 0.5',
      'def gen_gaussian_kernel(k):',
      '    out = []',
      '    for i in range(k):',
      '        out.append(i * 0.1)',
      '    return out',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    // Line-level Scalene: 99.3% dominant hotspot (no Python loop) vs 5.3% confirmed helper loop
    const prof = parseScaleneJson({
      elapsed_time_sec: 1.0,
      files: {
        [srcPy]: {
          lines: [
            { lineno: 3, func: 'gaussian_filter', line: 'return img * 0.5', n_cpu_percent_python: 45.0, n_cpu_percent_c: 54.3, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 0 },
            { lineno: 6, func: 'gen_gaussian_kernel', line: 'for i in range(k):', n_cpu_percent_python: 5.3, n_cpu_percent_c: 0.0, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 0 }
          ]
        }
      }
    });

    const diag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: prof });
    assert.equal(diag.priorities[0].func, 'gaussian_filter', 'Dominant 99.3% hotspot must remain rank #1');
    assert.equal(diag.priorities[0].verdict, 'PY_HOT_FUNCTION');
    const report = { schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'filters.py', ...diag };
    const plan = buildAgentPlan(report);
    assert.equal(plan.status, 'VERIFY_CAUSE');
    assert.match(plan.primaryTarget.target, /gaussian_filter/);
  });
});

test('DEF-D04-01: Honest agentPlan status taxonomy (A-I), safetyBlocks vs lowRoiWarnings, HTML rendering & IR 0.4', () => {
  // Case A: Empty {} report -> NO_USABLE_EVIDENCE (NEVER TARGET_MET!)
  const planEmpty = buildAgentPlan({});
  assert.equal(planEmpty.status, 'NO_USABLE_EVIDENCE');
  assert.equal(planEmpty.schemaVersion, 2);

  // Case B: schemaHealth=ok with zero runs/kernels/functions/priorities -> NO_USABLE_EVIDENCE
  const planZero = buildAgentPlan({ mode: 'runtime', schemaHealth: { status: 'ok', profiler: 'probe' }, runs: [] });
  assert.equal(planZero.status, 'NO_USABLE_EVIDENCE');

  // Case C: SEMANTIC_DRIFT (equivalence pass=false) -> CONTRACT_FAILED (NEVER TARGET_MET!)
  const driftReport = {
    mode: 'runtime',
    sourceFile: 'bench.cpp',
    runs: [{
      id: 'DriftRun',
      pass: false,
      wallUs: 100,
      equivalence: { attached: true, pass: false, casesPassed: 0, casesTested: 1 },
      stages: [{
        id: 'vec_fn', role: 'Compute', thread: 'T1', us: 98, pctOfCompute: 98,
        facts: { found: true, vectorized: true },
        diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false }
      }],
      priorities: [],
      wastedEffortWarnings: []
    }]
  };
  const planDrift = buildAgentPlan(driftReport);
  assert.equal(planDrift.status, 'CONTRACT_FAILED');
  const gateDrift = evaluateCheckGate({ report: driftReport });
  assert.equal(gateDrift.exitCode, 2);
  assert.equal(gateDrift.agentPlan.status, 'CONTRACT_FAILED');

  // Case D: schemaHealth != ok -> VERIFY_SCHEMA
  const planSchema = buildAgentPlan({ mode: 'ncu', schemaHealth: { status: 'partial', profiler: 'ncu', warnings: ['missing'] } });
  assert.equal(planSchema.status, 'VERIFY_SCHEMA');

  // Case E: Static-only clean Python (PY_STATIC_CLEAN) -> STATIC_CLEAN (NEVER TARGET_MET!)
  const planStaticPy = buildAgentPlan({
    mode: 'python',
    sourceFile: 'clean.py',
    verdict: 'PY_STATIC_CLEAN',
    confidence: 'static-heuristic',
    priorities: [],
    wastedEffortWarnings: []
  });
  assert.equal(planStaticPy.status, 'STATIC_CLEAN');

  // Case F: Static-only clean C++ -> STATIC_CLEAN
  const planStaticCpp = buildAgentPlan({
    mode: 'static',
    sourceFile: 'clean.cpp',
    functions: [{ fnName: 'foo', vectorized: true, lines: [1, 5] }],
    hostFindings: []
  });
  assert.equal(planStaticCpp.status, 'STATIC_CLEAN');

  // Case G: Verified runtime clean report -> NO_ACTIONABLE_FINDINGS (not TARGET_MET) + safetyBlocks vs lowRoiWarnings
  const cleanRuntimeReport = {
    schema: 'mousetrap-ir/0.4',
    mode: 'runtime',
    sourceFile: 'clean_rt.cpp',
    toolchain: { compiler: 'g++', version: '13', arch: 'x86_64' },
    generatedAt: '2026-12-24T00:00:00Z',
    runs: [{
      id: 'CleanRt',
      pass: true,
      wallUs: 100,
      criticalThread: 'T1',
      criticalThreadComputeUs: 97,
      threads: [{ thread: 'T1', computeUs: 97 }],
      stages: [
        { id: 'main_vec', role: 'Compute', thread: 'T1', us: 97, pctOfCompute: 97, isCriticalThread: true, facts: { found: true, vectorized: true }, diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false } },
        { id: 'cold_fn', role: 'Cold', thread: 'T1', us: 3, pctOfCompute: 3, isCriticalThread: true, facts: { found: true, vectorized: false }, diagnosis: { verdict: 'MINOR_STAGE', severity: 'low', wastedEffort: false } }
      ],
      priorities: [],
      wastedEffortWarnings: []
    }],
    opChains: [{ target: 'p.py:L10 (prod)', staticSafety: 'BLOCK_SHARED_BOUNDARY_ESCAPE', safetyReasons: ['crosses queue'] }]
  };
  const planClean = buildAgentPlan(cleanRuntimeReport);
  assert.equal(planClean.status, 'NO_ACTIONABLE_FINDINGS');
  assert.ok(planClean.safetyBlocks.some(b => /prod/.test(b.target)));
  assert.ok(planClean.lowRoiWarnings.some(w => /cold_fn/.test(w.target)));
  assert.ok(planClean.doNotTouch.every(d => d.kind === 'safety_block' || d.kind === 'low_roi'));

  // Case H: export-html.mjs renders agentPlan consistently with markdown.mjs
  cleanRuntimeReport.agentPlan = planClean;
  const html = renderExportHtml(cleanRuntimeReport);
  const md = formatFullReportMarkdown(cleanRuntimeReport);
  assert.match(html, /NO_ACTIONABLE_FINDINGS/);
  assert.match(html, /Agent Next-Step Plan|Safety Blocks/i);
  assert.match(md, /NO_ACTIONABLE_FINDINGS/);

  // Case I: SKILL.md does not hardcode TARGET_MET as consumer termination policy
  const skillText = fs.readFileSync(path.join(ROOT, 'templates', 'agent', 'SKILL.md'), 'utf8');
  assert.match(skillText, /NO_ACTIONABLE_FINDINGS/);
  assert.match(skillText, /CONTRACT_FAILED/);
  assert.doesNotMatch(skillText, /Repeat until `agentPlan\.status === "TARGET_MET"`/);
});

test('DEF-A1-01, DEF-A2-03/B3-04 & DEF-B2-01: Uncertain topology -> fpsCeiling=null & VERIFY_CAUSE; import dilution guard; external wrapper SIMD unknown', () => {
  // DEF-A1-01: Uncertain multi-thread legacy run -> fpsCeiling=null & VERIFY_CAUSE (never falls through to HOST_LOCK_OR_HEAP_CHURN)
  const uncRun = analyzeRun({
    run: {
      id: 'LegacyMT',
      wallUs: 1000,
      stages: [
        { id: 's1', role: 'A', thread: 'T1', us: 500 },
        { id: 's2', role: 'B', thread: 'T2', us: 350 }
      ]
    },
    fnFactsMap: new Map([
      ['s1', { fnName: 's1', found: true, vectorized: true }],
      ['s2', { fnName: 's2', found: true, vectorized: true }]
    ]),
    structsMap: new Map()
  });
  assert.equal(uncRun.topologyStatus, 'uncertain');
  assert.equal(uncRun.fpsCeiling, null);
  const uncPlan = buildAgentPlan({
    mode: 'runtime',
    sourceFile: 'legacy_mt.cpp',
    runs: [uncRun],
    hostFindings: [{
      file: 'legacy_mt.cpp', basename: 'legacy_mt.cpp', line: 42, func: 'worker',
      severity: 'medium', verdict: 'HOST_LOCK_OR_HEAP_CHURN', pathRole: 'compute-spine',
      action: 'Hoist mutex'
    }]
  });
  assert.equal(uncPlan.status, 'VERIFY_CAUSE');

  // DEF-A2-03 / DEF-B3-04: Import bootstrap >50% wall time -> explicit import-dilution warning & normalized shares (or VERIFY_CAUSE if diluted)
  const dilutedProf = parseCProfileJson({
    schema: 'mousetrap-cprofile/1',
    totalWallUs: 500000,
    entries: [
      { file: '<frozen importlib._bootstrap>', line: 100, func: '_find_and_load', calls: 500, selfUs: 420000, cumUs: 480000, isNative: false },
      { file: '/usr/lib/python3.12/site-packages/heavy_pkg/__init__.py', line: 1, func: '<module>', calls: 1, selfUs: 75000, cumUs: 75000, isNative: false },
      { file: '/repo/bench.py', line: 10, func: 'tiny_step', calls: 1, selfUs: 500, cumUs: 500, isNative: false }
    ]
  });
  assert.equal(dilutedProf.summary.importDiluted, true);
  assert.ok(dilutedProf.summary.importBootstrapSharePct > 50);
  const dilDiag = diagnosePython({ sourcePath: '/repo/bench.py', cpuProf: dilutedProf });
  assert.ok(dilDiag.uncertainty.some(u => /import/i.test(u) && /50%|bootstrap/i.test(u)));
  const dilPlan = buildAgentPlan({ mode: 'python', sourceFile: 'bench.py', ...dilDiag });
  assert.equal(dilPlan.status, 'VERIFY_CAUSE');

  // DEF-B2-01: External wrapper TU with zero local remarks -> "external call (SIMD unknown)" instead of "scalar, AVX2 1/8"
  const extDiag = classifyStage({
    stage: { id: 'ncnn_infer', role: 'Inference', thread: 'T1', us: 1200 },
    facts: {
      fnName: 'ncnn_infer',
      found: true,
      vectorized: false,
      simdLabel: 'AVX2',
      lanes: 1,
      maxLanes: 8,
      vecRemark: null,
      allRemarks: [],
      asm: { found: true, ymms: 0, xmms: 0, divs: 0, mtxLocks: 0 },
      mem: { memUtilPct: 100, strideBytes: 4, strideElems: 1 }
    },
    isCriticalThread: true,
    threadComputeUs: 1200,
    criticalThreadComputeUs: 1200,
    criticalThreadName: 'T1'
  });
  assert.match(extDiag.summary, /external call \(SIMD unknown\)/i);
  assert.doesNotMatch(extDiag.summary, /scalar,\s*AVX2\s*1\/8/i);
  assert.doesNotMatch(extDiag.action, /multi-accumulator unrolling/i);
});

test('D03 & D06: PTX loop-header & selp/predication invalidation + partial unknowns; explicit --lut provenance="local-pinned"', () => {
  // D03a: Loop-modified register invalidated at loop header (must NOT assume pre-loop stride persists across loop back-edge)
  const ptxLoopKill = [
    '.visible .entry loop_overwrite(.param .u64 p_in, .param .u32 p_s, .param .u32 p_n) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;', // strided before loop
    'L_LOOP:',
    '  mul.wide.u32 %rd2, %r4, 4;', // reads %r4 at loop entry — %r4 is modified later in the loop!
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.f32 %f1, [%rd3];',
    '  mov.u32 %r4, %r1;',         // overwritten before back-edge -> invalidated at L_LOOP header!
    '  @%p1 bra L_LOOP;',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxLoopKill), null);

  // D03b: `selp` with divergent/unknown predicate invalidates both stride and lane-uniformity
  const ptxSelp = [
    '.visible .entry selp_kill(.param .u64 p_in, .param .u32 p_s) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  setp.gt.s32 %p1, %r1, 16;',
    '  selp.u32 %r3, %r2, 1, %p1;', // divergent predicate -> %r3 is no longer uniform param!
    '  mul.lo.s32 %r4, %r1, %r3;',
    '  mul.wide.u32 %rd2, %r4, 4;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxSelp), null);

  // D03c: Partial unknown properties (32-bit wrap & unknown pitch/block_dim) separated on genuine runtime-stride hit
  const ptxWrap = [
    '.visible .entry strided_wrap(.param .u64 p_in, .param .u32 p_s) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  cvt.s64.s32 %rd4, %r4;',
    '  shl.b64 %rd2, %rd4, 2;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  const wrapRes = analyzePtxRuntimeStride(ptxWrap);
  assert.ok(wrapRes && wrapRes.kind === 'parametric-stride');
  assert.equal(wrapRes.overflowStatus, 'unproven_32bit_wrap');
  assert.equal(wrapRes.warpContiguity, 'unknown_block_dim_or_pitch');

  // D06: Explicit --lut findings tagged provenance: "local-pinned"
  withTmpDir('mt-d06-', (tmp) => {
    const srcPy = path.join(tmp, 'pinned_lut.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'def step(x):',
      '    s = 0.0',
      '    for _ in range(10):',
      '        s += x.sum().item()',
      '    return s',
      ''
    ].join('\n'), 'utf8');
    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);
    assert.ok(lutResult.candidates.length > 0);
    assert.equal(lutResult.candidates[0].provenance, 'local-pinned');
    const diag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult });
    assert.equal(diag.priorities[0].provenance, 'local-pinned');
  });
});

// =========================================================================
// Prompt 1C: Candidate 2 Regressions (1-3) & Remaining Edge Cases (4-9)
// =========================================================================

test('1C-1 (REG-C2-01): DEFENSIVE_COPY_PROTECTED populates opChain steps/domains and never crashes CLI --json, Markdown, or HTML', () => {
  withTmpDir('mt-1c-reg-c2-01-', (tmp) => {
    const srcPy = path.join(tmp, 'b3_snapshot_clone.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'class SnapshotMod(nn.Module):',
      '    def forward(self, init_state):',
      '        state = init_state.clone()',
      '        for _ in range(10):',
      '            state.mul_(0.95)',
      '        return state',
      ''
    ].join('\n'), 'utf8');

    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const htmlOut = path.join(tmp, 'out.html');
    const staticCli = spawnSync(
      process.execPath,
      [cliPath, 'analyze', srcPy, '--static', '--lut', TPL_PYTORCH, '--json', '--export-html', htmlOut],
      { encoding: 'utf8' }
    );
    assert.equal(staticCli.status, 0, `CLI --static --json crashed:\n${staticCli.stderr}`);
    const parsed = JSON.parse(staticCli.stdout);
    const defChain = (parsed.opChains || []).find(c => c.pattern === 'DEFENSIVE_COPY_PROTECTED');
    assert.ok(defChain, 'Expected DEFENSIVE_COPY_PROTECTED opChain');
    assert.ok(Array.isArray(defChain.steps) && defChain.steps.length > 0, 'DEFENSIVE_COPY_PROTECTED must populate steps[]');
    assert.ok(Array.isArray(defChain.safetyReasons) && defChain.safetyReasons.length > 0);
    assert.ok(fs.existsSync(htmlOut), 'HTML export must succeed');

    // Direct Markdown/HTML guard even if a synthetic opChain lacks steps/safetyReasons
    const md = formatFullReportMarkdown({
      schema: 'mousetrap-ir/0.4',
      mode: 'python',
      sourceFile: 'b3_snapshot_clone.py',
      verdict: 'PY_STATIC_CLEAN',
      confidence: 'static-heuristic',
      summary: { parser: 'python-ast' },
      priorities: [],
      opChains: [{ pattern: 'DEFENSIVE_COPY_PROTECTED', target: 'b3.py:L5 (forward)', staticSafety: 'BLOCK_DEFENSIVE_COPY', explanation: 'guarded', action: 'keep' }],
      uncertainty: []
    });
    assert.match(md, /DEFENSIVE_COPY_PROTECTED/);
    const html = renderExportHtml(parsed);
    assert.match(html, /Agent Next-Step Plan/);
  });
});

test('1C-2 (REG-A2-01): High-fanout Python pixel loop (190k micro-calls, 56.6% Python, 14.3% self) emits PY_INTERPRETER_LOOP_BOUND while neg_ctrl_b & neg_ctrl_c stay clean', () => {
  withTmpDir('mt-1c-reg-a2-01-', (tmp) => {
    const srcPy = path.join(tmp, 'gaussian_cases.py');
    fs.writeFileSync(srcPy, [
      'def gaussian_filter(img, kernel):',
      '    out = []',
      '    for y in range(len(img)):',
      '        for x in range(len(img[0])):',
      '            out.append(img[y][x])',
      '    return out',
      '',
      'def neg_ctrl_b(a, b):',
      '    acc = 0',
      '    for i in range(4):',
      '        acc += i',
      '    return acc',
      '',
      'def neg_ctrl_c_driver(img):',
      '    res = None',
      '    for _ in range(10):',
      '        res = img',
      '    return res',
      ''
    ].join('\n'), 'utf8');
    const scanResult = scanPythonFile({ sourcePath: srcPy });

    // A. Flagship gaussian_filter: 63,504-iter pixel loop calling _ArrayFunctionDispatcher (ravel) 190,515 times
    // Python share = 56.6%, native = 43.4%, gaussian_filter selfPct = 14.3% (< 35% of incPct), tiny avg callee time (~2 us/call)
    const gaussProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 1000000,
      entries: [
        { file: srcPy, line: 1, func: 'gaussian_filter', calls: 1, selfUs: 143000, cumUs: 950000, isNative: false },
        { file: '/venv/site-packages/arraylib/core.py', line: 50, func: 'ravel', calls: 190515, selfUs: 423000, cumUs: 807000, isNative: false },
        { file: '~', line: 0, func: '{built-in method _ArrayFunctionDispatcher}', calls: 190515, selfUs: 434000, cumUs: 434000, isNative: true }
      ]
    });
    const gaussDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: gaussProf });
    assert.equal(gaussDiag.verdict, 'PY_INTERPRETER_LOOP_BOUND',
      `Expected PY_INTERPRETER_LOOP_BOUND for high-fanout pixel loop, got ${gaussDiag.verdict}: ${JSON.stringify(gaussDiag.priorities[0])}`);
    const gaussPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'gaussian_cases.py', ...gaussDiag });
    assert.equal(gaussPlan.status, 'ACTION_REQUIRED');

    // B. neg_ctrl_b: 98.5% native (30 big dot calls, ~32ms/call) -> stays PY_NATIVE_KERNEL_HANDOFF
    const negBProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 1000000,
      entries: [
        { file: srcPy, line: 8, func: 'neg_ctrl_b', calls: 1, selfUs: 15000, cumUs: 995000, isNative: false },
        { file: '~', line: 0, func: '{built-in method _ArrayFunctionDispatcher.dot}', calls: 30, selfUs: 985000, cumUs: 985000, isNative: true }
      ]
    });
    const negBDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: negBProf });
    assert.equal(negBDiag.verdict, 'PY_NATIVE_KERNEL_HANDOFF');

    // C. neg_ctrl_c: driver loop calling 10 outer vectorized frames (low selfPct=3%, low call count=10) -> stays PY_HOT_FUNCTION (VERIFY_CAUSE)
    const negCProf = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 1000000,
      entries: [
        { file: srcPy, line: 14, func: 'neg_ctrl_c_driver', calls: 1, selfUs: 30000, cumUs: 980000, isNative: false },
        { file: '/venv/site-packages/arraylib/ops.py', line: 10, func: 'vectorized_step', calls: 10, selfUs: 470000, cumUs: 950000, isNative: false },
        { file: '~', line: 0, func: '{built-in method _vec_kernel}', calls: 10, selfUs: 500000, cumUs: 500000, isNative: true }
      ]
    });
    const negCDiag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: negCProf });
    assert.equal(negCDiag.verdict, 'PY_HOT_FUNCTION');
  });
});

test('1C-3 (G2 regression): tiny_graph_once (550 cudaGraphLaunch_v10000, 1 instantiate, 41 us sync, 50 us gpuTotal) returns GPU_COMPUTE_ACTIVE', () => {
  const tinyGraphOnceCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '99.1,11390000,550,20709,20000,18000,30000,1000,cudaGraphLaunch_v10000',
    '0.5,60000,1,60000,60000,60000,60000,0,cudaGraphInstantiateWithFlags_v11040',
    '0.4,41030,1,41030,41030,41030,41030,0,cudaStreamSynchronize',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,50000,2,25000,25000,25000,25000,0,warmup_kernel'
  ].join('\n');
  const res = parseNsysStatsCsv(tinyGraphOnceCsv);
  assert.equal(res.verdict, 'GPU_COMPUTE_ACTIVE',
    `Expected GPU_COMPUTE_ACTIVE for tiny_graph_once, got ${res.verdict} (findings=${JSON.stringify(res.findings)})`);
  assert.notEqual(res.verdict, 'GPU_SYNC_STALL');
  assert.notEqual(res.verdict, 'CUDA_GRAPH_REINSTANTIATE');
});

test('1C-4 (D04-C1/C2): evaluateCheckGate fails with exitCode=1 on NO_USABLE_EVIDENCE (empty {} and empty schemaHealth=ok)', () => {
  const g1 = evaluateCheckGate({ report: {} });
  assert.equal(g1.pass, false);
  assert.equal(g1.exitCode, 1);
  assert.equal(g1.agentPlan.status, 'NO_USABLE_EVIDENCE');
  assert.ok(g1.reasons.some(r => /NO_USABLE_EVIDENCE/.test(r)));

  const g2 = evaluateCheckGate({
    report: {
      schema: 'mousetrap-ir/0.4',
      mode: 'runtime',
      schemaHealth: { status: 'ok', profiler: 'runtime' },
      runs: [],
      priorities: []
    }
  });
  assert.equal(g2.pass, false);
  assert.equal(g2.exitCode, 1);
  assert.equal(g2.agentPlan.status, 'NO_USABLE_EVIDENCE');
});

test('1C-5 (G6): --gpu-preset l4 preserves .ptx .target sm_80 header so fusePtxAndNcu abstains with arch_mismatch against sm_89 NCU', () => {
  withTmpDir('mt-1c-g6-preset-', (tmp) => {
    const ptxPath = path.join(tmp, 'stale_sm80.ptx');
    fs.writeFileSync(ptxPath, [
      '.version 7.5',
      '.target sm_80',
      '.address_size 64',
      '.visible .entry vec_add(.param .u64 a, .param .u64 b) {',
      '  .reg .f32 %f<4>;',
      '  .reg .b64 %rd<4>;',
      '  ld.param.u64 %rd1, [a];',
      '  ld.global.f32 %f1, [%rd1];',
      '  ret;',
      '}',
      ''
    ].join('\n'), 'utf8');

    const ncuPath = path.join(tmp, 'l4_sm89.csv');
    fs.writeFileSync(ncuPath, [
      '"ID","Kernel Name","CC","Block Size","Grid Size","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"',
      '"","","","(256,1,1)","(1024,1,1)","us","%","%"',
      '"0","vec_add(float*, float*)","8.9","(256,1,1)","(1024,1,1)","120.0","40.0","60.0"'
    ].join('\n'), 'utf8');

    const { report } = runAnalysis({
      sourcePath: ptxPath,
      ncuCsvPath: ncuPath,
      gpuPreset: 'l4',
      noLiveHw: true
    });
    assert.equal(report.toolchain.arch, 'sm_80', `PTX header .target sm_80 must NOT be overwritten by --gpu-preset l4; got ${report.toolchain.arch}`);
    assert.equal(report.kernels[0].arch, 'sm_80');
    assert.equal(report.ncu.kernels[0].staticPtx, null);
    assert.equal(report.ncu.kernels[0].staticPtxJoin.status, 'arch_mismatch');
    assert.equal(report.ncu.kernels.filter(k => k.staticPtx != null).length, 0);
  });
});

test('1C-6 (G7b): pinned_2stream_overlap (11 sync calls covering 73.1 ms GPU kernel+transfer work) returns GPU_VERIFY_OVERLAP (VERIFY_CAUSE)', () => {
  const overlap11Csv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '92.0,38200000,11,3472727,cudaStreamSynchronize',
    '8.0,3300000,44,75000,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,45100000,44,1025000,pipeline_gemm_f16',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Operation',
    '100.0,28000000,22,1272727,[CUDA memcpy Host to Device (Pinned)]'
  ].join('\n');
  const res = parseNsysStatsCsv(overlap11Csv);
  assert.equal(res.verdict, 'GPU_VERIFY_OVERLAP',
    `11 overlapped sync calls (38.2ms <= 1.15 * 73.1ms) must return GPU_VERIFY_OVERLAP, got ${res.verdict}`);
  assert.equal(res.causeConfirmed, false);
  const plan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'overlap11.csv', ...res });
  assert.equal(plan.status, 'VERIFY_CAUSE');

  // Genuine exposed sync stall where sync wait materially exceeds total GPU kernel+transfer work (>1.15x) still returns GPU_SYNC_STALL
  const exposedCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '90.0,90000000,100,900000,cudaStreamSynchronize',
    '10.0,10000000,100,100000,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,40000000,100,400000,short_kernel_f16'
  ].join('\n');
  const expRes = parseNsysStatsCsv(exposedCsv);
  assert.equal(expRes.verdict, 'GPU_SYNC_STALL');
  assert.equal(expRes.causeConfirmed, true);
});

test('1C-7 (DEF-B3-03 live-out return copy): local/loop/AugAssign live-out saved_mid = x.clone() stays in safetyBlocks, never ACTION_REQUIRED', () => {
  withTmpDir('mt-1c-b3-03-liveout-', (tmp) => {
    const srcPy = path.join(tmp, 'liveout_clone.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'class LiveOutMod(nn.Module):',
      '    def forward(self, init_state):',
      '        x = init_state.clone()',
      '        saved_mid = None',
      '        for i in range(10):',
      '            x.mul_(0.95)',
      '            if i == 5:',
      '                saved_mid = x.clone()',
      '        return x, saved_mid',
      '    def forward_aug(self, a):',
      '        saved_mid = None',
      '        for _ in range(2):',
      '            saved_mid = a.clone()',
      '            a *= 2.0',
      '        return a, saved_mid',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);
    const diag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult });
    const report = { schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'liveout_clone.py', ...diag };
    const plan = buildAgentPlan(report);

    assert.ok(
      !diag.priorities.some(p => p.ruleId === 'torch.clone_in_hot'),
      `Live-out/defensive .clone() must not remain in actionable priorities: ${JSON.stringify(diag.priorities)}`
    );
    assert.ok(plan.safetyBlocks.some(b => /:L10\b/.test(b.target)),
      `Loop-interior live-out snapshot at L10 must be in safetyBlocks: ${JSON.stringify(plan.safetyBlocks)}`);
    assert.ok(plan.safetyBlocks.some(b => /:L15\b/.test(b.target)),
      `AugAssign-mutated live-out snapshot at L15 must be in safetyBlocks: ${JSON.stringify(plan.safetyBlocks)}`);
    assert.notEqual(plan.status, 'ACTION_REQUIRED',
      `Protected defensive/live-out clones must NOT promote plan to ACTION_REQUIRED; got ${JSON.stringify(plan)}`);
  });
});

test('1C-8 (DEF-B3-01/02 --static & Kineto provenance): Static-only Python LUT hits emit causeConfirmed=false + VERIFY_CAUSE; Kineto propagates provenance="local-pinned"', () => {
  withTmpDir('mt-1c-static-prov-', (tmp) => {
    const srcPy = path.join(tmp, 'static_lut.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'class M(nn.Module):',
      '    def forward(self, x):',
      '        y = x.contiguous()',
      '        s = 0.0',
      '        for _ in range(10):',
      '            s += y.sum().item()',
      '        return s',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);

    // A. Static-only scan: priorities visible for inspection, but causeConfirmed=false & agentPlan.status=VERIFY_CAUSE
    const staticDiag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult });
    assert.ok(staticDiag.priorities.length > 0);
    assert.ok(staticDiag.priorities.every(p => p.causeConfirmed === false),
      `Static-heuristic priorities must have causeConfirmed=false: ${JSON.stringify(staticDiag.priorities)}`);
    const staticPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'static_lut.py', ...staticDiag });
    assert.equal(staticPlan.status, 'VERIFY_CAUSE');
    assert.equal(staticPlan.primaryTarget.causeConfirmed, false);

    // B. Kineto-fused explicit --lut propagates provenance="local-pinned"
    const kineto = parseKinetoTrace({
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: `${srcPy}(8): forward`, ts: 0, dur: 10000, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaStreamSynchronize', ts: 1000, dur: 6000, tid: 1 },
        { ph: 'X', cat: 'kernel', name: 'void sum_kernel(float*)', ts: 500, dur: 2000, tid: 7 }
      ]
    });
    const kinDiag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, kineto });
    const kinItem = kinDiag.priorities.find(p => p.ruleId === 'torch.tensor.item');
    assert.ok(kinItem, 'Expected Kineto-fused torch.tensor.item priority');
    assert.equal(kinItem.provenance, 'local-pinned');
  });
});

test('1C-9 (DEF-A2-03/B3-04): cProfile import dilution catches site-packages/inspect/typing helper frames and importlib cumUs >= 50%', () => {
  withTmpDir('mt-1c-import-helpers-', (tmp) => {
    const srcPy = path.join(tmp, 'heavy_import_app.py');
    fs.writeFileSync(srcPy, [
      'def run_work(vals):',
      '    s = 0',
      '    for v in vals:',
      '        s += v * v',
      '    return s',
      ''
    ].join('\n'), 'utf8');

    // Simulates PEP 669 trace of `import <heavy_pkg>` (~10s) where frozen importlib selfUs is only 23.3%,
    // while cumUs is 92% and site-packages/inspect/typing helper frames absorb the rest of import time,
    // leaving user work at only 3.6% of raw total wall time.
    const prof = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 10000000,
      entries: [
        { file: '<frozen importlib._bootstrap>', line: 1200, func: '_find_and_load', calls: 800, selfUs: 1330000, cumUs: 9200000, isNative: false },
        { file: '<frozen importlib._bootstrap_external>', line: 900, func: 'exec_module', calls: 400, selfUs: 1000000, cumUs: 7800000, isNative: false },
        { file: '/usr/lib/python3.12/inspect.py', line: 300, func: 'signature', calls: 1500, selfUs: 1800000, cumUs: 2000000, isNative: false },
        { file: '/usr/lib/python3.12/typing.py', line: 500, func: '_eval_type', calls: 2000, selfUs: 1700000, cumUs: 1900000, isNative: false },
        { file: '/venv/lib/python3.12/site-packages/heavy_pkg/_add_newdoc.py', line: 10, func: '_add_newdoc', calls: 900, selfUs: 3810000, cumUs: 3900000, isNative: false },
        { file: srcPy, line: 1, func: 'run_work', calls: 1, selfUs: 360000, cumUs: 360000, isNative: false }
      ]
    });

    assert.equal(prof.summary.importDiluted, true,
      `Expected importDiluted=true when importlib cumUs=92% & helper frames dominate; got ${JSON.stringify(prof.summary)}`);
    assert.ok(prof.summary.importBootstrapSharePct >= 30,
      `Expected importBootstrapSharePct >= 30%, got ${prof.summary.importBootstrapSharePct}`);

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const diag = diagnosePython({ sourcePath: srcPy, scanResult, cpuProf: prof });
    assert.notEqual(diag.verdict, 'PY_NON_CRITICAL_COLD');
    assert.ok(diag.uncertainty.some(u => /import/i.test(u)), 'Expected import-dilution uncertainty warning');
    assert.ok(diag.priorities.some(p => p.func === 'run_work' && p.wallSharePct >= 50),
      `Expected run_work steady-state share to be rescued from import dilution; got ${JSON.stringify(diag.priorities)}`);
  });
});

// =========================================================================
// Prompt 1D: Final Surgical Polish (1 P2 + 2 P3)
// =========================================================================

test('1D-1 (DEF-B3-03 escaping param clone & cProfile copy-share inflation): AliasSafeMLP stays in safetyBlocks; cProfile copy share bounded by native copy frame', () => {
  withTmpDir('mt-1d-alias-safe-', (tmp) => {
    const srcPy = path.join(tmp, 'alias_safe_mlp.py');
    fs.writeFileSync(srcPy, [
      'import torch',
      'import torch.nn as nn',
      'import torch.nn.functional as F',
      'class AliasSafeMLP(nn.Module):',
      '    def forward(self, x):',
      '        saved_mid = x.clone()',
      '        h = F.relu(self.fc1(saved_mid))',
      '        h = F.relu(self.fc2(h))',
      '        out = self.fc3(h)',
      '        return out, saved_mid',
      ''
    ].join('\n'), 'utf8');

    const scanResult = scanPythonFile({ sourcePath: srcPy });
    const loaded = loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: srcPy });
    const lutResult = matchPythonLut(scanResult, loaded);

    // A. Static scan: saved_mid = x.clone() escapes & x is param -> DEFENSIVE_COPY_PROTECTED in safetyBlocks, not ACTION_REQUIRED
    const staticDiag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult });
    const staticPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'alias_safe_mlp.py', ...staticDiag });
    assert.ok(!staticDiag.priorities.some(p => p.ruleId === 'torch.clone_in_hot'),
      `Escaping param clone must not be emitted as actionable copy removal: ${JSON.stringify(staticDiag.priorities)}`);
    assert.ok(staticPlan.safetyBlocks.some(b => /:L6\b/.test(b.target) && /BLOCK_DEFENSIVE_COPY/.test(b.reason)),
      `Expected L6 escaping param clone in safetyBlocks: ${JSON.stringify(staticPlan.safetyBlocks)}`);
    assert.notEqual(staticPlan.status, 'ACTION_REQUIRED');

    // B. cProfile fusion: forward=94.3% inclusive (linear 58.3%, relu 7.3%, TensorBase.clone 5.2%) -> still protected in safetyBlocks, never PY_PAGEABLE_OR_HIDDEN_COPY
    const cprof = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: srcPy, line: 5, func: 'forward', calls: 10, selfUs: 12000, cumUs: 94300, isNative: false },
        { file: '~', line: 0, func: "{built-in method torch._C._nn.linear}", calls: 30, selfUs: 58300, cumUs: 58300, isNative: true },
        { file: '~', line: 0, func: "{built-in method torch.relu}", calls: 20, selfUs: 7300, cumUs: 7300, isNative: true },
        { file: '~', line: 0, func: "{method 'TensorBase.clone'}", calls: 10, selfUs: 5200, cumUs: 5200, isNative: true },
        { file: '/venv/site-packages/mod.py', line: 1, func: '__call__', calls: 30, selfUs: 17200, cumUs: 82300, isNative: false }
      ]
    });
    const profDiag = diagnosePython({ sourcePath: srcPy, scanResult, lutResult, cpuProf: cprof });
    const profPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'alias_safe_mlp.py', ...profDiag });
    assert.ok(!profDiag.priorities.some(p => p.verdict === 'PY_PAGEABLE_OR_HIDDEN_COPY'),
      `Escaping param clone under cProfile must not emit PY_PAGEABLE_OR_HIDDEN_COPY: ${JSON.stringify(profDiag.priorities)}`);
    assert.ok(profPlan.safetyBlocks.some(b => /:L6\b/.test(b.target)));
    assert.notEqual(profPlan.primaryTarget?.verdict, 'PY_PAGEABLE_OR_HIDDEN_COPY');
    assert.equal(profPlan.primaryTarget?.verdict, 'PY_NATIVE_KERNEL_HANDOFF');

    // C. Defense-in-depth: non-escaping local clone under cProfile must NOT inflate enclosing 94.3% share into confirmed copy bottleneck
    const localPy = path.join(tmp, 'local_clone.py');
    fs.writeFileSync(localPy, [
      'import torch',
      'import torch.nn as nn',
      'class LocalClone(nn.Module):',
      '    def forward(self, x):',
      '        local_buf = x + 1.0',
      '        tmp = local_buf.clone()',
      '        return self.fc1(tmp)',
      ''
    ].join('\n'), 'utf8');
    const lScan = scanPythonFile({ sourcePath: localPy });
    const lLut = matchPythonLut(lScan, loadLutRules({ lutPaths: [TPL_PYTORCH], sourcePath: localPy }));
    const lProfLowCopy = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: localPy, line: 4, func: 'forward', calls: 10, selfUs: 15000, cumUs: 94300, isNative: false },
        { file: '~', line: 0, func: "{built-in method torch._C._nn.linear}", calls: 10, selfUs: 58000, cumUs: 58000, isNative: true },
        { file: '~', line: 0, func: "{method 'TensorBase.clone'}", calls: 10, selfUs: 2500, cumUs: 2500, isNative: true },
        { file: '/venv/site-packages/mod.py', line: 1, func: 'wrap', calls: 10, selfUs: 24500, cumUs: 79300, isNative: false }
      ]
    });
    const lDiagLow = diagnosePython({ sourcePath: localPy, scanResult: lScan, lutResult: lLut, cpuProf: lProfLowCopy });
    const lPlanLow = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'python', sourceFile: 'local_clone.py', ...lDiagLow });
    assert.equal(lDiagLow.priorities[0].causeConfirmed, false,
      `cProfile clone frame <5% (2.5%) must NOT confirm 94.3% copy bottleneck: ${JSON.stringify(lDiagLow.priorities[0])}`);
    assert.equal(lPlanLow.status, 'VERIFY_CAUSE');

    // When native clone frame IS >=5% (e.g. 12%), reported wallSharePct is bounded by native copy frame (12%), not enclosing 94.3%
    const lProfMedCopy = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: localPy, line: 4, func: 'forward', calls: 10, selfUs: 15000, cumUs: 94300, isNative: false },
        { file: '~', line: 0, func: "{built-in method torch._C._nn.linear}", calls: 10, selfUs: 48000, cumUs: 48000, isNative: true },
        { file: '~', line: 0, func: "{method 'TensorBase.clone'}", calls: 10, selfUs: 12000, cumUs: 12000, isNative: true },
        { file: '/venv/site-packages/mod.py', line: 1, func: 'wrap', calls: 10, selfUs: 25000, cumUs: 79300, isNative: false }
      ]
    });
    const lDiagMed = diagnosePython({ sourcePath: localPy, scanResult: lScan, lutResult: lLut, cpuProf: lProfMedCopy });
    assert.equal(lDiagMed.priorities[0].verdict, 'PY_PAGEABLE_OR_HIDDEN_COPY');
    assert.ok(lDiagMed.priorities[0].wallSharePct <= 12.1,
      `Copy wallSharePct must be bounded by native clone frame (12%), not inflated to 94.3%; got ${lDiagMed.priorities[0].wallSharePct}`);
  });
});

test('1D-2 (P3 A4_tiny_graph_once): NSYS graph workload with 0 kernel sum and tiny 50.72 us setup/teardown copies returns GPU_COMPUTE_ACTIVE', () => {
  const tinyGraphNoKernCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '99.1,11390000,550,20709,20000,18000,30000,1000,cudaGraphLaunch_v10000',
    '0.5,60000,1,60000,60000,60000,60000,0,cudaGraphInstantiateWithFlags_v11040',
    '0.4,41030,1,41030,41030,41030,41030,0,cudaStreamSynchronize',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation',
    '53.5,27140,1,27140,27140,27140,27140,0,[CUDA memcpy Host-to-Device]',
    '46.5,23580,1,23580,23580,23580,23580,0,[CUDA memcpy Device-to-Host]'
  ].join('\n');
  const res = parseNsysStatsCsv(tinyGraphNoKernCsv);
  assert.equal(res.verdict, 'GPU_COMPUTE_ACTIVE',
    `tiny_graph_once with 50.72 us setup/teardown copies must return GPU_COMPUTE_ACTIVE, got ${res.verdict}`);

  // Real multi-ms async transfer pipeline still returns GPU_VERIFY_OVERLAP
  const realTransferCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
    '95.0,2000000,200,10000,cudaLaunchKernel',
    '5.0,100000,20,5000,cudaMemcpyAsync',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Name',
    '100.0,40000000,200,200000,gemm_f16',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Operation',
    '100.0,25000000,20,1250000,[CUDA memcpy Host-to-Device (Pinned)]'
  ].join('\n');
  const xferRes = parseNsysStatsCsv(realTransferCsv);
  assert.equal(xferRes.verdict, 'GPU_VERIFY_OVERLAP');
  assert.equal(xferRes.causeConfirmed, false);
});

test('1D-3 (P3 import-dilution clamp <=100% & consistent <import-bootstrap> inclusive % display)', () => {
  // A. Outer frame cumUs includes stripped import bootstrap children -> hotLocations must clamp <= 100%
  const prof = parseCProfileJson({
    schema: 'mousetrap-cprofile/1',
    totalWallUs: 10000000,
    entries: [
      { file: '<frozen importlib._bootstrap>', line: 1200, func: '_find_and_load', calls: 500, selfUs: 2220000, cumUs: 9760000, isNative: false },
      { file: '/usr/lib/python3.12/inspect.py', line: 100, func: 'signature', calls: 1000, selfUs: 4000000, cumUs: 4100000, isNative: false },
      { file: '/app/script.py', line: 1, func: '<module>', calls: 1, selfUs: 200000, cumUs: 9900000, isNative: false },
      { file: '/app/script.py', line: 20, func: 'outer_main', calls: 1, selfUs: 300000, cumUs: 9700000, isNative: false },
      { file: '/app/script.py', line: 35, func: 'worker', calls: 1, selfUs: 3280000, cumUs: 3280000, isNative: false }
    ]
  });
  assert.equal(prof.summary.importDiluted, true);
  assert.ok(prof.hotLocations.length > 0);
  for (const loc of prof.hotLocations) {
    assert.ok(loc.wallSharePct <= 100, `wallSharePct must be <= 100%, got ${loc.wallSharePct} on ${loc.func}`);
    assert.ok(loc.inclusivePct <= 100, `inclusivePct must be <= 100%, got ${loc.inclusivePct} on ${loc.func}`);
  }

  // B. Fallback <import-bootstrap> priority reports inclusive % (97.6%), never contradictory "22.2% (>50%)"
  const profOnlyImport = parseCProfileJson({
    schema: 'mousetrap-cprofile/1',
    totalWallUs: 10000000,
    entries: [
      { file: '<frozen importlib._bootstrap>', line: 1200, func: '_find_and_load', calls: 500, selfUs: 2220000, cumUs: 9760000, isNative: false },
      { file: '~', line: 0, func: '{built-in method _imp.exec_dynamic}', calls: 20, selfUs: 7770000, cumUs: 7770000, isNative: true }
    ]
  });
  // Simulate self-only 22.2% vs inclusive 97.6% fallback when no steady-state user priority survives
  profOnlyImport.summary.importBootstrapSharePct = 22.2;
  profOnlyImport.summary.importBootstrapCumPct = 97.6;
  profOnlyImport.summary.importDiluted = true;
  profOnlyImport.hotLocations = [];
  const diag = diagnosePython({ sourcePath: '/app/tiny.py', cpuProf: profOnlyImport });
  const bootPrio = diag.priorities.find(p => p.func === '<import-bootstrap>');
  assert.ok(bootPrio, `Expected <import-bootstrap> fallback priority, got: ${JSON.stringify(diag.priorities)}`);
  assert.equal(bootPrio.wallSharePct, 97.6, `Expected inclusive 97.6% on <import-bootstrap>, got ${bootPrio.wallSharePct}`);
  assert.match(bootPrio.evidence, /97\.6%/);
  assert.doesNotMatch(bootPrio.evidence, /22\.2%.*\(>50%\)/);
});

// =========================================================================
// v0.9.1 Micro-Patch: LUT Match Validation, Malformed NCU CSV, PTX mul.wide/rem
// =========================================================================

test('v0.9.1-1: validateLutDocument rejects unknown match keys, empty match {}, and empty/unknown anyOf while all templates pass', () => {
  const mkDoc = (matchObj) => ({
    schema: 'mousetrap-lut/1',
    name: 'test-lut',
    rules: [{
      id: 'test.bad_rule',
      trait: 'HIDDEN_COPY_LAYOUT',
      match: matchObj,
      explanation: 'test explanation',
      fixPattern: 'test fix'
    }]
  });

  // Unknown match key (e.g. "method") must throw instead of silently acting as a wildcard
  assert.throws(
    () => validateLutDocument(mkDoc({ nodeType: 'call', method: 'copy' }), 'bad.lut.json'),
    /unknown.*match.*key|method/i
  );

  // Empty match: {} must throw
  assert.throws(
    () => validateLutDocument(mkDoc({}), 'empty.lut.json'),
    /empty|predicate/i
  );

  // Ineffective matcher (anyOf: [] or null-only keys) must throw
  assert.throws(
    () => validateLutDocument(mkDoc({ anyOf: [] }), 'empty_anyof.lut.json'),
    /empty|predicate|anyOf/i
  );

  // Unknown key nested inside anyOf must throw
  assert.throws(
    () => validateLutDocument(mkDoc({ nodeType: 'call', anyOf: [{ method: 'foo' }] }), 'nested_bad.lut.json'),
    /unknown.*key|method/i
  );

  // Unknown key nested inside hotContext must throw
  assert.throws(
    () => validateLutDocument(mkDoc({ nodeType: 'call', attrIn: ['foo'], hotContext: { bogus: 1 } }), 'hc_bad.lut.json'),
    /unknown.*hotContext|bogus/i
  );

  // All shipped templates under templates/lut/*.json must pass validation
  const tplDir = path.join(ROOT, 'templates', 'lut');
  const tplFiles = fs.readdirSync(tplDir).filter(f => f.endsWith('.json'));
  assert.ok(tplFiles.length >= 3);
  for (const f of tplFiles) {
    const raw = JSON.parse(fs.readFileSync(path.join(tplDir, f), 'utf8'));
    const validated = validateLutDocument(raw, f);
    assert.ok(validated.rules.length > 0, `Template ${f} must validate cleanly`);
  }
});

test('v0.9.1-2: ERR_NVGPUCTRPERM / malformed NCU CSV emits structured VERIFY_SCHEMA JSON (never 0-byte stdout) and --ncu-source-csv never silently swallows errors', () => {
  withTmpDir('mt-091-ncu-err-', (tmp) => {
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const errText = [
      '==PROF== Connected to process 12345 (/workspace/bench)',
      '==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.',
      '==ERROR== Profiling failed.'
    ].join('\n');

    const errCsv = path.join(tmp, 'ncu_perm_err.csv');
    fs.writeFileSync(errCsv, errText, 'utf8');

    const validNcuCsv = path.join(tmp, 'ncu_ok.csv');
    fs.writeFileSync(validNcuCsv, [
      '"ID","Kernel Name","CC","Block Size","Grid Size","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"',
      '"","","","(256,1,1)","(1024,1,1)","us","%","%"',
      '"0","vec_add(float*, float*)","8.9","(256,1,1)","(1024,1,1)","120.0","40.0","65.0"'
    ].join('\n'), 'utf8');

    const ptxPath = path.join(tmp, 'sample.ptx');
    fs.writeFileSync(ptxPath, [
      '.version 8.0',
      '.target sm_89',
      '.address_size 64',
      '.visible .entry vec_add(.param .u64 a) {',
      '  .reg .f32 %f<2>;',
      '  .reg .b64 %rd<2>;',
      '  ld.param.u64 %rd1, [a];',
      '  ld.global.f32 %f1, [%rd1];',
      '  ret;',
      '}',
      ''
    ].join('\n'), 'utf8');

    // A. Direct malformed/error NCU CSV via CLI --json -> valid JSON (never 0 bytes), schemaHealth=invalid, agentPlan=VERIFY_SCHEMA
    const directRes = spawnSync(process.execPath, [cliPath, 'analyze', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(directRes.status, 0, `Direct error NCU CSV --json must emit structured report, stderr:\n${directRes.stderr}`);
    assert.ok(directRes.stdout.trim().length > 0, 'CLI --json stdout must NEVER be 0 bytes on NCU error CSV');
    const directIr = JSON.parse(directRes.stdout);
    assert.equal(directIr.schema, 'mousetrap-ir/0.4');
    assert.equal(directIr.mode, 'ncu');
    assert.equal(directIr.schemaHealth.status, 'invalid');
    assert.equal(directIr.agentPlan.status, 'VERIFY_SCHEMA');
    assert.match(JSON.stringify(directIr.schemaHealth.warnings), /ERR_NVGPUCTRPERM/);

    // B. --ncu-csv attached to .ptx with ERR_NVGPUCTRPERM -> valid JSON, schemaHealth=invalid, agentPlan=VERIFY_SCHEMA
    const attachedRes = spawnSync(process.execPath, [cliPath, 'analyze', ptxPath, '--ncu-csv', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(attachedRes.status, 0, `Attached --ncu-csv error must emit structured report, stderr:\n${attachedRes.stderr}`);
    const attachedIr = JSON.parse(attachedRes.stdout);
    assert.equal(attachedIr.schemaHealth.status, 'invalid');
    assert.equal(attachedIr.agentPlan.status, 'VERIFY_SCHEMA');
    assert.match(JSON.stringify(attachedIr.schemaHealth.warnings), /ERR_NVGPUCTRPERM/);

    // C. --ncu-source-csv with ERR_NVGPUCTRPERM paired with valid NCU CSV -> never silently ignored; sourceSchemaHealth='invalid' + warnings + agentPlan notes
    const srcPairRes = spawnSync(process.execPath, [cliPath, 'analyze', validNcuCsv, '--ncu-source-csv', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(srcPairRes.status, 0, srcPairRes.stderr);
    const srcPairIr = JSON.parse(srcPairRes.stdout);
    assert.equal(srcPairIr.sourceSchemaHealth, 'invalid');
    assert.ok(
      (srcPairIr.warnings || []).some(w => /ERR_NVGPUCTRPERM/i.test(w)) ||
      (srcPairIr.uncertainty || []).some(u => /ERR_NVGPUCTRPERM/i.test(u)),
      `Expected ERR_NVGPUCTRPERM warning on report: ${JSON.stringify(srcPairIr)}`
    );
    assert.ok(
      (srcPairIr.agentPlan.notes || []).some(n => /ERR_NVGPUCTRPERM|ncu-source/i.test(n)),
      `Expected source CSV error surfaced in agentPlan.notes: ${JSON.stringify(srcPairIr.agentPlan)}`
    );

    // D. --ncu-source-csv with ERR_NVGPUCTRPERM attached to .ptx WITHOUT --ncu-csv -> never silently swallowed
    const srcOnlyRes = spawnSync(process.execPath, [cliPath, 'analyze', ptxPath, '--ncu-source-csv', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(srcOnlyRes.status, 0, srcOnlyRes.stderr);
    const srcOnlyIr = JSON.parse(srcOnlyRes.stdout);
    assert.equal(srcOnlyIr.sourceSchemaHealth, 'invalid');
    assert.ok(
      (srcOnlyIr.uncertainty || []).some(u => /ERR_NVGPUCTRPERM/i.test(u)) ||
      (srcOnlyIr.warnings || []).some(w => /ERR_NVGPUCTRPERM/i.test(w)),
      `Standalone --ncu-source-csv on .ptx must not silently swallow error: ${JSON.stringify(srcOnlyIr)}`
    );
    assert.ok((srcOnlyIr.agentPlan.notes || []).some(n => /ERR_NVGPUCTRPERM|ncu-source/i.test(n)));

    // E. `mousetrap check` on ERR_NVGPUCTRPERM NCU CSV exits 1 with structured JSON
    const chkRes = spawnSync(process.execPath, [cliPath, 'check', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(chkRes.status, 1, `mousetrap check on ERR_NVGPUCTRPERM CSV must exit 1; got ${chkRes.status}`);
    const chkIr = JSON.parse(chkRes.stdout);
    assert.equal(chkIr.pass, false);
    assert.equal(chkIr.agentPlan.status, 'VERIFY_SCHEMA');
  });
});

test('v0.9.1-3: PTX mul.wide.s32 + cvta.to.global propagates stride with unproven_32bit_wrap; rem.s32 & non-uniform mul conservatively invalidate', () => {
  // A. nvcc -O3 pattern: mul.lo.s32 -> mul.wide.s32 -> add.s64 -> cvta.to.global.u64 -> ld.global.nc.f32
  const ptxWide = [
    '.visible .entry strided_wide(.param .u64 p_in, .param .u32 p_s) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  mul.wide.s32 %rd2, %r4, 4;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  cvta.to.global.u64 %rd4, %rd3;',
    '  ld.global.nc.f32 %f1, [%rd4];',
    '  ret;',
    '}'
  ].join('\n');
  const wideRes = analyzePtxRuntimeStride(ptxWide);
  assert.ok(wideRes && wideRes.kind === 'parametric-stride',
    `Expected parametric-stride through mul.wide.s32 + cvta.to.global, got: ${JSON.stringify(wideRes)}`);
  assert.equal(wideRes.overflowStatus, 'unproven_32bit_wrap');

  // B. rem.s32 conservative boundary: mul.lo.s32 -> rem.s32 -> mul.wide.s32 -> ld.global.nc.f32 -> invalidated (null)
  const ptxRem = [
    '.visible .entry strided_rem(.param .u64 p_in, .param .u32 p_s, .param .u32 p_n) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  ld.param.u32 %r3, [p_n];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  rem.s32 %r5, %r4, %r3;',
    '  mul.wide.s32 %rd2, %r5, 4;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.nc.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxRem), null, 'rem.s32 must conservatively invalidate strided provenance');

  // C. rem.s32 on %tid itself must invalidate %tid provenance (no stale leak into later mul.lo.s32)
  const ptxRemTid = [
    '.visible .entry rem_tid(.param .u64 p_in, .param .u32 p_s, .param .u32 p_n) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  ld.param.u32 %r3, [p_n];',
    '  mov.u32 %r1, %tid.x;',
    '  rem.s32 %r1, %r1, %r3;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  mul.wide.s32 %rd2, %r4, 4;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.nc.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxRemTid), null, 'rem.s32 overwriting %tid reg must invalidate %tid provenance');

  // D. mul.wide.s32 with non-uniform lane-varying multiplier must conservatively invalidate (not claim linear stride)
  const ptxNonUniMul = [
    '.visible .entry nonuni_mul(.param .u64 p_in, .param .u32 p_s) {',
    '  ld.param.u64 %rd1, [p_in];',
    '  ld.param.u32 %r2, [p_s];',
    '  mov.u32 %r1, %tid.x;',
    '  mul.lo.s32 %r4, %r1, %r2;',
    '  mul.wide.s32 %rd2, %r4, %r1;',
    '  add.s64 %rd3, %rd1, %rd2;',
    '  ld.global.nc.f32 %f1, [%rd3];',
    '  ret;',
    '}'
  ].join('\n');
  assert.equal(analyzePtxRuntimeStride(ptxNonUniMul), null, 'mul.wide.s32 by non-uniform register must conservatively invalidate linear stride');
});

test('v0.9.2-1: ncu 2024.3.2 --page source --print-source cuda,sass (File Path + Function Name + duplicate Source + L2 Excessive) parses cleanly; SASS-only invalid & metric-less partial', () => {
  // Real ncu 2024.3.2 cuda,sass fixture covering:
  //   - K1:L8 with metrics on CUDA row + SASS child sub-row (must NOT double count; must NOT add Ideal into total sectors)
  //   - K2:L7 with blank metrics on CUDA row + metrics on SASS child sub-row
  const ncu2024CudaSassCsv = [
    '"File Path","/workspace/kernels/stride_bench.cu"',
    '"Function Name","k1_strided(const float*, float*, int, int)"',
    '"Line No","Source","Address","Source","Instructions Executed","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Ideal","L2 Theoretical Sectors Global Excessive"',
    '"7","int idx = blockIdx.x * blockDim.x + threadIdx.x;","","","1048576","","",""',
    '"8","out[idx] = in[idx * stride];","","","2097152","4718592","1048576","3670016"',
    '"","","0x00000120","LDG.E.SYS R2, [R2.64]","1048576","4718592","1048576","3670016"',
    '"File Path","/workspace/kernels/transpose_bench.cu"',
    '"Function Name","k2_transpose_naive(const float*, float*, int)"',
    '"Line No","Source","Address","Source","Instructions Executed","L2 Theoretical Sectors Global Excessive"',
    '"7","out[x * N + y] = in[y * N + x];","","","1048576",""',
    '"","","0x00000240","STG.E.SYS [R4.64], R3","1048576","2097152"'
  ].join('\n');

  assert.equal(isNcuSourceCsv(ncu2024CudaSassCsv), true, 'isNcuSourceCsv must detect File Path + Function Name + cuda,sass header');
  const parsed = parseNcuSourceCsv(ncu2024CudaSassCsv);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.sourceSchemaHealth, 'ok');
  assert.equal(parsed.uncoalescedLines.length, 2);

  const k1Line = parsed.uncoalescedLines.find(l => l.basename === 'stride_bench.cu' && l.line === 8);
  assert.ok(k1Line, `Expected K1:L8 in uncoalescedLines: ${JSON.stringify(parsed.uncoalescedLines)}`);
  assert.equal(k1Line.kernelName, 'k1_strided(const float*, float*, int, int)');
  assert.equal(k1Line.code, 'out[idx] = in[idx * stride];', 'Must prefer CUDA Source column over duplicate SASS Source column');
  assert.equal(k1Line.sectors, 4718592, 'Must NOT inflate total sectors with Ideal column or SASS child row');
  assert.equal(k1Line.excessiveSectors, 3670016);
  assert.equal(k1Line.excessivePct, 77.8);

  const k2Line = parsed.uncoalescedLines.find(l => l.basename === 'transpose_bench.cu' && l.line === 7);
  assert.ok(k2Line, `Expected K2:L7 in uncoalescedLines: ${JSON.stringify(parsed.uncoalescedLines)}`);
  assert.equal(k2Line.kernelName, 'k2_transpose_naive(const float*, float*, int)');
  assert.equal(k2Line.code, 'out[x * N + y] = in[y * N + x];');
  assert.equal(k2Line.excessiveSectors, 2097152);

  // SASS-only ("Address","Source" with no "Line No") must stay "invalid"
  const sassOnlyCsv = [
    '"File Path","/workspace/kernels/stride_bench.cu"',
    '"Function Name","k1_strided(const float*, float*, int, int)"',
    '"Address","Source","L2 Theoretical Sectors Global Excessive"',
    '"0x00000120","LDG.E.SYS R2, [R2.64]","3670016"'
  ].join('\n');
  const sassRes = parseNcuSourceCsv(sassOnlyCsv);
  assert.equal(sassRes.ok, false);
  assert.equal(sassRes.sourceSchemaHealth, 'invalid');

  // Metric-less ("Line No","Source" without sector metrics) must stay "partial"
  const metricLessWithPath = [
    '"File Path","/workspace/kernels/clean.cu"',
    '"Line No","Source"',
    '"1","__global__ void clean(float* a) {}"'
  ].join('\n');
  const partialRes1 = parseNcuSourceCsv(metricLessWithPath);
  assert.equal(partialRes1.ok, true);
  assert.equal(partialRes1.sourceSchemaHealth, 'partial');

  const metricLessBare = [
    '"Line No","Source"',
    '"1","__global__ void clean(float* a) {}"'
  ].join('\n');
  const partialRes2 = parseNcuSourceCsv(metricLessBare);
  assert.equal(partialRes2.ok, true);
  assert.equal(partialRes2.sourceSchemaHealth, 'partial');
});

test('v0.9.2-2: standalone invalid --ncu-source-csv escalates agentPlan.status to VERIFY_SCHEMA and fails check gate (exit 1)', () => {
  withTmpDir('mt-092-src-escalate-', (tmp) => {
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const errCsv = path.join(tmp, 'bad_source.csv');
    fs.writeFileSync(errCsv, '==ERROR== ERR_NVGPUCTRPERM - Permission denied for GPU performance counters.\n', 'utf8');

    const ptxPath = path.join(tmp, 'clean.ptx');
    fs.writeFileSync(ptxPath, [
      '.version 8.0',
      '.target sm_89',
      '.address_size 64',
      '.visible .entry clean_copy(.param .u64 a) {',
      '  .reg .f32 %f<2>;',
      '  .reg .b64 %rd<2>;',
      '  ld.param.u64 %rd1, [a];',
      '  ld.global.f32 %f1, [%rd1];',
      '  ret;',
      '}',
      ''
    ].join('\n'), 'utf8');

    // Standalone invalid --ncu-source-csv on clean PTX must NEVER claim STATIC_CLEAN -> VERIFY_SCHEMA
    const analyzeRes = spawnSync(process.execPath, [cliPath, 'analyze', ptxPath, '--ncu-source-csv', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(analyzeRes.status, 0, analyzeRes.stderr);
    const ir = JSON.parse(analyzeRes.stdout);
    assert.equal(ir.sourceSchemaHealth, 'invalid');
    assert.equal(ir.agentPlan.status, 'VERIFY_SCHEMA',
      `Standalone invalid --ncu-source-csv must escalate to VERIFY_SCHEMA (never STATIC_CLEAN); got ${JSON.stringify(ir.agentPlan)}`);

    // `mousetrap check` on standalone invalid --ncu-source-csv must exit 1
    const checkRes = spawnSync(process.execPath, [cliPath, 'check', ptxPath, '--ncu-source-csv', errCsv, '--json'], { encoding: 'utf8' });
    assert.equal(checkRes.status, 1, `mousetrap check must exit 1 on standalone invalid --ncu-source-csv; got ${checkRes.status}`);
    const chk = JSON.parse(checkRes.stdout);
    assert.equal(chk.pass, false);
    assert.equal(chk.agentPlan.status, 'VERIFY_SCHEMA');
  });
});

test('v0.9.3-1: NSYS cold lazy-load cudaLaunchKernel spike on captured CUDA Graph resolves to GPU_COMPUTE_ACTIVE while eager tiny-kernel stays GPU_LAUNCH_BOUND', () => {
  // Exact live NVIDIA L4 PyTorch 2.14.1+cu126 CUDA Graph trace (6.55x real speedup)
  const pytorchCudaGraphCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '67.1,75431090,57,1323352.5,6880.0,3200,17997370,3821400.0,cudaLaunchKernel',
    '19.0,21371490,4,5342872.5,4100000.0,1200000,11900000,4500000.0,cuLibraryLoadData',
    '12.8,14390000,12,1199166.7,900000.0,100000,4000000,1100000.0,cudaMalloc',
    '1.0,1111710,200,5558.6,4740.0,3900,28100,2400.0,cudaGraphLaunch_v10000',
    '0.1,141200,1,141200.0,141200.0,141200,141200,0.0,cudaGraphInstantiateWithFlags_v11040',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,144160,52,2772.3,2650.0,1920,5120,640.0,void at::native::elementwise_kernel<float>(int)'
  ].join('\n');

  const graphRes = parseNsysStatsCsv(pytorchCudaGraphCsv);
  assert.equal(graphRes.verdict, 'GPU_COMPUTE_ACTIVE',
    `Captured CUDA Graph with cold lazy-load cudaLaunchKernel warmup must emit GPU_COMPUTE_ACTIVE; got ${graphRes.verdict} (${JSON.stringify(graphRes.findings)})`);
  assert.equal(graphRes.apiSummary.graphLaunchCount, 200);
  assert.equal(graphRes.apiSummary.eagerLaunchCount, 57);
  assert.ok(graphRes.apiSummary.coldLaunchInitUs > 70000,
    `Expected cold lazy-load skew > 70,000 us separated from launchApiUs; got ${graphRes.apiSummary.coldLaunchInitUs}`);
  assert.ok(graphRes.findings.some(f => /cold lazy-load/i.test(f)),
    `Expected informative cold lazy-load finding; got ${JSON.stringify(graphRes.findings)}`);

  // Minimal 4-row CUDA Graph trace (no extra cudaMalloc rows) must ALSO resolve to GPU_COMPUTE_ACTIVE
  const minimalGraphCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '76.9,75431090,57,1323352.5,6880.0,3200,17997370,3821400.0,cudaLaunchKernel',
    '21.8,21371490,4,5342872.5,4100000.0,1200000,11900000,4500000.0,cuLibraryLoadData',
    '1.1,1111710,200,5558.6,4740.0,3900,28100,2400.0,cudaGraphLaunch_v10000',
    '0.1,141200,1,141200.0,141200.0,141200,141200,0.0,cudaGraphInstantiateWithFlags_v11040',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,144160,52,2772.3,2650.0,1920,5120,640.0,void at::native::elementwise_kernel<float>(int)'
  ].join('\n');
  const minGraphRes = parseNsysStatsCsv(minimalGraphCsv);
  assert.equal(minGraphRes.verdict, 'GPU_COMPUTE_ACTIVE',
    `Minimal 4-row CUDA Graph CSV must emit GPU_COMPUTE_ACTIVE; got ${minGraphRes.verdict}`);

  // Live PyTorch L4 Eager trace (1,037 cudaLaunchKernel, 0 cudaGraphLaunch, avgKernelUs = 2.77 us) must stay GPU_LAUNCH_BOUND
  const pytorchEagerCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '79.0,80886000,1037,78000.0,6880.0,3200,17997370,950000.0,cudaLaunchKernel',
    '21.0,21371490,4,5342872.5,4100000.0,1200000,11900000,4500000.0,cuLibraryLoadData',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,2872490,1037,2770.0,2650.0,1920,5120,640.0,void at::native::elementwise_kernel<float>(int)'
  ].join('\n');
  const eagerRes = parseNsysStatsCsv(pytorchEagerCsv);
  assert.equal(eagerRes.verdict, 'GPU_LAUNCH_BOUND',
    `Live eager tiny-kernel trace must remain GPU_LAUNCH_BOUND; got ${eagerRes.verdict}`);
});

test('v0.9.3-2: unprofiled Python static candidates sort by (severity, hotContext, loopDepth, line) while keeping causeConfirmed=false and VERIFY_CAUSE', () => {
  withTmpDir('mt-093-static-sort-', (tmp) => {
    const pyPath = path.join(tmp, 'vision_pipeline.py');
    const lines = [
      'def preprocess_aux_channel_01(x):',
      '    # cold/uncalled loopDepth=0 medium decoy',
      '    y = x.dup_copy()',
      '    return y',
      ''
    ];
    while (lines.length < 36) lines.push('# filler');
    lines.push(
      'def run_inspection_batch(frames, dev):',
      '    total = 0.0',
      '    for frame in frames:',
      '        t = frame.upload_sync(dev)',
      '        total += t.read_scalar()',
      '    return total',
      ''
    );
    fs.writeFileSync(pyPath, lines.join('\n'), 'utf8');

    const lutPath = path.join(tmp, 'custom.lut.json');
    fs.writeFileSync(lutPath, JSON.stringify({
      schema: 'mousetrap-lut/1',
      name: 'h1-sort-test',
      rules: [
        {
          id: 'h1.cold_copy',
          trait: 'HIDDEN_COPY_LAYOUT',
          severity: 'medium',
          match: { nodeType: 'call', attrIn: ['dup_copy'] },
          explanation: 'Defensive or redundant copy outside loop.',
          fixPattern: 'Verify whether copy is hot before eliminating.'
        },
        {
          id: 'h1.loop_sync',
          trait: 'IMPLICIT_GPU_SYNC',
          severity: 'high',
          match: { nodeType: 'call', attrIn: ['read_scalar'], minLoopDepth: 1 },
          explanation: 'Host-device scalar sync inside hot loop.',
          fixPattern: 'Batch scalar readouts outside the loop.'
        },
        {
          id: 'h1.loop_h2d',
          trait: 'HIDDEN_COPY_LAYOUT',
          severity: 'high',
          match: { nodeType: 'call', attrIn: ['upload_sync'], minLoopDepth: 1 },
          explanation: 'Per-frame H2D upload inside hot loop.',
          fixPattern: 'Use pinned async staging outside the loop.'
        }
      ]
    }, null, 2), 'utf8');

    const { report } = runAnalysis({
      sourcePath: pyPath,
      staticOnly: true,
      lutPaths: [lutPath]
    });

    assert.equal(report.confidence, 'static-heuristic');
    assert.ok(report.priorities.length >= 3);
    assert.equal(report.priorities[0].severity, 'high',
      `Expected high-severity hot-loop finding first, got: ${JSON.stringify(report.priorities.map(p => ({ line: p.line, sev: p.severity, depth: p.loopDepth })))}`);
    assert.equal(report.priorities[0].line, 40,
      `Expected loopDepth=1 high finding at L40 first, got L${report.priorities[0].line}`);
    assert.equal(report.priorities[0].causeConfirmed, false);
    assert.equal(report.agentPlan.status, 'VERIFY_CAUSE');
    assert.equal(report.agentPlan.primaryTarget.line, 40);
    assert.equal(report.agentPlan.primaryTarget.causeConfirmed, false);
    // Medium loopDepth=0 decoy at L3 must rank after both L40 and L41 high-severity loop hits
    assert.equal(report.priorities[report.priorities.length - 1].line, 3);
  });
});

test('v0.9.3-3: full live L4 PyTorch CUDA Graph trace suppresses invalid ratioSyncSignal against warmup-only gpuTotalUs while genuine >=35% sync still flags', () => {
  const fullL4GraphCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '67.1,75431090,57,1323352.5,6880.0,3200,17997370,3821400.0,cudaLaunchKernel',
    '19.0,21371490,4,5342872.5,4100000.0,1200000,11900000,4500000.0,cuLibraryLoadData',
    '3.6,4071010,2,2035505.0,2035505.0,1500000,2571010,750000.0,cudaGetDeviceProperties_v2_v12000',
    '2.3,2531870,1,2531870.0,2531870.0,2531870,2531870,0.0,cudaFree',
    '2.1,2393490,128,18699.1,15000.0,5000,90000,12000.0,cudaStreamCreateWithPriority',
    '1.1,1280400,1,1280400.0,1280400.0,1280400,1280400,0.0,cudaHostAlloc',
    '1.1,1255440,4,313860.0,280000.0,100000,600000,180000.0,cudaDeviceSynchronize',
    '1.0,1111710,200,5558.6,4740.0,3900,28100,2400.0,cudaGraphLaunch_v10000',
    '0.8,934070,9,103785.6,90000.0,20000,250000,60000.0,cudaMalloc',
    '0.1,141200,1,141200.0,141200.0,141200,141200,0.0,cudaGraphInstantiateWithFlags_v11040',
    '0.1,75270,5,15054.0,14000.0,8000,25000,5000.0,cudaStreamSynchronize',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,144160,52,2772.3,2650.0,1920,5120,640.0,void at::native::elementwise_kernel<float>(int)',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation',
    '93.9,47970,12,3997.5,3500.0,1200,9000,2000.0,[CUDA memcpy Host-to-Device]',
    '3.7,1890,2,945.0,945.0,800,1090,205.0,[CUDA memcpy Device-to-Host]',
    '2.4,1250,2,625.0,625.0,600,650,35.0,[CUDA memcpy Device-to-Device]'
  ].join('\n');

  const parsed = parseNsysStatsCsv(fullL4GraphCsv);
  assert.equal(parsed.verdict, 'GPU_COMPUTE_ACTIVE',
    `Full live L4 PyTorch CUDA Graph CSV must emit GPU_COMPUTE_ACTIVE (not GPU_SYNC_STALL); got ${parsed.verdict} (${JSON.stringify(parsed.findings)})`);
  const plan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'b3_cuda_nsys_graph.csv', ...parsed });
  assert.equal(plan.status, 'NO_ACTIONABLE_FINDINGS',
    `Expected NO_ACTIONABLE_FINDINGS on healthy captured CUDA Graph trace; got ${JSON.stringify(plan)}`);

  // Negative control: captured CUDA Graph with genuinely high steady-state sync share (>= 35%) MUST still flag sync stall
  const syncHeavyGraphCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '60.0,75431090,57,1323352.5,6880.0,3200,17997370,3821400.0,cudaLaunchKernel',
    '17.0,21371490,4,5342872.5,4100000.0,1200000,11900000,4500000.0,cuLibraryLoadData',
    '18.0,20000000,200,100000.0,95000.0,40000,300000,20000.0,cudaStreamSynchronize',
    '1.0,1111710,200,5558.6,4740.0,3900,28100,2400.0,cudaGraphLaunch_v10000',
    '0.1,141200,1,141200.0,141200.0,141200,141200,0.0,cudaGraphInstantiateWithFlags_v11040',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,144160,52,2772.3,2650.0,1920,5120,640.0,void at::native::elementwise_kernel<float>(int)'
  ].join('\n');
  const syncHeavy = parseNsysStatsCsv(syncHeavyGraphCsv);
  assert.equal(syncHeavy.verdict, 'GPU_SYNC_STALL',
    `Graph workload with >=35% steady sync share must still flag GPU_SYNC_STALL; got ${syncHeavy.verdict}`);
});

test('v0.9.4-1: NSYS high pinned-host alloc overhead (33x cudaMallocHost/cudaFreeHost = 1.409s) emits PINNED_HOST_ALLOC_CHURN + VERIFY_CAUSE + HTML badge on summary-only CSV', () => {
  const pinnedChurnCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '55.0,1043000000,33,31606060.6,31000000.0,18000000,45000000,6000000.0,cudaMallocHost',
    '19.3,366000000,33,11090909.1,10500000.0,6000000,19000000,3000000.0,cudaFreeHost',
    '20.0,379000000,4200,90238.1,85000.0,10000,300000,20000.0,cudaLaunchKernel',
    '5.7,108000000,120,900000.0,850000.0,200000,2000000,200000.0,cudaStreamSynchronize',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,7200000000,4200,1714285.7,1680000.0,900000,2800000,300000.0,void matmul_q_kernel<float>(int)',
    '',
    'Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation',
    '100.0,45000000,66,681818.2,650000.0,300000,1200000,150000.0,[CUDA memcpy Host-to-Device]'
  ].join('\n');

  const parsed = parseNsysStatsCsv(pinnedChurnCsv);
  assert.equal(parsed.verdict, 'PINNED_HOST_ALLOC_CHURN',
    `Expected PINNED_HOST_ALLOC_CHURN on 33x cudaMallocHost/cudaFreeHost overhead; got ${parsed.verdict}`);
  assert.equal(parsed.causeConfirmed, false,
    'Summary-only NSYS CSV has no per-event timestamps and must keep causeConfirmed=false');
  assert.equal(parsed.apiSummary.pinnedHostAllocPairs, 33);
  assert.equal(parsed.apiSummary.pinnedHostAllocCount, 33);
  assert.equal(parsed.apiSummary.pinnedHostFreeCount, 33);
  assert.equal(parsed.apiSummary.pinnedHostAllocUs, 1409000);
  assert.ok(parsed.apiSummary.pinnedHostAllocShareOfApiPct >= 74.0);
  assert.ok(parsed.findings.some(f => /33.*pair|pinned/i.test(f)));
  assert.ok(parsed.uncertainty.some(u => /timestamp|interval|overlap|startup/i.test(u)));

  const report = { schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'pinned_churn.csv', ...parsed };
  const plan = buildAgentPlan(report);
  assert.equal(plan.status, 'VERIFY_CAUSE');
  assert.equal(plan.primaryTarget.verdict, 'PINNED_HOST_ALLOC_CHURN');
  assert.equal(plan.primaryTarget.causeConfirmed, false);
  assert.ok(plan.primaryTarget.requiredContractChecks.some(c => /cuda_api_trace/i.test(c) && /cuda_gpu_trace/i.test(c)),
    `Expected timeline verification contract check: ${JSON.stringify(plan.primaryTarget.requiredContractChecks)}`);
  assert.ok(plan.primaryTarget.requiredContractChecks.some(c => /verify_equivalence/i.test(c) && /pool|alias|isolat/i.test(c)),
    `Expected pooling/aliasing contract check: ${JSON.stringify(plan.primaryTarget.requiredContractChecks)}`);

  const html = renderExportHtml({ ...report, agentPlan: plan });
  assert.ok(html.includes('badge b-high">PINNED_HOST_ALLOC_CHURN'),
    'HTML export must render PINNED_HOST_ALLOC_CHURN with b-high badge');
});

test('v0.9.4-2: NSYS medium-tier pinned-host alloc pairs (3 <= pairs <= 8) emits PINNED_HOST_ALLOC_CHURN with causeConfirmed=false and VERIFY_CAUSE', () => {
  const mediumPinnedCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '48.0,120000000,5,24000000.0,23000000.0,18000000,30000000,4000000.0,cudaHostAlloc',
    '16.0,40000000,5,8000000.0,8000000.0,5000000,12000000,2000000.0,cudaFreeHost',
    '36.0,90000000,600,150000.0,140000.0,50000,300000,30000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,1000000000,600,1666666.7,1600000.0,1000000,2400000,250000.0,void compute_stage<float>(int)'
  ].join('\n');

  const parsed = parseNsysStatsCsv(mediumPinnedCsv);
  assert.equal(parsed.verdict, 'PINNED_HOST_ALLOC_CHURN');
  assert.equal(parsed.causeConfirmed, false, '3 <= pairs <= 8 must remain causeConfirmed=false (could be N-stream pool)');
  assert.equal(parsed.apiSummary.pinnedHostAllocPairs, 5);

  const plan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'med_pinned.csv', ...parsed });
  assert.equal(plan.status, 'VERIFY_CAUSE');
  assert.equal(plan.primaryTarget.verdict, 'PINNED_HOST_ALLOC_CHURN');
  assert.equal(plan.primaryTarget.causeConfirmed, false);
  assert.ok(plan.primaryTarget.requiredContractChecks.some(c => /cuda_api_trace/i.test(c) && /cuda_gpu_trace/i.test(c)),
    `Expected timeline verification contract check: ${JSON.stringify(plan.primaryTarget.requiredContractChecks)}`);
});

test('v0.9.4-3: NSYS sync device alloc overhead (24x cudaMalloc/cudaFree) emits GPU_ALLOC_CHURN + VERIFY_CAUSE while cudaMallocAsync/cudaFreeAsync stays clean', () => {
  const syncDevChurnCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '45.7,320000000,24,13333333.3,13000000.0,9000000,20000000,2500000.0,cudaMalloc',
    '20.0,140000000,24,5833333.3,5500000.0,3000000,9000000,1200000.0,cudaFree',
    '34.3,240000000,1200,200000.0,190000.0,80000,400000,40000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,2000000000,1200,1666666.7,1650000.0,1200000,2200000,200000.0,void dense_gemm<float>(int)'
  ].join('\n');

  const syncRes = parseNsysStatsCsv(syncDevChurnCsv);
  assert.equal(syncRes.verdict, 'GPU_ALLOC_CHURN');
  assert.equal(syncRes.causeConfirmed, false, 'Summary-only NSYS CSV must keep GPU_ALLOC_CHURN causeConfirmed=false');
  assert.equal(syncRes.apiSummary.deviceSyncAllocPairs, 24);
  assert.equal(syncRes.apiSummary.deviceSyncAllocUs, 460000);
  const syncPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'sync_dev.csv', ...syncRes });
  assert.equal(syncPlan.status, 'VERIFY_CAUSE');
  assert.equal(syncPlan.primaryTarget.verdict, 'GPU_ALLOC_CHURN');
  assert.equal(syncPlan.primaryTarget.causeConfirmed, false);

  // Stream-ordered cudaMallocAsync / cudaFreeAsync must NOT trigger GPU_ALLOC_CHURN
  const asyncDevCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '45.7,320000000,24,13333333.3,13000000.0,9000000,20000000,2500000.0,cudaMallocAsync',
    '20.0,140000000,24,5833333.3,5500000.0,3000000,9000000,1200000.0,cudaFreeAsync',
    '34.3,240000000,1200,200000.0,190000.0,80000,400000,40000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,2000000000,1200,1666666.7,1650000.0,1200000,2200000,200000.0,void dense_gemm<float>(int)'
  ].join('\n');
  const asyncRes = parseNsysStatsCsv(asyncDevCsv);
  assert.notEqual(asyncRes.verdict, 'GPU_ALLOC_CHURN',
    `Stream-ordered cudaMallocAsync/cudaFreeAsync must NOT trigger GPU_ALLOC_CHURN; got ${asyncRes.verdict}`);
  assert.equal(asyncRes.apiSummary.deviceSyncAllocPairs, 0);
});

test('v0.9.4-4: NSYS alloc churn negative controls (2-stream pool, 0-free cold resize, <5ms micro-alloc) produce 0 FP while Driver API cuMemAllocHost_v2 is detected as VERIFY_CAUSE', () => {
  // A. 2-stream startup/teardown pinned pool (pairs === 2 -> stays in allocInitUs, NO PINNED_HOST_ALLOC_CHURN)
  const twoStreamPoolCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '75.0,145500000,2,72750000.0,72750000.0,70000000,75500000,3800000.0,cudaHostAlloc',
    '4.8,9400000,2,4700000.0,4700000.0,4500000,4900000,280000.0,cudaFreeHost',
    '20.2,39200000,120,326666.7,320000.0,200000,500000,40000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,73100000,120,609166.7,600000.0,500000,750000,50000.0,void stream_work<float>(int)'
  ].join('\n');
  const twoStreamRes = parseNsysStatsCsv(twoStreamPoolCsv);
  assert.notEqual(twoStreamRes.verdict, 'PINNED_HOST_ALLOC_CHURN',
    `2-stream startup/teardown pinned pool (pairs=2) must NOT trigger PINNED_HOST_ALLOC_CHURN; got ${twoStreamRes.verdict}`);
  assert.equal(twoStreamRes.apiSummary.pinnedHostAllocPairs, 2);
  assert.ok(twoStreamRes.apiSummary.allocInitUs >= 154900, 'pairs=2 startup/teardown pool must remain in allocInitUs');

  // B. Cold dynamic resize (10x cudaMallocHost, 0x cudaFreeHost -> pairs === 0 -> NO PINNED_HOST_ALLOC_CHURN)
  const coldResizeCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '80.0,120000000,10,12000000.0,11500000.0,8000000,18000000,2000000.0,cudaMallocHost',
    '20.0,30000000,200,150000.0,145000.0,80000,250000,20000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,400000000,200,2000000.0,1950000.0,1500000,2500000,200000.0,void work_kernel<float>(int)'
  ].join('\n');
  const coldResizeRes = parseNsysStatsCsv(coldResizeCsv);
  assert.notEqual(coldResizeRes.verdict, 'PINNED_HOST_ALLOC_CHURN',
    `Cold resize with 0 frees (pairs=0) must NOT trigger PINNED_HOST_ALLOC_CHURN; got ${coldResizeRes.verdict}`);
  assert.equal(coldResizeRes.apiSummary.pinnedHostAllocPairs, 0);

  // C. Trivial micro-alloc (12x cudaMallocHost 400 us + 12x cudaFreeHost 200 us < 5 ms, < 1% GPU -> NO PINNED_HOST_ALLOC_CHURN)
  const microAllocCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '0.4,400000,12,33333.3,32000.0,20000,50000,5000.0,cudaMallocHost',
    '0.2,200000,12,16666.7,16000.0,10000,25000,3000.0,cudaFreeHost',
    '99.4,99400000,500,198800.0,195000.0,100000,300000,20000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,500000000,500,1000000.0,990000.0,800000,1200000,80000.0,void heavy_kernel<float>(int)'
  ].join('\n');
  const microRes = parseNsysStatsCsv(microAllocCsv);
  assert.notEqual(microRes.verdict, 'PINNED_HOST_ALLOC_CHURN',
    `Trivial <5ms micro-alloc must NOT trigger PINNED_HOST_ALLOC_CHURN; got ${microRes.verdict}`);

  // D. Driver API pinned host (12x cuMemAllocHost_v2 + 12x cuMemFreeHost, 200 ms, 40% API -> PINNED_HOST_ALLOC_CHURN, VERIFY_CAUSE on summary CSV)
  const driverApiCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '28.0,140000000,12,11666666.7,11500000.0,8000000,16000000,2000000.0,cuMemAllocHost_v2',
    '12.0,60000000,12,5000000.0,4900000.0,3000000,7000000,1000000.0,cuMemFreeHost',
    '60.0,300000000,800,375000.0,370000.0,200000,600000,50000.0,cuLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,1200000000,800,1500000.0,1480000.0,1100000,2000000,150000.0,void driver_kernel<float>(int)'
  ].join('\n');
  const driverRes = parseNsysStatsCsv(driverApiCsv);
  assert.equal(driverRes.verdict, 'PINNED_HOST_ALLOC_CHURN',
    `Driver API 12x cuMemAllocHost_v2/cuMemFreeHost must trigger PINNED_HOST_ALLOC_CHURN; got ${driverRes.verdict}`);
  assert.equal(driverRes.causeConfirmed, false);
  assert.equal(driverRes.apiSummary.pinnedHostAllocPairs, 12);
  const driverPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'driver_pinned.csv', ...driverRes });
  assert.equal(driverPlan.status, 'VERIFY_CAUSE');

  // E. Epistemic boundary: 9 startup/teardown pinned ring-buffer slots vs 9 per-request pairs produce identical summary CSV
  //    and therefore MUST stay causeConfirmed=false / VERIFY_CAUSE (never premature ACTION_REQUIRED).
  const ninePairAmbiguousCsv = [
    'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '45.0,180000000,9,20000000.0,19500000.0,14000000,25000000,3000000.0,cudaMallocHost',
    '15.0,60000000,9,6666666.7,6500000.0,4000000,9000000,1200000.0,cudaFreeHost',
    '40.0,160000000,900,177777.8,175000.0,90000,300000,25000.0,cudaLaunchKernel',
    '',
    'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
    '100.0,1500000000,900,1666666.7,1640000.0,1100000,2200000,200000.0,void ring_stage<float>(int)'
  ].join('\n');
  const ninePairRes = parseNsysStatsCsv(ninePairAmbiguousCsv);
  assert.equal(ninePairRes.verdict, 'PINNED_HOST_ALLOC_CHURN');
  assert.equal(ninePairRes.causeConfirmed, false,
    '9 startup/teardown pinned slots produce the exact same summary CSV as 9 per-request pairs and must stay causeConfirmed=false');
  assert.equal(ninePairRes.apiSummary.pinnedHostAllocPairs, 9);
  const ninePairPlan = buildAgentPlan({ schema: 'mousetrap-ir/0.4', mode: 'nsys', sourceFile: 'nine_pair.csv', ...ninePairRes });
  assert.equal(ninePairPlan.status, 'VERIFY_CAUSE');
  assert.equal(ninePairPlan.primaryTarget.verdict, 'PINNED_HOST_ALLOC_CHURN');
});

function mkEqRun(id, wallUs, eq) {
  return {
    id,
    wallUs,
    stages: [{ id: 'stage_a', role: 'compute', us: wallUs, waitUs: 0, facts: { found: true, vectorized: true }, diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low' } }],
    priorities: [],
    ...(eq !== undefined ? { equivalence: eq } : {})
  };
}

const BASE_EQ = {
  pass: true,
  casesTested: 4,
  casesPassed: 4,
  maxAbsDiff: 1e-7,
  rtol: 1e-5,
  atol: 1e-6,
  inputImmutabilityChecked: true,
  inputMutationViolations: 0,
  repeatRuns: 5,
  unordered: false,
  violations: []
};

test('v0.9.5-1: CONTRACT_WEAKENED when headRun removes verify_equivalence() — exit 2 & formatDiffMarkdown prints FAIL (CONTRACT_WEAKENED)', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRun = mkEqRun('candidate', 500, undefined);
  const diff = diffRuns(baseRun, headRun);
  assert.equal(diff.contractWeakened, true);
  assert.ok(diff.regressions.some(r => r.startsWith('CONTRACT_WEAKENED:')), `Expected CONTRACT_WEAKENED regression: ${JSON.stringify(diff.regressions)}`);
  assert.ok(!diff.improvements.some(i => /Equivalence gate PASSED/i.test(i)));

  const md = formatDiffMarkdown(diff);
  assert.ok(md.includes('FAIL (CONTRACT_WEAKENED)'), `Expected FAIL (CONTRACT_WEAKENED) in diff markdown:\n${md}`);

  const gate = evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRun] }, diff });
  assert.equal(gate.pass, false);
  assert.equal(gate.exitCode, 2);
  assert.equal(gate.agentPlan.status, 'CONTRACT_FAILED');
});

test('v0.9.5-2: CONTRACT_WEAKENED when atol is relaxed (1e-6 -> 1e-2) — no contradictory Equivalence gate PASSED & exit 2', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRun = mkEqRun('candidate', 600, { ...BASE_EQ, atol: 1e-2 });
  const diff = diffRuns(baseRun, headRun);
  assert.equal(diff.contractWeakened, true);
  assert.ok(diff.regressions.some(r => /CONTRACT_WEAKENED:.*atol/i.test(r)));
  assert.ok(!diff.improvements.some(i => /Equivalence gate PASSED/i.test(i)),
    `Weakened contract must NEVER emit Equivalence gate PASSED in improvements: ${JSON.stringify(diff.improvements)}`);

  const md = formatDiffMarkdown(diff);
  assert.ok(md.includes('FAIL (CONTRACT_WEAKENED)'), `Expected FAIL (CONTRACT_WEAKENED) in markdown:\n${md}`);

  const gate = evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRun] }, diff });
  assert.equal(gate.exitCode, 2);
});

test('v0.9.5-3: CONTRACT_WEAKENED when rtol is relaxed (1e-5 -> 1e-3) or non-finite (Infinity)', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const relaxed = diffRuns(baseRun, mkEqRun('cand_relaxed', 600, { ...BASE_EQ, rtol: 1e-3 }));
  assert.equal(relaxed.contractWeakened, true);
  assert.ok(relaxed.regressions.some(r => /CONTRACT_WEAKENED:.*rtol/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [mkEqRun('cand_relaxed', 600, { ...BASE_EQ, rtol: 1e-3 })] }, diff: relaxed }).exitCode, 2);

  const nonFinite = diffRuns(baseRun, mkEqRun('cand_inf', 600, { ...BASE_EQ, rtol: Infinity }));
  assert.equal(nonFinite.contractWeakened, true);
  assert.ok(nonFinite.regressions.some(r => /CONTRACT_WEAKENED:.*rtol/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [mkEqRun('cand_inf', 600, { ...BASE_EQ, rtol: Infinity })] }, diff: nonFinite }).exitCode, 2);
});

test('v0.9.5-4: CONTRACT_WEAKENED when casesTested is reduced (4 -> 1)', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRun = mkEqRun('candidate', 600, { ...BASE_EQ, casesTested: 1, casesPassed: 1 });
  const diff = diffRuns(baseRun, headRun);
  assert.equal(diff.contractWeakened, true);
  assert.ok(diff.regressions.some(r => /CONTRACT_WEAKENED:.*casesTested 4 -> 1/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRun] }, diff }).exitCode, 2);
});

test('v0.9.5-5: CONTRACT_WEAKENED when inputImmutabilityChecked is disabled (true -> false)', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRun = mkEqRun('candidate', 600, { ...BASE_EQ, inputImmutabilityChecked: false });
  const diff = diffRuns(baseRun, headRun);
  assert.equal(diff.contractWeakened, true);
  assert.ok(diff.regressions.some(r => /CONTRACT_WEAKENED:.*inputImmutabilityChecked true -> false/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRun] }, diff }).exitCode, 2);
});

test('v0.9.5-6: CONTRACT_WEAKENED when repeatRuns is reduced (5 -> 1) or unordered is weakened (false -> true)', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRepeat = mkEqRun('cand_repeat', 600, { ...BASE_EQ, repeatRuns: 1 });
  const diffRepeat = diffRuns(baseRun, headRepeat);
  assert.equal(diffRepeat.contractWeakened, true);
  assert.ok(diffRepeat.regressions.some(r => /CONTRACT_WEAKENED:.*repeatRuns 5 -> 1/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRepeat] }, diff: diffRepeat }).exitCode, 2);

  const headUnord = mkEqRun('cand_unord', 600, { ...BASE_EQ, unordered: true });
  const diffUnord = diffRuns(baseRun, headUnord);
  assert.equal(diffUnord.contractWeakened, true);
  assert.ok(diffUnord.regressions.some(r => /CONTRACT_WEAKENED:.*unordered false -> true/i.test(r)));
  assert.equal(evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headUnord] }, diff: diffUnord }).exitCode, 2);
});

test('v0.9.5-7: Negative control — tightening equivalence contract stays contractWeakened=false, Equivalence gate PASSED, exit 0', () => {
  const baseRun = mkEqRun('baseline', 1000, {
    ...BASE_EQ,
    casesTested: 2,
    casesPassed: 2,
    atol: 1e-5,
    rtol: 1e-4,
    inputImmutabilityChecked: false,
    repeatRuns: 1,
    unordered: true
  });
  const headRun = mkEqRun('candidate', 600, {
    ...BASE_EQ,
    casesTested: 4,
    casesPassed: 4,
    atol: 1e-6,
    rtol: 1e-5,
    inputImmutabilityChecked: true,
    repeatRuns: 5,
    unordered: false
  });
  const diff = diffRuns(baseRun, headRun);
  assert.equal(diff.contractWeakened, false);
  assert.equal(diff.regressions.length, 0);
  assert.ok(diff.improvements.some(i => /Equivalence gate PASSED/i.test(i)));

  const gate = evaluateCheckGate({ report: { schema: 'mousetrap-ir/0.4', mode: 'runtime', runs: [headRun] }, diff });
  assert.equal(gate.pass, true);
  assert.equal(gate.exitCode, 0);
});

test('v0.9.5-8: Backward compatibility — baseRun without equivalence skips weakening checks (0 FP)', () => {
  const baseLegacy = mkEqRun('baseline_legacy', 1000, undefined);
  const headNoEq = mkEqRun('cand_no_eq', 600, undefined);
  const diff1 = diffRuns(baseLegacy, headNoEq);
  assert.equal(diff1.contractWeakened, false);
  assert.equal(diff1.regressions.length, 0);

  const headWithEq = mkEqRun('cand_with_eq', 600, { ...BASE_EQ });
  const diff2 = diffRuns(baseLegacy, headWithEq);
  assert.equal(diff2.contractWeakened, false);
  assert.equal(diff2.regressions.length, 0);
  assert.ok(diff2.improvements.some(i => /Equivalence gate PASSED/i.test(i)));
});

test('v0.9.5-9: evaluateCheckGate with pre-built NO_ACTIONABLE_FINDINGS agentPlan (runCheck --baseline) recomputes CONTRACT_FAILED & clean CONTRACT_WEAKENED reason prefix', () => {
  const baseRun = mkEqRun('baseline', 1000, { ...BASE_EQ });
  const headRun = mkEqRun('candidate', 600, { ...BASE_EQ, atol: 1e-2 });
  const report = {
    schema: 'mousetrap-ir/0.4',
    mode: 'runtime',
    sourceFile: 'bench.cpp',
    runs: [headRun]
  };
  // Simulate runAnalysis() pre-populating report.agentPlan BEFORE runCheck computes diff vs --baseline
  report.agentPlan = buildAgentPlan(report);
  assert.equal(report.agentPlan.status, 'NO_ACTIONABLE_FINDINGS');

  const diff = diffRuns(baseRun, headRun);
  const gate = evaluateCheckGate({ report, diff });
  assert.equal(gate.pass, false);
  assert.equal(gate.exitCode, 2);
  assert.equal(gate.agentPlan.status, 'CONTRACT_FAILED',
    `Expected gate.agentPlan.status === CONTRACT_FAILED on --baseline weakening; got ${JSON.stringify(gate.agentPlan)}`);
  assert.ok(gate.reasons.some(r => r.startsWith('CONTRACT_WEAKENED:')),
    `Expected clean CONTRACT_WEAKENED: prefix without REGRESSION: double-prefix; got ${JSON.stringify(gate.reasons)}`);
  assert.ok(!gate.reasons.some(r => r.startsWith('REGRESSION: CONTRACT_WEAKENED:')),
    `Must NOT double-prefix REGRESSION: CONTRACT_WEAKENED:; got ${JSON.stringify(gate.reasons)}`);
});

// =============================================================================
// v0.9.6 — Field Bug Regressions (ncu cuda,sass 2x double-count, Python IR diff, kineto_capture)
// =============================================================================

test('v0.9.6-1: ncu --page source --print-source cuda,sass with repeated Line No on SASS child rows does NOT 2x double-count', () => {
  // Real ncu 2024.3.2 format: CUDA summary row has Line No=8 & blank Address;
  // subsequent SASS child rows ALSO repeat Line No=8 WITH hex Address.
  const csvWithRepeatedLine = [
    '"File Path","/workspace/strided_k1.cu"',
    '"Function Name","strided_load_k1(const float*, float*, int, int)"',
    '"Line No","Source","Address","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
    '"8","    out[tid] = in[tid * stride];","","","147456","114688"',
    '"8","","0x000000c0","LDG.E R4, [R2.64]","131072","114688"',
    '"8","","0x000000d0","STG.E [R6.64], R4","16384","0"',
    '"9","}","","","0","0"'
  ].join('\n');

  const parsed = parseNcuSourceCsv(csvWithRepeatedLine);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.sourceSchemaHealth, 'ok');
  assert.equal(parsed.uncoalescedLines.length, 1);
  assert.equal(parsed.uncoalescedLines[0].line, 8);
  assert.equal(parsed.uncoalescedLines[0].sectors, 147456,
    `Expected exact 147456 sectors (not 2x double-counted); got ${parsed.uncoalescedLines[0].sectors}`);
  assert.equal(parsed.uncoalescedLines[0].excessiveSectors, 114688,
    `Expected exact 114688 excessiveSectors (not 229376); got ${parsed.uncoalescedLines[0].excessiveSectors}`);
  assert.equal(parsed.uncoalescedLines[0].excessivePct, 77.8);
  assert.match(parsed.uncoalescedLines[0].code, /in\[tid \* stride\]/);

  // Negative/fallback check: when CUDA summary row carries 0 metrics and only SASS child rows have metrics,
  // line-level attribution still aggregates SASS rows cleanly.
  const sassOnlyMetricsCsv = [
    '"File Path","/workspace/strided_k2.cu"',
    '"Function Name","strided_load_k2"',
    '"Line No","Source","Address","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
    '"7","    float v = in[tid * 8];","","","0","0"',
    '"7","","0x000000a0","LDG.E R4, [R2.64]","1048576","917504"',
    '"7","","0x000000b0","STG.E [R6.64], R4","131072","0"'
  ].join('\n');

  const parsedFallback = parseNcuSourceCsv(sassOnlyMetricsCsv);
  assert.equal(parsedFallback.ok, true);
  assert.equal(parsedFallback.uncoalescedLines.length, 1);
  assert.equal(parsedFallback.uncoalescedLines[0].line, 7);
  assert.equal(parsedFallback.uncoalescedLines[0].sectors, 1179648);
  assert.equal(parsedFallback.uncoalescedLines[0].excessiveSectors, 917504);
  assert.match(parsedFallback.uncoalescedLines[0].code, /in\[tid \* 8\]/);
});

test('v0.9.6-2: mousetrap diff handles mode:"python" profiler IR JSONs without runs[] (and enforces SILENT_FUSION_REGRESSION & CONTRACT_WEAKENED)', () => {
  withTmpDir('mt-v096-pydiff-', (dir) => {
    const baseIr = {
      schema: 'mousetrap-ir/0.4',
      mode: 'python',
      submode: 'profiler-fused',
      sourceFile: 'decode_loop.py',
      verdict: 'PY_IMPLICIT_GPU_SYNC',
      agentPlan: { schemaVersion: 2, status: 'ACTION_REQUIRED' },
      summary: {
        traceWallUs: 480000,
        gpuBusyUs: 310000,
        totalSyncUs: 124270,
        syncCalls: 412,
        totalAtenCopyUs: 18500,
        kernelInstances: 42341,
        cpuProf: { totalWallUs: 475000 }
      },
      priorities: [
        {
          verdict: 'PY_IMPLICIT_GPU_SYNC',
          target: 'decode_loop.py:L142 (decode_step)',
          wallSharePct: 25.9,
          syncCalls: 412
        }
      ],
      equivalence: {
        pass: true,
        casesTested: 6,
        casesPassed: 6,
        maxAbsDiff: 0,
        rtol: 1e-5,
        atol: 1e-6,
        inputImmutabilityChecked: true,
        inputMutationViolations: 0
      }
    };

    const headImprovedIr = {
      ...baseIr,
      verdict: 'PY_NATIVE_KERNEL_HANDOFF',
      agentPlan: { schemaVersion: 2, status: 'NO_ACTIONABLE_FINDINGS' },
      summary: {
        traceWallUs: 345000,
        gpuBusyUs: 308000,
        totalSyncUs: 7830,
        syncCalls: 12,
        totalAtenCopyUs: 6200,
        kernelInstances: 41506,
        cpuProf: { totalWallUs: 340000 }
      },
      priorities: [
        {
          verdict: 'PY_NATIVE_KERNEL_HANDOFF',
          target: 'decode_loop.py:L142 (decode_step)',
          wallSharePct: 89.3,
          syncCalls: 12
        }
      ]
    };

    const basePath = path.join(dir, 'base.json');
    const headPath = path.join(dir, 'head.json');
    fs.writeFileSync(basePath, JSON.stringify(baseIr), 'utf8');
    fs.writeFileSync(headPath, JSON.stringify(headImprovedIr), 'utf8');

    const { diff, markdown } = runDiffFiles(basePath, headPath);
    assert.equal(diff.baseWallUs, 480000);
    assert.equal(diff.headWallUs, 345000);
    assert.equal(diff.speedup, 1.39);
    assert.equal(diff.contractWeakened, false);
    assert.equal(diff.regressions.length, 0);
    assert.ok(diff.pythonMetricDiff, 'Expected pythonMetricDiff on Python profiler IR diff');
    assert.equal(diff.pythonMetricDiff.totalSyncUs.base, 124270);
    assert.equal(diff.pythonMetricDiff.totalSyncUs.head, 7830);
    assert.equal(diff.pythonMetricDiff.kernelInstances.base, 42341);
    assert.equal(diff.pythonMetricDiff.kernelInstances.head, 41506);
    assert.match(markdown, /124270.*7830/);
    assert.match(markdown, /PY_IMPLICIT_GPU_SYNC.*PY_NATIVE_KERNEL_HANDOFF/);

    // Trigger SILENT_FUSION_REGRESSION + CONTRACT_WEAKENED on Python IR diff
    const headRegressedIr = {
      ...baseIr,
      summary: {
        ...baseIr.summary,
        traceWallUs: 540000,
        gpuBusyUs: 390000,
        kernelInstances: 70000
      },
      equivalence: {
        ...baseIr.equivalence,
        casesTested: 2
      }
    };
    const regPath = path.join(dir, 'reg.json');
    fs.writeFileSync(regPath, JSON.stringify(headRegressedIr), 'utf8');

    const { diff: regDiff } = runDiffFiles(basePath, regPath);
    assert.equal(regDiff.contractWeakened, true);
    assert.ok(regDiff.regressions.some(r => r.includes('SILENT_FUSION_REGRESSION')),
      `Expected SILENT_FUSION_REGRESSION; got ${JSON.stringify(regDiff.regressions)}`);
    assert.ok(regDiff.regressions.some(r => r.startsWith('CONTRACT_WEAKENED:')),
      `Expected CONTRACT_WEAKENED; got ${JSON.stringify(regDiff.regressions)}`);

    const gate = evaluateCheckGate({ report: headRegressedIr, diff: regDiff });
    assert.equal(gate.pass, false);
    assert.equal(gate.exitCode, 2);

    // Static-only Python IR JSONs (wallUs === 0) must also diff cleanly without crash or "nullx"
    const staticBasePath = path.join(dir, 'static_base.json');
    const staticHeadPath = path.join(dir, 'static_head.json');
    fs.writeFileSync(staticBasePath, JSON.stringify({ schema: 'mousetrap-ir/0.4', mode: 'python', submode: 'static', sourceFile: 'app.py', verdict: 'PY_IMPLICIT_GPU_SYNC', priorities: [] }), 'utf8');
    fs.writeFileSync(staticHeadPath, JSON.stringify({ schema: 'mousetrap-ir/0.4', mode: 'python', submode: 'static', sourceFile: 'app.py', verdict: 'PY_NON_CRITICAL_COLD', priorities: [] }), 'utf8');
    const staticRes = runDiffFiles(staticBasePath, staticHeadPath);
    assert.equal(staticRes.diff.baseWallUs, 0);
    assert.equal(staticRes.diff.headWallUs, 0);
    assert.ok(!staticRes.markdown.includes('nullx'), `Markdown must not print "nullx": ${staticRes.markdown}`);
  });
});

test('v0.9.6-3: kineto_capture() uses signature-aware discovery to skip legacy autograd.profiler lacking activities=', () => {
  const py = resolvePythonInterpreter();
  assert.ok(py, 'Python 3 interpreter is required for kineto_capture test');
  withTmpDir('mt-v096-kineto-', (dir) => {
    const traceOut = path.join(dir, 'trace.json');
    const probeDir = path.join(ROOT, 'include');
    const script = [
      'import contextlib, json, sys, types',
      `sys.path.insert(0, ${JSON.stringify(probeDir)})`,
      'import mousetrap_probe as mt',
      '',
      '# Register a nested submodule FIRST whose .profiler.profile(use_cuda=True) lacks activities=',
      'legacy_parent = types.ModuleType("mlfw_mock.autograd")',
      'legacy_prof_mod = types.ModuleType("mlfw_mock.autograd.profiler")',
      'class LegacyActivity: CPU = "CPU"',
      'def legacy_profile(enabled=True, use_cuda=False):',
      '    raise AssertionError("Legacy autograd.profiler.profile must NOT be selected")',
      'legacy_prof_mod.profile = legacy_profile',
      'legacy_prof_mod.ProfilerActivity = LegacyActivity',
      'legacy_parent.profiler = legacy_prof_mod',
      'sys.modules["mlfw_mock.autograd"] = legacy_parent',
      '',
      '# Register top-level module SECOND whose .profiler.profile(activities=None, ...) accepts activities=',
      'top_mod = types.ModuleType("mlfw_mock")',
      'modern_prof_mod = types.ModuleType("mlfw_mock.profiler")',
      'class ModernActivity:',
      '    CPU = "CPU"',
      '    CUDA = "CUDA"',
      'class FakeProf:',
      '    def __init__(self, activities): self.activities = list(activities)',
      '    def export_chrome_trace(self, p):',
      '        with open(p, "w", encoding="utf-8") as f:',
      '            json.dump({"traceEvents": [], "activities": self.activities}, f)',
      '@contextlib.contextmanager',
      'def modern_profile(activities=None, with_stack=False, profile_memory=False, record_shapes=False):',
      '    yield FakeProf(activities or [])',
      'modern_prof_mod.profile = modern_profile',
      'modern_prof_mod.ProfilerActivity = ModernActivity',
      'cuda_mod = types.ModuleType("mlfw_mock.cuda")',
      'cuda_mod.is_available = lambda: False',
      'top_mod.profiler = modern_prof_mod',
      'top_mod.cuda = cuda_mod',
      'sys.modules["mlfw_mock"] = top_mod',
      '',
      `with mt.kineto_capture(${JSON.stringify(traceOut)}):`,
      '    pass',
      'with open(' + JSON.stringify(traceOut) + ', "r", encoding="utf-8") as f:',
      '    data = json.load(f)',
      'assert data["activities"] == ["CPU"], f"unexpected activities: {data}"',
      '',
      '# Also verify explicit profiler_mod accepts both top-level root and direct .profiler module',
      `trace2 = ${JSON.stringify(path.join(dir, 'trace2.json'))}`,
      'with mt.kineto_capture(trace2, profiler_mod=top_mod):',
      '    pass',
      `trace3 = ${JSON.stringify(path.join(dir, 'trace3.json'))}`,
      'with mt.kineto_capture(trace3, profiler_mod=modern_prof_mod):',
      '    pass',
      'print("OK")'
    ].join('\n');

    const res = spawnSync(py.bin, [...py.prefixArgs, '-B', '-c', script], {
      encoding: 'utf8',
      windowsHide: true
    });
    assert.equal(res.status, 0, `kineto_capture test failed (exit ${res.status}):\n${res.stderr || res.stdout}`);
    assert.match(res.stdout, /OK/);
  });
});

// =============================================================================
// v0.9.7 — Field Micro-Patch (ncu '-' Address placeholder & RuntimeError-safe kineto_capture)
// =============================================================================

test('v0.9.7-1: ncu 2024.3.2 cuda,sass with literal "-" Address on CUDA summary row does NOT double-count SASS child rows', () => {
  const csvWithDashAddr = [
    '"File Path","/workspace/strided_k1.cu"',
    '"Function Name","strided_load_k1"',
    '"Line No","Source","Address","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
    '"8","    out[idx] = in[src];","-","-","147456","114688"',
    '"","","0x000000c0","LDG.E.CONSTANT R4, [R2.64]","131072","114688"',
    '"","","0x000000d0","STG.E [R6.64], R4","16384","0"'
  ].join('\n');

  const parsed = parseNcuSourceCsv(csvWithDashAddr);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.sourceSchemaHealth, 'ok');
  assert.equal(parsed.uncoalescedLines.length, 1);
  assert.equal(parsed.uncoalescedLines[0].line, 8);
  assert.equal(parsed.uncoalescedLines[0].sectors, 147456,
    `Expected exact 147456 sectors (not 2x); got ${parsed.uncoalescedLines[0].sectors}`);
  assert.equal(parsed.uncoalescedLines[0].excessiveSectors, 114688,
    `Expected exact 114688 excessiveSectors (not 229376); got ${parsed.uncoalescedLines[0].excessiveSectors}`);
  assert.equal(parsed.uncoalescedLines[0].excessivePct, 77.8);
  assert.match(parsed.uncoalescedLines[0].code, /out\[idx\] = in\[src\]/);
});

test('v0.9.7-2: kineto_capture() survives RuntimeError __getattr__ proxies in sys.modules and resolves root .cuda for direct submodule profiler_mod', () => {
  const py = resolvePythonInterpreter();
  assert.ok(py, 'Python 3 interpreter is required for kineto_capture test');
  withTmpDir('mt-v097-kineto-', (dir) => {
    const traceAuto = path.join(dir, 'trace_auto.json');
    const traceDirect = path.join(dir, 'trace_direct.json');
    const probeDir = path.join(ROOT, 'include');
    const script = [
      'import contextlib, json, sys, types',
      `sys.path.insert(0, ${JSON.stringify(probeDir)})`,
      'import mousetrap_probe as mt',
      '',
      '# (a) Hostile proxy object in sys.modules whose __getattr__ raises RuntimeError (e.g. _ClassNamespace)',
      'class HostileProxy:',
      '    def __getattr__(self, name):',
      '        raise RuntimeError(f"proxy cannot resolve {name}")',
      'sys.modules["hostile_ns_proxy"] = HostileProxy()',
      '',
      '# (b) Valid top-level framework root exposing .cuda + .profiler submodule (where .cuda lives ONLY on root)',
      'mock_root = types.ModuleType("mlfw_v097")',
      'mock_prof = types.ModuleType("mlfw_v097.profiler")',
      'class Activity:',
      '    CPU = "CPU"',
      '    CUDA = "CUDA"',
      'class FakeProf:',
      '    def __init__(self, activities): self.activities = list(activities)',
      '    def export_chrome_trace(self, p):',
      '        with open(p, "w", encoding="utf-8") as f:',
      '            json.dump({"traceEvents": [], "activities": self.activities}, f)',
      '@contextlib.contextmanager',
      'def profile(activities=None, with_stack=False, profile_memory=False, record_shapes=False):',
      '    yield FakeProf(activities or [])',
      'mock_prof.profile = profile',
      'mock_prof.ProfilerActivity = Activity',
      'cuda_mod = types.ModuleType("mlfw_v097.cuda")',
      'cuda_mod.is_available = lambda: True',
      'mock_root.profiler = mock_prof',
      'mock_root.cuda = cuda_mod',
      'sys.modules["mlfw_v097"] = mock_root',
      'sys.modules["mlfw_v097.profiler"] = mock_prof',
      '',
      '# Auto-discovery must survive HostileProxy RuntimeError and pick up CPU + CUDA',
      `with mt.kineto_capture(${JSON.stringify(traceAuto)}):`,
      '    pass',
      `with open(${JSON.stringify(traceAuto)}, "r", encoding="utf-8") as f:`,
      '    d_auto = json.load(f)',
      'assert d_auto["activities"] == ["CPU", "CUDA"], f"auto activities mismatch: {d_auto}"',
      '',
      '# Direct submodule profiler_mod=mock_root.profiler must still resolve root .cuda and include CUDA',
      `with mt.kineto_capture(${JSON.stringify(traceDirect)}, profiler_mod=mock_root.profiler):`,
      '    pass',
      `with open(${JSON.stringify(traceDirect)}, "r", encoding="utf-8") as f:`,
      '    d_direct = json.load(f)',
      'assert d_direct["activities"] == ["CPU", "CUDA"], f"direct activities mismatch: {d_direct}"',
      'print("OK")'
    ].join('\n');

    const res = spawnSync(py.bin, [...py.prefixArgs, '-B', '-c', script], {
      encoding: 'utf8',
      windowsHide: true
    });
    assert.equal(res.status, 0, `v0.9.7-2 kineto_capture test failed (exit ${res.status}):\n${res.stderr || res.stdout}`);
    assert.match(res.stdout, /OK/);
  });
});



