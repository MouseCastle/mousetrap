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
import { analyzeRun } from '../src/analyzer/critical-path.mjs';
import { classifyStage } from '../src/analyzer/roofline.mjs';
import { buildAgentPlan, evaluateCheckGate } from '../src/analyzer/agent-plan.mjs';
import { parseCProfileJson, parseScaleneJson } from '../src/adapters/python/cpu-prof.mjs';
import { parseKinetoTrace } from '../src/adapters/python/kineto.mjs';
import { scanPythonFile } from '../src/adapters/python/ast-scan.mjs';
import { loadLutRules, matchPythonLut } from '../src/adapters/python/lut.mjs';
import { analyzeOpChains } from '../src/analyzer/python-chain.mjs';
import { diagnosePython } from '../src/analyzer/python-verdict.mjs';
import { runAnalysis } from '../src/core/engine.mjs';
import { formatFullReportMarkdown } from '../src/report/markdown.mjs';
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

    const pyRes = spawnSync('python3', [script], { encoding: 'utf8' });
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
