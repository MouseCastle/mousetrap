/**
 * mousetrap · Self-Contained Cross-Platform Verification Suite
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { runAnalysis, runCheck } from '../src/core/engine.mjs';
import { buildAgentPlan } from '../src/analyzer/agent-plan.mjs';
import { parseNvidiaSmiCsv, probeLiveGpuEnvironment } from '../src/core/hw-probe.mjs';
import { parseClangRemarks, parseUnixAsmForFunction, resolveClangToolchain } from '../src/adapters/native/clang.mjs';
import { parseGccRemarks, resolveGccToolchain } from '../src/adapters/native/gcc.mjs';
import { resolveMsvcToolchain } from '../src/adapters/native/msvc.mjs';
import { extractCompileFlags } from '../src/core/compile-db.mjs';
import { resolveNvccToolchain, estimateSmOccupancy, analyzePtxText } from '../src/adapters/native/cuda.mjs';
import { parseNcuCsv, parseNcuCsvDetailed, parseNcuSourceCsv } from '../src/adapters/native/ncu.mjs';
import { parseNsysStatsCsv } from '../src/adapters/native/nsys.mjs';
import { resolvePythonInterpreter, fallbackJsPythonScan, scanPythonFile } from '../src/adapters/python/ast-scan.mjs';
import { matchPythonLut, loadLutRules, validateLutDocument } from '../src/adapters/python/lut.mjs';
import { parseKinetoTrace } from '../src/adapters/python/kineto.mjs';
import { parseDynamoLog } from '../src/adapters/python/dynamo.mjs';
import { parseScaleneJson, parseSpeedscopeJson, parseCProfileJson } from '../src/adapters/python/cpu-prof.mjs';
import { diagnosePython } from '../src/analyzer/python-verdict.mjs';
import { buildDomainCeilings, resolveGpuPreset } from '../src/analyzer/roofline.mjs';
import { parseFunctions, parseVecReport, extractFunctionFacts, scanIncludedStructs } from '../src/analyzer/compiler-facts.mjs';
import { analyzeRun, diffRuns } from '../src/analyzer/critical-path.mjs';
import { scanHostCudaSource } from '../src/analyzer/host-cuda-scan.mjs';
import { classifySubscriptStride, analyzeSourceAffineStrides } from '../src/analyzer/affine-stride.mjs';
import { formatHostFindingsMarkdown } from '../src/report/markdown.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const BENCH_CPP = path.join(ROOT, 'examples', 'pipeline_bench.cpp');
const CUDA_CU = path.join(ROOT, 'examples', 'kernels_cuda.cu');
const TPL_TORCH = path.join(ROOT, 'templates', 'lut', 'pytorch.lut.json');
const TPL_ETL = path.join(ROOT, 'templates', 'lut', 'data-etl.lut.json');
const TMP_BUILD = fs.mkdtempSync(path.join(os.tmpdir(), 'mousetrap-test-'));

let passed = 0;
let total = 0;

function test(name, fn) {
  total++;
  try {
    fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    console.error(`FAIL  ${name}\n  ${err.stack || err.message}`);
    process.exitCode = 1;
  }
}

try {
  // 1. Live host C++ compiler test (MSVC on Windows, Clang/GCC on Linux/macOS)
  test('1. Live host C++ runtime + root-cause + AoS + False Sharing + A/B diff + HTML export', () => {
    const htmlOut = path.join(TMP_BUILD, 'report.html');
    const jsonOut = path.join(TMP_BUILD, 'ir.json');
    const { report } = runAnalysis({
      sourcePath: BENCH_CPP,
      buildDir: TMP_BUILD,
      outJsonPath: jsonOut,
      exportHtmlPath: htmlOut
    });
    assert.equal(report.schema, 'mousetrap-ir/0.4');
    assert.equal(report.runs.length, 2);
    const stReduce = report.runs[0].stages.find(s => s.id === 'gamma_reduce_slow');
    assert.equal(stReduce.diagnosis.verdict, 'SIMD_BLOCKED');
    assert.equal(stReduce.facts.rootCause.line, 29);
    assert.match(stReduce.facts.rootCause.code, /total_energy \+= v;/);

    const stAos = report.runs[0].stages.find(s => s.id === 'delta_aos_walk');
    assert.equal(stAos.facts.mem.memUtilPct, 13);
    assert.equal(stAos.diagnosis.verdict, 'MEMORY_BW_BOUND');

    const stFast = report.runs[1].stages.find(s => s.id === 'gamma_scale_fast');
    assert.equal(stFast.facts.vectorized, true);
    assert.ok(report.diff.speedup > 1.5);
    assert.ok(fs.existsSync(htmlOut) && fs.statSync(htmlOut).size > 2000);
    assert.ok(fs.existsSync(jsonOut));
  });

  // 2. Live CUDA nvcc test (skips cleanly if nvcc not installed)
  test('2. CUDA nvcc + ptxas register/spill/coalescing diagnosis', () => {
    if (!resolveNvccToolchain()) {
      console.log('      (skipped: nvcc not installed on this host)');
      return;
    }
    const { report, markdown } = runAnalysis({
      sourcePath: CUDA_CU,
      buildDir: path.join(TMP_BUILD, 'cuda')
    });
    assert.equal(report.mode, 'cuda');
    assert.ok(report.kernels.length >= 2);
    assert.match(markdown, /MouseTrap CUDA Analysis/);
    assert.ok(report.kernels.every(k => typeof k.registers === 'number' && k.verdict.startsWith('GPU_')));
  });

  // 3. Linux GCC (-fopt-info-vec + x86_64 .s) normalization
  test('3. Linux GCC (-fopt-info-vec + x86_64 ASM) normalization & root-cause locator', () => {
    const srcText = fs.readFileSync(BENCH_CPP, 'utf8').replace(/\r\n/g, '\n');
    const srcLines = srcText.split('\n');
    const fnMap = parseFunctions(srcText);
    const structsMap = scanIncludedStructs(srcText, BENCH_CPP, []);

    const gccLog = [
      `${BENCH_CPP}:27:23: missed: couldn't vectorize loop`,
      `${BENCH_CPP}:27:23: missed: not vectorized: reduction requires -funsafe-math-optimizations`,
      `${BENCH_CPP}:37:23: optimized: loop vectorized using 32 byte vectors`
    ].join('\n');

    const gccAsm = [
      '_Z17gamma_reduce_slowPfPKfS1_i:',
      '  .loc 1 29 5',
      '  vaddss %xmm0, %xmm1, %xmm1',
      '  .cfi_endproc',
      '_Z16gamma_scale_fastPfPKfS1_i:',
      '  .loc 1 38 9',
      '  vmovups (%rsi,%rax,4), %ymm0',
      '  vfmadd213ps (%rdx,%rax,4), %ymm0, %ymm1',
      '  vmovups %ymm1, (%rdi,%rax,4)',
      '  .cfi_endproc'
    ].join('\n');

    const vecByLine = parseGccRemarks(gccLog, BENCH_CPP);
    const fSlow = extractFunctionFacts({
      fnName: 'gamma_reduce_slow', fnMap, structsMap, vecByLine,
      asmText: gccAsm, srcPath: BENCH_CPP, srcLines,
      asmParser: parseUnixAsmForFunction, isaHint: 'x86_64'
    });
    const fFast = extractFunctionFacts({
      fnName: 'gamma_scale_fast', fnMap, structsMap, vecByLine,
      asmText: gccAsm, srcPath: BENCH_CPP, srcLines,
      asmParser: parseUnixAsmForFunction, isaHint: 'x86_64'
    });

    assert.equal(fSlow.vectorized, false);
    assert.equal(fSlow.vecRemark.category, 'fp-reduction');
    assert.equal(fSlow.rootCause.line, 29);
    assert.equal(fFast.vectorized, true);
    assert.equal(fFast.lanes, 8);
    assert.equal(fFast.simdLabel, 'AVX2');
  });

  // 4. macOS Apple Silicon Clang (-Rpass + ARM64 NEON .s) normalization
  test('4. macOS Apple Silicon Clang (-Rpass + ARM64 NEON ASM) normalization', () => {
    const srcText = fs.readFileSync(BENCH_CPP, 'utf8').replace(/\r\n/g, '\n');
    const srcLines = srcText.split('\n');
    const fnMap = parseFunctions(srcText);
    const structsMap = scanIncludedStructs(srcText, BENCH_CPP, []);

    const clangLog = [
      `${BENCH_CPP}:27:5: remark: loop not vectorized: cannot prove it is safe to reorder floating-point operations [-Rpass-analysis=loop-vectorize]`,
      `${BENCH_CPP}:27:5: remark: loop not vectorized [-Rpass-missed=loop-vectorize]`,
      `${BENCH_CPP}:37:5: remark: vectorized loop (vectorization width: 4, interleaved count: 2) [-Rpass=loop-vectorize]`
    ].join('\n');

    const arm64Asm = [
      '__Z17gamma_reduce_slowPfPKfS1_i:',
      '  .loc 1 29 9',
      '  fmadd s0, s1, s2, s3',
      '  fadd s4, s4, s0',
      '  .cfi_endproc',
      '__Z16gamma_scale_fastPfPKfS1_i:',
      '  .loc 1 38 9',
      '  ldr q0, [x1, x8]',
      '  fmla v0.4s, v1.4s, v2.4s',
      '  fadd v0.4s, v0.4s, v3.4s',
      '  str q0, [x0, x8]',
      '  .cfi_endproc'
    ].join('\n');

    const vecByLine = parseClangRemarks(clangLog, BENCH_CPP);
    const fSlow = extractFunctionFacts({
      fnName: 'gamma_reduce_slow', fnMap, structsMap, vecByLine,
      asmText: arm64Asm, srcPath: BENCH_CPP, srcLines,
      asmParser: parseUnixAsmForFunction, isaHint: 'arm64'
    });
    const fFast = extractFunctionFacts({
      fnName: 'gamma_scale_fast', fnMap, structsMap, vecByLine,
      asmText: arm64Asm, srcPath: BENCH_CPP, srcLines,
      asmParser: parseUnixAsmForFunction, isaHint: 'arm64'
    });

    assert.equal(fSlow.isa, 'arm64');
    assert.equal(fSlow.simdLabel, 'NEON');
    assert.equal(fSlow.maxLanes, 4);
    assert.equal(fSlow.rootCause.line, 29);
    assert.equal(fFast.vectorized, true);
    assert.equal(fFast.lanes, 4);
  });

  // 5. NUMA & PCIe BAR/DMA multi-domain Roofline
  test('5. Extensible NUMA_REMOTE_BOUND & PCIE_BAR_BOUND multi-domain Roofline', () => {
    const facts = new Map([
      ['numa_worker', { fnName: 'numa_worker', found: true, vectorized: true, lanes: 8, maxLanes: 8, simdLabel: 'AVX2', asm: {}, mem: { memUtilPct: 100 } }],
      ['bar_dma_push', { fnName: 'bar_dma_push', found: true, vectorized: true, lanes: 8, maxLanes: 8, simdLabel: 'AVX2', asm: {}, mem: { memUtilPct: 100 } }]
    ]);
    const numaRun = analyzeRun({
      run: {
        id: 'NumaCrossSocket',
        wallUs: 100,
        stages: [{ id: 'numa_worker', role: 'T1 · NumaWorker', thread: 'T1', us: 95, bytesPerIter: 1800000, memoryDomain: 'numa-remote', numaNode: 0, dataNumaNode: 1 }]
      },
      fnFactsMap: facts,
      structsMap: new Map()
    });
    assert.equal(numaRun.stages[0].diagnosis.verdict, 'NUMA_REMOTE_BOUND');

    const barRun = analyzeRun({
      run: {
        id: 'PcieBarPush',
        wallUs: 100,
        stages: [{ id: 'bar_dma_push', role: 'T1 · BarPush', thread: 'T1', us: 90, bytesPerIter: 950000, barBytesPerIter: 950000, memoryDomain: 'pcie-bar' }]
      },
      fnFactsMap: facts,
      structsMap: new Map()
    });
    assert.equal(barRun.stages[0].diagnosis.verdict, 'PCIE_BAR_BOUND');
  });

  // 6. MCP stdio server
  test('6. Zero-dependency stdio JSON-RPC 2.0 MCP server', () => {
    const reqs = [
      { jsonrpc: '2.0', id: 1, method: 'initialize', params: {} },
      { jsonrpc: '2.0', id: 2, method: 'tools/list' },
      { jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'mousetrap_static_scan', arguments: { sourcePath: BENCH_CPP } } }
    ].map(r => JSON.stringify(r)).join('\n') + '\n';
    const res = spawnSync('node', [path.join(ROOT, 'src', 'cli.mjs'), 'mcp'], { input: reqs, encoding: 'utf8' });
    assert.equal(res.status, 0);
    const msgs = res.stdout.trim().split(/\r?\n/).map(l => JSON.parse(l));
    assert.equal(msgs[0].result.serverInfo.name, 'mousetrap');
    assert.equal(msgs[1].result.tools.length, 5);
    assert.match(msgs[2].result.content[0].text, /total_energy \+= v;/);
  });

  // 7. 4-factor arch-aware SM occupancy model (registers, smem, blockDim, maxBlocks)
  test('7. Arch-aware 4-factor SM occupancy model (sm_80 / sm_86 / sm_90 limiters)', () => {
    const regA100 = estimateSmOccupancy({ arch: 'sm_80', registers: 64, blockDim: 256 });
    assert.equal(regA100.occupancyPct, 50);
    assert.equal(regA100.limitingFactor, 'registers');

    const regGa10x = estimateSmOccupancy({ arch: 'sm_86', registers: 64, blockDim: 256 });
    assert.equal(regGa10x.occupancyPct, 67);
    assert.equal(regGa10x.limitingFactor, 'registers');

    const smemLim = estimateSmOccupancy({ arch: 'sm_86', registers: 32, staticSmemBytes: 49152, blockDim: 256 });
    assert.equal(smemLim.activeBlocksPerSm, 2);
    assert.equal(smemLim.occupancyPct, 33);
    assert.equal(smemLim.limitingFactor, 'smem');

    const maxBlkLim = estimateSmOccupancy({ arch: 'sm_86', registers: 16, blockDim: 32 });
    assert.equal(maxBlkLim.activeBlocksPerSm, 16);
    assert.equal(maxBlkLim.occupancyPct, 33);
    assert.equal(maxBlkLim.limitingFactor, 'maxBlocks');

    const blkDimLim = estimateSmOccupancy({ arch: 'sm_80', registers: 16, blockDim: 384 });
    assert.equal(blkDimLim.activeBlocksPerSm, 5);
    assert.equal(blkDimLim.occupancyPct, 94);
    assert.equal(blkDimLim.limitingFactor, 'blockDim');

    const h100DynSmem = estimateSmOccupancy({
      arch: 'sm_90a', registers: 96, staticSmemBytes: 0, dynamicSmemBytes: 131072,
      blockDim: 128, hasDynamicSmem: true
    });
    assert.equal(h100DynSmem.arch, 'sm_90');
    assert.equal(h100DynSmem.activeBlocksPerSm, 1);
    assert.equal(h100DynSmem.limitingFactor, 'smem');
  });

  // 8. Real inference PTX patterns (no fake shl.b32 misdiagnosis + Tensor Core / TMA / DP4A / Norm)
  test('8. Inference PTX patterns: float4 coalesced (no false uncoalesced), Ampere MMA+cp.async, Hopper WGMMA+TMA, DP4A dequant', () => {
    const ptxFixture = [
      '.version 8.4',
      '.target sm_90a',
      '.address_size 64',
      '.extern .shared .align 16 .b8 dyn_smem[];',
      '',
      '.visible .entry vec4_coalesced_fp32(.param .u64 a, .param .u64 out)',
      '.maxntid 256, 1, 1',
      '{',
      '  shl.b32 %r1, %r0, 4;',
      '  ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];',
      '  fma.rn.f32 %f5, %f1, %f2, %f3;',
      '  st.global.v4.f32 [%rd2], {%f5, %f2, %f3, %f4};',
      '  ret;',
      '}',
      '',
      '.visible .entry flash_attn_hopper_wgmma(.param .u64 q, .param .u64 k)',
      '.maxntid 128, 1, 1',
      '{',
      '  mov.u64 %rd5, dyn_smem;',
      '  mbarrier.init.shared.b64 [%r1], 128;',
      '  cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r3, %r4}], [%r1];',
      '  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0}, %rd10, %rd11, 1, 1, 1;',
      '  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f1}, %rd10, %rd11, 1, 1, 1;',
      '  ex2.approx.ftz.f32 %f2, %f0;',
      '  ret;',
      '}',
      '',
      '.visible .entry ggml_q4_dp4a_gemv(.param .u64 w, .param .u64 x)',
      '.reqntid 128, 1, 1',
      '{',
      '  ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1];',
      '  cvt.rn.f16.f32 %h1, %f1;',
      '  cvt.rn.f16.f32 %h2, %f2;',
      '  cvt.rn.f16.f32 %h3, %f3;',
      '  cvt.rn.f16.f32 %h4, %f4;',
      '  cvt.f32.f16 %f5, %h1;',
      '  cvt.f32.f16 %f6, %h2;',
      '  cvt.f32.f16 %f7, %h3;',
      '  cvt.f32.f16 %f8, %h4;',
      '  dp4a.s32.s32 %r10, %r1, %r2, %r10;',
      '  shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;',
      '  bar.sync 0;',
      '  ret;',
      '}'
    ].join('\n');

    const ptxasLog = [
      "ptxas info    : Compiling entry function 'vec4_coalesced_fp32' for 'sm_90a'",
      'ptxas info    : Used 24 registers, 0 bytes smem, 368 bytes cmem[0]',
      "ptxas info    : Compiling entry function 'flash_attn_hopper_wgmma' for 'sm_90a'",
      'ptxas info    : Used 168 registers, 0 bytes smem, 400 bytes cmem[0]',
      "ptxas info    : Compiling entry function 'ggml_q4_dp4a_gemv' for 'sm_90a'",
      'ptxas info    : Used 40 registers, 1024 bytes smem, 360 bytes cmem[0]'
    ].join('\n');

    const res = analyzePtxText({ ptxText: ptxFixture, ptxasLog, dynamicSmemBytes: 98304 });
    assert.equal(res.toolchain.arch, 'sm_90a');
    assert.equal(res.kernels.length, 3);

    const kVec4 = res.kernels.find(k => k.kernelName === 'vec4_coalesced_fp32');
    assert.equal(kVec4.memory.ldGlobalVec, 1);
    assert.equal(kVec4.memory.globalVecRatioPct, 100);
    assert.notEqual(kVec4.verdict, 'GPU_UNCOALESCED_GLOBAL');
    assert.equal(kVec4.verdict, 'GPU_STATIC_OK');
    assert.ok(kVec4.uncertainty.some(u => /Nsight Compute|ncu/i.test(u)));

    const kHopper = res.kernels.find(k => k.kernelName === 'flash_attn_hopper_wgmma');
    assert.equal(kHopper.kernelProfile, 'tensor-core-wgmma');
    assert.equal(kHopper.compute.tensorCoreWgmma, 2);
    assert.equal(kHopper.memory.tmaAsync, 1);
    assert.equal(kHopper.syncControl.mbarrier, 1);
    assert.equal(kHopper.occupancy.blockDim, 128);
    assert.equal(kHopper.occupancy.blockDimSource, 'maxntid');
    assert.equal(kHopper.verdict, 'GPU_TENSOR_TILE_LOW_OCCUPANCY');

    const kQuant = res.kernels.find(k => k.kernelName === 'ggml_q4_dp4a_gemv');
    assert.equal(kQuant.kernelProfile, 'quantized-dequant');
    assert.equal(kQuant.compute.dp4aInt8, 1);
    assert.equal(kQuant.compute.cvtOps, 8);
    assert.equal(kQuant.syncControl.warpShuffle, 1);
    assert.ok(kQuant.findings.some(f => /dequantization/i.test(f)));
  });

  // 9. Standalone .ptx file analysis via runAnalysis + HTML export (zero nvcc required)
  test('9. Standalone .ptx direct analysis (no nvcc) + Markdown & HTML export', () => {
    const ptxPath = path.join(TMP_BUILD, 'triton_fused_gemm.ptx');
    const htmlPath = path.join(TMP_BUILD, 'triton_report.html');
    fs.writeFileSync(ptxPath, [
      '.version 8.2',
      '.target sm_80',
      '.address_size 64',
      '.extern .shared .align 16 .b8 global_smem[];',
      '.visible .entry triton_matmul_kernel(.param .u64 a, .param .u64 b)',
      '.maxntid 128, 1, 1',
      '{',
      '  cp.async.cg.shared.global [%r1], [%rd1], 16;',
      '  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r2,%r3,%r4,%r5}, [%r1];',
      '  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r2,%r3,%r4,%r5}, {%r6,%r7}, {%f0,%f1,%f2,%f3};',
      '  bar.sync 0;',
      '  ret;',
      '}'
    ].join('\n'), 'utf8');

    const { report, markdown } = runAnalysis({
      sourcePath: ptxPath,
      dynamicSmemBytes: 65536,
      exportHtmlPath: htmlPath
    });
    assert.equal(report.mode, 'cuda');
    assert.equal(report.toolchain.compiler, 'ptx');
    assert.equal(report.toolchain.arch, 'sm_80');
    assert.equal(report.kernels.length, 1);
    assert.equal(report.kernels[0].kernelProfile, 'tensor-core-mma');
    assert.equal(report.kernels[0].memory.cpAsync, 1);
    assert.equal(report.kernels[0].memory.ldMatrix, 1);
    assert.equal(report.kernels[0].compute.tensorCoreMma, 1);
    assert.equal(report.kernels[0].occupancy.limitingFactor, 'smem');
    assert.match(markdown, /triton_matmul_kernel/);
    assert.match(markdown, /Uncertainty \/ Runtime Profiler Cross-Check/);
    assert.ok(fs.existsSync(htmlPath) && fs.readFileSync(htmlPath, 'utf8').includes('triton_matmul_kernel'));
  });

  // 10. Real-world PTX regressions caught on llama.cpp: bare .entry + nested braces + ptxas 0B spill truth
  test('10. Real-world PTX regressions: bare .entry, nested inline-asm braces, and ptxas 0B/0B spill ground truth', () => {
    const nestedPtx = [
      '.version 8.4',
      '.target sm_80',
      '.entry _Z9mul_mat_qILi16EEvPKcPf(.param .u64 a, .param .u64 b)',
      '.maxntid 128, 1, 1',
      '{',
      '  .local .align 4 .b8 __local_depot[16];',
      '  st.local.u32 [__local_depot], %r1;',
      '  {',
      '    // inline asm scope closing brace at col 0 must NOT truncate kernel body',
      '}',
      '  ldmatrix.sync.aligned.m8n8.x4.b16 {%r2,%r3,%r4,%r5}, [%rd1];',
      '  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r6,%r7,%r8,%r9}, {%r2,%r3,%r4,%r5}, {%r10,%r11}, {%r6,%r7,%r8,%r9};',
      '  bar.sync 0;',
      '  ret;',
      '}'
    ].join('\n');
    const ptxasLog = [
      "ptxas info    : Compiling entry function '_Z9mul_mat_qILi16EEvPKcPf' for 'sm_80'",
      'ptxas info    : Used 64 registers, 0 bytes smem, 384 bytes cmem[0]'
    ].join('\n');

    const res = analyzePtxText({ ptxText: nestedPtx, ptxasLog });
    assert.equal(res.kernels.length, 1);
    const k = res.kernels[0];
    assert.equal(k.shortName, 'mul_mat_q<...>');
    assert.equal(k.kernelProfile, 'tensor-core-mma');
    assert.equal(k.compute.tensorCoreMma, 1);
    assert.equal(k.memory.ldMatrix, 1);
    // ptxas reported 0B spill -> must NOT misclassify pre-SROA PTX st.local as GPU_REG_SPILL
    assert.notEqual(k.verdict, 'GPU_REG_SPILL');
  });

  // 11. IR v0.3 Host-GPU stalls, PCIe/NVLink overlap guardrails, and Dual-Roofline (Decode vs Prefill)
  test('11. IR v0.3 Host-GPU (GPU_SYNC_STALL, GPU_LAUNCH_BOUND), NVLink overlap guardrail, and A100 Dual-Roofline', () => {
    const a100 = resolveGpuPreset('a100');
    const ceilings = buildDomainCeilings({ gpuPreset: a100 });
    assert.equal(ceilings['device-vram'], 2039);
    assert.equal(ceilings.nvlink, 300);

    const runSync = analyzeRun({
      run: {
        id: 'HostSyncStall',
        wallUs: 200,
        stages: [{ id: 'decode_step', role: 'GPU · Decode', thread: 'T1', us: 180, memoryDomain: 'device-vram', hostLaunchUs: 10, gpuKernelUs: 90, syncWaitUs: 80 }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runSync.stages[0].diagnosis.verdict, 'GPU_SYNC_STALL');

    const runLaunch = analyzeRun({
      run: {
        id: 'TinyKernelLaunch',
        wallUs: 100,
        stages: [{ id: 'rmsnorm_rope', role: 'GPU · Norm', thread: 'T1', us: 80, memoryDomain: 'device-vram', hostLaunchUs: 55, gpuKernelUs: 12, syncWaitUs: 0, gpuIdleGapUs: 30 }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runLaunch.stages[0].diagnosis.verdict, 'GPU_LAUNCH_BOUND');

    const runCommExposed = analyzeRun({
      run: {
        id: 'NvlinkExposed',
        wallUs: 100,
        stages: [{ id: 'peer_allreduce', role: 'GPU · AllReduce', thread: 'T1', us: 100, memoryDomain: 'nvlink', commDomain: 'nvlink', transferUs: 60, exposedTransferUs: 50 }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runCommExposed.stages[0].diagnosis.verdict, 'COMM_EXPOSED_BOUND');

    const runCommHidden = analyzeRun({
      run: {
        id: 'NvlinkOverlapped',
        wallUs: 100,
        stages: [{ id: 'peer_overlapped', role: 'GPU · AsyncCopy', thread: 'T1', us: 100, memoryDomain: 'nvlink', commDomain: 'nvlink', transferUs: 50, overlapPct: 92 }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runCommHidden.stages[0].diagnosis.verdict, 'NON_CRITICAL_IDLE');
    assert.equal(runCommHidden.stages[0].diagnosis.wastedEffort, true);

    // Dual-Roofline on A100 (2039 GB/s HBM, 312 TFLOPS FP16 Tensor -> ridge ~153 FLOP/B)
    const runDecode = analyzeRun({
      run: {
        id: 'DecodeGemv',
        wallUs: 100,
        stages: [{
          id: 'q4_gemv', role: 'GPU · DecodeGEMV', thread: 'T1', us: 100, memoryDomain: 'device-vram',
          gpuKernelUs: 100, bytesPerIter: 160_000_000, flopsPerIter: 320_000_000, usesTensorCore: true
        }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runDecode.stages[0].diagnosis.verdict, 'MEMORY_BW_BOUND');

    const runPrefill = analyzeRun({
      run: {
        id: 'PrefillGemm',
        wallUs: 100,
        stages: [{
          id: 'fp16_gemm', role: 'GPU · PrefillGEMM', thread: 'T1', us: 100, memoryDomain: 'device-vram',
          gpuKernelUs: 100, bytesPerIter: 50_000_000, flopsPerIter: 22_000_000_000, usesTensorCore: true
        }]
      },
      fnFactsMap: new Map(), structsMap: new Map(), domainCeilings: ceilings, gpuPreset: a100
    });
    assert.equal(runPrefill.stages[0].diagnosis.verdict, 'TENSOR_COMPUTE_BOUND');
  });

  // 12. Nsight Compute (ncu --csv) ingestion + PTX+NCU fusion + HTML export
  test('12. Nsight Compute (ncu --csv) parser, bottleneck classification, and PTX+NCU fusion', () => {
    const ncuCsv = [
      '==PROF== Connected to process 1234',
      '"ID","Kernel Name","Block Size","Grid Size","Metric Name","Metric Unit","Metric Value"',
      '"0","void flash_attn_ext_f16<128>(const half*, half*)","(128,1,1)","(64,1,1)","gpu__time_duration.sum","us","245.6"',
      '"0","void flash_attn_ext_f16<128>(const half*, half*)","(128,1,1)","(64,1,1)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","72.4"',
      '"0","void flash_attn_ext_f16<128>(const half*, half*)","(128,1,1)","(64,1,1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","38.2"',
      '"0","void flash_attn_ext_f16<128>(const half*, half*)","(128,1,1)","(64,1,1)","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active","%","68.5"',
      '"0","void flash_attn_ext_f16<128>(const half*, half*)","(128,1,1)","(64,1,1)","smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio","","2.4"',
      '"1","void q4_gemv_decode(const char*, float*)","(256,1,1)","(128,1,1)","gpu__time_duration.sum","us","110.2"',
      '"1","void q4_gemv_decode(const char*, float*)","(256,1,1)","(128,1,1)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"',
      '"1","void q4_gemv_decode(const char*, float*)","(256,1,1)","(128,1,1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","84.5"',
      '"1","void q4_gemv_decode(const char*, float*)","(256,1,1)","(128,1,1)","l1tex__t_sector_hit_rate.pct","%","18.2"',
      '"1","void q4_gemv_decode(const char*, float*)","(256,1,1)","(128,1,1)","lts__t_sector_hit_rate.pct","%","42.0"',
      '"2","void gather_scatter_bad(const float*, float*)","(256,1,1)","(64,1,1)","gpu__time_duration.sum","us","95.0"',
      '"2","void gather_scatter_bad(const float*, float*)","(256,1,1)","(64,1,1)","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio","","24.0"',
      '"2","void gather_scatter_bad(const float*, float*)","(256,1,1)","(64,1,1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","52.0"',
      '"3","void smem_transpose_bad(const float*, float*)","(256,1,1)","(64,1,1)","gpu__time_duration.sum","us","60.0"',
      '"3","void smem_transpose_bad(const float*, float*)","(256,1,1)","(64,1,1)","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","","128,000"',
      '"3","void smem_transpose_bad(const float*, float*)","(256,1,1)","(64,1,1)","smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio","","4.8"'
    ].join('\n');

    const ncuPath = path.join(TMP_BUILD, 'sample_ncu.csv');
    const htmlPath = path.join(TMP_BUILD, 'ncu_report.html');
    fs.writeFileSync(ncuPath, ncuCsv, 'utf8');

    const parsed = parseNcuCsv(ncuCsv);
    assert.equal(parsed.length, 4);
    assert.equal(parsed[0].verdict, 'NCU_TENSOR_COMPUTE_BOUND');
    assert.equal(parsed[1].verdict, 'NCU_DRAM_BW_BOUND');
    assert.equal(parsed[2].verdict, 'NCU_UNCOALESCED_GLOBAL');
    assert.equal(parsed[3].verdict, 'NCU_SMEM_BANK_CONFLICT');

    const { report, markdown } = runAnalysis({ sourcePath: ncuPath, exportHtmlPath: htmlPath });
    assert.equal(report.mode, 'ncu');
    assert.equal(report.schema, 'mousetrap-ir/0.4');
    assert.match(markdown, /NCU_TENSOR_COMPUTE_BOUND/);
    assert.match(markdown, /NCU_DRAM_BW_BOUND/);
    assert.ok(fs.existsSync(htmlPath) && fs.readFileSync(htmlPath, 'utf8').includes('NCU_UNCOALESCED_GLOBAL'));
  });

  // 13. Nsight Systems (nsys stats --format csv) Host-GPU timeline diagnosis
  test('13. Nsight Systems (nsys stats --format csv) multi-section timeline diagnosis', () => {
    const nsysLaunchCsv = [
      'Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
      '62.0,6200000,1000,6200,6000,5000,12000,500,cudaLaunchKernel',
      '28.0,2800000,20,140000,130000,100000,200000,10000,cudaStreamSynchronize',
      '10.0,1000000,10,100000,100000,80000,120000,5000,cudaMemcpyAsync',
      '',
      'Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name',
      '55.0,5500000,600,9166,9000,8000,12000,400,rms_norm_f32',
      '45.0,4500000,400,11250,11000,10000,15000,500,rope_neox_f32',
      '',
      'Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation',
      '100.0,500000,10,50000,50000,40000,60000,2000,[CUDA memcpy Host-to-Device]'
    ].join('\n');

    const nsysPath = path.join(TMP_BUILD, 'sample_nsys.csv');
    const htmlPath = path.join(TMP_BUILD, 'nsys_report.html');
    fs.writeFileSync(nsysPath, nsysLaunchCsv, 'utf8');

    const res = parseNsysStatsCsv(nsysLaunchCsv);
    assert.equal(res.verdict, 'GPU_LAUNCH_BOUND');
    assert.equal(res.kernelSummary.totalKernelInstances, 1000);
    assert.equal(res.kernelSummary.avgKernelUs, 10);

    const { report, markdown } = runAnalysis({ sourcePath: nsysPath, exportHtmlPath: htmlPath });
    assert.equal(report.mode, 'nsys');
    assert.equal(report.verdict, 'GPU_LAUNCH_BOUND');
    assert.match(markdown, /CUDA Graphs|fuse/);
    assert.ok(fs.existsSync(htmlPath) && fs.readFileSync(htmlPath, 'utf8').includes('GPU_LAUNCH_BOUND'));

    // Also test CUDA Graph re-instantiation hotspot (like ggml-cuda.cu:3260)
    const graphRebuildCsv = [
      'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
      '75.0,15000000,5,3000000,cudaGraphInstantiate',
      '25.0,5000000,500,10000,cudaGraphLaunch'
    ].join('\n');
    const grRes = parseNsysStatsCsv(graphRebuildCsv);
    assert.equal(grRes.verdict, 'CUDA_GRAPH_REINSTANTIATE');
  });

  // 14. nsys cold-init separation consistency between findings and verdict
  test('14. nsys cold cudaMalloc init does not mask steady-state GPU_SYNC_STALL / GPU_LAUNCH_BOUND verdicts', () => {
    // Case A: cudaMalloc is 80% of raw API; steady-state sync is 80% of steady API and exceeds GPU kernel sum (16ms > 1.15 * 10ms)
    const coldSyncCsv = [
      'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
      '80.0,80000000,4,20000000,cudaMalloc',
      '16.0,16000000,40,400000,cudaStreamSynchronize',
      '4.0,4000000,400,10000,cudaLaunchKernel',
      '',
      'Time (%),Total Time (ns),Instances,Avg (ns),Name',
      '100.0,10000000,100,100000,heavy_kernel_f16'
    ].join('\n');
    const syncRes = parseNsysStatsCsv(coldSyncCsv);
    assert.equal(syncRes.verdict, 'GPU_SYNC_STALL');
    assert.equal(syncRes.apiSummary.syncShareOfSteadyApiPct, 80);
    assert.ok(syncRes.findings.some(f => /Host sync bottleneck/i.test(f)));

    // Case B: cudaMalloc is 75% of raw API; steady-state launch is 60% of steady API with tiny avgKernelUs = 8 us
    const coldLaunchCsv = [
      'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
      '75.0,75000000,4,18750000,cudaMalloc',
      '15.0,15000000,2000,7500,cudaLaunchKernel',
      '10.0,10000000,20,500000,cudaMemcpyAsync',
      '',
      'Time (%),Total Time (ns),Instances,Avg (ns),Name',
      '100.0,16000000,2000,8000,tiny_decode_norm'
    ].join('\n');
    const launchRes = parseNsysStatsCsv(coldLaunchCsv);
    assert.equal(launchRes.verdict, 'GPU_LAUNCH_BOUND');
    assert.equal(launchRes.apiSummary.launchShareOfSteadyApiPct, 60);

    // Case C: Healthy long compute-active GPU run where steady API is tiny (< 5% of GPU kernel time)
    const healthyComputeCsv = [
      'Time (%),Total Time (ns),Num Calls,Avg (ns),Name',
      '99.6,100000000,4,25000000,cudaMalloc',
      '0.25,250000,1,250000,cudaStreamSynchronize',
      '0.15,150000,20,7500,cudaLaunchKernel',
      '',
      'Time (%),Total Time (ns),Instances,Avg (ns),Name',
      '100.0,500000000,20,25000000,gemm_prefill_f16'
    ].join('\n');
    const healthyRes = parseNsysStatsCsv(healthyComputeCsv);
    assert.equal(healthyRes.verdict, 'GPU_COMPUTE_ACTIVE');
  });

  // 15. ncu occupancy warp-count vs pct separation and shared memory Kbyte unit conversion (long + wide CSV)
  test('15. ncu occupancy warp count vs percentage and shared memory Kbyte/byte unit normalization', () => {
    const longCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void k_warps_only(float*)","gpu__time_duration.sum","us","50.0"',
      '"0","void k_warps_only(float*)","launch__occupancy_limit_warps","warp","48"',
      '"0","void k_warps_only(float*)","Static Shared Memory Per Block","Kbyte","4.00"',
      '"0","void k_warps_only(float*)","Dynamic Shared Memory Per Block","byte","512"',
      '"1","void k_pct_and_warps(float*)","gpu__time_duration.sum","us","40.0"',
      '"1","void k_pct_and_warps(float*)","launch__occupancy_limit_warps","warp","48"',
      '"1","void k_pct_and_warps(float*)","sm__maximum_warps_per_active_cycle_pct","%","100.0"',
      '"1","void k_pct_and_warps(float*)","launch__shared_mem_per_block_allocated","Kbyte/block","48.00"'
    ].join('\n');
    const longParsed = parseNcuCsv(longCsv);
    assert.equal(longParsed.length, 2);
    assert.equal(longParsed[0].occupancyLimitWarps, 48);
    assert.equal(longParsed[0].theoreticalOccupancyPct, null);
    assert.equal(longParsed[0].sharedMemBytes, 4608); // 4 * 1024 + 512
    assert.equal(longParsed[1].occupancyLimitWarps, 48);
    assert.equal(longParsed[1].theoreticalOccupancyPct, 100);
    assert.equal(longParsed[1].sharedMemBytes, 49152); // 48 * 1024

    const wideCsv = [
      '"ID","Kernel Name","gpu__time_duration.sum","sm__maximum_warps_per_active_cycle_pct","launch__occupancy_limit_warps","launch__shared_mem_per_block_allocated"',
      '"","","ms","%","warp","Kbyte"',
      '"0","void k_wide_raw(half*)","1.25","66.7","32","64.00"'
    ].join('\n');
    const wideParsed = parseNcuCsv(wideCsv);
    assert.equal(wideParsed.length, 1);
    assert.equal(wideParsed[0].durationUs, 1250);
    assert.equal(wideParsed[0].theoreticalOccupancyPct, 66.7);
    assert.equal(wideParsed[0].occupancyLimitWarps, 32);
    assert.equal(wideParsed[0].sharedMemBytes, 65536);
  });

  // 16. Python AST + external declarative LUT static scan (including import aliases + pure-JS fallback)
  test('16. Python AST + declarative LUT static scan (alias resolution, static-heuristic + JS fallback)', () => {
    const pyExample = path.join(ROOT, 'examples', 'python_pipeline_bench.py');
    // Without any LUT file: core has zero hardcoded rules -> 0 static candidates + clear guidance
    const noLutRes = runAnalysis({ sourcePath: pyExample, staticOnly: true });
    assert.equal(noLutRes.report.verdict, 'PY_STATIC_CLEAN');
    assert.equal(noLutRes.report.summary.lutRuleCount, 0);
    assert.ok(noLutRes.report.uncertainty.some(u => /No project LUT file loaded/i.test(u)));

    // With explicit external starter templates (layered via lutPaths)
    const { report, markdown } = runAnalysis({
      sourcePath: pyExample,
      staticOnly: true,
      lutPaths: [TPL_TORCH, TPL_ETL]
    });
    assert.equal(report.mode, 'python');
    assert.equal(report.confidence, 'static-heuristic');
    assert.equal(report.verdict, 'PY_STATIC_CANDIDATES');
    assert.ok(report.summary.lutRuleCount > 0);
    assert.ok(report.uncertainty.length > 0, 'Static-only Python scan must emit explicit uncertainty');

    const ruleIds = new Set(report.priorities.map(p => p.ruleId));
    assert.ok(ruleIds.has('torch.tensor.item'), 'Must detect .item() in hot loop');
    assert.ok(ruleIds.has('torch.to_blocking_h2d'), 'Must detect blocking .to("cuda") without non_blocking=True');
    assert.ok(ruleIds.has('torch.cat_stack_in_loop'), 'Must resolve `import torch as th` alias for th.cat');
    assert.ok(ruleIds.has('torch.compile.branch_tensor_cond'), 'Must detect data-dependent branch in forward()');
    assert.ok(ruleIds.has('host.json_pickle_in_loop'), 'Must detect json.loads inside hot loop');
    assert.match(markdown, /static-heuristic/);

    // Pure-JS fallback (when no Python binary exists) must still catch core alias + loop patterns cleanly
    const fbScan = fallbackJsPythonScan(fs.readFileSync(pyExample, 'utf8'));
    assert.equal(fbScan.parser, 'js-fallback');
    const fbLut = matchPythonLut(fbScan, loadLutRules({ lutPaths: [TPL_TORCH, TPL_ETL], autoDiscover: false }));
    const fbIds = new Set(fbLut.candidates.map(c => c.ruleId));
    assert.ok(fbIds.has('torch.tensor.item'));
    assert.ok(fbIds.has('torch.cat_stack_in_loop'));
    assert.ok(fbIds.has('torch.to_blocking_h2d'));
  });

  // 17. Profiler-First Kineto JSON fusion: hot PY_IMPLICIT_GPU_SYNC, cold PY_NON_CRITICAL_COLD guard,
  //     LUT-less PY_LAUNCH_OVERHEAD, and PY_NATIVE_KERNEL_HANDOFF + HTML export
  test('17. Kineto Profiler-First fusion (Windows/POSIX paths, cold guard, LUT-less launch overhead, native handoff)', () => {
    const pyExample = path.join(ROOT, 'examples', 'python_pipeline_bench.py');
    // Synthetic Kineto trace mixing Windows path format for hot forward() and cold_epoch_summary()
    const kinetoSyncTrace = {
      traceEvents: [
        // Hot forward() frame (0..10000 us -> 98% wall) calling cudaStreamSynchronize (4500 us) + pageable H2D (2000 us)
        { ph: 'X', cat: 'python_function', name: 'D:\\repo\\examples\\python_pipeline_bench.py(15): forward', ts: 0, dur: 10000, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::_local_scalar_dense', ts: 500, dur: 4600, tid: 1, args: { correlation: 101 } },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaStreamSynchronize', ts: 550, dur: 4500, tid: 1, args: { correlation: 101 } },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaMemcpyAsync', ts: 6000, dur: 300, tid: 1, args: { correlation: 102 } },
        { ph: 'X', cat: 'gpu_memcpy', name: 'Memcpy HtoD (Pageable -> Device)', ts: 6050, dur: 2000, tid: 7, args: { correlation: 102, bytes: 16777216 } },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 8200, dur: 20, tid: 1, args: { correlation: 103 } },
        { ph: 'X', cat: 'kernel', name: 'void ampere_sgemm_128x64_nn(float*)', ts: 8230, dur: 1200, tid: 7, args: { correlation: 103 } },
        // Cold epoch summary (10000..10120 us -> ~1.2% wall): even though it has .item(), MUST be guarded as PY_NON_CRITICAL_COLD!
        { ph: 'X', cat: 'python_function', name: '/home/dev/examples/python_pipeline_bench.py(28): cold_epoch_summary', ts: 10000, dur: 120, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaStreamSynchronize', ts: 10020, dur: 80, tid: 1, args: { correlation: 104 } }
      ]
    };
    const tracePath = path.join(TMP_BUILD, 'kineto_sync.json');
    const htmlPath = path.join(TMP_BUILD, 'python_report.html');
    fs.writeFileSync(tracePath, JSON.stringify(kinetoSyncTrace), 'utf8');

    const { report, markdown } = runAnalysis({
      sourcePath: pyExample,
      kinetoPath: tracePath,
      lutPaths: [TPL_TORCH],
      exportHtmlPath: htmlPath
    });
    assert.equal(report.mode, 'python');
    assert.equal(report.confidence, 'profiler-confirmed');
    assert.equal(report.verdict, 'PY_IMPLICIT_GPU_SYNC');
    assert.ok(report.wastedEffortWarnings.some(w => w.verdict === 'PY_NON_CRITICAL_COLD' && /cold_epoch_summary/.test(w.target)),
      'Cold .item() (<5% wall) must be suppressed by PY_NON_CRITICAL_COLD Wasted-Effort Guard');
    assert.match(markdown, /PY_IMPLICIT_GPU_SYNC/);
    assert.match(markdown, /PY_NON_CRITICAL_COLD/);
    assert.ok(fs.existsSync(htmlPath) && fs.readFileSync(htmlPath, 'utf8').includes('PY_IMPLICIT_GPU_SYNC'));

    // Standalone Kineto trace (no .py source, no LUT): native GPU kernel dominates (>=85% GPU util) -> PY_NATIVE_KERNEL_HANDOFF
    const nativeHandoffTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/workspace/infer.py(88): decode_layer', ts: 0, dur: 10000, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 10, dur: 15, tid: 1, args: { correlation: 201 } },
        { ph: 'X', cat: 'kernel', name: 'void flash_attn_fwd_fp16(const half*, half*)', ts: 30, dur: 9200, tid: 7, args: { correlation: 201 } }
      ]
    };
    const handoffPath = path.join(TMP_BUILD, 'kineto_handoff.json');
    fs.writeFileSync(handoffPath, JSON.stringify(nativeHandoffTrace), 'utf8');
    const hRes = runAnalysis({ sourcePath: handoffPath });
    assert.equal(hRes.report.mode, 'python');
    assert.equal(hRes.report.verdict, 'PY_NATIVE_KERNEL_HANDOFF');
    assert.match(hRes.report.action, /mousetrap analyze/);

    // Standalone Kineto trace without LUT: tiny-kernel launch flood -> PY_LAUNCH_OVERHEAD
    const launchEvents = [
      { ph: 'X', cat: 'python_function', name: '/workspace/custom_ext.py(40): custom_decode', ts: 0, dur: 2000, tid: 1 }
    ];
    for (let i = 0; i < 40; i++) {
      launchEvents.push({ ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: i * 50, dur: 35, tid: 1, args: { correlation: 300 + i } });
      launchEvents.push({ ph: 'X', cat: 'kernel', name: 'void tiny_custom_op(float*)', ts: i * 50 + 36, dur: 6, tid: 7, args: { correlation: 300 + i } });
    }
    const launchParsed = parseKinetoTrace({ traceEvents: launchEvents });
    const launchDiag = diagnosePython({ kineto: launchParsed });
    assert.equal(launchDiag.verdict, 'PY_LAUNCH_OVERHEAD');
  });

  // 18. Cross-platform mousetrap_probe.py live execution + MCP Content-Type-first / UTF-8 BOM framing
  test('18. mousetrap_probe.py runtime metrics + MCP Content-Length (Content-Type-first & BOM) framing', () => {
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const mkFrame = (obj, extraHdr = '') => {
      const s = JSON.stringify(obj);
      return `${extraHdr}Content-Length: ${Buffer.byteLength(s, 'utf8')}\r\n\r\n${s}`;
    };
    const payload = '\uFEFF'
      + mkFrame({ jsonrpc: '2.0', id: 101, method: 'initialize', params: { protocolVersion: '2025-03-26' } }, 'Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n')
      + mkFrame({ jsonrpc: '2.0', id: 102, method: 'ping' });
    const mcpRes = spawnSync(process.execPath, [cliPath, 'mcp'], { input: payload, encoding: 'utf8', timeout: 10000 });
    assert.equal(mcpRes.status, 0, mcpRes.stderr);
    assert.match(mcpRes.stdout, /Content-Length:\s*\d+/i);
    assert.match(mcpRes.stdout, /"id":101.*"name":"mousetrap"/);
    assert.match(mcpRes.stdout, /"id":102.*"result":\{\}/);

    const py = resolvePythonInterpreter();
    if (py) {
      const probeScript = path.join(TMP_BUILD, 'live_py_probe.py');
      fs.writeFileSync(probeScript, [
        'import mousetrap_probe as mt',
        'run = mt.Run("PyProbe_Live", warmup_iters=2, measure_iters=5, work_items=100)',
        's1 = run.stage("CPU - Prep", "prep_data", thread="Main")',
        'for i in range(7):',
        '    if i == 2: run.mark_measure_start()',
        '    with s1.work_scope(i >= 2, logical_bytes=4096):',
        '        _ = sum(range(200))',
        'run.finish(True)',
        'mt.emit_json()',
        ''
      ].join('\n'), 'utf8');
      const { report } = runAnalysis({ sourcePath: probeScript });
      assert.equal(report.mode, 'runtime');
      assert.equal(report.language, 'python');
      assert.equal(report.runs.length, 1);
      assert.equal(report.runs[0].id, 'PyProbe_Live');
      assert.ok(report.runs[0].wallUs > 0);
    } else {
      console.log('  (Python 3 not installed on host — skipped live mousetrap_probe.py execution; JS fallback verified in test 16)');
    }
  });

  // 19. torch._dynamo.explain() + TORCH_LOGS graph_breaks & recompiles fusion (Windows + POSIX paths)
  test('19. torch._dynamo.explain() & TORCH_LOGS graph_breaks/recompiles fusion + standalone log detection', () => {
    const pyExample = path.join(ROOT, 'examples', 'python_pipeline_bench.py');
    const dynamoLog = [
      'Graph Count: 3',
      'Graph Break Count: 2',
      'Op Count: 18',
      'Break Reasons:',
      '  Break Reason 1:',
      '    Reason: generic_jump TensorVariable()',
      '    User Stack:',
      '      <FrameSummary file D:\\repo\\examples\\python_pipeline_bench.py, line 15 in forward>',
      '  Break Reason 2:',
      '    Reason: call_method TensorVariable() item () {}',
      '    User Stack:',
      '      <FrameSummary file /home/dev/examples/python_pipeline_bench.py, line 22 in forward>',
      '[__recompiles] Recompiling function forward in /home/dev/examples/python_pipeline_bench.py:14',
      '[__recompiles]     triggered by the following guard failure(s):',
      '[__recompiles]     - 0/0: tensor \'x\' size mismatch at index 0. expected 32, actual 64',
      '[__recompiles] Recompiling function forward in /home/dev/examples/python_pipeline_bench.py:14',
      '[__recompiles]     - 0/1: tensor \'x\' size mismatch at index 0. expected 32, actual 128',
      '[__recompiles] torch._dynamo hit config.cache_size_limit (8), skipping frame'
    ].join('\n');

    const logPath = path.join(TMP_BUILD, 'dynamo_explain.log');
    fs.writeFileSync(logPath, dynamoLog, 'utf8');

    const { report, markdown } = runAnalysis({ sourcePath: pyExample, dynamoLogPath: logPath, lutPaths: [TPL_TORCH] });
    assert.equal(report.mode, 'python');
    assert.equal(report.confidence, 'profiler-confirmed');
    assert.equal(report.summary.dynamo.graphBreakCount, 2);
    assert.equal(report.summary.dynamo.recompileCount, 2);
    assert.equal(report.summary.dynamo.cacheLimitHit, true);
    assert.ok(report.priorities.some(p => p.verdict === 'PY_GRAPH_BREAK' && p.line === 15 && p.ruleId === 'torch.compile.branch_tensor_cond'));
    assert.ok(report.priorities.some(p => p.verdict === 'PY_GRAPH_BREAK' && p.line === 22));
    assert.ok(report.priorities.some(p => p.verdict === 'PY_DYNAMIC_RECOMPILE' && p.count === 2));
    assert.match(markdown, /PY_GRAPH_BREAK/);
    assert.match(markdown, /PY_DYNAMIC_RECOMPILE/);

    // Standalone .log auto-detection
    const standalone = runAnalysis({ sourcePath: logPath });
    assert.equal(standalone.report.mode, 'python');
    assert.equal(standalone.report.submode, 'dynamo-only');
    assert.equal(standalone.report.summary.dynamo.graphBreakCount, 2);
  });

  // 20. Scalene JSON & py-spy Speedscope JSON (sampled + evented) + PY_NATIVE_KERNEL_HANDOFF
  test('20. Scalene JSON & py-spy Speedscope JSON (Python row loop, copy traffic, cold guard, native handoff)', () => {
    const pyScript = path.join(TMP_BUILD, 'etl_job.py');
    fs.writeFileSync(pyScript, [
      'import pandas as pd',
      'import numpy as np',
      'def run_etl(df):',
      '    out = []',
      '    for idx, row in df.iterrows():',
      '        out.append(row["a"] * 2)',
      '    arr = np.array(out, copy=True)',
      '    return arr',
      'def cold_debug(t):',
      '    for _ in range(1):',
      '        x = t.item()',
      '    return x',
      ''
    ].join('\n'), 'utf8');

    const scaleneJson = {
      elapsed_time_sec: 2.5,
      files: {
        'D:\\work\\etl_job.py': {
          percent_cpu_time: 95.0,
          lines: [
            { lineno: 5, line: 'for idx, row in df.iterrows():', n_cpu_percent_python: 66.0, n_cpu_percent_c: 5.0, n_sys_percent: 1.0, n_gpu_percent: 0, n_copy_mb_s: 0 },
            { lineno: 7, line: 'arr = np.array(out, copy=True)', n_cpu_percent_python: 4.0, n_cpu_percent_c: 6.0, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 420.0 },
            { lineno: 11, line: 'x = t.item()', n_cpu_percent_python: 0.8, n_cpu_percent_c: 0.2, n_sys_percent: 0, n_gpu_percent: 0, n_copy_mb_s: 0 }
          ]
        }
      }
    };
    const scalenePath = path.join(TMP_BUILD, 'scalene_prof.json');
    fs.writeFileSync(scalenePath, JSON.stringify(scaleneJson), 'utf8');

    const scRes = runAnalysis({ sourcePath: pyScript, scalenePath, lutPaths: [TPL_ETL] });
    assert.equal(scRes.report.mode, 'python');
    assert.equal(scRes.report.verdict, 'PY_INTERPRETER_LOOP_BOUND');
    assert.ok(scRes.report.priorities.some(p => p.verdict === 'PY_INTERPRETER_LOOP_BOUND' && p.ruleId === 'pandas.iterrows'));
    assert.ok(scRes.report.priorities.some(p => p.verdict === 'PY_PAGEABLE_OR_HIDDEN_COPY' && p.line === 7));
    // Line 11 cold_debug (<5%) with LUT or without LUT must not be promoted as hot
    assert.ok(!scRes.report.priorities.some(p => p.line === 11));

    // py-spy Speedscope sampled JSON where native C/CUDA lib dominates (>=85% self-time) -> PY_NATIVE_KERNEL_HANDOFF
    const pyspyNative = {
      $schema: 'https://www.speedscope.app/file-format-schema.json',
      shared: {
        frames: [
          { name: 'infer_step', file: '/app/infer.py', line: 42 },
          { name: 'aten::mm', file: '/usr/lib/libtorch_cuda.so', line: 0 }
        ]
      },
      profiles: [{
        type: 'sampled',
        unit: 'seconds',
        samples: [[0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]],
        weights: [0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
      }]
    };
    const pyspyPath = path.join(TMP_BUILD, 'pyspy_native.json');
    fs.writeFileSync(pyspyPath, JSON.stringify(pyspyNative), 'utf8');
    const pyRes = runAnalysis({ sourcePath: pyspyPath });
    assert.equal(pyRes.report.mode, 'python');
    assert.equal(pyRes.report.verdict, 'PY_NATIVE_KERNEL_HANDOFF');
    assert.match(pyRes.report.action, /mousetrap analyze/);

    // py-spy Speedscope evented profile parser sanity check
    const evented = parseSpeedscopeJson({
      shared: { frames: [{ name: 'parse_loop', file: 'C:\\app\\job.py', line: 10 }] },
      profiles: [{ type: 'evented', unit: 'milliseconds', events: [{ type: 'O', at: 0, frame: 0 }, { type: 'C', at: 150, frame: 0 }] }]
    });
    assert.equal(evented.summary.pythonShareOfCpuPct, 100);
    assert.equal(evented.hotLocations[0].basename, 'job.py');
    assert.equal(evented.hotLocations[0].selfUs, 150000);
  });

  // 21. Pro vs Noob Python AST+LUT precision (no [-1]/non-torch false positives; catch noob traps)
  test('21. Pro vs Noob Python AST+LUT: zero FP on [-1]/non-torch clone/__call__, catches wildcard/eval-no-grad/loss-leak/axis=columns', () => {
    const proDjangoStyle = path.join(TMP_BUILD, 'pro_orm.py');
    fs.writeFileSync(proDjangoStyle, [
      'class QueryMiddleware:',
      '    def __call__(self, req):',
      '        print("debug middleware")',
      '        return req',
      'def compile_joins(joins, queries):',
      '    out = []',
      '    for q in queries:',
      '        last = joins[-1]',
      '        out.append(q.clone())',
      '    return out, last',
      ''
    ].join('\n'), 'utf8');
    const proRes = runAnalysis({ sourcePath: proDjangoStyle, staticOnly: true, lutPaths: [TPL_TORCH, TPL_ETL] });
    assert.equal(proRes.report.verdict, 'PY_STATIC_CLEAN',
      `Pure-Python ORM code should have 0 torch FP hits, got: ${proRes.report.priorities.map(p => p.ruleId).join(', ')}`);

    const noobTorchScript = path.join(TMP_BUILD, 'noob_ml.py');
    fs.writeFileSync(noobTorchScript, [
      'import torch',
      'from numpy import *',
      'import pandas as pd',
      'def train_bad(model, loader, opt):',
      '    total = 0',
      '    hist = []',
      '    for x, y in loader:',
      '        loss = ((model(x) - y) ** 2).mean()',
      '        opt.zero_grad()',
      '        loss.backward()',
      '        opt.step()',
      '        total += loss',
      '        hist.append(loss)',
      '    return total, hist',
      'def eval_bad(model, loader):',
      '    model.eval()',
      '    preds = []',
      '    for x, _ in loader:',
      '        preds.append(model(x))',
      '    return preds',
      'def etl_bad(df, x, y):',
      '    df["w"] = df.apply(lambda r: r["a"] + r["b"], axis="columns")',
      '    acc = array([])',
      '    for v in range(10):',
      '        acc = append(acc, v)',
      '    s = 0.0',
      '    for i in range(len(x)):',
      '        s += x[i] * y[i]',
      '    return s, acc',
      ''
    ].join('\n'), 'utf8');
    const noobRes = runAnalysis({ sourcePath: noobTorchScript, staticOnly: true, lutPaths: [TPL_TORCH, TPL_ETL] });
    const rules = new Set(noobRes.report.priorities.map(p => p.ruleId));
    assert.ok(rules.has('pandas.apply_axis1'), 'Must catch axis="columns"');
    assert.ok(rules.has('numpy.concat_in_loop'), 'Must catch wildcard `append()` from `from numpy import *`');
    if (noobRes.report.summary.parser === 'python-ast') {
      assert.ok(rules.has('torch.eval_without_no_grad'), 'Must catch model.eval() loop without torch.no_grad()');
      assert.ok(rules.has('torch.loss_graph_retention'), 'Must catch += loss / .append(loss) graph retention');
      assert.ok(rules.has('numpy.scalar_range_loop'), 'Must catch pure-Python range(len) arithmetic loop');
    }
  });

  // 22. Zero-dependency cProfile JSON adapter + Python probe runtime fusion (no C++ AVX2 output)
  test('22. Zero-dependency cProfile adapter (native handoff + hot loop) & Python probe fusion without C++ AVX2', () => {
    const cprofNative = parseCProfileJson({
      schema: 'mousetrap-cprofile/1',
      totalWallUs: 100000,
      entries: [
        { file: 'D:\\proj\\vec.py', line: 10, func: 'compute', calls: 5, selfUs: 4000, cumUs: 96000, isNative: false },
        { file: '~', line: 0, func: '{built-in method numpy.core._multiarray_umath.matmul}', calls: 5, selfUs: 92000, cumUs: 92000, isNative: true }
      ]
    });
    assert.equal(cprofNative.profiler, 'cprofile');
    assert.ok(cprofNative.summary.nativeShareOfCpuPct >= 90);
    const diagNative = diagnosePython({ cpuProf: cprofNative });
    assert.equal(diagNative.verdict, 'PY_NATIVE_KERNEL_HANDOFF');
    assert.ok(diagNative.uncertainty.some(u => /cProfile/i.test(u)));

    const py = resolvePythonInterpreter();
    if (py) {
      const probePy = path.join(TMP_BUILD, 'probe_fusion.py');
      fs.writeFileSync(probePy, [
        'import json',
        'import mousetrap_probe as mt',
        'def hot_stage(items):',
        '    out = []',
        '    for s in items:',
        '        out.append(json.loads(s))',
        '    return out',
        'run = mt.Run("PyFuse", warmup_iters=1, measure_iters=2, work_items=50)',
        's_hot = run.stage("CPU - Parse", "hot_stage", thread="Main")',
        'payloads = [json.dumps({"i": i}) for i in range(200)]',
        'run.mark_measure_start()',
        'for i in range(3):',
        '    with s_hot.work_scope(i >= 1):',
        '        hot_stage(payloads)',
        'run.finish(True)',
        'mt.emit_json()',
        ''
      ].join('\n'), 'utf8');
      const { report, markdown } = runAnalysis({ sourcePath: probePy, lutPaths: [TPL_ETL] });
      assert.equal(report.mode, 'runtime');
      assert.equal(report.language, 'python');
      assert.ok(report.pythonAnalysis.priorities.some(p => p.ruleId === 'host.json_pickle_in_loop' && p.confidence === 'probe-confirmed'));
      assert.doesNotMatch(markdown, /AVX2 1\/8/, 'Python runtime report must never emit C++ AVX2 roofline advice');
      assert.match(markdown, /host\.json_pickle_in_loop/);

      // Also verify live --profile-cpu execution (even with ZERO LUT loaded!)
      const profRes = runAnalysis({ sourcePath: probePy, profileCpu: true });
      assert.equal(profRes.report.mode, 'python');
      assert.equal(profRes.report.confidence, 'profiler-confirmed');
      assert.ok(profRes.report.summary.profilers.includes('cprofile'));
    }
  });

  // 23. Project-local .mousetrap.lut.json auto-discovery, custom SDK rules, schema validation, and init-lut CLI
  test('23. Project-local .mousetrap.lut.json auto-discovery, custom service SDK rules, schema validation, and init-lut', () => {
    const svcDir = path.join(TMP_BUILD, 'custom_service');
    const subDir = path.join(svcDir, 'handlers');
    fs.mkdirSync(subDir, { recursive: true });

    // Create project-local .mousetrap.lut.json via `cli.mjs init-lut`
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const lutTarget = path.join(svcDir, '.mousetrap.lut.json');
    const initRes = spawnSync(process.execPath, [cliPath, 'init-lut', lutTarget, '--template', 'minimal'], { encoding: 'utf8' });
    assert.equal(initRes.status, 0, initRes.stderr);
    assert.ok(fs.existsSync(lutTarget));

    // Write a service handler using custom internal `my_sdk` (zero PyTorch/pandas!)
    const handlerPy = path.join(subDir, 'order_handler.py');
    fs.writeFileSync(handlerPy, [
      'import my_sdk as sdk',
      'def process_orders(order_ids):',
      '    out = []',
      '    for oid in order_ids:',
      '        out.append(sdk.fetch_item(oid))',
      '    return out',
      ''
    ].join('\n'), 'utf8');

    // Auto-discovers parent `.mousetrap.lut.json` with ZERO changes to mousetrap core and NO --lut flag!
    const svcRes = runAnalysis({ sourcePath: handlerPy, staticOnly: true });
    assert.equal(svcRes.report.verdict, 'PY_STATIC_CANDIDATES');
    assert.equal(svcRes.report.summary.lutFiles.length, 1);
    assert.ok(svcRes.report.priorities.some(p => p.ruleId === 'service.sync_rpc_in_loop' && p.line === 5));

    // Schema validation must reject malformed LUT JSON cleanly
    assert.throws(() => validateLutDocument({ schema: 'wrong/0', rules: [] }, 'bad.json'), /Invalid LUT file/);
    assert.throws(() => validateLutDocument({
      schema: 'mousetrap-lut/1',
      rules: [{ id: 'bad.trait', trait: 'NON_EXISTENT', match: {}, explanation: 'x', fixPattern: 'y' }]
    }, 'bad.json'), /unknown trait/);
  });

  // 24. Service Op-Chain Fast-Route detection + Static In-place Safety Pre-Check (library-agnostic)
  test('24. Service Op-Chain Fast-Route (ping-pong, redundant copy) + Static In-place Safety (BLOCK/WARN/PASS)', () => {
    const chainDir = path.join(TMP_BUILD, 'chain_service');
    fs.mkdirSync(chainDir, { recursive: true });

    // Project-local custom LUT tagging domain transitions & alloc_copy effects (zero ML libs!)
    fs.writeFileSync(path.join(chainDir, '.mousetrap.lut.json'), JSON.stringify({
      schema: 'mousetrap-lut/1',
      name: 'custom-pipeline',
      rules: [
        {
          id: 'pipe.to_accel',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'host-py',
          domainTransition: 'host->device',
          effect: 'alloc_copy',
          match: { nodeType: 'call', resolvedCalleeIn: ['pipe.to_accel'] },
          explanation: 'Moves buffer from host to accelerator.',
          fixPattern: 'Keep on accelerator.'
        },
        {
          id: 'pipe.to_host',
          trait: 'IMPLICIT_GPU_SYNC',
          domain: 'device-gpu',
          domainTransition: 'device->host',
          effect: 'sync',
          match: { nodeType: 'call', resolvedCalleeIn: ['pipe.to_host'] },
          explanation: 'Moves buffer back to host.',
          fixPattern: 'Avoid round-trip.'
        },
        {
          id: 'pipe.copy_buf',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'host-native',
          effect: 'alloc_copy',
          match: { nodeType: 'call', resolvedCalleeIn: ['pipe.copy_buf'] },
          explanation: 'Allocates a fresh buffer copy.',
          fixPattern: 'Reuse buffer or view.'
        }
      ]
    }, null, 2), 'utf8');

    const svcPy = path.join(chainDir, 'routes.py');
    fs.writeFileSync(svcPy, [
      'import pipe',
      'class RouteHandler:',
      '    def pingpong_live_alias(self, req):',
      '        g1 = pipe.to_accel(req)',
      '        saved = g1',
      '        h1 = pipe.to_host(g1)',
      '        g2 = pipe.to_accel(h1)',
      '        return g2, saved',
      '    def copy_on_param(self, buf):',
      '        c1 = pipe.copy_buf(buf)',
      '        c2 = pipe.copy_buf(c1)',
      '        return c2',
      '    def copy_local_only(self):',
      '        raw = [1, 2, 3]',
      '        c1 = pipe.copy_buf(raw)',
      '        c2 = pipe.copy_buf(c1)',
      '        return c2',
      '    def side_effect_chain(self, req):',
      '        self.last_g = pipe.to_accel(req)',
      '        h1 = pipe.to_host(self.last_g)',
      '        return h1',
      ''
    ].join('\n'), 'utf8');

    const res = runAnalysis({ sourcePath: svcPy, staticOnly: true });
    if (res.report.summary.parser === 'python-ast') {
      const chains = res.report.opChains || [];
      const pp = chains.find(c => c.func === 'RouteHandler.pingpong_live_alias');
      assert.ok(pp, 'Must detect domain ping-pong chain');
      assert.equal(pp.pattern, 'CHAIN_DOMAIN_PINGPONG');
      assert.equal(pp.staticSafety, 'BLOCK_LIVE_OUT_ALIAS', 'Live alias `saved = g1` returned later must block unsafe rewrite');
      assert.equal(pp.safeForInplace, false);
      assert.equal(pp.requiresEquivalenceGate, true);

      const cpParam = chains.find(c => c.func === 'RouteHandler.copy_on_param');
      assert.ok(cpParam, 'Must detect redundant copy chain on param');
      assert.equal(cpParam.pattern, 'CHAIN_REDUNDANT_COPY');
      assert.equal(cpParam.staticSafety, 'WARN_PARAM_ALIAS', 'Param input must warn about caller reference');

      const cpLocal = chains.find(c => c.func === 'RouteHandler.copy_local_only');
      assert.ok(cpLocal, 'Must detect redundant copy chain on local var');
      assert.equal(cpLocal.pattern, 'CHAIN_REDUNDANT_COPY');
      assert.equal(cpLocal.staticSafety, 'PASS_LOCAL_ONLY');
      assert.equal(cpLocal.safeForInplace, true);

      assert.match(res.markdown, /Fast-Route Op-Chain Candidates/);
      assert.match(res.markdown, /BLOCK_LIVE_OUT_ALIAS/);
    }
  });

  // 25. Live Runtime Semantic Equivalence Gate (`verify_equivalence`) + `mousetrap diff` SEMANTIC_DRIFT exit code 2
  test('25. Runtime Semantic Equivalence Gate (pass, input mutation, contract/value/downstream drift) + diff exit code 2', () => {
    const py = resolvePythonInterpreter();
    if (!py) {
      console.log('  (Python 3 not installed on host — skipped live verify_equivalence execution)');
      return;
    }

    const eqDir = path.join(TMP_BUILD, 'eq_gate');
    fs.mkdirSync(eqDir, { recursive: true });
    const basePy = path.join(eqDir, 'base_route.py');
    const goodPy = path.join(eqDir, 'fast_good.py');
    const badInplacePy = path.join(eqDir, 'fast_mutates_input.py');
    const baseJson = path.join(eqDir, 'base.json');
    const goodJson = path.join(eqDir, 'good.json');
    const badJson = path.join(eqDir, 'bad.json');

    const sharedHeader = [
      'import json',
      'import mousetrap_probe as mt',
      'def slow_route(vals):',
      '    out = [float(v) * 2.0 + 1.0 for v in vals]',
      '    return {"scores": out, "count": len(out)}',
      'def downstream_serialize(res):',
      '    return json.dumps({"n": res["count"], "top": round(max(res["scores"]), 4)})',
      'CASES = [([1.0, 2.0, 3.0],), ([0.5, -1.5, 4.0],)]',
    ].join('\n');

    fs.writeFileSync(basePy, [
      sharedHeader,
      'run = mt.Run("Route_Base", warmup_iters=1, measure_iters=3)',
      's = run.stage("CPU - Route", "slow_route", thread="Main")',
      'run.mark_measure_start()',
      'for i in range(4):',
      '    with s.work_scope(i >= 1):',
      '        _ = slow_route([float(k) for k in range(300)])',
      'run.finish(True)',
      'mt.emit_json()',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(goodPy, [
      sharedHeader,
      'def fast_safe(vals):',
      '    return {"scores": [v * 2.0 + 1.0 for v in vals], "count": len(vals)}',
      'eq = mt.verify_equivalence(slow_route, fast_safe, CASES, rtol=1e-6, atol=1e-7, check_input_immutability=True, downstream_fn=downstream_serialize)',
      'assert eq["pass"] is True, eq',
      '# Also verify topk, contract mismatch, value drift, and downstream drift detection',
      'eq_drift = mt.verify_equivalence(lambda x: [1.0, 3.0, 2.0], lambda x: [1.0, 2.0, 3.0], [([0],)], topk=2)',
      'assert eq_drift["pass"] is False and any(v["code"] == "VALUE_DRIFT" for v in eq_drift["violations"])',
      'eq_contract = mt.verify_equivalence(lambda x: {"a": 1, "b": 2}, lambda x: {"a": 1}, [([0],)])',
      'assert eq_contract["pass"] is False and any(v["code"] == "CONTRACT_MISMATCH" for v in eq_contract["violations"])',
      'eq_ds = mt.verify_equivalence(lambda x: 1.0, lambda x: 1.0, [([0],)], downstream_fn=lambda y: 1 if y else 0)',
      'assert eq_ds["pass"] is True',
      'run = mt.Run("Route_FastSafe", warmup_iters=1, measure_iters=3)',
      's = run.stage("CPU - Route", "fast_safe", thread="Main")',
      'run.mark_measure_start()',
      'for i in range(4):',
      '    with s.work_scope(i >= 1):',
      '        _ = fast_safe([float(k) for k in range(300)])',
      'run.attach_equivalence(eq)',
      'run.finish(True)',
      'mt.emit_json()',
      ''
    ].join('\n'), 'utf8');

    // Candidate that unsafely mutates caller's input list in-place!
    fs.writeFileSync(badInplacePy, [
      sharedHeader,
      'def fast_unsafe_inplace(vals):',
      '    for i in range(len(vals)):',
      '        vals[i] = vals[i] * 2.0 + 1.0',
      '    return {"scores": vals, "count": len(vals)}',
      'eq = mt.verify_equivalence(slow_route, fast_unsafe_inplace, CASES, check_input_immutability=True)',
      'assert eq["pass"] is False',
      'assert eq["inputMutationViolations"] == 2',
      'run = mt.Run("Route_UnsafeInplace", warmup_iters=1, measure_iters=3)',
      's = run.stage("CPU - Route", "fast_unsafe_inplace", thread="Main")',
      'run.mark_measure_start()',
      'for i in range(4):',
      '    with s.work_scope(i >= 1):',
      '        _ = fast_unsafe_inplace([float(k) for k in range(300)])',
      'run.attach_equivalence(eq)',
      'run.finish(True)',
      'mt.emit_json()',
      ''
    ].join('\n'), 'utf8');

    runAnalysis({ sourcePath: basePy, outJsonPath: baseJson });
    runAnalysis({ sourcePath: goodPy, outJsonPath: goodJson });
    runAnalysis({ sourcePath: badInplacePy, outJsonPath: badJson });

    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const diffOk = spawnSync(process.execPath, [cliPath, 'diff', baseJson, goodJson], { encoding: 'utf8' });
    assert.equal(diffOk.status, 0, diffOk.stderr || diffOk.stdout);
    assert.match(diffOk.stdout, /Equivalence Gate.*PASS/);

    // Unsafe in-place mutation MUST trigger SEMANTIC_DRIFT and exit code 2!
    const diffFail = spawnSync(process.execPath, [cliPath, 'diff', baseJson, badJson], { encoding: 'utf8' });
    assert.equal(diffFail.status, 2, 'SEMANTIC_DRIFT must fail mousetrap diff with exit code 2');
    assert.match(diffFail.stdout, /SEMANTIC_DRIFT/);
    assert.match(diffFail.stdout, /INPUT_MUTATION_VIOLATION/);
  });

  // 26. Live C++17 Equivalence Gate (`mousetrap_probe.h`: verify_buffers, verify_equivalence, attach_equivalence + diff exit code 2)
  test('26. Live C++17 Equivalence Gate (verify_buffers, verify_equivalence, input immutability, SEMANTIC_DRIFT exit code 2)', () => {
    const cppDir = path.join(TMP_BUILD, 'cpp_eq_gate');
    fs.mkdirSync(cppDir, { recursive: true });
    const cppBase = path.join(cppDir, 'cpp_base.cpp');
    const cppGood = path.join(cppDir, 'cpp_good.cpp');
    const cppBad = path.join(cppDir, 'cpp_bad_inplace.cpp');
    const baseJson = path.join(cppDir, 'cpp_base.json');
    const goodJson = path.join(cppDir, 'cpp_good.json');
    const badJson = path.join(cppDir, 'cpp_bad.json');

    const commonCpp = [
      '#include "mousetrap_probe.h"',
      '#include <cassert>',
      '#include <cmath>',
      '#include <vector>',
      'static std::vector<float> slow_scale(const std::vector<float>& in) {',
      '    std::vector<float> out(in.size());',
      '    for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * 2.0f + 1.0f;',
      '    return out;',
      '}',
    ].join('\n');

    fs.writeFileSync(cppBase, [
      commonCpp,
      'int main() {',
      '    std::vector<float> buf(1024, 1.5f);',
      '    mousetrap::Run run("CppRoute_Base", 1, 4, 1024);',
      '    auto& s = run.stage("CPU - Scale", "slow_scale", "Main");',
      '    run.mark_measure_start();',
      '    for (int i = 0; i < 5; ++i) {',
      '        auto sc = s.work_scope(i >= 1, 1024 * 8);',
      '        volatile auto out = slow_scale(buf);',
      '        (void)out;',
      '    }',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(cppGood, [
      commonCpp,
      'static std::vector<float> fast_safe(const std::vector<float>& in) {',
      '    std::vector<float> out(in.size());',
      '    for (size_t i = 0; i < in.size(); ++i) out[i] = std::fmaf(in[i], 2.0f, 1.0f);',
      '    return out;',
      '}',
      'int main() {',
      '    std::vector<std::vector<float>> cases = {{1.0f, 2.0f, 3.0f}, {-0.5f, 4.0f, 0.25f}};',
      '    auto eq = mousetrap::verify_equivalence(slow_scale, fast_safe, cases, 1e-5, 1e-6, true, 2);',
      '    assert(eq.pass && eq.cases_passed == 2 && eq.input_mutation_violations == 0);',
      '    // Also verify CONTRACT_MISMATCH, VALUE_DRIFT, and top-k detection in verify_buffers',
      '    auto eq_len = mousetrap::verify_buffers(std::vector<float>{1.0f, 2.0f}, std::vector<float>{1.0f});',
      '    assert(!eq_len.pass && eq_len.violations[0].code == "CONTRACT_MISMATCH");',
      '    auto eq_top = mousetrap::verify_buffers(std::vector<float>{1.0f, 3.0f, 2.0f}, std::vector<float>{1.0f, 2.0f, 3.0f}, 1e-5, 1e-6, 2);',
      '    assert(!eq_top.pass && eq_top.violations[0].code == "VALUE_DRIFT");',
      '    auto eq_int = mousetrap::verify_buffers(std::vector<int>{1, 2, 3}, std::vector<int>{1, 2, 4});',
      '    assert(!eq_int.pass && eq_int.violations[0].code == "VALUE_DRIFT");',
      '    std::vector<float> buf(1024, 1.5f);',
      '    mousetrap::Run run("CppRoute_FastSafe", 1, 4, 1024);',
      '    auto& s = run.stage("CPU - Scale", "fast_safe", "Main");',
      '    run.mark_measure_start();',
      '    for (int i = 0; i < 5; ++i) {',
      '        auto sc = s.work_scope(i >= 1, 1024 * 8);',
      '        volatile auto out = fast_safe(buf);',
      '        (void)out;',
      '    }',
      '    run.attach_equivalence(eq);',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    // Unsafe C++ in-place rewrite that mutates caller input buffer!
    fs.writeFileSync(cppBad, [
      commonCpp,
      'static std::vector<float> fast_unsafe_inplace(std::vector<float>& in) {',
      '    for (size_t i = 0; i < in.size(); ++i) in[i] = in[i] * 2.0f + 1.0f;',
      '    return in;',
      '}',
      'int main() {',
      '    std::vector<std::vector<float>> cases = {{1.0f, 2.0f, 3.0f}, {-0.5f, 4.0f, 0.25f}};',
      '    auto eq = mousetrap::verify_equivalence(slow_scale, fast_unsafe_inplace, cases, 1e-5, 1e-6, true);',
      '    assert(!eq.pass && eq.input_mutation_violations == 2);',
      '    std::vector<float> buf(1024, 1.5f);',
      '    mousetrap::Run run("CppRoute_UnsafeInplace", 1, 4, 1024);',
      '    auto& s = run.stage("CPU - Scale", "fast_unsafe_inplace", "Main");',
      '    run.mark_measure_start();',
      '    for (int i = 0; i < 5; ++i) {',
      '        auto sc = s.work_scope(i >= 1, 1024 * 8);',
      '        auto tmp = buf;',
      '        volatile auto out = fast_unsafe_inplace(tmp);',
      '        (void)out;',
      '    }',
      '    run.attach_equivalence(eq);',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    runAnalysis({ sourcePath: cppBase, buildDir: path.join(cppDir, 'b1'), outJsonPath: baseJson });
    runAnalysis({ sourcePath: cppGood, buildDir: path.join(cppDir, 'b2'), outJsonPath: goodJson });
    runAnalysis({ sourcePath: cppBad, buildDir: path.join(cppDir, 'b3'), outJsonPath: badJson });

    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const diffOk = spawnSync(process.execPath, [cliPath, 'diff', baseJson, goodJson], { encoding: 'utf8' });
    assert.equal(diffOk.status, 0, diffOk.stderr || diffOk.stdout);
    assert.match(diffOk.stdout, /Equivalence Gate.*PASS/);

    const diffFail = spawnSync(process.execPath, [cliPath, 'diff', baseJson, badJson], { encoding: 'utf8' });
    assert.equal(diffFail.status, 2, 'C++ INPUT_MUTATION_VIOLATION must trigger SEMANTIC_DRIFT exit code 2');
    assert.match(diffFail.stdout, /SEMANTIC_DRIFT/);
    assert.match(diffFail.stdout, /INPUT_MUTATION_VIOLATION/);
  });

  // 27. Async event-loop blocking (`inAsyncFunc`/`isAwaited`) + Cross-Thread/Coroutine Channel Op-Chain & BLOCK_SHARED_BOUNDARY_ESCAPE
  test('27. Async event-loop blocking + Cross-Channel Producer->Consumer Op-Chain & BLOCK_SHARED_BOUNDARY_ESCAPE', () => {
    const asyncDir = path.join(TMP_BUILD, 'async_chains');
    fs.mkdirSync(asyncDir, { recursive: true });

    fs.writeFileSync(path.join(asyncDir, '.mousetrap.lut.json'), JSON.stringify({
      schema: 'mousetrap-lut/1',
      name: 'async-service-lut',
      rules: [
        {
          id: 'async.blocking_sync_call',
          trait: 'SERIAL_HOST_IO_GIL',
          severity: 'high',
          domain: 'serialized',
          effect: 'alloc_copy',
          match: {
            nodeType: 'call',
            resolvedCalleeIn: ['json.dumps', 'json.loads'],
            inAsyncFunc: true,
            isAwaited: false
          },
          explanation: 'Synchronous serialization call inside `async def` blocks the event loop.',
          fixPattern: 'Offload to worker thread (`asyncio.to_thread`) or pass in-memory objects directly.'
        },
        {
          id: 'channel.send',
          trait: 'SERIAL_HOST_IO_GIL',
          channelRole: 'send',
          match: { nodeType: 'call', attrIn: ['put', 'put_nowait', 'submit'] },
          explanation: 'Dispatches payload across async/thread boundary.',
          fixPattern: 'Transfer ownership cleanly.'
        },
        {
          id: 'channel.recv',
          trait: 'SERIAL_HOST_IO_GIL',
          channelRole: 'recv',
          match: { nodeType: 'call', attrIn: ['get', 'get_nowait'] },
          explanation: 'Receives payload from async/thread boundary.',
          fixPattern: 'Consume without redundant copy/deserialization.'
        },
        {
          id: 'buf.copy',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'host-py',
          effect: 'alloc_copy',
          match: { nodeType: 'call', attrIn: ['copy'], minLoopDepth: 1 },
          explanation: 'Copies mutable buffer.',
          fixPattern: 'Avoid double copy.'
        }
      ]
    }, null, 2), 'utf8');

    const asyncPy = path.join(asyncDir, 'async_pipeline.py');
    fs.writeFileSync(asyncPy, [
      'import asyncio',
      'import json',
      'class AsyncPipeline:',
      '    async def producer(self, items):',
      '        for item in items:',
      '            blob = json.dumps(item)',
      '            await self.work_q.put(blob)',
      '    async def consumer(self):',
      '        raw = await self.work_q.get()',
      '        obj = json.loads(raw)',
      '        return obj',
      '    def race_copy(self, items):',
      '        for x in items:',
      '            c1 = x.copy()',
      '            self.work_q.put(c1)',
      '            c2 = c1.copy()',
      '        return c2',
      ''
    ].join('\n'), 'utf8');

    const res = runAnalysis({ sourcePath: asyncPy, staticOnly: true });
    const ruleIds = new Set(res.report.priorities.map(p => p.ruleId));
    assert.ok(ruleIds.has('async.blocking_sync_call'), 'Must catch unawaited sync json.dumps/loads inside async def');

    if (res.report.summary.parser === 'python-ast') {
      const chains = res.report.opChains || [];
      const cross = chains.find(c => c.pattern === 'CHAIN_CROSS_BOUNDARY_PINGPONG');
      assert.ok(cross, `Must detect cross-channel serialize->queue->parse ping-pong; got: ${JSON.stringify(chains.map(c => c.pattern))}`);
      assert.equal(cross.channel, 'work_q');
      assert.equal(cross.staticSafety, 'BLOCK_SHARED_BOUNDARY_ESCAPE');
      assert.equal(cross.safeForInplace, false);

      const race = chains.find(c => c.func === 'AsyncPipeline.race_copy');
      assert.ok(race, 'Must detect copy chain in race_copy');
      assert.equal(race.staticSafety, 'BLOCK_SHARED_BOUNDARY_ESCAPE', 'Variable sent to work_q.put(c1) must block in-place mutation');
    }
  });

  // 28. Live Python asyncio + ThreadPoolExecutor: async with scopes, multi-thread --profile-cpu, unordered & repeat_runs CONCURRENCY_FLAKE
  test('28. Live asyncio/multithread probe, multi-thread --profile-cpu merge, and async/unordered/flake equivalence gate', () => {
    const py = resolvePythonInterpreter();
    if (!py) {
      console.log('  (Python 3 not installed on host — skipped live async/multithread execution)');
      return;
    }

    const mtDir = path.join(TMP_BUILD, 'mt_async_live');
    fs.mkdirSync(mtDir, { recursive: true });

    // A. Live multi-thread script profiled with --profile-cpu (verifies worker threads are merged!)
    const mtProfPy = path.join(mtDir, 'mt_workers.py');
    fs.writeFileSync(mtProfPy, [
      'from concurrent.futures import ThreadPoolExecutor',
      'def worker_heavy(n):',
      '    s = 0',
      '    for i in range(n):',
      '        s += (i * 3) ^ (i >> 1)',
      '    return s',
      'if __name__ == "__main__":',
      '    with ThreadPoolExecutor(max_workers=2) as ex:',
      '        res = list(ex.map(worker_heavy, [250000, 250000]))',
      '    assert len(res) == 2',
      ''
    ].join('\n'), 'utf8');
    const mtProfRes = runAnalysis({ sourcePath: mtProfPy, profileCpu: true });
    assert.equal(mtProfRes.report.mode, 'python');
    assert.ok(mtProfRes.report.summary.cpuProf.threadsProfiled >= 2,
      `Expected >=2 threads profiled in multi-thread cProfile, got ${mtProfRes.report.summary.cpuProf.threadsProfiled}`);
    assert.ok(mtProfRes.report.priorities.some(p => p.func === 'worker_heavy'),
      'Worker thread function `worker_heavy` must appear on critical path');

    // A2. Directly exercise `_PerThreadProfileRecorder` across concurrent threads (verifies Python 3.12+ PEP 669 path even on 3.11 hosts)
    const sep = process.platform === 'win32' ? ';' : ':';
    const recCheck = spawnSync(py.bin, [...py.prefixArgs, '-B', '-c', [
      'import json, threading, time, mousetrap_probe as mt',
      'rec = mt._PerThreadProfileRecorder()',
      'def sample_fn(): pass',
      'code = sample_fn.__code__',
      'def run_worker():',
      '    rec.on_py_start(code, 0)',
      '    rec.on_call(code, 2, len, [1, 2])',
      '    time.sleep(0.005)',
      '    rec.on_c_return(code, 2, len, [1, 2])',
      '    rec.on_py_return(code, 4, None)',
      'threads = [threading.Thread(target=run_worker) for _ in range(3)]',
      'for t in threads: t.start()',
      'for t in threads: t.join()',
      'out = rec.to_dict()',
      'assert out["schema"] == "mousetrap-cprofile/1"',
      'assert out["threadsProfiled"] == 3, out',
      'py_e = [e for e in out["entries"] if e["func"] == "sample_fn"]',
      'assert len(py_e) == 1 and py_e[0]["calls"] == 3 and py_e[0]["cumUs"] >= 10000, py_e',
      'c_e = [e for e in out["entries"] if e["isNative"] and "len" in e["func"]]',
      'assert len(c_e) == 1 and c_e[0]["calls"] == 3 and c_e[0]["selfUs"] >= 10000, c_e',
      'print("OK")'
    ].join('\n')], {
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: path.join(ROOT, 'include') + (process.env.PYTHONPATH ? sep + process.env.PYTHONPATH : '') },
      encoding: 'utf8'
    });
    assert.equal(recCheck.status, 0, recCheck.stderr || recCheck.stdout);

    // B. Live asyncio probe (`async with work_scope`/`wait_scope`) + `verify_equivalence_async` (`unordered` PASS & `repeat_runs` CONCURRENCY_FLAKE -> diff exit code 2)
    const asyncBasePy = path.join(mtDir, 'async_base.py');
    const asyncGoodPy = path.join(mtDir, 'async_good.py');
    const asyncFlakyPy = path.join(mtDir, 'async_flaky.py');
    const baseJson = path.join(mtDir, 'ab.json');
    const goodJson = path.join(mtDir, 'ag.json');
    const flakyJson = path.join(mtDir, 'af.json');

    const asyncCommon = [
      'import asyncio',
      'import mousetrap_probe as mt',
      'async def baseline_coro(items):',
      '    return [{"id": x, "val": x * 2} for x in items]',
      'CASES = [([1, 2, 3, 4],)]',
    ].join('\n');

    fs.writeFileSync(asyncBasePy, [
      asyncCommon,
      'async def main():',
      '    run = mt.Run("Async_Base", warmup_iters=0, measure_iters=2)',
      '    s = run.stage("Async - Work", "baseline_coro", thread="Loop")',
      '    run.mark_measure_start()',
      '    for _ in range(2):',
      '        async with s.wait_scope(True):',
      '            await asyncio.sleep(0.001)',
      '        async with s.work_scope(True):',
      '            _ = await baseline_coro([1, 2, 3, 4])',
      '    run.finish(True)',
      '    mt.emit_json()',
      'asyncio.run(main())',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(asyncGoodPy, [
      asyncCommon,
      'async def cand_unordered(items):',
      '    # Returns same items in reversed completion order (like asyncio.as_completed)',
      '    return [{"id": x, "val": x * 2} for x in reversed(items)]',
      'eq = mt.verify_equivalence_async(baseline_coro, cand_unordered, CASES, unordered=True, sort_key=lambda r: r["id"], repeat_runs=3)',
      'assert eq["pass"] is True and eq["unordered"] is True and eq["repeatRuns"] == 3, eq',
      'async def main():',
      '    run = mt.Run("Async_FastUnordered", warmup_iters=0, measure_iters=2)',
      '    s = run.stage("Async - Work", "cand_unordered", thread="Loop")',
      '    run.mark_measure_start()',
      '    for _ in range(2):',
      '        async with s.work_scope(True):',
      '            _ = await cand_unordered([1, 2, 3, 4])',
      '    run.attach_equivalence(eq)',
      '    run.finish(True)',
      '    mt.emit_json()',
      'asyncio.run(main())',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(asyncFlakyPy, [
      asyncCommon,
      'CALL_CNT = 0',
      'async def cand_flaky_race(items):',
      '    global CALL_CNT',
      '    CALL_CNT += 1',
      '    # Passes on first run, drifts on 3rd repeat simulating intermittent race!',
      '    if CALL_CNT == 3:',
      '        return [{"id": x, "val": x * 2 + 99} for x in items]',
      '    return [{"id": x, "val": x * 2} for x in items]',
      'eq = mt.verify_equivalence_async(baseline_coro, cand_flaky_race, CASES, repeat_runs=4)',
      'assert eq["pass"] is False and any(v["code"] == "CONCURRENCY_FLAKE" for v in eq["violations"]), eq',
      'async def main():',
      '    run = mt.Run("Async_FlakyRace", warmup_iters=0, measure_iters=2)',
      '    s = run.stage("Async - Work", "cand_flaky_race", thread="Loop")',
      '    run.mark_measure_start()',
      '    for _ in range(2):',
      '        async with s.work_scope(True):',
      '            _ = await cand_flaky_race([1, 2, 3, 4])',
      '    run.attach_equivalence(eq)',
      '    run.finish(True)',
      '    mt.emit_json()',
      'asyncio.run(main())',
      ''
    ].join('\n'), 'utf8');

    runAnalysis({ sourcePath: asyncBasePy, outJsonPath: baseJson });
    runAnalysis({ sourcePath: asyncGoodPy, outJsonPath: goodJson });
    runAnalysis({ sourcePath: asyncFlakyPy, outJsonPath: flakyJson });

    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const diffOk = spawnSync(process.execPath, [cliPath, 'diff', baseJson, goodJson], { encoding: 'utf8' });
    assert.equal(diffOk.status, 0, diffOk.stderr || diffOk.stdout);
    assert.match(diffOk.stdout, /Equivalence Gate.*PASS/);

    const diffFlaky = spawnSync(process.execPath, [cliPath, 'diff', baseJson, flakyJson], { encoding: 'utf8' });
    assert.equal(diffFlaky.status, 2, 'CONCURRENCY_FLAKE must fail mousetrap diff with exit code 2');
    assert.match(diffFlaky.stdout, /SEMANTIC_DRIFT/);
    assert.match(diffFlaky.stdout, /CONCURRENCY_FLAKE/);
  });

  // 29. Live C++17 multi-thread shared atomic StageMeter + unordered & repeat_runs CONCURRENCY_FLAKE gate
  test('29. Live C++17 multi-thread lock-free atomic StageMeter + unordered & repeat_runs CONCURRENCY_FLAKE diff exit 2', () => {
    const cppMtDir = path.join(TMP_BUILD, 'cpp_mt_eq');
    fs.mkdirSync(cppMtDir, { recursive: true });
    const baseCpp = path.join(cppMtDir, 'mt_base.cpp');
    const goodCpp = path.join(cppMtDir, 'mt_unordered_good.cpp');
    const flakyCpp = path.join(cppMtDir, 'mt_flaky_race.cpp');
    const baseJson = path.join(cppMtDir, 'b.json');
    const goodJson = path.join(cppMtDir, 'g.json');
    const flakyJson = path.join(cppMtDir, 'f.json');

    const hdr = [
      '#include "mousetrap_probe.h"',
      '#include <algorithm>',
      '#include <cassert>',
      '#include <thread>',
      '#include <vector>',
      'static std::vector<float> base_work(const std::vector<float>& in) {',
      '    std::vector<float> out(in.size());',
      '    for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * 2.0f;',
      '    return out;',
      '}',
    ].join('\n');

    fs.writeFileSync(baseCpp, [
      hdr,
      'int main() {',
      '    mousetrap::Run run("CppMT_Base", 0, 1, 400);',
      '    auto& s = run.stage("Pool - Workers", "base_work", "Workers");',
      '    run.mark_measure_start();',
      '    std::vector<std::thread> threads;',
      '    for (int t = 0; t < 4; ++t) {',
      '        threads.emplace_back([&]() {',
      '            for (int k = 0; k < 100; ++k) {',
      '                auto sc = s.work_scope(true, 64);',
      '                volatile float acc = 0.0f;',
      '                for (int i = 0; i < 64; ++i) acc += static_cast<float>(i);',
      '                (void)acc;',
      '            }',
      '        });',
      '    }',
      '    for (auto& th : threads) th.join();',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(goodCpp, [
      hdr,
      'static std::vector<float> cand_unordered(const std::vector<float>& in) {',
      '    std::vector<float> out = base_work(in);',
      '    std::reverse(out.begin(), out.end());',
      '    return out;',
      '}',
      'int main() {',
      '    std::vector<std::vector<float>> cases = {{1.0f, 3.0f, 2.0f, 5.0f}};',
      '    auto eq = mousetrap::verify_equivalence(base_work, cand_unordered, cases, 1e-5, 1e-6, true, 0, /*unordered=*/true, /*repeat_runs=*/3);',
      '    assert(eq.pass && eq.unordered && eq.repeat_runs == 3);',
      '    mousetrap::Run run("CppMT_UnorderedGood", 0, 1, 400);',
      '    auto& s = run.stage("Pool - Workers", "cand_unordered", "Workers");',
      '    run.mark_measure_start();',
      '    { auto sc = s.work_scope(true, 25600); volatile auto o = cand_unordered(cases[0]); (void)o; }',
      '    run.attach_equivalence(eq);',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    fs.writeFileSync(flakyCpp, [
      hdr,
      'static int g_call = 0;',
      'static std::vector<float> cand_flaky(const std::vector<float>& in) {',
      '    ++g_call;',
      '    std::vector<float> out = base_work(in);',
      '    if (g_call == 3) out[0] += 42.0f;',
      '    return out;',
      '}',
      'int main() {',
      '    std::vector<std::vector<float>> cases = {{1.0f, 3.0f, 2.0f, 5.0f}};',
      '    auto eq = mousetrap::verify_equivalence(base_work, cand_flaky, cases, 1e-5, 1e-6, true, 0, /*unordered=*/false, /*repeat_runs=*/4);',
      '    assert(!eq.pass && !eq.violations.empty() && eq.violations[0].code == "CONCURRENCY_FLAKE");',
      '    mousetrap::Run run("CppMT_FlakyRace", 0, 1, 400);',
      '    auto& s = run.stage("Pool - Workers", "cand_flaky", "Workers");',
      '    run.mark_measure_start();',
      '    { auto sc = s.work_scope(true, 25600); volatile auto o = cand_flaky(cases[0]); (void)o; }',
      '    run.attach_equivalence(eq);',
      '    run.finish(true);',
      '    mousetrap::emit_json();',
      '    return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    const baseRes = runAnalysis({ sourcePath: baseCpp, buildDir: path.join(cppMtDir, 'b1'), outJsonPath: baseJson });
    assert.equal(baseRes.report.runs[0].stages[0].bytesPerIter, 4 * 100 * 64, 'Lock-free atomic StageMeter must record all 4x100 worker calls accurately');
    runAnalysis({ sourcePath: goodCpp, buildDir: path.join(cppMtDir, 'b2'), outJsonPath: goodJson });
    runAnalysis({ sourcePath: flakyCpp, buildDir: path.join(cppMtDir, 'b3'), outJsonPath: flakyJson });

    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const diffOk = spawnSync(process.execPath, [cliPath, 'diff', baseJson, goodJson], { encoding: 'utf8' });
    assert.equal(diffOk.status, 0, diffOk.stderr || diffOk.stdout);
    assert.match(diffOk.stdout, /Equivalence Gate.*PASS/);

    const diffFlaky = spawnSync(process.execPath, [cliPath, 'diff', baseJson, flakyJson], { encoding: 'utf8' });
    assert.equal(diffFlaky.status, 2, 'C++ CONCURRENCY_FLAKE must trigger SEMANTIC_DRIFT exit code 2');
    assert.match(diffFlaky.stdout, /SEMANTIC_DRIFT/);
    assert.match(diffFlaky.stdout, /CONCURRENCY_FLAKE/);
  });

  // 30. Profiler & Compiler Version Compatibility Guardrail (locale-agnostic MSVC, NCU/NSYS/Kineto/Dynamo/Scalene schemaHealth)
  test('30. Compiler locale-agnostic MSVC C5001/C5002 & profiler schemaHealth / multi-version aliases', () => {
    // 1. Localized Korean MSVC output parses identically to English `info C5001`/`info C5002`
    const enLog = [
      `kernels.cpp(8) : info C5001: loop vectorized`,
      `kernels.cpp(14) : info C5002: loop not vectorized due to reason '1105'`
    ].join('\n');
    const koLog = [
      `kernels.cpp(8) : 정보 C5001: 루프가 벡터화되었습니다.`,
      `kernels.cpp(14) : 정보 C5002: 루프가 벡터화되지 않았습니다. 이유: '1105'`
    ].join('\n');
    const enMap = parseVecReport(enLog, '/repo/kernels.cpp');
    const koMap = parseVecReport(koLog, '/repo/kernels.cpp');
    assert.equal(koMap.size, 2);
    assert.deepEqual(
      { code: koMap.get(8).code, vectorized: koMap.get(8).vectorized, category: koMap.get(8).category },
      { code: enMap.get(8).code, vectorized: enMap.get(8).vectorized, category: enMap.get(8).category }
    );
    assert.deepEqual(
      { code: koMap.get(14).code, reason: koMap.get(14).reason, tag: koMap.get(14).tag, vectorized: koMap.get(14).vectorized, category: koMap.get(14).category },
      { code: enMap.get(14).code, reason: enMap.get(14).reason, tag: enMap.get(14).tag, vectorized: enMap.get(14).vectorized, category: enMap.get(14).category }
    );

    // 2A. NCU unknown/renamed future metrics -> NCU_SCHEMA_INCOMPLETE + schemaHealth.status='partial' + Markdown [SCHEMA WARNING]
    const ncuFutureCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void future_kernel(float*)","gpu__time_duration.sum","us","120.0"',
      '"0","void future_kernel(float*)","sm__future_v14_throughput.avg.pct","%","77.5"',
      '"0","void future_kernel(float*)","hbm4__future_bw.avg.pct","%","68.0"'
    ].join('\n');
    const ncuFuturePath = path.join(TMP_BUILD, 'ncu_future_unknown.csv');
    fs.writeFileSync(ncuFuturePath, ncuFutureCsv, 'utf8');
    const ncuFutureRes = runAnalysis({ sourcePath: ncuFuturePath, profiler: 'ncu' });
    assert.equal(ncuFutureRes.report.kernels[0].verdict, 'NCU_SCHEMA_INCOMPLETE');
    assert.equal(ncuFutureRes.report.schemaHealth.status, 'partial');
    assert.ok(ncuFutureRes.report.schemaHealth.missingCoreFields.includes('smThroughputPct'));
    assert.ok(ncuFutureRes.report.schemaHealth.warnings.some(w => /ncu --csv --page raw/i.test(w)));
    assert.ok(ncuFutureRes.report.schemaHealth.warnings.some(w => /sm__future_v14_throughput/.test(w)));
    assert.match(ncuFutureRes.markdown, /> \[SCHEMA WARNING\]/);

    // 2B. NCU missing duration as well -> schemaHealth.status='mismatch'
    const ncuMismatchCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void unknown_all(float*)","custom__unknown_metric.sum","","42"'
    ].join('\n');
    const ncuMismatch = parseNcuCsvDetailed(ncuMismatchCsv);
    assert.equal(ncuMismatch.schemaHealth.status, 'mismatch');
    assert.equal(ncuMismatch.kernels[0].verdict, 'NCU_SCHEMA_INCOMPLETE');

    // 2C. NCU Volta (`dram__throughput...`) + Hopper (`sm__pipe_tensor_op_hmma...`) + bank conflict alias -> status='ok'
    const ncuMultiArchCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void volta_gemv(float*)","gpu__time_duration.sum","us","80.0"',
      '"0","void volta_gemv(float*)","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","82.5"',
      '"0","void volta_gemv(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","24.0"',
      '"1","void hopper_gemm(half*)","gpu__time_duration.sum","us","140.0"',
      '"1","void hopper_gemm(half*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","75.0"',
      '"1","void hopper_gemm(half*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","35.0"',
      '"1","void hopper_gemm(half*)","sm__pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active","%","71.0"',
      '"1","void hopper_gemm(half*)","l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum","","512"'
    ].join('\n');
    const ncuMultiArch = parseNcuCsvDetailed(ncuMultiArchCsv);
    assert.equal(ncuMultiArch.schemaHealth.status, 'ok');
    const hopperK = ncuMultiArch.kernels.find(k => k.shortName === 'hopper_gemm');
    const voltaK = ncuMultiArch.kernels.find(k => k.shortName === 'volta_gemv');
    assert.equal(hopperK.verdict, 'NCU_TENSOR_COMPUTE_BOUND');
    assert.equal(hopperK.smemBankConflicts, 512);
    assert.equal(voltaK.verdict, 'NCU_DRAM_BW_BOUND');

    // 2D. NSYS CUDA 12+ `cudaLaunchKernelExC` / `cuLaunchKernelEx` + `Time(%)` + `[CUDA memcpy HtoD]` + zero-sum partial
    const nsysModernCsv = [
      'Time(%),Total Time (ns),Num Calls,Avg (ns),Name',
      '65.0,6500000,1000,6500,cudaLaunchKernelExC',
      '35.0,3500000,500,7000,cuLaunchKernelEx',
      '',
      'Time(%),Total Time (ns),Instances,Avg (ns),Name',
      '100.0,12000000,1500,8000,tiny_fused_op',
      '',
      'Time(%),Total Time (ns),Count,Avg (ns),Operation',
      '100.0,400000,10,40000,[CUDA memcpy HtoD]'
    ].join('\n');
    const nsysModern = parseNsysStatsCsv(nsysModernCsv);
    assert.equal(nsysModern.schemaHealth.status, 'ok');
    assert.equal(nsysModern.verdict, 'GPU_LAUNCH_BOUND');
    assert.equal(nsysModern.apiSummary.launchApiUs, 10000);
    assert.equal(nsysModern.memSummary.h2dUs, 400);

    const nsysEmptyDataCsv = 'Time(%),Total Time (ns),Num Calls,Avg (ns),Name\n0.0,0,0,0,cudaLaunchKernel';
    const nsysEmpty = parseNsysStatsCsv(nsysEmptyDataCsv);
    assert.equal(nsysEmpty.schemaHealth.status, 'partial');

    // 3. Kineto trace without `with_stack=True` + `cuda_driver` `cuLaunchKernelEx` -> status='partial' + hint
    const kinetoNoStack = {
      traceEvents: [
        { ph: 'X', cat: 'cuda_driver', name: 'cuLaunchKernelEx', ts: 10, dur: 25, tid: 1, args: { correlation: 77 } },
        { ph: 'X', cat: 'kernel', name: 'void flash_fwd(half*)', ts: 40, dur: 400, tid: 7, args: { correlation: 77 } }
      ]
    };
    const kinetoNoStackPath = path.join(TMP_BUILD, 'kineto_no_stack.json');
    fs.writeFileSync(kinetoNoStackPath, JSON.stringify(kinetoNoStack), 'utf8');
    const kNoStackRes = runAnalysis({ sourcePath: kinetoNoStackPath });
    assert.equal(kNoStackRes.report.schemaHealth.status, 'partial');
    assert.equal(kNoStackRes.report.summary.totalLaunchCount, 1);
    assert.ok(kNoStackRes.report.schemaHealth.warnings.some(w => /with_stack=True/.test(w)));
    assert.match(kNoStackRes.markdown, /> \[SCHEMA WARNING\]/);

    // 4. Scalene 2.x unprefixed keys -> status='ok', plus zero-sum schema drift -> status='partial'
    const scaleneV2 = {
      elapsed_time_sec: 1.5,
      files: {
        '/app/infer.py': {
          lines: [
            { lineno: 42, line: 'res = [x * 2 for x in data]', cpu_percent_python: 78.5, cpu_percent_c: 4.5, sys_percent: 1.0, gpu_percent: 0.0, copy_mb_s: 12.0 }
          ]
        }
      }
    };
    const scV2Parsed = parseScaleneJson(scaleneV2);
    assert.equal(scV2Parsed.schemaHealth.status, 'ok');
    assert.equal(scV2Parsed.hotLocations.length, 1);
    assert.equal(scV2Parsed.hotLocations[0].line, 42);
    assert.equal(scV2Parsed.hotLocations[0].pythonPct, 78.5);

    const scaleneDrift = {
      elapsed_time_sec: 1.0,
      files: {
        '/app/infer.py': {
          lines: [{ lineno: 10, line: 'pass', v3_py_pct: 90.0 }]
        }
      }
    };
    const scDriftParsed = parseScaleneJson(scaleneDrift);
    assert.equal(scDriftParsed.schemaHealth.status, 'partial');

    // 5. Dynamo PyTorch 2.5+/2.6+ `Explanation:` format -> ok, and unrecognized non-empty log -> mismatch
    const dynamoModernLog = [
      'Graph break from user code at:',
      '  File "/app/model.py", line 55, in forward',
      '  Explanation: Tensor.item() cannot be traced inside torch.compile'
    ].join('\n');
    const dynModern = parseDynamoLog(dynamoModernLog);
    assert.equal(dynModern.schemaHealth.status, 'ok');
    assert.equal(dynModern.breaks.length, 1);
    assert.equal(dynModern.breaks[0].line, 55);

    const dynUnknown = parseDynamoLog('2026-01-01 INFO something completely unrelated to dynamo\n');
    assert.equal(dynUnknown.schemaHealth.status, 'mismatch');
    assert.ok(dynUnknown.schemaHealth.warnings.some(w => /torch\._dynamo\.explain/i.test(w)));
  });

  // 31. Context-Aware C++/CUDA Host-Device Orchestration Static Scanner (zero FP on cold init/dtor)
  test('31. Context-aware C++/CUDA host-device orchestration scanner (6 hot-path rules + zero cold FP)', () => {
    const dirtyCu = [
      '#include <vector>',
      '#include <mutex>',
      'class Engine {',
      '  float* d_buf = nullptr;',
      '  float* h_pinned = nullptr;',
      '  std::mutex mtx;',
      'public:',
      '  Engine() {',
      '    cudaMalloc(&d_buf, 1024 * sizeof(float));',
      '  }',
      '  void init(size_t n) {',
      '    for (size_t i = 0; i < 4; ++i) {',
      '      cudaMalloc(&d_buf, n * sizeof(float));',
      '      cudaHostAlloc(&h_pinned, n * sizeof(float), 0);',
      '      cudaMemcpy(d_buf, h_pinned, n * sizeof(float), cudaMemcpyHostToDevice);',
      '    }',
      '  }',
      '  ~Engine() {',
      '    cudaFree(d_buf);',
      '    cudaFreeHost(h_pinned);',
      '  }',
      '  void decode_step(float* host_in, float* host_out, int layers, cudaStream_t stream, cudaEvent_t done_ev) {',
      '    // Comment mention of cudaMalloc() and cudaMemcpy() must be ignored',
      '    cudaMemcpy(d_buf, host_in, 4096, cudaMemcpyHostToDevice);',
      '    float* tmp = nullptr;',
      '    cudaMalloc(&tmp, 4096);',
      '    cudaMemcpyAsync(d_buf, host_in, 4096, cudaMemcpyHostToDevice, stream);',
      '    norm_kernel<<<64, 256>>>(d_buf, tmp);',
      '    for (int l = 0; l < layers; ++l) {',
      '      std::lock_guard<std::mutex> lk(mtx);',
      '      std::vector<float> scratch(256);',
      '      rmsnorm_k<<<32, 256, 0, stream>>>(d_buf);',
      '      rope_k<<<32, 256, 0, stream>>>(d_buf);',
      '      silu_k<<<32, 256, 0, stream>>>(d_buf);',
      '      cudaStreamSynchronize(stream);',
      '    }',
      '    cudaFree(tmp);',
      '    cudaEventRecord(done_ev, stream);',
      '    cudaEventSynchronize(done_ev);',
      '  }',
      '};',
      ''
    ].join('\n');

    const findings = scanHostCudaSource({ sourceText: dirtyCu, filePath: '/repo/src/engine.cu' });
    const rules = new Set(findings.map(f => f.ruleId));
    const verdicts = new Set(findings.map(f => f.verdict));

    assert.ok(rules.has('cuda.sync_memcpy_in_hot_path'), 'Must catch hot-path sync cudaMemcpy');
    assert.ok(rules.has('cuda.dynamic_alloc_in_hot_path'), 'Must catch hot-path cudaMalloc/cudaFree');
    assert.ok(rules.has('cuda.blocking_sync_in_loop'), 'Must catch cudaStreamSynchronize inside loop');
    assert.ok(rules.has('cuda.default_stream_serialization'), 'Must catch default-stream launch alongside cudaMemcpyAsync');
    assert.ok(rules.has('cuda.ungraphed_micro_launch_loop'), 'Must catch >=3 kernel launches in loop without graph capture');
    assert.ok(rules.has('cpp.hot_loop_heap_or_lock'), 'Must catch mutex lock & local vector alloc inside loop');

    assert.ok(verdicts.has('PAGEABLE_SYNC_TRANSFER'));
    assert.ok(verdicts.has('HOT_DEVICE_ALLOC_SYNC'));
    assert.ok(verdicts.has('HOST_SYNC_BARRIER_IN_LOOP'));
    assert.ok(verdicts.has('DEFAULT_STREAM_SERIALIZED'));
    assert.ok(verdicts.has('DECODE_LAUNCH_FANOUT'));
    assert.ok(verdicts.has('HOST_LOCK_OR_HEAP_CHURN'));

    // Zero false positives on cold Engine(), Engine::init(), Engine::~Engine(), or end-of-batch cudaEventSynchronize
    assert.ok(findings.every(f => f.func === 'Engine::decode_step'),
      `Expected zero findings in cold lifecycle functions, got: ${JSON.stringify(findings.map(f => [f.func, f.ruleId, f.line]))}`);
    assert.ok(!findings.some(f => /cudaEventSynchronize/.test(f.code)),
      'End-of-batch cudaEventSynchronize outside loop must not trigger');

    // Markdown table helper renders properly
    const md = formatHostFindingsMarkdown(findings).join('\n');
    assert.match(md, /### Host-Device & Pipeline Architecture Findings/);
    assert.match(md, /PAGEABLE_SYNC_TRANSFER/);
    assert.match(md, /HOT_DEVICE_ALLOC_SYNC/);

    // Clean pipelined engine with pre-allocated arena, explicit stream, CUDA Graph capture -> 0 findings
    const cleanCu = [
      'class CleanEngine {',
      '  float* d_arena = nullptr;',
      'public:',
      '  void init() { cudaMalloc(&d_arena, 1 << 20); }',
      '  ~CleanEngine() { cudaFree(d_arena); }',
      '  void forward(float* h_pin, int steps, cudaStream_t s, cudaEvent_t ev, cudaGraphExec_t graph) {',
      '    cudaMemcpyAsync(d_arena, h_pin, 4096, cudaMemcpyHostToDevice, s);',
      '    for (int i = 0; i < steps; ++i) {',
      '      cudaGraphLaunch(graph, s);',
      '    }',
      '    cudaEventRecord(ev, s);',
      '    cudaEventSynchronize(ev);',
      '  }',
      '};',
      ''
    ].join('\n');
    const cleanFindings = scanHostCudaSource({ sourceText: cleanCu, filePath: '/repo/src/clean.cu' });
    assert.equal(cleanFindings.length, 0, `Clean engine must produce 0 findings, got: ${JSON.stringify(cleanFindings)}`);

    // Live static C++ analysis attaches hostFindings to report + Markdown
    const cppChurnPath = path.join(TMP_BUILD, 'host_churn.cpp');
    fs.writeFileSync(cppChurnPath, [
      '#include <vector>',
      '#include <mutex>',
      'std::mutex g_mtx;',
      'float run_batch(const float* in, int n) {',
      '  float acc = 0.0f;',
      '  for (int i = 0; i < n; ++i) {',
      '    std::lock_guard<std::mutex> guard(g_mtx);',
      '    std::vector<float> tmp(16, in[i]);',
      '    acc += tmp[0];',
      '  }',
      '  return acc;',
      '}',
      ''
    ].join('\n'), 'utf8');
    const staticRes = runAnalysis({ sourcePath: cppChurnPath, staticOnly: true, buildDir: path.join(TMP_BUILD, 'host_churn_b') });
    assert.ok(Array.isArray(staticRes.report.hostFindings) && staticRes.report.hostFindings.length >= 2);
    assert.ok(staticRes.report.hostFindings.some(f => f.verdict === 'HOST_LOCK_OR_HEAP_CHURN'));
    assert.match(staticRes.markdown, /### Host-Device & Pipeline Architecture Findings/);
  });

  // 32. Multi-file CMake project: compile_commands.json + @response.rsp + directory project-static + --bin runtime fusion
  test('32. Multi-file CMake project (compile_commands.json, @rsp, project-static dir scan, and --bin fusion)', () => {
    // A. Unit test extractCompileFlags for MSVC, POSIX, and nvcc -gencode flags
    const extractedNvcc = extractCompileFlags({
      directory: TMP_BUILD,
      file: 'kernel.cu',
      command: 'nvcc -Iinclude -isystem /opt/cuda/inc -DENABLE_FP16=1 -std=c++20 -gencode arch=compute_90,code=sm_90 -c -o kernel.o -MD -MF kernel.d kernel.cu'
    });
    assert.equal(extractedNvcc.std, 'c++20');
    assert.equal(extractedNvcc.arch, 'sm_90');
    assert.ok(extractedNvcc.defines.includes('ENABLE_FP16=1'));
    assert.equal(extractedNvcc.includeDirs.length, 2);

    // B. Build a real 2-TU CMake-style project with header mutex/false-sharing + @flags.rsp + compile_commands.json
    const projDir = path.join(TMP_BUILD, 'cmake_proj');
    const incDir = path.join(projDir, 'include');
    const srcDir = path.join(projDir, 'src');
    const buildDir = path.join(projDir, 'build');
    fs.mkdirSync(incDir, { recursive: true });
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(buildDir, { recursive: true });

    const ringHpp = path.join(incDir, 'shared_ring.hpp');
    fs.writeFileSync(ringHpp, [
      '#pragma once',
      '#include <atomic>',
      '#include <mutex>',
      'struct SharedRing {',
      '  std::atomic<uint64_t> head{0};',
      '  std::atomic<uint64_t> tail{0};',
      '  std::mutex mtx;',
      '};',
      'float hot_kernel(const float* src, float* dst, int n);',
      ''
    ].join('\n'), 'utf8');

    const kernelsCpp = path.join(srcDir, 'kernels.cpp');
    fs.writeFileSync(kernelsCpp, [
      '#include "shared_ring.hpp"',
      '#include <vector>',
      'float hot_kernel(const float* src, float* dst, int n) {',
      '  float acc = 0.0f;',
      '  for (int i = 0; i < n; ++i) {',
      '    float v = src[i] * SCALE_FACTOR;',
      '    acc += v;',
      '    dst[i] = v + acc * 1e-4f;',
      '  }',
      '  return acc;',
      '}',
      'void step_churn(SharedRing& r, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    std::lock_guard<std::mutex> lk(r.mtx);',
      '    std::vector<int> scratch(8, i);',
      '    r.head.store(static_cast<uint64_t>(scratch[0]));',
      '  }',
      '}',
      ''
    ].join('\n'), 'utf8');

    const mainCpp = path.join(srcDir, 'main.cpp');
    fs.writeFileSync(mainCpp, [
      '#include "shared_ring.hpp"',
      '#include "mousetrap_probe.h"',
      '#include <cstring>',
      '#include <cstdlib>',
      '#include <vector>',
      'int main(int argc, char** argv) {',
      '  int iters = 2;',
      '  for (int i = 1; i + 1 < argc; ++i) {',
      '    if (std::strcmp(argv[i], "--iters") == 0) iters = std::atoi(argv[i + 1]);',
      '  }',
      '  const int N = 16384;',
      '  std::vector<float> src(N, 1.25f), dst(N, 0.0f);',
      '  mousetrap::Run run("CMakePrebuilt", 1, iters, N);',
      '  auto& st = run.stage("Compute - HotKernel", "hot_kernel", "Main");',
      '  float sink = 0.0f;',
      '  for (int it = 0; it < iters + 1; ++it) {',
      '    if (it == 1) run.mark_measure_start();',
      '    auto sc = st.work_scope(it >= 1, static_cast<size_t>(N) * 8);',
      '    sink += hot_kernel(src.data(), dst.data(), N);',
      '  }',
      '  run.finish(sink > 0.0f);',
      '  mousetrap::emit_json();',
      '  return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    const rspPath = path.join(buildDir, 'flags.rsp');
    fs.writeFileSync(rspPath, `-DSCALE_FACTOR=1.5f -I"${incDir.replace(/\\/g, '/')}"\n`, 'utf8');

    const ccJsonPath = path.join(buildDir, 'compile_commands.json');
    fs.writeFileSync(ccJsonPath, JSON.stringify([
      {
        directory: buildDir,
        file: kernelsCpp,
        arguments: ['c++', '@flags.rsp', '-std=c++17', '-c', kernelsCpp, '-o', 'kernels.o']
      },
      {
        directory: buildDir,
        file: mainCpp,
        arguments: ['c++', '@flags.rsp', `-I${path.join(ROOT, 'include')}`, '-std=c++17', '-c', mainCpp, '-o', 'main.o']
      }
    ], null, 2), 'utf8');

    // Build pre-built executable using host compiler (Windows MSVC / Unix Clang or GCC)
    const prebuiltExe = path.join(buildDir, process.platform === 'win32' ? 'cmake_demo.exe' : 'cmake_demo');
    const probeInc = path.join(ROOT, 'include');
    let buildRes;
    if (process.platform === 'win32') {
      const msvc = resolveMsvcToolchain();
      buildRes = spawnSync(
        msvc.bin,
        ['/nologo', '/O2', '/std:c++17', '/EHsc', `/I${incDir}`, `/I${probeInc}`, '/DSCALE_FACTOR=1.5f', `/Fe${prebuiltExe}`, kernelsCpp, mainCpp],
        { cwd: buildDir, env: msvc.env, encoding: 'utf8' }
      );
    } else {
      const tc = resolveClangToolchain() || resolveGccToolchain();
      assert.ok(tc, 'Host C++ compiler required for Test 32');
      buildRes = spawnSync(
        tc.bin,
        ['-O3', '-std=c++17', `-I${incDir}`, `-I${probeInc}`, '-DSCALE_FACTOR=1.5f', '-pthread', '-o', prebuiltExe, kernelsCpp, mainCpp],
        { cwd: buildDir, encoding: 'utf8' }
      );
    }
    assert.equal(buildRes.status, 0, `Prebuilt CMake demo compile failed:\n${buildRes.stdout}\n${buildRes.stderr}`);
    assert.ok(fs.existsSync(prebuiltExe));

    // C. Directory target (`project-static`) auto-discovers parent `build/compile_commands.json` + expands `@flags.rsp`
    const dirRes = runAnalysis({
      sourcePath: srcDir,
      staticOnly: true,
      buildDir: path.join(TMP_BUILD, 'cmake_proj_static_b')
    });
    assert.equal(dirRes.report.mode, 'project-static');
    assert.ok(dirRes.report.compileCommandsPath && dirRes.report.compileCommandsPath.endsWith('compile_commands.json'));
    assert.ok(dirRes.report.functions.some(f => f.fnName === 'hot_kernel' && f.found),
      'Directory project-static must compile kernels.cpp via compile_commands.json + @flags.rsp and extract hot_kernel');
    assert.ok(dirRes.report.structs.some(s => s.id === 'SharedRing' && s.sameCacheLineAtomics),
      'Must detect SharedRing false-sharing struct from included header');
    assert.ok(dirRes.report.hostFindings.some(f => f.verdict === 'HOST_LOCK_OR_HEAP_CHURN'),
      'Must detect hot-loop lock/heap churn across project files');
    assert.match(dirRes.markdown, /Multi-File Project Static Analysis/);

    // D. Pre-built executable fusion (`--bin` + `--bin-args`) targeting multi-file directory
    const binRes = runAnalysis({
      sourcePath: srcDir,
      binPath: prebuiltExe,
      binArgs: '--iters 3',
      buildDir: path.join(TMP_BUILD, 'cmake_proj_bin_b')
    });
    assert.equal(binRes.report.mode, 'runtime');
    assert.equal(binRes.report.runs[0].id, 'CMakePrebuilt');
    assert.equal(binRes.report.runs[0].measureIters, 3, 'Must forward --bin-args "--iters 3"');
    assert.ok(binRes.report.matchedTus.includes('kernels.cpp'), 'Must match and compile only critical-path TU kernels.cpp');
    const hotStage = binRes.report.runs[0].stages.find(s => s.id === 'hot_kernel');
    assert.ok(hotStage && hotStage.facts && hotStage.facts.found,
      'Must fuse pre-built runtime stage metrics with per-TU compiler facts for hot_kernel');
    assert.ok(binRes.report.hostFindings.some(f => f.verdict === 'HOST_LOCK_OR_HEAP_CHURN'));
  });

  // 33. Deterministic agentPlan + `mousetrap check` gate exit codes (0, 2, 3) + doNotTouch & TARGET_MET
  test('33. agentPlan & mousetrap check exit codes (exit 3 high arch, exit 2 drift/regression, exit 0 TARGET_MET)', () => {
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');

    // A. exit 3 on high-severity HOT_DEVICE_ALLOC_SYNC in static directory check
    const badArchDir = path.join(TMP_BUILD, 'check_bad_arch');
    fs.mkdirSync(badArchDir, { recursive: true });
    fs.writeFileSync(path.join(badArchDir, 'hot_alloc.cu'), [
      'class Runner {',
      'public:',
      '  void step(float* out, int n) {',
      '    float* tmp = nullptr;',
      '    cudaMalloc(&tmp, n * sizeof(float));',
      '    cudaFree(tmp);',
      '  }',
      '};',
      ''
    ].join('\n'), 'utf8');

    const badCheck = spawnSync(process.execPath, [cliPath, 'check', badArchDir, '--static', '--json'], { encoding: 'utf8' });
    assert.equal(badCheck.status, 3, `Expected exit 3 on HOT_DEVICE_ALLOC_SYNC, got ${badCheck.status}:\n${badCheck.stdout}\n${badCheck.stderr}`);
    const badJson = JSON.parse(badCheck.stdout);
    assert.equal(badJson.pass, false);
    assert.equal(badJson.exitCode, 3);
    assert.equal(badJson.agentPlan.status, 'ACTION_REQUIRED');
    assert.equal(badJson.agentPlan.primaryTarget.kind, 'architecture');
    assert.equal(badJson.agentPlan.primaryTarget.verdict, 'HOT_DEVICE_ALLOC_SYNC');

    // B. exit 2 on --baseline regression / SEMANTIC_DRIFT
    const baseIr = {
      schema: 'mousetrap-ir/0.3',
      mode: 'runtime',
      runs: [{
        id: 'BaseClean',
        pass: true,
        wallUs: 100.0,
        stages: [{
          id: 'fast_step',
          role: 'Compute - Fast',
          thread: 'Main',
          us: 98.0,
          pctOfCompute: 98.0,
          facts: { found: true, vectorized: true, vecRemark: { code: 'C5001', tag: 'C5001' } },
          diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false }
        }]
      }]
    };
    const baseIrPath = path.join(TMP_BUILD, 'check_base.json');
    fs.writeFileSync(baseIrPath, JSON.stringify(baseIr, null, 2), 'utf8');

    const driftCpp = path.join(TMP_BUILD, 'check_drift.cpp');
    fs.writeFileSync(driftCpp, [
      '#include "mousetrap_probe.h"',
      '#include <vector>',
      'static std::vector<float> ref_fn(const std::vector<float>& x) { return x; }',
      'static std::vector<float> bad_fn(const std::vector<float>& x) { auto y = x; y[0] += 5.0f; return y; }',
      'int main() {',
      '  std::vector<std::vector<float>> cases = {{1.0f, 2.0f, 3.0f, 4.0f}};',
      '  auto eq = mousetrap::verify_equivalence(ref_fn, bad_fn, cases, 1e-5, 1e-6, true);',
      '  mousetrap::Run run("CandDrift", 0, 1, 4);',
      '  auto& st = run.stage("Compute - Fast", "bad_fn", "Main");',
      '  run.mark_measure_start();',
      '  { auto sc = st.work_scope(true, 32); volatile auto r = bad_fn(cases[0]); (void)r; }',
      '  run.attach_equivalence(eq);',
      '  run.finish(true);',
      '  mousetrap::emit_json();',
      '  return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');
    const driftCheck = spawnSync(
      process.execPath,
      [cliPath, 'check', driftCpp, '--baseline', baseIrPath, '--build-dir', path.join(TMP_BUILD, 'check_drift_b'), '--json'],
      { encoding: 'utf8' }
    );
    assert.equal(driftCheck.status, 2, `Expected exit 2 on SEMANTIC_DRIFT, got ${driftCheck.status}:\n${driftCheck.stdout}\n${driftCheck.stderr}`);
    const driftJson = JSON.parse(driftCheck.stdout);
    assert.equal(driftJson.pass, false);
    assert.ok(driftJson.reasons.some(r => /SEMANTIC_DRIFT/.test(r)));

    // C. exit 0 + status='STATIC_CLEAN' on static-only clean, 'NO_ACTIONABLE_FINDINGS' on runtime clean, plus doNotTouch/safetyBlocks/lowRoiWarnings & VERIFY_SCHEMA
    const cleanDir = path.join(TMP_BUILD, 'check_clean_dir');
    fs.mkdirSync(cleanDir, { recursive: true });
    fs.writeFileSync(path.join(cleanDir, 'clean.cu'), [
      'class Clean {',
      'public:',
      '  void init(float** p) { cudaMalloc(p, 1024); }',
      '  void forward(float* d, float* h, cudaStream_t s) { cudaMemcpyAsync(d, h, 256, cudaMemcpyHostToDevice, s); }',
      '};',
      ''
    ].join('\n'), 'utf8');
    const cleanCheck = runCheck({ sourcePath: cleanDir, staticOnly: true });
    assert.equal(cleanCheck.pass, true);
    assert.equal(cleanCheck.exitCode, 0);
    assert.equal(cleanCheck.agentPlan.status, 'STATIC_CLEAN');
    assert.ok(cleanCheck.agentPlan.stopReason && cleanCheck.agentPlan.stopReason.length > 10);
    assert.match(cleanCheck.markdown, /### Agent Next-Step Plan/);

    const syntheticPlan = buildAgentPlan({
      mode: 'runtime',
      hostFindings: [],
      runs: [{
        id: 'BalancedRun',
        wallUs: 100,
        stages: [
          {
            id: 'main_vec', role: 'Compute - Vec', thread: 'T1', us: 97, pctOfCompute: 97,
            facts: { found: true, vectorized: true },
            diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false }
          },
          {
            id: 'cold_log', role: 'Cold - Log', thread: 'T1', us: 3, pctOfCompute: 3,
            facts: { found: true, vectorized: false },
            diagnosis: { verdict: 'MINOR_STAGE', severity: 'low', wastedEffort: false }
          }
        ],
        priorities: [{
          target: 'Compute - Vec (main_vec)', verdict: 'COMPUTE_BOUND', severity: 'low', costUs: 97, maxWallSavingIfHalvedPct: 48.5, action: 'ok'
        }],
        wastedEffortWarnings: []
      }],
      opChains: [{ target: 'pipe.py:L20 (producer)', staticSafety: 'BLOCK_SHARED_BOUNDARY_ESCAPE', safetyReasons: ['Escapes to work_q'] }]
    });
    assert.equal(syntheticPlan.status, 'NO_ACTIONABLE_FINDINGS');
    assert.equal(syntheticPlan.schemaVersion, 2);
    assert.ok(syntheticPlan.lowRoiWarnings.some(d => /cold_log/.test(d.target)), 'Cold <5% stage must appear in lowRoiWarnings');
    assert.ok(syntheticPlan.safetyBlocks.some(d => /producer/.test(d.target)), 'BLOCK_SHARED_BOUNDARY_ESCAPE chain must appear in safetyBlocks');
    assert.ok(syntheticPlan.doNotTouch.some(d => /cold_log/.test(d.target)), 'Cold <5% stage must appear in doNotTouch');
    assert.ok(syntheticPlan.doNotTouch.some(d => /producer/.test(d.target)), 'BLOCK_SHARED_BOUNDARY_ESCAPE chain must appear in doNotTouch');

    const schemaPlan = buildAgentPlan({
      mode: 'ncu',
      schemaHealth: { status: 'partial', profiler: 'ncu', warnings: ['Missing core throughput columns'] }
    });
    assert.equal(schemaPlan.status, 'VERIFY_SCHEMA');
  });

  // 34. `mousetrap init-agent` scaffolder + MCP `mousetrap_check` tool over JSON-RPC 2.0
  test('34. mousetrap init-agent (SKILL.md + --with-bench) & MCP mousetrap_check tool', () => {
    const cliPath = path.join(ROOT, 'src', 'cli.mjs');
    const scaffoldDir = path.join(TMP_BUILD, 'agent_bootstrap');
    fs.mkdirSync(scaffoldDir, { recursive: true });

    const initRes = spawnSync(
      process.execPath,
      [cliPath, 'init-agent', scaffoldDir, '--domain', 'cpp-cuda', '--with-bench'],
      { encoding: 'utf8' }
    );
    assert.equal(initRes.status, 0, initRes.stderr || initRes.stdout);

    const skillPath = path.join(scaffoldDir, '.agents', 'skills', 'mousetrap-workflow', 'SKILL.md');
    const benchPath = path.join(scaffoldDir, 'bench', 'mousetrap_smoke.cpp');
    assert.ok(fs.existsSync(skillPath), 'init-agent must create .agents/skills/mousetrap-workflow/SKILL.md');
    assert.ok(fs.existsSync(benchPath), 'init-agent --with-bench must create bench/mousetrap_smoke.cpp');

    const skillText = fs.readFileSync(skillPath, 'utf8');
    assert.match(skillText, /^---\r?\nname:\s*mousetrap-workflow/m);
    assert.match(skillText, /Phase 1/);
    assert.match(skillText, /Phase 2/);
    assert.match(skillText, /Phase 3/);
    assert.match(skillText, /NO_ACTIONABLE_FINDINGS/);
    assert.match(skillText, /CONTRACT_FAILED/);

    const benchText = fs.readFileSync(benchPath, 'utf8');
    assert.match(benchText, /mousetrap_probe\.h/);
    assert.match(benchText, /verify_equivalence/);

    // Verify scaffolded smoke benchmark compiles and runs cleanly with MouseTrap!
    const smokeRes = runAnalysis({ sourcePath: benchPath, buildDir: path.join(TMP_BUILD, 'smoke_b') });
    assert.equal(smokeRes.report.mode, 'runtime');
    assert.equal(smokeRes.report.runs[0].pass, true);
    assert.equal(smokeRes.report.runs[0].equivalence.pass, true);

    // MCP `mousetrap_check` over JSON-RPC 2.0
    const checkDir = path.join(TMP_BUILD, 'mcp_check_proj');
    fs.mkdirSync(checkDir, { recursive: true });
    fs.writeFileSync(path.join(checkDir, 'dirty.cu'), [
      'void forward(float* d, float* h) {',
      '  cudaMemcpy(d, h, 4096, cudaMemcpyHostToDevice);',
      '}',
      ''
    ].join('\n'), 'utf8');

    const rpcPayload = [
      JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
      JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list' }),
      JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'mousetrap_check', arguments: { sourcePath: checkDir, staticOnly: true } } })
    ].join('\n') + '\n';

    const mcpRes = spawnSync(process.execPath, [cliPath, 'mcp'], { input: rpcPayload, encoding: 'utf8', timeout: 15000 });
    assert.equal(mcpRes.status, 0, mcpRes.stderr);
    const rpcLines = mcpRes.stdout.trim().split(/\r?\n/).map(l => JSON.parse(l));
    const listResp = rpcLines.find(m => m.id === 2);
    assert.ok(listResp.result.tools.some(t => t.name === 'mousetrap_check'), 'tools/list must expose mousetrap_check');
    const checkResp = rpcLines.find(m => m.id === 3);
    assert.ok(!checkResp.result.isError, checkResp.result.content[0].text);
    const checkBody = JSON.parse(checkResp.result.content[0].text);
    assert.equal(checkBody.pass, false);
    assert.equal(checkBody.exitCode, 3);
    assert.equal(checkBody.agentPlan.primaryTarget.verdict, 'PAGEABLE_SYNC_TRANSFER');
    assert.match(checkBody.markdown, /MouseTrap Check Gate/);
  });

  // 35. Zero-Touch Python `--profile-cpu` Runtime Tensor/Array Stride Sniffer (no `import mousetrap_probe` in user code)
  test('35. Zero-touch Python --profile-cpu runtime tensor/array layout sniffer (PY_RUNTIME_NON_CONTIGUOUS_VIEW)', () => {
    const py = resolvePythonInterpreter();
    if (!py) {
      console.log('  (Python 3 not installed on host — skipped live zero-touch sniffer test)');
      return;
    }

    const sniffDir = path.join(TMP_BUILD, 'py_zero_touch_sniff');
    fs.mkdirSync(sniffDir, { recursive: true });
    const pyScript = path.join(sniffDir, 'strided_infer.py');
    // Note: ZERO `import mousetrap_probe` anywhere in user script!
    fs.writeFileSync(pyScript, [
      'class MockTensor:',
      '    def __init__(self, shape, strides, elem_size=4, addr=4096 + 64, dev="cuda:0"):',
      '        self.shape = tuple(shape)',
      '        self._strides = tuple(strides)',
      '        self._elem_size = elem_size',
      '        self._addr = addr',
      '        self.device = dev',
      '        self.dtype = "torch.float32"',
      '    def stride(self):',
      '        return self._strides',
      '    def element_size(self):',
      '        return self._elem_size',
      '    def is_contiguous(self):',
      '        return self._strides[-1] == 1',
      '    def data_ptr(self):',
      '        return self._addr',
      '',
      'class MockArrayIface:',
      '    def __init__(self, shape, byte_strides):',
      '        self.__array_interface__ = {',
      '            "shape": tuple(shape),',
      '            "strides": tuple(byte_strides),',
      '            "typestr": "<f4",',
      '            "data": (8192, False),',
      '            "version": 3,',
      '        }',
      '',
      'def cold_init_view(buf):',
      '    return buf.__array_interface__["shape"][0]',
      '',
      'def hot_row_kernel(mat):',
      '    acc = 0',
      '    for i in range(180000):',
      '        acc += (i * 5) ^ (i >> 2)',
      '    return acc + mat.shape[0]',
      '',
      'if __name__ == "__main__":',
      '    t1 = MockTensor((512, 1024), (1, 512))',
      '    t2 = MockTensor((256, 1024), (1, 256))',
      '    arr = MockArrayIface((512, 1024), (4, 2048))',
      '    _ = cold_init_view(arr)',
      '    _ = hot_row_kernel(t1)',
      '    _ = hot_row_kernel(t2)',
      ''
    ].join('\n'), 'utf8');

    const { report, markdown } = runAnalysis({ sourcePath: pyScript, profileCpu: true });
    assert.equal(report.mode, 'python');
    assert.ok(Array.isArray(report.tensorLayouts) && report.tensorLayouts.length >= 2,
      `Expected >=2 captured tensorLayouts, got: ${JSON.stringify(report.tensorLayouts)}`);

    const hotLayout = report.tensorLayouts.find(tl => tl.func === 'hot_row_kernel' && tl.argName === 'mat');
    assert.ok(hotLayout, `Missing hot_row_kernel mat layout: ${JSON.stringify(report.tensorLayouts)}`);
    assert.equal(hotLayout.is_contiguous, false);
    assert.equal(hotLayout.innerStride, 512);
    assert.deepEqual(hotLayout.shape, [512, 1024]);
    assert.deepEqual(hotLayout.strides, [1, 512]);
    assert.equal(hotLayout.ptr_mod_128, 64);
    assert.equal(hotLayout.dynamic_shape, true, 'Shape changed between call #1 and call #2 -> dynamic_shape must be true');

    const arrLayout = report.tensorLayouts.find(tl => tl.func === 'cold_init_view' && tl.argName === 'buf');
    assert.ok(arrLayout, 'Must also capture __array_interface__ byte-strided array normalized to element strides');
    assert.deepEqual(arrLayout.strides, [1, 512]);
    assert.equal(arrLayout.is_contiguous, false);

    assert.equal(report.verdict, 'PY_RUNTIME_NON_CONTIGUOUS_VIEW');
    assert.equal(report.agentPlan.status, 'ACTION_REQUIRED');
    assert.equal(report.agentPlan.primaryTarget.verdict, 'PY_RUNTIME_NON_CONTIGUOUS_VIEW');
    assert.ok(!report.priorities.some(p => p.func === 'cold_init_view'),
      'Cold function (<5% wall) must NOT be promoted into priorities even if non-contiguous');
    assert.match(markdown, /PY_RUNTIME_NON_CONTIGUOUS_VIEW/);
    assert.match(markdown, /Captured Runtime Tensor\/Array Layouts/);
  });

  // 36. Offline Kineto `Input Strides` + hidden `aten::contiguous` + misaligned FP16 GEMM (`align1`)
  test('36. Offline Kineto Input Strides, hidden aten::contiguous, and misaligned FP16 GEMM correlation', () => {
    // A. Non-contiguous Input Strides + hidden aten::contiguous on exact caller line
    const ncTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/model.py(74): apply_proj', ts: 0, dur: 9000, tid: 1 },
        {
          ph: 'X', cat: 'cpu_op', name: 'aten::mul', ts: 100, dur: 1200, tid: 1,
          args: {
            'Input Dims': [[512, 1024], [512, 1024]],
            'Input Strides': [[1, 512], [1024, 1]],
            'Input type': ['float', 'float']
          }
        },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 1400, dur: 2800, tid: 1, args: {} },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 1500, dur: 20, tid: 1, args: { correlation: 401 } },
        { ph: 'X', cat: 'kernel', name: 'void vectorized_elementwise_kernel(float*)', ts: 1600, dur: 3500, tid: 7, args: { correlation: 401 } }
      ]
    };
    const ncParsed = parseKinetoTrace(ncTrace);
    assert.equal(ncParsed.summary.nonContiguousOpCount, 1);
    assert.equal(ncParsed.hotLocations[0].nonContiguousOps.length, 1);
    assert.equal(ncParsed.hotLocations[0].nonContiguousOps[0].innerStride, 512);
    assert.equal(ncParsed.hotLocations[0].hiddenCopyOps.length, 1);

    const ncDiag = diagnosePython({ kineto: ncParsed });
    assert.equal(ncDiag.verdict, 'PY_RUNTIME_NON_CONTIGUOUS_VIEW');
    assert.equal(ncDiag.priorities[0].line, 74);
    assert.match(ncDiag.priorities[0].evidence, /aten::contiguous/);

    // B. Misaligned FP16 GEMM (`K=513, N=257` + `align1` cuBLAS/CUTLASS fallback kernel)
    const gemmTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/decoder.py(118): mlp_forward', ts: 0, dur: 10000, tid: 1 },
        {
          ph: 'X', cat: 'cpu_op', name: 'aten::mm', ts: 50, dur: 400, tid: 1,
          args: {
            'Input Dims': [[128, 513], [513, 257]],
            'Input Strides': [[513, 1], [257, 1]],
            'Input type': ['c10::Half', 'c10::Half'],
            correlation: 501
          }
        },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 100, dur: 15, tid: 1, args: { correlation: 501 } },
        { ph: 'X', cat: 'kernel', name: 'ampere_fp16_s1688gemm_fp16_64x64_align1', ts: 130, dur: 8200, tid: 7, args: { correlation: 501 } }
      ]
    };
    const gemmPath = path.join(TMP_BUILD, 'kineto_misaligned_gemm.json');
    fs.writeFileSync(gemmPath, JSON.stringify(gemmTrace), 'utf8');
    const gemmRes = runAnalysis({ sourcePath: gemmPath });
    assert.equal(gemmRes.report.verdict, 'PY_TENSORCORE_MISALIGNED_SHAPE');
    assert.equal(gemmRes.report.priorities[0].line, 118);
    assert.equal(gemmRes.report.agentPlan.status, 'ACTION_REQUIRED');
    assert.equal(gemmRes.report.agentPlan.primaryTarget.verdict, 'PY_TENSORCORE_MISALIGNED_SHAPE');
    assert.equal(gemmRes.report.agentPlan.primaryTarget.line, 118);
    assert.match(gemmRes.markdown, /PY_TENSORCORE_MISALIGNED_SHAPE/);
  });

  // 37. Compile-Time Affine Lane/Loop Stride Classifier & PTX `%tid.x * %param` Register Provenance
  test('37. Compile-time affine stride classifier & PTX %tid.x * %param provenance (GPU_RUNTIME_STRIDE_RISK)', () => {
    // A. Direct subscript classification cases
    const defStrided = classifySubscriptStride({ expr: 'tx * N + ty', activeVar: 'tx', outerVars: ['ty'] });
    assert.equal(defStrided.classification, 'DEFINITE_STRIDED_VAR');
    assert.equal(defStrided.verdict, 'DEFINITE_NON_COALESCED');
    assert.equal(defStrided.strideVar, 'N');

    const paramStrided = classifySubscriptStride({ expr: 'tx * stride', activeVar: 'tx' });
    assert.equal(paramStrided.classification, 'PARAMETRIC_RUNTIME_STRIDE');
    assert.equal(paramStrided.verdict, 'RUNTIME_STRIDE_DEPENDENT');
    assert.equal(paramStrided.strideVar, 'stride');

    const loopStepStrided = classifySubscriptStride({ expr: 'i', activeVar: 'i', loopStepVar: 'step' });
    assert.equal(loopStepStrided.classification, 'PARAMETRIC_RUNTIME_STRIDE');
    assert.equal(loopStepStrided.strideVar, 'step');

    const indirectGather = classifySubscriptStride({ expr: 'idx[i]', activeVar: 'i' });
    assert.equal(indirectGather.classification, 'INDIRECT_RUNTIME_GATHER');
    assert.equal(indirectGather.verdict, 'RUNTIME_INDIRECT_GATHER');

    const pagedKvGather = classifySubscriptStride({ expr: 'block_table[seq] * B + d', activeVar: 'd' });
    assert.equal(pagedKvGather.classification, 'INDIRECT_RUNTIME_GATHER');

    const unitClean = classifySubscriptStride({ expr: 'ty * N + tx', activeVar: 'tx', outerVars: ['ty'] });
    assert.equal(unitClean.classification, 'UNIT_STRIDE');
    assert.equal(unitClean.verdict, null);
    assert.equal(unitClean.alignmentRisk, null);

    const vecAlignRisk = classifySubscriptStride({
      expr: 'row * lda + tx',
      activeVar: 'tx',
      outerVars: ['row'],
      lineContext: 'float4 v = reinterpret_cast<const float4*>(in)[row * lda + tx];'
    });
    assert.equal(vecAlignRisk.classification, 'UNIT_STRIDE');
    assert.ok(vecAlignRisk.alignmentRisk, 'Vector cast with symbolic pitch lda must report alignmentRisk');
    assert.equal(vecAlignRisk.alignmentRisk.pitchVar, 'lda');
    assert.equal(vecAlignRisk.alignmentRisk.reqBytes, 16);

    // B. Source-level scanner across CUDA kernel + C++ loop
    const sampleSrc = [
      '__global__ void bad_stride_kernel(const float* in, const int* idx, float* out, int N, int stride, int lda) {',
      '  int tx = blockIdx.x * blockDim.x + threadIdx.x;',
      '  int ty = threadIdx.y;',
      '  float a = in[tx * N + ty];',
      '  float b = in[tx * stride];',
      '  float c = in[idx[tx]];',
      '  float4 v = ((const float4*)in)[ty * lda + tx];',
      '  out[ty * N + tx] = a + b + c + v.x;',
      '}',
      'float cpu_step_loop(const float* a, int n, int step) {',
      '  float s = 0.0f;',
      '  for (int i = 0; i < n; i += step) {',
      '    s += a[i];',
      '  }',
      '  return s;',
      '}',
      ''
    ].join('\n');
    const srcFindings = analyzeSourceAffineStrides(sampleSrc, '/repo/strided.cu');
    const classes = new Set(srcFindings.map(f => f.classification));
    assert.ok(classes.has('DEFINITE_STRIDED_VAR'));
    assert.ok(classes.has('PARAMETRIC_RUNTIME_STRIDE'));
    assert.ok(classes.has('INDIRECT_RUNTIME_GATHER'));
    assert.ok(srcFindings.some(f => f.classification === 'UNIT_STRIDE' && f.alignmentRisk?.pitchVar === 'lda'));
    assert.ok(!srcFindings.some(f => f.expr === 'ty * N + tx'), 'Clean unit-stride out[ty * N + tx] must emit zero findings');

    // C. PTX `%tid.x * %param` provenance -> GPU_RUNTIME_STRIDE_RISK (both parametric & definite-uncoalesced) vs clean coalesced
    const ptxText = [
      '.version 8.0',
      '.target sm_86',
      '.visible .entry strided_param_k(.param .u64 p_in, .param .u32 p_stride) {',
      '  .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<4>;',
      '  ld.param.u64 %rd1, [p_in];',
      '  ld.param.u32 %r2, [p_stride];',
      '  mov.u32 %r1, %tid.x;',
      '  mul.wide.s32 %rd2, %r1, %r2;',
      '  shl.b64 %rd3, %rd2, 2;',
      '  add.s64 %rd4, %rd1, %rd3;',
      '  ld.global.f32 %f1, [%rd4];',
      '  ret;',
      '}',
      '.visible .entry definite_transposed_k(.param .u64 p_in, .param .u32 p_N) {',
      '  .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<4>;',
      '  ld.param.u64 %rd1, [p_in];',
      '  ld.param.u32 %r2, [p_N];',
      '  mov.u32 %r1, %tid.x;',
      '  mov.u32 %r3, %tid.y;',
      '  mad.lo.s32 %r4, %r1, %r2, %r3;',
      '  mul.wide.s32 %rd2, %r4, 4;',
      '  add.s64 %rd3, %rd1, %rd2;',
      '  ld.global.f32 %f1, [%rd3];',
      '  ret;',
      '}',
      '.visible .entry clean_coalesced_k(.param .u64 p_in) {',
      '  .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<4>;',
      '  ld.param.u64 %rd1, [p_in];',
      '  mov.u32 %r1, %tid.x;',
      '  mul.wide.u32 %rd2, %r1, 16;',
      '  add.s64 %rd3, %rd1, %rd2;',
      '  ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];',
      '  ret;',
      '}',
      ''
    ].join('\n');

    const ptxRes = analyzePtxText({ ptxText, arch: 'sm_86' });
    const kParam = ptxRes.kernels.find(k => k.kernelName === 'strided_param_k');
    const kDef = ptxRes.kernels.find(k => k.kernelName === 'definite_transposed_k');
    const kClean = ptxRes.kernels.find(k => k.kernelName === 'clean_coalesced_k');

    assert.equal(kParam.verdict, 'GPU_RUNTIME_STRIDE_RISK');
    assert.equal(kParam.runtimeStride.kind, 'parametric-stride');
    assert.equal(kParam.runtimeStride.paramReg, '%r2');

    assert.equal(kDef.verdict, 'GPU_RUNTIME_STRIDE_RISK');
    assert.equal(kDef.runtimeStride.kind, 'definite-uncoalesced');

    assert.equal(kClean.verdict, 'GPU_STATIC_OK');
    assert.equal(kClean.runtimeStride, null);
  });

  // 38. Dtype-Aware NCU FP16 Coalescing, `--page source` Line Attribution, & Zero-Probe `--bin` (`binary-unprobed`)
  test('38. Dtype-aware NCU FP16 coalescing, --page source line attribution, and zero-probe --bin mode', () => {
    // A. FP16 kernel at 7.5 sectors/req + `ncu --csv --page source` attributes exact `.cu:line` in agentPlan.primaryTarget
    const ncuFp16Csv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void transpose_fp16_kernel(const half*, half*)","gpu__time_duration.sum","us","88.0"',
      '"0","void transpose_fp16_kernel(const half*, half*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"',
      '"0","void transpose_fp16_kernel(const half*, half*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","48.0"',
      '"0","void transpose_fp16_kernel(const half*, half*)","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio","","7.5"'
    ].join('\n');
    const ncuSourceCsv = [
      '"Source File","Line","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive","Source"',
      '"/repo/kernels/transpose.cu","42","102400","76800","half v = in[tx * N + ty];"',
      '"/repo/kernels/transpose.cu","45","32768","1024","out[ty * N + tx] = v;"'
    ].join('\n');

    const ncuFp16Path = path.join(TMP_BUILD, 'ncu_fp16.csv');
    const ncuSrcPath = path.join(TMP_BUILD, 'ncu_page_source.csv');
    fs.writeFileSync(ncuFp16Path, ncuFp16Csv, 'utf8');
    fs.writeFileSync(ncuSrcPath, ncuSourceCsv, 'utf8');

    const srcParsed = parseNcuSourceCsv(ncuSourceCsv);
    assert.equal(srcParsed.schemaHealth.status, 'ok');
    assert.equal(srcParsed.uncoalescedLines[0].line, 42);
    assert.equal(srcParsed.uncoalescedLines[0].excessivePct, 75);

    const ncuRes = runAnalysis({ sourcePath: ncuFp16Path, ncuSourceCsvPath: ncuSrcPath });
    assert.equal(ncuRes.report.kernels[0].verdict, 'NCU_UNCOALESCED_GLOBAL',
      'FP16 kernel at 7.5 sectors/req (>=6.0 narrow threshold) must be flagged NCU_UNCOALESCED_GLOBAL');
    assert.equal(ncuRes.report.agentPlan.primaryTarget.verdict, 'NCU_UNCOALESCED_GLOBAL');
    assert.equal(ncuRes.report.agentPlan.primaryTarget.line, 42);
    assert.match(ncuRes.report.agentPlan.primaryTarget.file, /transpose\.cu$/);
    assert.match(ncuRes.markdown, /Source-Line Coalescing Hotspots/);

    // B. Global store coalescing (>16 sectors/req exceeds 128-bit full-warp max) and excessive sector ratio (>=35%) trigger NCU_UNCOALESCED_GLOBAL
    const ncuStoreAndExcessiveCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void scatter_store(float*)","gpu__time_duration.sum","us","50.0"',
      '"0","void scatter_store(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","20.0"',
      '"0","void scatter_store(float*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"',
      '"0","void scatter_store(float*)","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st.ratio","","20.0"',
      '"1","void excessive_l2(float*)","gpu__time_duration.sum","us","40.0"',
      '"1","void excessive_l2(float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","22.0"',
      '"1","void excessive_l2(float*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","42.0"',
      '"1","void excessive_l2(float*)","memory_l2_theoretical_sectors_global","","10000"',
      '"1","void excessive_l2(float*)","derived__memory_l2_theoretical_sectors_global_excessive","","4500"'
    ].join('\n');
    const stExParsed = parseNcuCsv(ncuStoreAndExcessiveCsv);
    assert.equal(stExParsed[0].verdict, 'NCU_UNCOALESCED_GLOBAL');
    assert.equal(stExParsed[1].verdict, 'NCU_UNCOALESCED_GLOBAL');
    assert.equal(stExParsed[1].excessiveSectorsPct, 45);

    // C. Zero-Probe `--bin` on an unmodified C++ binary (ZERO `mousetrap_probe.h`!) -> `mode: 'binary-unprobed'`
    const unprobedDir = path.join(TMP_BUILD, 'unprobed_bin_proj');
    fs.mkdirSync(unprobedDir, { recursive: true });
    const unprobedCpp = path.join(unprobedDir, 'plain_app.cpp');
    fs.writeFileSync(unprobedCpp, [
      '#include <cstdio>',
      '#include <vector>',
      'float strided_sum(const float* a, int n, int step) {',
      '  float s = 0.0f;',
      '  for (int i = 0; i < n; i += step) {',
      '    s += a[i];',
      '  }',
      '  return s;',
      '}',
      'int main() {',
      '  std::vector<float> v(4096, 1.0f);',
      '  float r = strided_sum(v.data(), 4096, 2);',
      '  std::printf("done %.1f\\n", r);',
      '  return 0;',
      '}',
      ''
    ].join('\n'), 'utf8');

    const plainExe = path.join(unprobedDir, process.platform === 'win32' ? 'plain_app.exe' : 'plain_app');
    let buildRes;
    if (process.platform === 'win32') {
      const msvc = resolveMsvcToolchain();
      buildRes = spawnSync(
        msvc.bin,
        ['/nologo', '/O2', '/std:c++17', '/EHsc', `/Fe${plainExe}`, unprobedCpp],
        { cwd: unprobedDir, env: msvc.env, encoding: 'utf8' }
      );
    } else {
      const tc = resolveClangToolchain() || resolveGccToolchain();
      assert.ok(tc, 'Host C++ compiler required for Test 38');
      buildRes = spawnSync(
        tc.bin,
        ['-O3', '-std=c++17', '-o', plainExe, unprobedCpp],
        { cwd: unprobedDir, encoding: 'utf8' }
      );
    }
    assert.equal(buildRes.status, 0, `Unprobed C++ build failed:\n${buildRes.stdout}\n${buildRes.stderr}`);

    const unprobedRes = runAnalysis({
      sourcePath: unprobedDir,
      binPath: plainExe,
      autoProfile: true,
      buildDir: path.join(TMP_BUILD, 'unprobed_b')
    });
    assert.equal(unprobedRes.report.mode, 'binary-unprobed');
    assert.equal(unprobedRes.report.binaryExitCode, 0);
    assert.ok(unprobedRes.report.affineStrideFindings.some(f => f.classification === 'PARAMETRIC_RUNTIME_STRIDE' && f.strideVar === 'step'),
      'Zero-probe binary mode must still attach affine stride findings');
    assert.match(unprobedRes.markdown, /Zero-Probe Binary Analysis/);
  });

  // 39. v0.5.1 micro-hardening: GPU K-loop FP guard, FP16 M=1 decode GEMM, hostile proxy sniffer + callee priority, combined NCU CSV & unprobed agentPlan
  test('39. v0.5.1 micro-hardening (GPU K-loop FP, FP16 M=1 decode, proxy-safe sniffer, combined NCU CSV)', () => {
    // 1. Coalesced K-loop inside `__global__` and `__device__` must NOT trigger CPU for-loop false positives
    const gpuKLoopSrc = [
      '__device__ float helper_accum(const float* mat, int N, int tx) {',
      '  float s = 0.0f;',
      '  for (int k = 0; k < N; ++k) {',
      '    s += mat[k * N + tx];',
      '  }',
      '  return s;',
      '}',
      '__global__ void gemm_k_loop(const float* in, float* out, int N) {',
      '  int tx = blockIdx.x * blockDim.x + threadIdx.x;',
      '  float acc = 0.0f;',
      '  for (int k = 0; k < N; ++k) {',
      '    acc += in[k * N + tx];',
      '  }',
      '  out[tx] = acc + helper_accum(in, N, tx);',
      '}',
      ''
    ].join('\n');
    const gpuKFindings = analyzeSourceAffineStrides(gpuKLoopSrc, '/repo/gemm.cu');
    assert.equal(gpuKFindings.length, 0,
      `Coalesced K-loop inside __global__/__device__ must produce 0 findings, got: ${JSON.stringify(gpuKFindings)}`);

    // 2. Single-token LLM decode FP16 GEMM (`M=1`, `[1, 4096] x [4096, 4096]`) must NOT false-positive,
    //    even when an unrelated `align1` kernel runs elsewhere in the same Python function outside `[op.ts, op.endTs]`
    const decodeTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/llm.py(50): decode_step', ts: 0, dur: 10000, tid: 1 },
        // Clean M=1 FP16 decode GEMM in [100, 500]
        {
          ph: 'X', cat: 'cpu_op', name: 'aten::mm', ts: 100, dur: 400, tid: 1,
          args: {
            'Input Dims': [[1, 4096], [4096, 4096]],
            'Input Strides': [[4096, 1], [4096, 1]],
            'Input type': ['c10::Half', 'c10::Half']
          }
        },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 150, dur: 20, tid: 1, args: { correlation: 601 } },
        { ph: 'X', cat: 'kernel', name: 'ampere_fp16_s1688gemm_fp16_128x128_align8', ts: 200, dur: 7000, tid: 7, args: { correlation: 601 } },
        // Unrelated op later in the same function at [2000, 2200] launching an `align1` kernel
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 2050, dur: 15, tid: 1, args: { correlation: 602 } },
        { ph: 'X', cat: 'kernel', name: 'custom_tiny_epilogue_align1', ts: 2100, dur: 500, tid: 7, args: { correlation: 602 } }
      ]
    };
    const decParsed = parseKinetoTrace(decodeTrace);
    assert.equal(decParsed.summary.misalignedGemmCount, 0,
      'Single-token M=1 FP16 decode GEMM must NOT false-positive or inherit unrelated sibling kernels');
    const decDiag = diagnosePython({ kineto: decParsed });
    assert.notEqual(decDiag.verdict, 'PY_TENSORCORE_MISALIGNED_SHAPE');

    // 3. Hostile proxy object + callee layout verdict outranking enclosing driver loop
    const py = resolvePythonInterpreter();
    if (py) {
      const proxyDir = path.join(TMP_BUILD, 'py_proxy_priority');
      fs.mkdirSync(proxyDir, { recursive: true });
      const proxyPy = path.join(proxyDir, 'driver_callee.py');
      fs.writeFileSync(proxyPy, [
        'class HostileProxy:',
        '    @property',
        '    def __array_interface__(self):',
        '        raise RuntimeError("boom on __array_interface__")',
        '    @property',
        '    def shape(self):',
        '        raise RuntimeError("boom on shape")',
        '',
        'class CudaLikeTensor:',
        '    def __init__(self, shape, strides):',
        '        self.shape = tuple(shape)',
        '        self._strides = tuple(strides)',
        '        self.device = "cuda:0"',
        '    def stride(self):',
        '        return self._strides',
        '    def element_size(self):',
        '        return 4',
        '    def is_contiguous(self):',
        '        return False',
        '    @property',
        '    def __array_interface__(self):',
        '        raise TypeError("must NOT access __array_interface__ when .stride() already succeeded")',
        '',
        'def hot_callee(proxy, mat):',
        '    acc = 0',
        '    for i in range(120000):',
        '        acc += (i * 3) ^ (i >> 1)',
        '    return acc + mat.shape[0]',
        '',
        'def driver_loop():',
        '    p = HostileProxy()',
        '    t = CudaLikeTensor((256, 512), (1, 256))',
        '    total = 0',
        '    for _ in range(2):',
        '        total += hot_callee(p, t)',
        '    return total',
        '',
        'if __name__ == "__main__":',
        '    _ = driver_loop()',
        ''
      ].join('\n'), 'utf8');

      const proxyRes = runAnalysis({ sourcePath: proxyPy, profileCpu: true });
      assert.equal(proxyRes.report.verdict, 'PY_RUNTIME_NON_CONTIGUOUS_VIEW',
        'Callee PY_RUNTIME_NON_CONTIGUOUS_VIEW must outrank enclosing driver_loop generic PY_INTERPRETER_LOOP_BOUND');
      assert.equal(proxyRes.report.agentPlan.primaryTarget.verdict, 'PY_RUNTIME_NON_CONTIGUOUS_VIEW');
      assert.equal(proxyRes.report.priorities[0].func, 'hot_callee');
    }

    // 4A. Combined NCU CSV (kernel table + trailing `--page source` table) must NOT create bogus kernel rows
    const combinedNcuCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void real_fp16_kernel(half*)","gpu__time_duration.sum","us","90.0"',
      '"0","void real_fp16_kernel(half*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"',
      '"0","void real_fp16_kernel(half*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","45.0"',
      '"0","void real_fp16_kernel(half*)","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio","","7.2"',
      '',
      '"Source File","Line","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive","Source"',
      '"/repo/k.cu","31","64000","48000","half x = in[tx * N + ty];"'
    ].join('\n');
    const combPath = path.join(TMP_BUILD, 'ncu_combined.csv');
    fs.writeFileSync(combPath, combinedNcuCsv, 'utf8');
    const combRes = runAnalysis({ sourcePath: combPath });
    assert.equal(combRes.report.kernels.length, 1,
      `Combined NCU CSV must parse exactly 1 real kernel (no bogus source rows), got ${combRes.report.kernels.length}`);
    assert.equal(combRes.report.kernels[0].verdict, 'NCU_UNCOALESCED_GLOBAL');
    assert.equal(combRes.report.schemaHealth.status, 'ok');
    assert.equal(combRes.report.agentPlan.primaryTarget.line, 31);

    // 4B. `binary-unprobed` with `autoProfile: true` keeps agentPlan actionable (NOT masked by VERIFY_SCHEMA)
    const unprobedDir2 = path.join(TMP_BUILD, 'unprobed_plan_check');
    fs.mkdirSync(unprobedDir2, { recursive: true });
    const appCpp2 = path.join(unprobedDir2, 'app2.cpp');
    fs.writeFileSync(appCpp2, [
      '#include <vector>',
      'float strided_fn(const float* a, int n, int step) {',
      '  float s = 0.0f;',
      '  for (int i = 0; i < n; i += step) { s += a[i]; }',
      '  return s;',
      '}',
      'int main() { std::vector<float> a(256, 1.0f); return strided_fn(a.data(), 256, 2) > 0 ? 0 : 1; }',
      ''
    ].join('\n'), 'utf8');
    const exe2 = path.join(unprobedDir2, process.platform === 'win32' ? 'app2.exe' : 'app2');
    let b2;
    if (process.platform === 'win32') {
      const msvc = resolveMsvcToolchain();
      b2 = spawnSync(msvc.bin, ['/nologo', '/O2', '/std:c++17', '/EHsc', `/Fe${exe2}`, appCpp2], { cwd: unprobedDir2, env: msvc.env, encoding: 'utf8' });
    } else {
      const tc = resolveClangToolchain() || resolveGccToolchain();
      b2 = spawnSync(tc.bin, ['-O3', '-std=c++17', '-o', exe2, appCpp2], { cwd: unprobedDir2, encoding: 'utf8' });
    }
    assert.equal(b2.status, 0);
    const res2 = runAnalysis({ sourcePath: unprobedDir2, binPath: exe2, autoProfile: true, buildDir: path.join(TMP_BUILD, 'unprobed_plan_b') });
    assert.equal(res2.report.mode, 'binary-unprobed');
    assert.notEqual(res2.report.agentPlan.status, 'VERIFY_SCHEMA',
      `autoProfile perf fallback must NOT mask static/affine primaryTarget with VERIFY_SCHEMA; got: ${JSON.stringify(res2.report.agentPlan)}`);
    assert.equal(res2.report.agentPlan.primaryTarget.kind, 'runtime-stage');
    assert.ok((res2.report.affineStrideFindings || []).some(f => f.verdict === 'RUNTIME_STRIDE_DEPENDENT'));
    const hasBlockedC5002 = (res2.report.functions || []).some(f => !f.vectorized && f.vecRemark?.code === 'C5002');
    if (hasBlockedC5002) {
      // MSVC /Qvec-report:2 explicitly emits C5002:502 (non-unit induction step) on `i += step`
      assert.equal(res2.report.agentPlan.status, 'ACTION_REQUIRED');
      assert.equal(res2.report.agentPlan.primaryTarget.verdict, 'SIMD_BLOCKED');
    } else {
      // Without compiler C5002 remark, unprofiled CPU stride risk stays VERIFY_CAUSE (never kernel ACTION_REQUIRED)
      assert.equal(res2.report.agentPlan.status, 'VERIFY_CAUSE');
      assert.equal(res2.report.agentPlan.primaryTarget.verdict, 'RUNTIME_STRIDE_DEPENDENT');
    }
  });

  // 40. v0.6.0 Runtime Launch Geometry & Wave Quantization Cliff Detector (Kineto & NCU)
  test('40. Kineto & NCU runtime launch geometry cliffs (dynamic smem, tiny grid, wave tail)', () => {
    const h100 = resolveGpuPreset('h100');
    assert.equal(h100.numSms, 132);
    assert.equal(h100.l2CacheMB, 50);
    const h100pcie = resolveGpuPreset('h100pcie');
    assert.equal(h100pcie.numSms, 114);
    assert.equal(h100pcie.vramGBs, 2000);
    assert.equal(h100pcie.tensorFp16Tflops, 756);

    // A. Kineto: 96 KB dynamic shared memory -> GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF
    const smemTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/attn.py(42): flash_fwd', ts: 0, dur: 900, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 10, dur: 12, tid: 1, args: { correlation: 101 } },
        {
          ph: 'X', cat: 'kernel', name: 'void flash_attn_fwd_fp16(half*)', ts: 25, dur: 850, tid: 7,
          args: { correlation: 101, grid: [264, 1, 1], block: [256, 1, 1], 'shared memory': 98304, 'registers per thread': 32 }
        }
      ]
    };
    const kSmem = parseKinetoTrace(smemTrace, { gpuPreset: h100 });
    assert.equal(kSmem.topKernels[0].totalBlocks, 264);
    assert.equal(kSmem.topKernels[0].threadsPerBlock, 256);
    assert.ok(kSmem.topKernels[0].runtimeOccupancy.occupancyPct <= 25,
      `96 KB dynamic smem on H100 with 256 threads must cap occupancy <= 25%, got ${kSmem.topKernels[0].runtimeOccupancy.occupancyPct}%`);
    assert.equal(kSmem.topKernels[0].launchGeometry.verdict, 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF');
    const smemDiag = diagnosePython({ kineto: kSmem });
    assert.equal(smemDiag.verdict, 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF');

    // B. Kineto: tiny grid [16, 1, 1] on 132-SM H100 -> GPU_TINY_GRID_UNDERUTILIZED
    const tinyTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/decode.py(88): decode_step', ts: 0, dur: 600, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 5, dur: 8, tid: 1, args: { correlation: 202 } },
        {
          ph: 'X', cat: 'kernel', name: 'void paged_decode_kv_kernel(half*)', ts: 15, dur: 560, tid: 7,
          args: { correlation: 202, grid: [16, 1, 1], block: [256, 1, 1], 'shared memory': 4096, 'registers per thread': 32 }
        }
      ]
    };
    const kTiny = parseKinetoTrace(tinyTrace, { gpuPreset: h100 });
    assert.equal(kTiny.topKernels[0].launchGeometry.verdict, 'GPU_TINY_GRID_UNDERUTILIZED');
    assert.ok(kTiny.topKernels[0].launchGeometry.activeSmPct < 15);
    assert.match(kTiny.topKernels[0].launchGeometry.action, /Split-K|FlashDecoding|Stream-K/);

    // C. Kineto & NCU: grid=[133, 1, 1] with 1 block/SM on 132-SM H100 -> GPU_WAVE_QUANTIZATION_TAIL
    const tailTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/gemm.py(19): run_gemm', ts: 0, dur: 800, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 5, dur: 8, tid: 1, args: { correlation: 303 } },
        {
          ph: 'X', cat: 'kernel', name: 'void custom_gemm_kernel(half*)', ts: 15, dur: 760, tid: 7,
          args: { correlation: 303, grid: [133, 1, 1], block: [256, 1, 1], 'shared memory': 8192, 'registers per thread': 255 }
        }
      ]
    };
    const kTail = parseKinetoTrace(tailTrace, { gpuPreset: h100 });
    assert.equal(kTail.topKernels[0].launchGeometry.activeBlocksPerSm, 1);
    assert.equal(kTail.topKernels[0].launchGeometry.waveCapacity, 132);
    assert.equal(kTail.topKernels[0].launchGeometry.numWaves, 2);
    assert.equal(kTail.topKernels[0].launchGeometry.tailBlocks, 1);
    assert.equal(kTail.topKernels[0].launchGeometry.verdict, 'GPU_WAVE_QUANTIZATION_TAIL');

    const ncuTailCsv = [
      '"ID","Kernel Name","Block Size","Grid Size","Metric Name","Metric Unit","Metric Value"',
      '"0","void custom_gemm_kernel(half*)","(256, 1, 1)","(133, 1, 1)","gpu__time_duration.sum","us","420.0"',
      '"0","void custom_gemm_kernel(half*)","(256, 1, 1)","(133, 1, 1)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","42.0"',
      '"0","void custom_gemm_kernel(half*)","(256, 1, 1)","(133, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","38.0"',
      '"0","void custom_gemm_kernel(half*)","(256, 1, 1)","(133, 1, 1)","launch__registers_per_thread","","255"',
      '"0","void custom_gemm_kernel(half*)","(256, 1, 1)","(133, 1, 1)","device__attribute_multiprocessor_count","","132"'
    ].join('\n');
    const ncuTail = parseNcuCsvDetailed(ncuTailCsv, { arch: 'sm_90' });
    assert.equal(ncuTail.schemaHealth.status, 'ok');
    assert.equal(ncuTail.kernels[0].totalBlocks, 133);
    assert.equal(ncuTail.kernels[0].launchGeometry.waveCapacity, 132);
    assert.equal(ncuTail.kernels[0].launchGeometry.verdict, 'GPU_WAVE_QUANTIZATION_TAIL');
    assert.equal(ncuTail.kernels[0].verdict, 'GPU_WAVE_QUANTIZATION_TAIL');
  });

  // 41. v0.6.0 Data-Dependent Warp Divergence & Global Atomic Contention (PTX + NCU)
  test('41. Data-dependent warp divergence & global atomic contention (PTX risk + NCU resolution)', () => {
    const ptxText = [
      '.version 8.0',
      '.target sm_86',
      '.address_size 64',
      '.visible .entry hist_divergent_kernel(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n) {',
      '  .reg .pred %p<4>;',
      '  .reg .b32 %r<8>;',
      '  .reg .f32 %f<4>;',
      '  .reg .b64 %rd<4>;',
      '  mov.u32 %r1, 0;',
      '$L_LOOP:',
      '  ld.global.f32 %f1, [%rd1];',
      '  setp.gt.f32 %p1, %f1, 0f00000000;',
      '  @%p1 bra $L_SKIP;',
      '  atom.global.add.f32 %f2, [%rd2], %f1;',
      '$L_SKIP:',
      '  add.s32 %r1, %r1, 1;',
      '  setp.lt.s32 %p2, %r1, %r2;',
      '  @%p2 bra $L_LOOP;',
      '  ret;',
      '}',
      '.visible .entry branchless_loop_kernel(.param .u64 p_in) {',
      '  .reg .pred %p<2>;',
      '  .reg .b32 %r<4>;',
      '  .reg .f32 %f<4>;',
      '  .reg .b64 %rd<2>;',
      '$L_CLEAN:',
      '  ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];',
      '  add.s32 %r1, %r1, 1;',
      '  setp.lt.s32 %p1, %r1, %r2;',
      '  @%p1 bra $L_CLEAN;',
      '  ret;',
      '}'
    ].join('\n');

    const ptxRes = analyzePtxText({ ptxText });
    const kDiv = ptxRes.kernels.find(k => k.kernelName === 'hist_divergent_kernel');
    const kClean = ptxRes.kernels.find(k => k.kernelName === 'branchless_loop_kernel');
    assert.equal(kDiv.syncControl.loopCondBranches, 1);
    assert.equal(kDiv.syncControl.globalAtomics, 1);
    assert.equal(kDiv.ptxRisk.dataDependentBranch, true);
    assert.equal(kDiv.ptxRisk.globalAtomicContention, true);
    assert.ok(kDiv.findings.some(f => /__shfl_down_sync/.test(f)));

    assert.equal(kClean.syncControl.loopCondBranches, 0);
    assert.equal(kClean.ptxRisk.dataDependentBranch, false);
    assert.equal(kClean.ptxRisk.globalAtomicContention, false);

    // NCU resolution: divergent kernel -> NCU_RUNTIME_WARP_DIVERGENCE; atomic hotspot -> NCU_GLOBAL_ATOMIC_CONTENTION
    const ncuCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","void hist_divergent_kernel(float*, float*, int)","gpu__time_duration.sum","us","220.0"',
      '"0","void hist_divergent_kernel(float*, float*, int)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"',
      '"0","void hist_divergent_kernel(float*, float*, int)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"',
      '"0","void hist_divergent_kernel(float*, float*, int)","smsp__thread_inst_executed_per_inst_executed.ratio","","14.2"',
      '"1","void scatter_atomic_kernel(float*, int*)","gpu__time_duration.sum","us","310.0"',
      '"1","void scatter_atomic_kernel(float*, int*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","22.0"',
      '"1","void scatter_atomic_kernel(float*, int*)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","35.0"',
      '"1","void scatter_atomic_kernel(float*, int*)","smsp__thread_inst_executed_per_inst_executed.ratio","","31.8"',
      '"1","void scatter_atomic_kernel(float*, int*)","lts__t_sectors_op_atom.sum","","64000"',
      '"1","void scatter_atomic_kernel(float*, int*)","smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio","","5.4"'
    ].join('\n');

    const ncuParsed = parseNcuCsvDetailed(ncuCsv);
    const nDiv = ncuParsed.kernels.find(k => k.shortName.includes('hist_divergent_kernel'));
    const nAtom = ncuParsed.kernels.find(k => k.shortName.includes('scatter_atomic_kernel'));
    assert.equal(nDiv.activeThreadsPerWarp, 14.2);
    assert.equal(nDiv.verdict, 'NCU_RUNTIME_WARP_DIVERGENCE');
    assert.equal(nAtom.atomicSectors, 64000);
    assert.equal(nAtom.verdict, 'NCU_GLOBAL_ATOMIC_CONTENTION');
  });

  // 42. v0.6.0 Compiler Dual-Loop Versioning ("Fake Vectorization" / Runtime Scalar Fallback)
  test('42. Compiler dual-loop versioning (cmpl $32 + %ymm/%xmm blocks -> SIMD_VERSIONED_SCALAR_FALLBACK_RISK)', () => {
    const srcText = [
      'void saxpy_aliased(float* y, const float* x, float a, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = a * x[i] + y[i];',
      '  }',
      '}',
      ''
    ].join('\n');
    const srcLines = srcText.split('\n');
    const fnMap = parseFunctions(srcText);
    const structsMap = new Map();
    const vecByLine = parseClangRemarks(
      'saxpy.cpp:2:3: remark: vectorized loop (vectorization width: 8, interleaved count: 2) [-Rpass=loop-vectorize]',
      'saxpy.cpp'
    );

    const versionedAsm = [
      '_Z13saxpy_aliasedPfPKffi:',
      '  .loc 1 2 3',
      '  cmpl $32, %edx',
      '  jl .LBB0_scalar',
      '  subq %rsi, %rdi',
      '  cmpq $32, %rdi',
      '  jb .LBB0_scalar',
      '.LBB0_vec:',
      '  .loc 1 3 5',
      '  vmovups (%rsi,%rax,4), %ymm1',
      '  vfmadd213ps (%rdi,%rax,4), %ymm0, %ymm1',
      '  vmovups %ymm1, (%rdi,%rax,4)',
      '  addq $8, %rax',
      '  jne .LBB0_vec',
      '  ret',
      '.LBB0_scalar:',
      '  .loc 1 3 5',
      '  vmovss (%rsi,%rax,4), %xmm1',
      '  vfmadd213ss (%rdi,%rax,4), %xmm0, %xmm1',
      '  vmovss %xmm1, (%rdi,%rax,4)',
      '  addq $1, %rax',
      '  jne .LBB0_scalar',
      '  .cfi_endproc'
    ].join('\n');

    const facts = extractFunctionFacts({
      fnName: 'saxpy_aliased',
      fnMap,
      structsMap,
      vecByLine,
      asmText: versionedAsm,
      srcPath: 'saxpy.cpp',
      srcLines,
      asmParser: parseUnixAsmForFunction,
      isaHint: 'x86_64'
    });
    assert.equal(facts.vectorized, true);
    assert.equal(facts.vecVersioning.versioned, true);
    assert.equal(facts.vecVersioning.minTripCount, 32);
    assert.equal(facts.vecVersioning.hasRuntimeGuard, true);

    const fnFactsMap = new Map([['saxpy_aliased', facts]]);
    // Underperforming runtime run (effectiveGBs ~ 4 GB/s < 25% of 50 GB/s peak) -> SIMD_VERSIONED_SCALAR_FALLBACK_RISK
    const slowRun = analyzeRun({
      run: {
        id: 'VersionedFallback',
        wallUs: 200.0,
        stages: [{
          id: 'saxpy_aliased',
          role: 'Compute - Saxpy',
          thread: 'Main',
          us: 195.0,
          bytesPerIter: 780000, // ~4.0 GB/s
          workItemsPerCall: 24
        }]
      },
      fnFactsMap,
      structsMap,
      peakBwGBs: 50
    });
    const slowStage = slowRun.stages[0];
    assert.equal(slowStage.diagnosis.verdict, 'SIMD_VERSIONED_SCALAR_FALLBACK_RISK');
    assert.match(slowStage.diagnosis.action, /MT_RESTRICT|__restrict/);
    assert.match(slowStage.diagnosis.action, /32/);

    // Fast runtime run (40 GB/s, workItems=65536 >= 32) -> must NOT false-trigger fallback risk
    const fastRun = analyzeRun({
      run: {
        id: 'VersionedFast',
        wallUs: 100.0,
        stages: [{
          id: 'saxpy_aliased',
          role: 'Compute - Saxpy',
          thread: 'Main',
          us: 98.0,
          bytesPerIter: 3920000, // 40 GB/s (80% of 50 GB/s)
          workItemsPerCall: 65536
        }]
      },
      fnFactsMap,
      structsMap,
      peakBwGBs: 50
    });
    assert.equal(fastRun.stages[0].diagnosis.verdict, 'MEMORY_BW_BOUND');
  });

  // 43. v0.6.0 Live `nvidia-smi` Hardware Roofline Calibration & Cache-Resident Working-Set Guard
  test('43. Live nvidia-smi hardware roofline calibration (H100 PCIe/clock/PCIe) & CACHE_RESIDENT_WORKING_SET guard', () => {
    const csv = 'NVIDIA H100 PCIe, 1200, 1755, 4, 5, 8, 16, SwPowerCap';
    const hw = parseNvidiaSmiCsv(csv);
    assert.ok(hw && hw.ok);
    assert.equal(hw.matchedPresetId, 'h100pcie');
    assert.equal(hw.calibratedPreset.vramGBs, 2000, 'H100 PCIe must auto-calibrate VRAM ceiling to 2000 GB/s (not 3350 SXM)');
    assert.equal(hw.calibratedPreset.numSms, 114);
    assert.equal(hw.calibratedPreset.l2CacheMB, 50);

    const expectedTensor = +(756 * (1200 / 1755)).toFixed(2);
    assert.ok(Math.abs(hw.calibratedPreset.tensorFp16Tflops - expectedTensor) <= 0.1,
      `Expected compute ceiling scaled by 1200/1755 (~${expectedTensor}), got ${hw.calibratedPreset.tensorFp16Tflops}`);
    assert.equal(hw.effectivePcieGBs, 12.5, 'Gen4 x8 PCIe link must calibrate to ~12.5 GB/s');
    assert.equal(hw.calibratedPreset.pcieGBs, 12.5);
    assert.ok(hw.hwWarnings.some(w => w.startsWith('HW_CLOCK_THROTTLED:')));
    assert.ok(hw.hwWarnings.some(w => w.startsWith('HW_PCIE_LINK_DEGRADED:')));

    // Also verify probeLiveGpuEnvironment respects injected CSV without spawning subprocess
    const probed = probeLiveGpuEnvironment({ nvidiaSmiCsv: csv });
    assert.equal(probed.calibratedPreset.vramGBs, 2000);

    // Cache-resident working-set guard on TARGET_MET (512 KB << 50% of 16 MB LLC / 50 MB H100 L2)
    const smallPlan = buildAgentPlan({
      mode: 'runtime',
      gpuPreset: hw.calibratedPreset,
      hostFindings: [],
      runs: [{
        id: 'SmokeSmall',
        wallUs: 20,
        stages: [{
          id: 'fast_kernel',
          role: 'Compute - Small',
          thread: 'T1',
          us: 19,
          pctOfCompute: 95,
          bytesPerIter: 512 * 1024, // 512 KB
          memoryDomain: 'device-vram',
          facts: { found: true, vectorized: true },
          diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false }
        }],
        priorities: [],
        wastedEffortWarnings: []
      }]
    });
    assert.equal(smallPlan.status, 'NO_ACTIONABLE_FINDINGS');
    assert.ok(smallPlan.scaleWarning && smallPlan.scaleWarning.startsWith('CACHE_RESIDENT_WORKING_SET:'),
      `512 KB smoke working set must attach CACHE_RESIDENT_WORKING_SET on NO_ACTIONABLE_FINDINGS; got: ${smallPlan.scaleWarning}`);

    // Large production working set (64 MB > 50% of 50 MB H100 L2) must NOT emit CACHE_RESIDENT_WORKING_SET
    const largePlan = buildAgentPlan({
      mode: 'runtime',
      gpuPreset: hw.calibratedPreset,
      hostFindings: [],
      runs: [{
        id: 'ProdLarge',
        wallUs: 120,
        stages: [{
          id: 'fast_kernel',
          role: 'Compute - Large',
          thread: 'T1',
          us: 118,
          pctOfCompute: 98,
          bytesPerIter: 64 * 1024 * 1024, // 64 MB
          memoryDomain: 'device-vram',
          facts: { found: true, vectorized: true },
          diagnosis: { verdict: 'COMPUTE_BOUND', severity: 'low', wastedEffort: false }
        }],
        priorities: [],
        wastedEffortWarnings: []
      }]
    });
    assert.equal(largePlan.status, 'NO_ACTIONABLE_FINDINGS');
    assert.equal(largePlan.scaleWarning, undefined);
  });

  // 44. v0.6.1 micro-fixes: 1-wave non-tail guard, run.workItems forwarding, NCU totalSmemBytes, H100 NVL distinction
  test('44. v0.6.1 micro-fixes (numWaves>=2 guard, run.workItems forwarding, NCU totalSmemBytes, H100 NVL)', () => {
    const h100 = resolveGpuPreset('h100');

    // A. grid=[264,1,1] on 132-SM H100 with 8 blocks/SM (waveCapacity=1056) is a single wave (numWaves=1): MUST NOT emit GPU_WAVE_QUANTIZATION_TAIL
    const oneWaveTrace = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/repo/step.py(12): run_step', ts: 0, dur: 500, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 5, dur: 8, tid: 1, args: { correlation: 404 } },
        {
          ph: 'X', cat: 'kernel', name: 'void healthy_one_wave_kernel(float*)', ts: 15, dur: 470, tid: 7,
          args: { correlation: 404, grid: [264, 1, 1], block: [256, 1, 1], 'shared memory': 4096, 'registers per thread': 32 }
        }
      ]
    };
    const kOneWave = parseKinetoTrace(oneWaveTrace, { gpuPreset: h100 });
    assert.equal(kOneWave.topKernels[0].launchGeometry.numWaves, 1);
    assert.equal(kOneWave.topKernels[0].launchGeometry.verdict, null,
      `Single-wave launch (264 blocks <= waveCapacity=1056) must NOT trigger GPU_WAVE_QUANTIZATION_TAIL; got ${kOneWave.topKernels[0].launchGeometry.verdict}`);

    // B. run.workItems forwarding into classifyStage -> triggers SIMD_VERSIONED_SCALAR_FALLBACK_RISK when run.workItems < minTripCount
    const verFacts = {
      fnName: 'saxpy_small',
      found: true,
      isa: 'x86_64',
      simdLabel: 'AVX2',
      lines: [1, 5],
      vectorized: true,
      lanes: 8,
      maxLanes: 8,
      vecRemark: { tag: 'Rpass:vec(w8)', vectorized: true },
      vecVersioning: { versioned: true, minTripCount: 32, hasRuntimeGuard: true },
      mem: { memUtilPct: 100, strideBytes: 4, strideElems: 1 },
      asm: { found: true, ymms: 4, xmms: 4, mtxLocks: 0, xchgLocks: 0, gathers: 0, divs: 0, spills: 0 }
    };
    const smallRun = analyzeRun({
      run: {
        id: 'RunWorkItemsFallback',
        wallUs: 50.0,
        workItems: 16, // < minTripCount (32), stage.workItemsPerCall omitted
        stages: [{
          id: 'saxpy_small',
          role: 'Compute - Small',
          thread: 'Main',
          us: 48.0,
          bytesPerIter: 2000000 // ~41.7 GB/s (high BW so ONLY run.workItems < 32 can trigger!)
        }]
      },
      fnFactsMap: new Map([['saxpy_small', verFacts]]),
      structsMap: new Map(),
      peakBwGBs: 50
    });
    assert.equal(smallRun.stages[0].diagnosis.verdict, 'SIMD_VERSIONED_SCALAR_FALLBACK_RISK',
      'analyzeRun must forward run.workItems to classifyStage for belowMinTrip detection');

    // C. NCU combined `launch__shared_mem_per_block` (without separate dynamic metric) forwards totalSmemBytes to evaluateLaunchGeometry
    const ncuAllocSmemCsv = [
      '"ID","Kernel Name","Block Size","Grid Size","Metric Name","Metric Unit","Metric Value"',
      '"0","void smem_alloc_kernel(half*)","(256, 1, 1)","(264, 1, 1)","gpu__time_duration.sum","us","310.0"',
      '"0","void smem_alloc_kernel(half*)","(256, 1, 1)","(264, 1, 1)","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"',
      '"0","void smem_alloc_kernel(half*)","(256, 1, 1)","(264, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","34.0"',
      '"0","void smem_alloc_kernel(half*)","(256, 1, 1)","(264, 1, 1)","launch__registers_per_thread","","32"',
      '"0","void smem_alloc_kernel(half*)","(256, 1, 1)","(264, 1, 1)","launch__shared_mem_per_block","Kbyte","96"'
    ].join('\n');
    const ncuSmem = parseNcuCsvDetailed(ncuAllocSmemCsv, { gpuPreset: h100 });
    assert.equal(ncuSmem.kernels[0].verdict, 'GPU_DYNAMIC_SMEM_OCCUPANCY_CLIFF');
    assert.equal(ncuSmem.kernels[0].launchGeometry.dynamicSmemBytes, 98304);

    // D. H100 NVL (~3900 GB/s) stays distinct from H100 PCIe (2000 GB/s)
    const nvl = parseNvidiaSmiCsv('NVIDIA H100 NVL, 1785, 1785, 5, 5, 16, 16, None');
    assert.equal(nvl.matchedPresetId, 'h100nvl');
    assert.equal(nvl.calibratedPreset.vramGBs, 3900);
    assert.equal(nvl.calibratedPreset.numSms, 132);
    const pcie = parseNvidiaSmiCsv('NVIDIA H100 PCIe, 1755, 1755, 5, 5, 16, 16, None');
    assert.equal(pcie.matchedPresetId, 'h100pcie');
    assert.equal(pcie.calibratedPreset.vramGBs, 2000);
  });

  // 45. v0.7.0 Compute-Spine Isolation, Frame-Retention Copy Protection & Observability-Sink Gating
  test('45. v0.7.0 compute-spine isolation, retention-copy protection, unguarded obs sync & --include-sinks', () => {
    // A. Python: self.frames.append(frame.clone()) protected vs real redundant .contiguous().clone() on return spine
    const pyDir = path.join(TMP_BUILD, 'v07_py');
    fs.mkdirSync(pyDir, { recursive: true });
    const pyFile = path.join(pyDir, 'pipeline.py');
    fs.writeFileSync(pyFile, [
      'import logging',
      'import torch',
      'logger = logging.getLogger(__name__)',
      '',
      'class InferenceRunner:',
      '    def __init__(self):',
      '        self.frames = []',
      '',
      '    def step(self, batch, step_idx, debug=False):',
      '        out = None',
      '        for frame in batch:',
      '            # Retention snapshot copy: frame stays live on compute-spine -> MUST NOT emit CHAIN_REDUNDANT_COPY',
      '            self.frames.append(frame.clone())',
      '            # Guarded debug sync: suppressed by default',
      '            if debug and step_idx % 60 == 0:',
      '                logger.debug(f"dbg={frame.mean().item()}")',
      '            # Unguarded observability sync -> PY_UNGUARDED_OBSERVABILITY_SYNC',
      '            logger.debug(f"max={frame.max().item()}")',
      '            # Real redundant copy on compute-spine -> MUST still be caught',
      '            y = frame.contiguous().clone()',
      '            out = y',
      '        return out',
      ''
    ].join('\n'), 'utf8');

    const pyRes = runAnalysis({
      sourcePath: pyFile,
      staticOnly: true,
      lutPaths: [TPL_TORCH]
    });
    assert.ok(pyRes.report.summary.suppressedSinksCount >= 1,
      `Expected guarded debug / retention copies suppressed, got suppressedSinksCount=${pyRes.report.summary.suppressedSinksCount}`);
    // Retention snapshot `self.frames.append(frame.clone())` (line 13) must NOT emit CHAIN_REDUNDANT_COPY or static copy deletion
    const retChains = (pyRes.report.opChains || []).filter(c => c.startLine === 13 || c.endLine === 13);
    assert.equal(retChains.length, 0,
      `Retention snapshot self.frames.append(frame.clone()) must NOT trigger CHAIN_REDUNDANT_COPY; got ${JSON.stringify(retChains)}`);
    // Real redundant `.contiguous().clone()` on compute-spine (line 20) MUST still be caught
    const spineChain = (pyRes.report.opChains || []).find(c => c.pattern === 'CHAIN_REDUNDANT_COPY' && c.startLine === 20);
    assert.ok(spineChain,
      `Real redundant .contiguous().clone() on compute-spine must still be caught; opChains=${JSON.stringify(pyRes.report.opChains)}`);
    // Unguarded `logger.debug(f"max={frame.max().item()}")` (line 18) -> PY_UNGUARDED_OBSERVABILITY_SYNC
    const obsSync = pyRes.report.priorities.find(p => p.verdict === 'PY_UNGUARDED_OBSERVABILITY_SYNC' && p.line === 18);
    assert.ok(obsSync,
      `Unguarded logger.debug(frame.max().item()) must emit PY_UNGUARDED_OBSERVABILITY_SYNC; priorities=${JSON.stringify(pyRes.report.priorities)}`);
    // Guarded `if debug and step_idx % 60 == 0:` (line 16) must be hidden by default
    assert.equal(pyRes.report.priorities.some(p => p.line === 16), false);

    // B. C++ / CUDA host scanner: frames.reserve(n) + push_back -> 0 heap-churn FP;
    //    #ifndef NDEBUG and `if (dump && step % 60 == 0)` cudaMemcpy -> 0 default findings, visible with includeSinks: true;
    //    unguarded D2H feeding printf -> UNGUARDED_OBSERVABILITY_SYNC
    const cppSrc = [
      '#include <vector>',
      '#include <cstdio>',
      'struct Frame { float v; };',
      'void step_loop(float* d_out, float* h_dbg, int n, bool dump) {',
      '  std::vector<Frame> frames;',
      '  frames.reserve(n);',
      '  for (int step = 0; step < n; ++step) {',
      '    frames.push_back(Frame{1.0f});',
      '#ifndef NDEBUG',
      '    cudaMemcpy(h_dbg, d_out, 64, cudaMemcpyDeviceToHost);',
      '#endif',
      '    if (dump && step % 60 == 0) {',
      '      cudaMemcpy(h_dbg, d_out, 64, cudaMemcpyDeviceToHost);',
      '    }',
      '  }',
      '}',
      ''
    ].join('\n');

    const defaultHost = scanHostCudaSource({ sourceText: cppSrc, filePath: 'guarded.cu' });
    assert.equal(defaultHost.length, 0,
      `frames.reserve+push_back + #ifndef NDEBUG + periodic dump cudaMemcpy must yield 0 default findings; got ${JSON.stringify(defaultHost)}`);
    assert.equal(defaultHost.suppressedSinksCount, 2,
      `Expected 2 suppressed observability-guarded sinks, got ${defaultHost.suppressedSinksCount}`);

    const withSinks = scanHostCudaSource({ sourceText: cppSrc, filePath: 'guarded.cu', includeSinks: true });
    assert.equal(withSinks.length, 2,
      `includeSinks: true must expose both guarded cudaMemcpy sinks; got ${withSinks.length}`);
    assert.ok(withSinks.every(f => f.pathRole === 'observability-guarded'));

    // Unguarded D2H feeding printf -> UNGUARDED_OBSERVABILITY_SYNC
    const unguardedObsCpp = [
      'void step_log(float* d_out, float* h_val, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    cudaMemcpy(h_val, d_out, sizeof(float), cudaMemcpyDeviceToHost);',
      '    printf("v=%f\\n", *h_val);',
      '  }',
      '}',
      ''
    ].join('\n');
    const obsHost = scanHostCudaSource({ sourceText: unguardedObsCpp, filePath: 'obs.cu' });
    assert.equal(obsHost.length, 1);
    assert.equal(obsHost[0].verdict, 'UNGUARDED_OBSERVABILITY_SYNC');
    assert.equal(obsHost[0].pathRole, 'observability-unguarded');

    // Retention D2H buffer copy -> state-retention, never recommends deleting the copy
    const retD2hCpp = [
      'void step_archive(float* d_out, float* saved_frames, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    cudaMemcpy(saved_frames, d_out, 4096, cudaMemcpyDeviceToHost);',
      '  }',
      '}',
      ''
    ].join('\n');
    const retHost = scanHostCudaSource({ sourceText: retD2hCpp, filePath: 'ret.cu' });
    assert.equal(retHost.length, 1);
    assert.equal(retHost[0].pathRole, 'state-retention');
    assert.match(retHost[0].action, /Preserve the retention snapshot copy|cudaMemcpyAsync/);
  });

  // 46. v0.7.1 micro-hardening: retention ping-pong exemption, nested `if (err) return` in hot outer if,
  //     snake_case `cfg.debug_dump`, static opChain -> agentPlan, guarded sinks in check gate, GCC 13 __restrict tail
  test('46. v0.7.1 micro-hardening (retention ping-pong, nested err-exit, snake_case flag, opChain plan, GCC13 __restrict tail)', () => {
    // A. Retention `.cpu().clone()` after H2D must NOT emit CHAIN_DOMAIN_PINGPONG, while compute-spine opChain feeds agentPlan
    const pyDir = path.join(TMP_BUILD, 'v071_py');
    fs.mkdirSync(pyDir, { recursive: true });
    const pyFile = path.join(pyDir, 'ret_pingpong.py');
    fs.writeFileSync(pyFile, [
      'import torch',
      'def step_with_retention(x, w, slot):',
      '    local_ring = [None] * 8',
      '    g = x.to("cuda", non_blocking=True)',
      '    out = g @ w',
      '    local_ring[slot] = out.cpu().clone()',
      '    return out',
      ''
    ].join('\n'), 'utf8');
    const pyRet = runAnalysis({ sourcePath: pyFile, staticOnly: true, lutPaths: [TPL_TORCH] });
    const pingPongs = (pyRet.report.opChains || []).filter(c => c.pattern === 'CHAIN_DOMAIN_PINGPONG');
    assert.equal(pingPongs.length, 0,
      `Retention snapshot local_ring[slot] = out.cpu().clone() must NOT emit CHAIN_DOMAIN_PINGPONG; got ${JSON.stringify(pingPongs)}`);

    // Static opChain with empty priorities still populates agentPlan.primaryTarget
    const chainPlan = buildAgentPlan({
      mode: 'python',
      sourceFile: 'chain_only.py',
      priorities: [],
      opChains: [{
        pattern: 'CHAIN_REDUNDANT_COPY',
        func: 'step',
        target: 'chain_only.py:10-11 (step)',
        startLine: 10,
        endLine: 11,
        dataflowRole: 'compute-spine',
        staticSafety: 'PASS_LOCAL_ONLY',
        action: 'Collapse redundant copies.'
      }]
    });
    assert.equal(chainPlan.status, 'ACTION_REQUIRED');
    assert.equal(chainPlan.primaryTarget.verdict, 'CHAIN_REDUNDANT_COPY');

    // B. Hot outer `if (batch_size > 1)` ending with nested `if (err) return;` must NOT suppress `cudaMalloc`,
    //    while snake_case `if (cfg.debug_dump)` MUST be guarded (and ignored by `evaluateCheckGate` even with `includeSinks: true`)
    const nestedSrc = [
      'void step_nested(float** d_buf, float* h_dbg, int batch_size, bool err, const Cfg& cfg) {',
      '  if (batch_size > 1) {',
      '    cudaMalloc(d_buf, batch_size * 4);',
      '    if (err) return;',
      '  }',
      '  if (cfg.debug_dump) {',
      '    cudaMemcpy(h_dbg, *d_buf, 64, cudaMemcpyDeviceToHost);',
      '  }',
      '}',
      ''
    ].join('\n');
    const defNested = scanHostCudaSource({ sourceText: nestedSrc, filePath: 'nested.cu' });
    assert.equal(defNested.length, 1,
      `Outer hot if ending with nested if(err) return must STILL report cudaMalloc, while cfg.debug_dump is suppressed; got ${JSON.stringify(defNested)}`);
    assert.equal(defNested[0].verdict, 'HOT_DEVICE_ALLOC_SYNC');
    assert.equal(defNested.suppressedSinksCount, 1);

    // Check gate must ignore observability-guarded findings even when includeSinks: true
    const cleanGuardedDir = path.join(TMP_BUILD, 'v071_check_sinks');
    fs.mkdirSync(cleanGuardedDir, { recursive: true });
    fs.writeFileSync(path.join(cleanGuardedDir, 'guarded_only.cu'), [
      'void forward(float* d, float* h, const Cfg& cfg) {',
      '  if (cfg.debug_dump) {',
      '    cudaMemcpy(h, d, 64, cudaMemcpyDeviceToHost);',
      '  }',
      '}',
      ''
    ].join('\n'), 'utf8');
    const chk = runCheck({ sourcePath: cleanGuardedDir, staticOnly: true, includeSinks: true });
    assert.equal(chk.exitCode, 0,
      `evaluateCheckGate must ignore observability-guarded sinks even with includeSinks: true; got exit ${chk.exitCode}: ${JSON.stringify(chk.reasons)}`);

    // C. GCC 13 `-O3` `__restrict` AoS loop with scalar tail epilogue must classify as MEMORY_BW_BOUND (not SIMD_VERSIONED_SCALAR_FALLBACK_RISK)
    const gccAosRun = analyzeRun({
      run: {
        id: 'Gcc13AosRestrict',
        wallUs: 100.0,
        workItems: 131072,
        stages: [{
          id: 'delta_aos_walk',
          role: 'Stage2 · AoSWalk',
          thread: 'T1',
          us: 95.0,
          bytesPerIter: 400000 // ~4.2 GB/s (<25% of 50 GB/s peak on VM)
        }]
      },
      fnFactsMap: new Map([['delta_aos_walk', {
        fnName: 'delta_aos_walk',
        found: true,
        isa: 'x86_64',
        simdLabel: 'AVX2',
        hasRestrict: true,
        lines: [42, 47],
        vectorized: true,
        lanes: 8,
        maxLanes: 8,
        vecRemark: { tag: 'opt-vec(w8)', vectorized: true },
        vecVersioning: { versioned: true, minTripCount: 16, hasRuntimeGuard: true },
        mem: { memUtilPct: 13, strideBytes: 32, strideElems: 8, aosStruct: 'HeavyVoxel' },
        asm: { found: true, ymms: 4, xmms: 4, mtxLocks: 0, xchgLocks: 0, gathers: 0, divs: 0, spills: 0 }
      }]]),
      structsMap: new Map(),
      peakBwGBs: 50
    });
    assert.equal(gccAosRun.stages[0].diagnosis.verdict, 'MEMORY_BW_BOUND');
  });

  // 47. Core Zero-Hardcoding Guard: py_ast_scan.py, host-cuda-scan.mjs & python-chain.mjs contain ZERO third-party library names
  test('47. Core zero-hardcoding guard (no wandb/spdlog/torch/numpy/pandas in core scanners) & LUT observability_sink', () => {
    const thirdPartyRe = /\b(?:wandb|spdlog|torch|numpy|pandas)\b/i;
    const coreFiles = [
      path.join(ROOT, 'src', 'adapters', 'python', 'py_ast_scan.py'),
      path.join(ROOT, 'src', 'analyzer', 'host-cuda-scan.mjs'),
      path.join(ROOT, 'src', 'analyzer', 'python-chain.mjs')
    ];
    for (const fp of coreFiles) {
      const content = fs.readFileSync(fp, 'utf8');
      const m = content.match(thirdPartyRe);
      assert.equal(m, null, `Core file ${path.basename(fp)} must contain ZERO third-party library identifiers, found: ${m?.[0]}`);
    }

    // Verify LUT-driven `effect: "observability_sink"` (`torch.cuda.nvtx.*`) is suppressed by default and visible under `--include-sinks`
    const nvtxDir = path.join(TMP_BUILD, 'v072_nvtx');
    fs.mkdirSync(nvtxDir, { recursive: true });
    const nvtxPy = path.join(nvtxDir, 'nvtx_test.py');
    fs.writeFileSync(nvtxPy, [
      'import torch',
      'def step_annotated(x):',
      '    torch.cuda.nvtx.range_push("fwd")',
      '    y = x + 1',
      '    torch.cuda.nvtx.range_pop()',
      '    return y',
      ''
    ].join('\n'), 'utf8');
    const defRes = runAnalysis({ sourcePath: nvtxPy, staticOnly: true, lutPaths: [TPL_TORCH] });
    assert.equal(defRes.report.priorities.some(p => p.ruleId === 'torch.nvtx.range_sink'), false,
      'LUT observability_sink rule must be suppressed by default');
    assert.ok(defRes.report.summary.suppressedSinksCount >= 1);

    const incRes = runAnalysis({ sourcePath: nvtxPy, staticOnly: true, lutPaths: [TPL_TORCH], includeSinks: true });
    assert.ok(incRes.report.priorities.some(p => p.ruleId === 'torch.nvtx.range_sink'),
      'includeSinks: true must expose LUT observability_sink rules');
  });

  // 48. v0.8.0 Name-Agnostic Static Loop-Buffer Reuse & Slot-Clobber Safety (Cases 1, 2, 3 + Negative Tests)
  test('48. v0.8.0 static loop-buffer reuse & slot-clobber gate (Cases 1/2/3 + ring/copy negative tests)', () => {
    const py = resolvePythonInterpreter();
    if (!py) return;
    const dir = path.join(TMP_BUILD, 'v080_static_clobber');
    fs.mkdirSync(dir, { recursive: true });

    // Case 1: direct in-loop mutation + uncopied escape -> BLOCK_LOOP_SLOT_CLOBBER
    const case1Py = path.join(dir, 'case1_direct.py');
    fs.writeFileSync(case1Py, [
      'def run_direct(scenes):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in scenes:',
      '        buf[:] = s',
      '        frames.append(buf)',
      '    return frames',
      ''
    ].join('\n'), 'utf8');
    const r1 = runAnalysis({ sourcePath: case1Py, staticOnly: true });
    const c1 = r1.report.opChains.find(c => c.staticSafety === 'BLOCK_LOOP_SLOT_CLOBBER');
    assert.ok(c1, `Case 1 must emit BLOCK_LOOP_SLOT_CLOBBER; got ${JSON.stringify(r1.report.opChains)}`);
    assert.equal(c1.pattern, 'LOOP_SLOT_CLOBBER');
    assert.equal(c1.varName, 'buf');

    // Case 2: intra-module interprocedural summary with arbitrary parameter name `banana` -> BLOCK_LOOP_SLOT_CLOBBER
    const case2Py = path.join(dir, 'case2_interproc.py');
    fs.writeFileSync(case2Py, [
      'def fill(src, banana):',
      '    banana[:] = src',
      '    return banana',
      '',
      'def run_helper(scenes):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in scenes:',
      '        res = fill(s, banana=buf)',
      '        frames.append(res)',
      '    return frames',
      ''
    ].join('\n'), 'utf8');
    const r2 = runAnalysis({ sourcePath: case2Py, staticOnly: true });
    const c2 = r2.report.opChains.find(c => c.staticSafety === 'BLOCK_LOOP_SLOT_CLOBBER' && c.func === 'run_helper');
    assert.ok(c2, `Case 2 must emit BLOCK_LOOP_SLOT_CLOBBER without kwarg name hardcoding; got ${JSON.stringify(r2.report.opChains)}`);
    assert.equal(c2.callee, 'fill');
    assert.equal(c2.argIndex, 1);

    // Case 3: opaque external call passing non-indexed pre-loop var -> WARN_OPAQUE_LOOP_BUFFER_REUSE
    const case3Py = path.join(dir, 'case3_opaque.py');
    fs.writeFileSync(case3Py, [
      'from ext_renderer import ext_render',
      'def run_opaque(scenes):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for scene in scenes:',
      '        res = ext_render(scene, target_slot=buf)',
      '        frames.append(res)',
      '    return frames',
      ''
    ].join('\n'), 'utf8');
    const r3 = runAnalysis({ sourcePath: case3Py, staticOnly: true });
    const c3 = r3.report.opChains.find(c => c.staticSafety === 'WARN_OPAQUE_LOOP_BUFFER_REUSE');
    assert.ok(c3, `Case 3 must emit WARN_OPAQUE_LOOP_BUFFER_REUSE; got ${JSON.stringify(r3.report.opChains)}`);
    assert.equal(c3.opaqueLoopArgReuse.varName, 'buf');
    assert.equal(c3.opaqueLoopArgReuse.kwName, 'target_slot');

    // Negative tests: ring-indexed `bufs[i % 2]` AND snapshot copy `frames.append(buf.copy())` must NOT false-positive
    const negPy = path.join(dir, 'neg_safe.py');
    fs.writeFileSync(negPy, [
      'from ext_renderer import ext_render',
      'def run_ring_and_copy(scenes):',
      '    bufs = [bytearray(64), bytearray(64)]',
      '    single = bytearray(64)',
      '    ring_frames = []',
      '    copied_frames = []',
      '    for i, scene in enumerate(scenes):',
      '        res = ext_render(scene, target_slot=bufs[i % 2])',
      '        ring_frames.append(res)',
      '        single[:] = scene',
      '        copied_frames.append(single.copy())',
      '    return ring_frames, copied_frames',
      ''
    ].join('\n'), 'utf8');
    const rNeg = runAnalysis({ sourcePath: negPy, staticOnly: true });
    const negClob = rNeg.report.opChains.filter(c =>
      c.staticSafety === 'BLOCK_LOOP_SLOT_CLOBBER' || c.staticSafety === 'WARN_OPAQUE_LOOP_BUFFER_REUSE'
    );
    assert.equal(negClob.length, 0, `Ring-indexed buf[i % 2] and buf.copy() must NOT false-positive; got ${JSON.stringify(negClob)}`);
  });

  // 49. v0.8.0 Zero-Probe Runtime Pointer-Alias (`ret_ptr == arg_ptr`) & Slot-Clobber Sniffer
  test('49. v0.8.0 zero-probe --profile-cpu ret_ptr==arg_ptr & RUNTIME_LOOP_SLOT_CLOBBER (clobber vs copy vs double-buffer)', () => {
    const py = resolvePythonInterpreter();
    if (!py) return;
    const dir = path.join(TMP_BUILD, 'v080_runtime_clobber');
    fs.mkdirSync(dir, { recursive: true });

    // A. Clobbering script with arbitrary kwarg name `slot_xyz`
    const clobberPy = path.join(dir, 'runtime_clobber.py');
    fs.writeFileSync(clobberPy, [
      'def render(scene, slot_xyz=None):',
      '    slot_xyz[0] = scene & 0xFF',
      '    return slot_xyz',
      '',
      'def run_clobber():',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in range(4):',
      '        frames.append(render(s, slot_xyz=buf))',
      '    return frames',
      '',
      'if __name__ == "__main__":',
      '    _ = run_clobber()',
      ''
    ].join('\n'), 'utf8');

    const resClob = runAnalysis({ sourcePath: clobberPy, profileCpu: true });
    assert.ok(
      resClob.report.returnAliases.some(ra => ra.callee === 'render' && ra.matchedArgPosition === 1 && ra.isInPlaceAlias),
      `Must detect ret_ptr == arg_ptr on arbitrary kwarg slot_xyz (pos 1); got ${JSON.stringify(resClob.report.returnAliases)}`
    );
    assert.ok(
      resClob.report.runtimeSlotClobbers.length >= 1,
      `Must detect cross-iteration physical address collision; got ${JSON.stringify(resClob.report.runtimeSlotClobbers)}`
    );
    assert.equal(resClob.report.verdict, 'RUNTIME_LOOP_SLOT_CLOBBER',
      `Must promote to hard RUNTIME_LOOP_SLOT_CLOBBER verdict; got ${resClob.report.verdict}`);
    const clobPrio = resClob.report.priorities.find(p => p.verdict === 'RUNTIME_LOOP_SLOT_CLOBBER');
    assert.equal(clobPrio.safetyBlock, 'BLOCK');
    assert.equal(clobPrio.severity, 'high');
    assert.ok(
      resClob.report.lineagePaths.some(lp => lp.hops.some(h => h.hopKind === 'direct_write' && h.returnsArgAlias)),
      `Runtime-confirmed ret_ptr == arg_ptr must auto-tag direct_write + returnsArgAlias without LUT; got ${JSON.stringify(resClob.report.lineagePaths)}`
    );

    // B. Clean copy script (copying snapshot before retaining -> 0 slot clobbers)
    const copyPy = path.join(dir, 'runtime_copy_clean.py');
    fs.writeFileSync(copyPy, [
      'def render(scene, slot_xyz=None):',
      '    slot_xyz[0] = scene & 0xFF',
      '    return slot_xyz',
      '',
      'def run_clean_copy():',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in range(4):',
      '        frames.append(render(s, slot_xyz=buf).copy())',
      '    return frames',
      '',
      'if __name__ == "__main__":',
      '    _ = run_clean_copy()',
      ''
    ].join('\n'), 'utf8');
    const resCopy = runAnalysis({ sourcePath: copyPy, profileCpu: true });
    assert.ok(resCopy.report.returnAliases.some(ra => ra.callee === 'render' && ra.isInPlaceAlias));
    assert.equal(resCopy.report.runtimeSlotClobbers.length, 0,
      `Copying before append must have 0 runtime slot clobbers; got ${JSON.stringify(resCopy.report.runtimeSlotClobbers)}`);
    assert.notEqual(resCopy.report.verdict, 'RUNTIME_LOOP_SLOT_CLOBBER');

    // C. Clean double-buffered ring script (`bufs[i % 2]` into 2-slot ring -> 0 slot clobbers)
    const dblPy = path.join(dir, 'runtime_double_buf.py');
    fs.writeFileSync(dblPy, [
      'def render(scene, slot_xyz=None):',
      '    slot_xyz[0] = scene & 0xFF',
      '    return slot_xyz',
      '',
      'def run_double_buf():',
      '    bufs = [bytearray(64), bytearray(64)]',
      '    ring = [None, None]',
      '    for i in range(4):',
      '        ring[i % 2] = render(i, slot_xyz=bufs[i % 2])',
      '    return ring',
      '',
      'if __name__ == "__main__":',
      '    _ = run_double_buf()',
      ''
    ].join('\n'), 'utf8');
    const resDbl = runAnalysis({ sourcePath: dblPy, profileCpu: true });
    assert.equal(resDbl.report.runtimeSlotClobbers.length, 0,
      `Double-buffered 2-slot ring must have 0 runtime slot clobbers; got ${JSON.stringify(resDbl.report.runtimeSlotClobbers)}`);
    assert.notEqual(resDbl.report.verdict, 'RUNTIME_LOOP_SLOT_CLOBBER');
  });

  // 50. v0.8.0 Closed 5-Hop Typed Memory Lineage + Strict Zero-Hardcoding & Zero-Kwarg-Whitelist Guard
  test('50. v0.8.0 typed 5-hop lineage (same-channel path separation, 4-hop chain, MD/HTML) & 0-hardcoding/0-kwarg guard', () => {
    const py = resolvePythonInterpreter();
    if (!py) return;
    const dir = path.join(TMP_BUILD, 'v080_lineage');
    fs.mkdirSync(dir, { recursive: true });

    const lutPath = path.join(dir, 'pipeline.lut.json');
    fs.writeFileSync(lutPath, JSON.stringify({
      schema: 'mousetrap-lut/1',
      name: 'typed-lineage-test',
      rules: [
        {
          id: 'chan.publish.direct',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'shared-mem',
          hopKind: 'direct_write',
          channelRole: 'send',
          pathLabel: 'direct-slot-overload',
          allowIfNoImports: true,
          match: { nodeType: 'call', attrIn: ['publish'], minArgCount: 2 },
          explanation: 'Direct write into pre-allocated shared-memory slot.',
          fixPattern: 'Keep direct-write overload.'
        },
        {
          id: 'chan.publish.copy',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'shared-mem',
          effect: 'alloc_copy',
          hopKind: 'alloc_copy',
          channelRole: 'send',
          pathLabel: 'copy-bytes-overload',
          allowIfNoImports: true,
          match: { nodeType: 'call', attrIn: ['publish'], maxArgCount: 1 },
          explanation: 'Copy-serializes payload bytes before writing into shared-memory slot.',
          fixPattern: 'Switch to 2-arg direct_write overload.'
        },
        {
          id: 'pipe.encode_copy',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'host',
          effect: 'alloc_copy',
          hopKind: 'alloc_copy',
          allowIfNoImports: true,
          match: { nodeType: 'call', rawCalleeIn: ['encode_copy'] },
          explanation: 'Materializes an avoidable payload copy on compute spine.',
          fixPattern: 'Serialize directly into destination slot.'
        },
        {
          id: 'pipe.ipc_share',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'ipc',
          hopKind: 'handle_share',
          allowIfNoImports: true,
          match: { nodeType: 'call', rawCalleeIn: ['ipc_share'] },
          explanation: 'Zero-copy IPC handle share.',
          fixPattern: 'Zero-copy handoff (clean).'
        },
        {
          id: 'pipe.wrap_view',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'view',
          hopKind: 'zero_copy_view',
          allowIfNoImports: true,
          match: { nodeType: 'call', rawCalleeIn: ['wrap_view'] },
          explanation: 'Metadata-only zero-copy view.',
          fixPattern: 'Zero-copy view (clean).'
        },
        {
          id: 'pipe.overlay_copy',
          trait: 'HIDDEN_COPY_LAYOUT',
          domain: 'ui',
          effect: 'alloc_copy',
          hopKind: 'sink_copy',
          allowIfNoImports: true,
          match: { nodeType: 'call', rawCalleeIn: ['overlay_copy'] },
          explanation: 'Intentional UI overlay snapshot copy.',
          fixPattern: 'Protected sink copy (do NOT remove).'
        }
      ]
    }, null, 2), 'utf8');

    // (a) Two paths on the SAME channel (`shm_bus`): direct_write vs alloc_copy must stay distinct
    const sameChanPy = path.join(dir, 'same_channel.py');
    fs.writeFileSync(sameChanPy, [
      'def send_both(shm_bus, msg, slot):',
      '    shm_bus.publish(msg, slot)',
      '    shm_bus.publish(msg)',
      ''
    ].join('\n'), 'utf8');
    const scRes = runAnalysis({ sourcePath: sameChanPy, staticOnly: true, lutPaths: [lutPath] });
    const scPaths = scRes.report.lineagePaths || [];
    assert.ok(scPaths.some(p => p.channel === 'shm_bus' && p.summaryLine === '[direct_write]' && !p.hasAvoidableCopy),
      `Same-channel direct_write overload must be emitted distinctly; got ${JSON.stringify(scPaths)}`);
    assert.ok(scPaths.some(p => p.channel === 'shm_bus' && p.summaryLine === '[alloc_copy]' && p.hasAvoidableCopy),
      `Same-channel alloc_copy overload must be emitted distinctly; got ${JSON.stringify(scPaths)}`);

    // (b) 4-hop chain: [alloc_copy] -> [handle_share] -> [zero_copy_view] -> [sink_copy (protected)]
    const fourHopPy = path.join(dir, 'four_hop.py');
    fs.writeFileSync(fourHopPy, [
      'def pipeline(frame):',
      '    raw = encode_copy(frame)',
      '    hdl = ipc_share(raw)',
      '    view = wrap_view(hdl)',
      '    ui_img = overlay_copy(view)',
      '    return ui_img',
      ''
    ].join('\n'), 'utf8');
    const htmlOut = path.join(dir, 'lineage.html');
    const fhRes = runAnalysis({ sourcePath: fourHopPy, staticOnly: true, lutPaths: [lutPath], exportHtmlPath: htmlOut });
    const fhPath = (fhRes.report.lineagePaths || []).find(p => p.func === 'pipeline');
    assert.ok(fhPath, `Must emit 4-hop lineage path; got ${JSON.stringify(fhRes.report.lineagePaths)}`);
    assert.equal(fhPath.summaryLine, '[alloc_copy] -> [handle_share] -> [zero_copy_view] -> [sink_copy (protected)]');
    assert.equal(fhPath.avoidableCopies.length, 1, 'Only the compute-spine alloc_copy must be flagged as avoidable');
    assert.equal(fhPath.avoidableCopies[0].callee, 'encode_copy');
    assert.equal(fhPath.zeroCopyHops.length, 2, 'handle_share and zero_copy_view must stay clean zero-copy hops');
    assert.equal(fhPath.protectedSinks.length, 1, 'sink_copy must be marked protected');
    assert.equal(fhPath.protectedSinks[0].callee, 'overlay_copy');
    assert.equal(fhRes.report.opChains.some(c => c.pattern === 'CHAIN_REDUNDANT_COPY'), false,
      'Protected sink_copy must NOT combine with 1 alloc_copy into false CHAIN_REDUNDANT_COPY');
    assert.ok(fhRes.markdown.includes('[alloc_copy] -> [handle_share] -> [zero_copy_view] -> [sink_copy (protected)]'),
      'Markdown report must render the 1-line typed 5-hop lineage chain');
    const htmlText = fs.readFileSync(htmlOut, 'utf8');
    assert.ok(htmlText.includes('[alloc_copy] -&gt; [handle_share] -&gt; [zero_copy_view] -&gt; [sink_copy (protected)]'),
      'HTML export must render the 1-line typed 5-hop lineage chain');

    // (c) Strict guard: 0 third-party library names & 0 kwarg-name whitelists (`out|dst|to|inplace`) in core files
    const thirdPartyRe = /\b(?:wandb|spdlog|torch|numpy|pandas|cupy)\b/i;
    const kwWhitelistRe = /(?:['"`])(?:out|dst|to|inplace)(?:['"`])\s*(?:,|\)|\]|:)/;
    const coreFiles = [
      path.join(ROOT, 'src', 'adapters', 'python', 'py_ast_scan.py'),
      path.join(ROOT, 'src', 'analyzer', 'python-chain.mjs'),
      path.join(ROOT, 'src', 'analyzer', 'host-cuda-scan.mjs'),
      path.join(ROOT, 'include', 'mousetrap_probe.py')
    ];
    for (const fp of coreFiles) {
      const content = fs.readFileSync(fp, 'utf8');
      const mLib = content.match(thirdPartyRe);
      assert.equal(mLib, null, `Core file ${path.basename(fp)} must contain ZERO third-party library names, found: ${mLib?.[0]}`);
      const mKw = content.match(kwWhitelistRe);
      assert.equal(mKw, null, `Core file ${path.basename(fp)} must contain ZERO kwarg-name whitelists (out/dst/to/inplace), found: ${mKw?.[0]}`);
    }

    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    assert.equal(pkg.version, '0.11.0');
  });

  // 51. v0.8.1 Adversarial Audit Fixes + Zero-Probe Runtime Pointer-Stability Violation + Check Gate Exit 1
  test('51. v0.8.1 read-only FP fix, multi-hop/method summary, RUNTIME_PTR_STABILITY_VIOLATION & check exit 1', () => {
    const py = resolvePythonInterpreter();
    if (!py) return;
    const dir = path.join(TMP_BUILD, 'v081_audit');
    fs.mkdirSync(dir, { recursive: true });

    // 1. Read-only pre-loop weights/config + non-empty literal `[1.0, 2.0, 3.0]` must produce 0 WARN_OPAQUE_LOOP_BUFFER_REUSE FP
    const roPy = path.join(dir, 'readonly_weights.py');
    fs.writeFileSync(roPy, [
      'from ext_ops import get_weights, compute, run_step',
      'def infer(xs, config):',
      '    weights = get_weights()',
      '    scales = [1.0, 2.0, 3.0]',
      '    outputs = []',
      '    results = []',
      '    for x in xs:',
      '        y = compute(x, weights, scales)',
      '        r = run_step(x, config)',
      '        outputs.append(y)',
      '        results.append(r)',
      '    return outputs, results',
      ''
    ].join('\n'), 'utf8');
    const roRes = runAnalysis({ sourcePath: roPy, staticOnly: true });
    const roWarns = roRes.report.opChains.filter(c => c.staticSafety === 'WARN_OPAQUE_LOOP_BUFFER_REUSE');
    assert.equal(roWarns.length, 0,
      `Read-only weights/config/non-empty list must produce 0 WARN_OPAQUE_LOOP_BUFFER_REUSE; got ${JSON.stringify(roWarns)}`);
    const roScan = scanPythonFile({ sourcePath: roPy });
    const inferFn = roScan.functions.find(f => f.name === 'infer');
    assert.equal(inferFn.dataflow.preLoopCollectors.includes('scales'), false,
      'Non-empty literal [1.0, 2.0, 3.0] must NOT be classified as an empty collector');
    assert.ok(inferFn.dataflow.preLoopCollectors.includes('outputs'));

    // 2. 2-hop helper (`outer -> inner`) AND unambiguous class method `p.fill_method(s, buf)` -> BLOCK_LOOP_SLOT_CLOBBER
    const mhPy = path.join(dir, 'multihop_method.py');
    fs.writeFileSync(mhPy, [
      'def inner(src, slot_a):',
      '    slot_a[:] = src',
      '    return slot_a',
      '',
      'def outer(s, z):',
      '    return inner(s, z)',
      '',
      'class Packer:',
      '    def fill_method(self, src, target_b):',
      '        target_b[:] = src',
      '        return target_b',
      '',
      'def run_two_hop(scenes):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in scenes:',
      '        frames.append(outer(s, buf))',
      '    return frames',
      '',
      'def run_method(scenes, p):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in scenes:',
      '        frames.append(p.fill_method(s, buf))',
      '    return frames',
      ''
    ].join('\n'), 'utf8');
    const mhRes = runAnalysis({ sourcePath: mhPy, staticOnly: true });
    assert.ok(
      mhRes.report.opChains.some(c => c.func === 'run_two_hop' && c.staticSafety === 'BLOCK_LOOP_SLOT_CLOBBER'),
      `2-hop outer->inner helper must emit BLOCK_LOOP_SLOT_CLOBBER; got ${JSON.stringify(mhRes.report.opChains)}`
    );
    assert.ok(
      mhRes.report.opChains.some(c => c.func === 'run_method' && c.staticSafety === 'BLOCK_LOOP_SLOT_CLOBBER'),
      `Unambiguous class method p.fill_method must emit BLOCK_LOOP_SLOT_CLOBBER; got ${JSON.stringify(mhRes.report.opChains)}`
    );

    // 3. Zero-probe `--profile-cpu` nested closure in-place realloc -> RUNTIME_PTR_STABILITY_VIOLATION + check exit 1
    const ptrMovePy = path.join(dir, 'ptr_move.py');
    fs.writeFileSync(ptrMovePy, [
      'def op(buf):',
      '    def inner_grow():',
      '        buf.extend(b"X" * (1 << 18))',
      '    inner_grow()',
      '    return len(buf)',
      '',
      'def run_realloc():',
      '    buf = bytearray(16)',
      '    return op(buf)',
      '',
      'if __name__ == "__main__":',
      '    _ = run_realloc()',
      ''
    ].join('\n'), 'utf8');
    const htmlMove = path.join(dir, 'ptr_move.html');
    const moveRes = runAnalysis({ sourcePath: ptrMovePy, profileCpu: true, exportHtmlPath: htmlMove });
    assert.ok(
      moveRes.report.runtimePtrMoves.some(pm => pm.callee === 'op' && pm.entryPtr !== pm.exitPtr),
      `Nested closure realloc must record runtimePtrMoves with entryPtr != exitPtr; got ${JSON.stringify(moveRes.report.runtimePtrMoves)}`
    );
    assert.equal(moveRes.report.verdict, 'RUNTIME_PTR_STABILITY_VIOLATION',
      `Must emit RUNTIME_PTR_STABILITY_VIOLATION; got ${moveRes.report.verdict}`);
    const movePrio = moveRes.report.priorities.find(p => p.verdict === 'RUNTIME_PTR_STABILITY_VIOLATION');
    assert.equal(movePrio.safetyBlock, 'BLOCK');
    assert.equal(movePrio.severity, 'high');
    assert.ok(
      moveRes.report.agentPlan.doNotTouch.some(d => /RUNTIME_PTR_STABILITY_VIOLATION/.test(d.reason)),
      `doNotTouch must include RUNTIME_PTR_STABILITY_VIOLATION; got ${JSON.stringify(moveRes.report.agentPlan.doNotTouch)}`
    );
    const moveHtml = fs.readFileSync(htmlMove, 'utf8');
    assert.ok(moveHtml.includes('badge b-crit">RUNTIME_PTR_STABILITY_VIOLATION'),
      'HTML export must render RUNTIME_PTR_STABILITY_VIOLATION with b-crit red badge');

    // `mousetrap check --profile-cpu` exits 1 for RUNTIME_PTR_STABILITY_VIOLATION
    const chkMove = runCheck({ sourcePath: ptrMovePy, profileCpu: true });
    assert.equal(chkMove.pass, false);
    assert.equal(chkMove.exitCode, 1, `mousetrap check must exit 1 on RUNTIME_PTR_STABILITY_VIOLATION; got ${chkMove.exitCode}`);

    // Opt-out `allowSafetyBlocks: true` allows check gate to pass
    const chkMoveOptOut = runCheck({ sourcePath: ptrMovePy, profileCpu: true, allowSafetyBlocks: true });
    assert.equal(chkMoveOptOut.pass, true);
    assert.equal(chkMoveOptOut.exitCode, 0);

    // `mousetrap check --profile-cpu` also exits 1 for RUNTIME_LOOP_SLOT_CLOBBER (CLI subprocess verification)
    const clobPy = path.join(dir, 'check_clobber.py');
    fs.writeFileSync(clobPy, [
      'def render(scene, slot_xyz=None):',
      '    slot_xyz[0] = scene & 0xFF',
      '    return slot_xyz',
      '',
      'def run_clobber():',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in range(4):',
      '        frames.append(render(s, slot_xyz=buf))',
      '    return frames',
      '',
      'if __name__ == "__main__":',
      '    _ = run_clobber()',
      ''
    ].join('\n'), 'utf8');
    const cliCheck = spawnSync(process.execPath, [path.join(ROOT, 'src', 'cli.mjs'), 'check', clobPy, '--profile-cpu'], {
      cwd: ROOT,
      encoding: 'utf8'
    });
    assert.equal(cliCheck.status, 1,
      `CLI mousetrap check --profile-cpu must exit 1 on RUNTIME_LOOP_SLOT_CLOBBER; got status=${cliCheck.status}, stdout=${cliCheck.stdout}`);

    // CLI `--help` prints exact `v0.11.0`
    const cliHelp = spawnSync(process.execPath, [path.join(ROOT, 'src', 'cli.mjs'), '--help'], {
      cwd: ROOT,
      encoding: 'utf8'
    });
    assert.equal(cliHelp.status, 0);
    assert.ok(cliHelp.stdout.includes('MouseTrap v0.11.0'),
      `CLI usage must print exact MouseTrap v0.11.0; got: ${cliHelp.stdout.split('\n')[0]}`);
  });

  // 52. v0.8.2 Inline Read-Only Fix, Object-Attribute Pointer Rebind, and diffRuns SILENT_FUSION_REGRESSION
  test('52. v0.8.2 inline read-only fix, attr pointer rebind (stable vs partial vs normal), and SILENT_FUSION_REGRESSION', () => {
    const py = resolvePythonInterpreter();
    if (!py) return;
    const dir = path.join(TMP_BUILD, 'v082_fixes');
    fs.mkdirSync(dir, { recursive: true });

    // 1. Inline read-only `weights = [1.0, 2.0, 3.0]; outputs.append(compute(x, weights))` -> 0 WARN_OPAQUE_LOOP_BUFFER_REUSE,
    //    while `buf = bytearray(64); frames.append(ext_fill(s, slot_xyz=buf))` still triggers!
    const inlinePy = path.join(dir, 'inline_readonly.py');
    fs.writeFileSync(inlinePy, [
      'from ext_ops import compute, ext_fill',
      'def run_readonly_inline(xs):',
      '    weights = [1.0, 2.0, 3.0]',
      '    outputs = []',
      '    for x in xs:',
      '        outputs.append(compute(x, weights))',
      '    return outputs',
      '',
      'def run_buf_inline(scenes):',
      '    buf = bytearray(64)',
      '    frames = []',
      '    for s in scenes:',
      '        frames.append(ext_fill(s, slot_xyz=buf))',
      '    return frames',
      ''
    ].join('\n'), 'utf8');
    const inRes = runAnalysis({ sourcePath: inlinePy, staticOnly: true });
    assert.equal(
      inRes.report.opChains.filter(c => c.func === 'run_readonly_inline' && c.staticSafety === 'WARN_OPAQUE_LOOP_BUFFER_REUSE').length,
      0,
      `Inline read-only compute(x, weights) must produce 0 WARN_OPAQUE_LOOP_BUFFER_REUSE; got ${JSON.stringify(inRes.report.opChains)}`
    );
    assert.ok(
      inRes.report.opChains.some(c => c.func === 'run_buf_inline' && c.staticSafety === 'WARN_OPAQUE_LOOP_BUFFER_REUSE'),
      `Inline bytearray ext_fill(s, slot_xyz=buf) must still emit WARN_OPAQUE_LOOP_BUFFER_REUSE; got ${JSON.stringify(inRes.report.opChains)}`
    );

    // 2A. Persistent-attribute rebind after 2+ stable forward calls -> RUNTIME_PTR_STABILITY_VIOLATION & check exit 1
    const attrRebindPy = path.join(dir, 'attr_rebind_stable.py');
    fs.writeFileSync(attrRebindPy, [
      'class Layer:',
      '    def __init__(self):',
      '        self.weight = bytearray(32)',
      '        self.scale = bytearray(16)',
      '    def forward(self, x):',
      '        return self.weight[0] + self.scale[0] + x',
      '    def update(self, new_bytes):',
      '        self.scale = bytearray(new_bytes)',
      '',
      'def main():',
      '    layer = Layer()',
      '    layer.forward(1)',
      '    layer.forward(2)',
      '    layer.update(b"1234567890abcdef")',
      '    return layer.forward(3)',
      '',
      'if __name__ == "__main__":',
      '    _ = main()',
      ''
    ].join('\n'), 'utf8');
    const rbRes = runAnalysis({ sourcePath: attrRebindPy, profileCpu: true });
    assert.equal(rbRes.report.verdict, 'RUNTIME_PTR_STABILITY_VIOLATION',
      `Persistent attr rebind after 2+ stable calls must emit RUNTIME_PTR_STABILITY_VIOLATION; got ${rbRes.report.verdict}`);
    const rbMove = rbRes.report.runtimePtrMoves.find(m => m.kind === 'attr_ptr_rebind_after_stable' && m.attrName === 'scale');
    assert.ok(rbMove, `Must record kind: attr_ptr_rebind_after_stable on scale; got ${JSON.stringify(rbRes.report.runtimePtrMoves)}`);
    const chkRb = runCheck({ sourcePath: attrRebindPy, profileCpu: true });
    assert.equal(chkRb.pass, false);
    assert.equal(chkRb.exitCode, 1);

    // 2B. In-place attribute copy (`self.scale[:] = new_bytes`) -> 0 violations, check exits 0
    const attrInplacePy = path.join(dir, 'attr_inplace_ok.py');
    fs.writeFileSync(attrInplacePy, [
      'class Layer:',
      '    def __init__(self):',
      '        self.weight = bytearray(32)',
      '        self.scale = bytearray(16)',
      '    def forward(self, x):',
      '        return self.weight[0] + self.scale[0] + x',
      '    def update(self, new_bytes):',
      '        self.scale[:] = new_bytes',
      '',
      'def main():',
      '    layer = Layer()',
      '    layer.forward(1)',
      '    layer.forward(2)',
      '    layer.update(b"1234567890abcdef")',
      '    return layer.forward(3)',
      '',
      'if __name__ == "__main__":',
      '    _ = main()',
      ''
    ].join('\n'), 'utf8');
    const chkInplace = runCheck({ sourcePath: attrInplacePy, profileCpu: true });
    assert.equal(chkInplace.pass, true);
    assert.equal(chkInplace.exitCode, 0);
    assert.equal(chkInplace.report.runtimePtrMoves.length, 0);
    assert.equal(chkInplace.report.runtimeAttrRebindWarnings.length, 0);

    // 2C. Normal per-step stateful output (`self.last_out = bytearray(16)` every step) -> 0 warnings & 0 violations
    const normalStatePy = path.join(dir, 'normal_stateful.py');
    fs.writeFileSync(normalStatePy, [
      'class StepRunner:',
      '    def __init__(self):',
      '        self.last_out = bytearray(16)',
      '    def step(self, i):',
      '        self.last_out = bytearray(16)',
      '        self.last_out[0] = i & 0xFF',
      '        return self.last_out',
      '',
      'def main():',
      '    r = StepRunner()',
      '    for i in range(4):',
      '        r.step(i)',
      '',
      'if __name__ == "__main__":',
      '    main()',
      ''
    ].join('\n'), 'utf8');
    const normRes = runAnalysis({ sourcePath: normalStatePy, profileCpu: true });
    assert.equal(normRes.report.runtimePtrMoves.length, 0,
      `Normal per-step self.last_out rebind must produce 0 runtimePtrMoves; got ${JSON.stringify(normRes.report.runtimePtrMoves)}`);
    assert.equal(normRes.report.runtimeAttrRebindWarnings.length, 0,
      `Normal per-step self.last_out rebind must produce 0 runtimeAttrRebindWarnings; got ${JSON.stringify(normRes.report.runtimeAttrRebindWarnings)}`);

    // 3. Single-call partial sibling rebind (`self.weight[:]` pinned, `self.scale = bytearray(...)` rebounds) -> WARN_ATTR_PTR_REBIND, check exit 0
    const partialPy = path.join(dir, 'partial_sibling.py');
    fs.writeFileSync(partialPy, [
      'class Layer:',
      '    def __init__(self):',
      '        self.weight = bytearray(32)',
      '        self.scale = bytearray(16)',
      '    def apply_patch(self, w, s):',
      '        self.weight[:] = w',
      '        self.scale = bytearray(s)',
      '',
      'def main():',
      '    layer = Layer()',
      '    layer.apply_patch(b"a" * 32, b"b" * 16)',
      '',
      'if __name__ == "__main__":',
      '    main()',
      ''
    ].join('\n'), 'utf8');
    const partRes = runCheck({ sourcePath: partialPy, profileCpu: true });
    assert.equal(partRes.pass, true, 'Advisory WARN_ATTR_PTR_REBIND must NOT fail check on single-call scripts');
    assert.equal(partRes.exitCode, 0);
    assert.ok(
      partRes.report.priorities.some(p => p.verdict === 'WARN_ATTR_PTR_REBIND' && p.kind === 'partial_sibling_attr_rebind'),
      `Single-call partial sibling rebind must emit WARN_ATTR_PTR_REBIND; got ${JSON.stringify(partRes.report.priorities)}`
    );

    // 4. `diffRuns()` SILENT_FUSION_REGRESSION when GPU kernel launches jump 20 -> 60 (+200%) with 1000 -> 1120 us
    const baseRun = {
      id: 'Before',
      wallUs: 1000,
      workItems: 1024,
      stages: [{
        id: 'decode_step',
        role: 'Decode',
        us: 1000,
        gpuLaunches: 20,
        diagnosis: { verdict: 'COMPUTE_BOUND' }
      }],
      priorities: [{ target: 'decode_step', verdict: 'COMPUTE_BOUND' }]
    };
    const headRun = {
      id: 'After',
      wallUs: 1120,
      workItems: 1024,
      stages: [{
        id: 'decode_step',
        role: 'Decode',
        us: 1120,
        gpuLaunches: 60,
        diagnosis: { verdict: 'COMPUTE_BOUND' }
      }],
      priorities: [{ target: 'decode_step', verdict: 'COMPUTE_BOUND' }]
    };
    const dRes = diffRuns(baseRun, headRun);
    assert.ok(
      dRes.regressions.some(r => r.includes('SILENT_FUSION_REGRESSION in decode_step') && r.includes('20 -> 60') && r.includes('+200%')),
      `diffRuns must detect SILENT_FUSION_REGRESSION; got ${JSON.stringify(dRes.regressions)}`
    );

    // Guard: confirm 0 method-name whitelists (`reload`/`load`) in mousetrap_probe.py
    const probeText = fs.readFileSync(path.join(ROOT, 'include', 'mousetrap_probe.py'), 'utf8');
    assert.equal(/(?:['"`])(?:reload|load_weights|reload_weights)(?:['"`])/.test(probeText), false,
      'mousetrap_probe.py must contain ZERO hardcoded method names like reload/load_weights');
  });

  console.log(`\nSummary: ${passed}/${total} passed.`);
} finally {
  fs.rmSync(TMP_BUILD, { recursive: true, force: true });
}
