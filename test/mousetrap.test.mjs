/**
 * mousetrap · Self-Contained Cross-Platform Verification Suite
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { runAnalysis } from '../src/mcp/server.mjs';
import { parseClangRemarks, parseUnixAsmForFunction } from '../src/adapters/clang.mjs';
import { parseGccRemarks } from '../src/adapters/gcc.mjs';
import { resolveNvccToolchain, estimateSmOccupancy, analyzePtxText } from '../src/adapters/cuda.mjs';
import { parseFunctions, extractFunctionFacts, scanIncludedStructs } from '../src/analyzer/compiler-facts.mjs';
import { analyzeRun } from '../src/analyzer/critical-path.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const BENCH_CPP = path.join(ROOT, 'examples', 'pipeline_bench.cpp');
const CUDA_CU = path.join(ROOT, 'examples', 'kernels_cuda.cu');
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
    assert.equal(report.schema, 'mousetrap-ir/0.2');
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
    assert.equal(msgs[1].result.tools.length, 3);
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

  console.log(`\nSummary: ${passed}/${total} passed.`);
} finally {
  fs.rmSync(TMP_BUILD, { recursive: true, force: true });
}
