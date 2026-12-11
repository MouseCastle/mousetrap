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
import { resolveNvccToolchain } from '../src/adapters/cuda.mjs';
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

  console.log(`\nSummary: ${passed}/${total} passed.`);
} finally {
  fs.rmSync(TMP_BUILD, { recursive: true, force: true });
}
