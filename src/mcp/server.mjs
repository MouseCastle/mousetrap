/**
 * mousetrap · Core Engine Orchestrator + Zero-Dependency Stdio MCP Server
 * Exposes `runAnalysis()` and `startMcpServer()` (JSON-RPC 2.0 over stdio) so AI coding agents
 * can directly invoke:
 *   - mousetrap_analyze      : Compile + execute probed C++ test, return compact bottleneck diagnosis
 *   - mousetrap_static_scan  : Compile-only (/c) static SIMD/C5002/lock/struct audit (no exe needed)
 *   - mousetrap_diff         : Compare two saved MouseTrap IR JSON files for regressions & shifts
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  selectCpuAdapter,
  isCudaSource,
  isPtxSource,
  isCsvSource,
  compileCuda,
  analyzePtxFile,
  analyzeNcuCsvFile,
  analyzeNsysCsvFile
} from '../adapters/index.mjs';
import {
  scanIncludedStructs,
  parseFunctions,
  parseVecReport,
  parseAsmForFunction,
  extractFunctionFacts
} from '../analyzer/compiler-facts.mjs';
import { analyzeRun, diffRuns } from '../analyzer/critical-path.mjs';
import { DEFAULT_PEAK_BW_GBS, DEFAULT_CEILINGS, buildDomainCeilings, resolveGpuPreset } from '../analyzer/roofline.mjs';
import { formatFullReportMarkdown, formatDiffMarkdown } from '../report/markdown.mjs';
import { renderExportHtml } from '../report/export-html.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROBE_INCLUDE_DIR = path.resolve(__dirname, '..', '..', 'include');

function extractMetricsFromStdout(stdoutText) {
  const m = stdoutText.match(/===MOUSETRAP_METRICS_BEGIN===([\s\S]*?)===MOUSETRAP_METRICS_END===/);
  if (m) return JSON.parse(m[1].trim());
  // Fallback: raw JSON stdout with { runs: [...] } or { tests: [...] }
  const trimmed = stdoutText.trim();
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    const parsed = JSON.parse(trimmed);
    if (Array.isArray(parsed.runs)) return parsed;
    if (Array.isArray(parsed.tests)) {
      return { runs: parsed.tests.map(t => ({ ...t, wallUs: t.wallUs ?? t.totalUs })) };
    }
  }
  return null;
}

export function runAnalysis({
  sourcePath,
  includeDirs = [],
  defines = [],
  std = 'c++17',
  buildDir = null,
  compiler = 'auto',
  compilerPath = '',
  arch = null,
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  numaBwGBs = DEFAULT_CEILINGS['numa-remote'],
  barBwGBs = DEFAULT_CEILINGS['pcie-bar'],
  vramBwGBs = null,
  nvlinkBwGBs = null,
  gpuPreset = null,
  blockDim = null,
  dynamicSmemBytes = 0,
  ptxasLogPath = null,
  ncuCsvPath = null,
  nsysCsvPath = null,
  profiler = 'auto',
  staticOnly = false,
  exportHtmlPath = null,
  outJsonPath = null
}) {
  const absSource = path.resolve(sourcePath);
  if (!fs.existsSync(absSource)) {
    throw new Error(`Source file not found: ${absSource}`);
  }
  const effectiveBuildDir = buildDir || path.join(path.dirname(absSource), '.mousetrap-build');
  const allIncludes = [PROBE_INCLUDE_DIR, ...includeDirs.map(d => path.resolve(d))];
  const resolvedPreset = resolveGpuPreset(gpuPreset);
  const domainCeilings = buildDomainCeilings({
    peakBwGBs,
    numaBwGBs,
    barBwGBs,
    vramBwGBs,
    nvlinkBwGBs,
    gpuPreset: resolvedPreset
  });

  const emitOutputs = (report) => {
    if (outJsonPath) {
      const absOut = path.resolve(outJsonPath);
      fs.mkdirSync(path.dirname(absOut), { recursive: true });
      fs.writeFileSync(absOut, JSON.stringify(report, null, 2), 'utf8');
    }
    if (exportHtmlPath) {
      const absHtml = path.resolve(exportHtmlPath);
      fs.mkdirSync(path.dirname(absHtml), { recursive: true });
      fs.writeFileSync(absHtml, renderExportHtml(report), 'utf8');
    }
    return { report, markdown: formatFullReportMarkdown(report) };
  };

  // Direct Nsight Compute (ncu --csv) or Nsight Systems (nsys stats --format csv) path
  if (isCsvSource(absSource) || profiler === 'ncu' || profiler === 'nsys') {
    const rawHead = fs.readFileSync(absSource, 'utf8').slice(0, 2048);
    const kind = (profiler === 'ncu' || profiler === 'nsys')
      ? profiler
      : (/kernel name/i.test(rawHead) && (/metric name/i.test(rawHead) || /gpu__time_duration|sm__throughput/i.test(rawHead)) ? 'ncu' : 'nsys');
    if (kind === 'ncu') {
      const ncu = analyzeNcuCsvFile({ csvPath: absSource });
      const report = {
        schema: 'mousetrap-ir/0.3',
        mode: 'ncu',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        gpuPreset: resolvedPreset,
        totalDurationUs: ncu.totalDurationUs,
        kernels: ncu.kernels
      };
      return emitOutputs(report);
    }
    const nsys = analyzeNsysCsvFile({ csvPath: absSource });
    const report = {
      schema: 'mousetrap-ir/0.3',
      mode: 'nsys',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      ...nsys
    };
    return emitOutputs(report);
  }

  // Direct PTX path (Triton/CUTLASS/FlashAttention `.ptx` without nvcc) or CUDA `.cu` path (+ optional ncu/nsys fusion)
  if (isPtxSource(absSource) || compiler === 'ptx' || isCudaSource(absSource) || compiler === 'cuda') {
    const targetArch = arch || resolvedPreset?.arch || null;
    const cuRes = (isPtxSource(absSource) || compiler === 'ptx')
      ? analyzePtxFile({
          sourcePath: absSource,
          ptxasLogPath: ptxasLogPath ? path.resolve(ptxasLogPath) : null,
          arch: targetArch,
          blockDim,
          dynamicSmemBytes
        })
      : compileCuda({
          sourcePath: absSource,
          buildDir: effectiveBuildDir,
          includeDirs: allIncludes,
          defines,
          std,
          arch: targetArch || 'sm_86',
          compilerPath,
          blockDim,
          dynamicSmemBytes
        });
    if (!cuRes.ok) throw new Error(cuRes.error);
    const ncuReport = ncuCsvPath ? analyzeNcuCsvFile({ csvPath: path.resolve(ncuCsvPath), ptxKernels: cuRes.kernels }) : null;
    const nsysReport = nsysCsvPath ? analyzeNsysCsvFile({ csvPath: path.resolve(nsysCsvPath) }) : null;
    const report = {
      schema: 'mousetrap-ir/0.3',
      mode: 'cuda',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      toolchain: cuRes.toolchain,
      kernels: cuRes.kernels,
      ...(ncuReport ? { ncu: ncuReport } : {}),
      ...(nsysReport ? { nsys: nsysReport } : {})
    };
    return emitOutputs(report);
  }

  const srcText = fs.readFileSync(absSource, 'utf8').replace(/\r\n/g, '\n');
  const srcLines = srcText.split('\n');

  const adapter = selectCpuAdapter(compiler, compilerPath);
  const comp = adapter.compile({
    sourcePath: absSource,
    buildDir: effectiveBuildDir,
    includeDirs: allIncludes,
    arch: arch || (adapter.id === 'msvc' ? 'AVX2' : 'native'),
    linkExe: !staticOnly,
    compilerPath
  });
  if (!comp.ok) {
    throw new Error(comp.error);
  }

  const structsMap = scanIncludedStructs(srcText, absSource, allIncludes);
  const fnMap = parseFunctions(srcText);
  const vecByLine = adapter.parseRemarks
    ? adapter.parseRemarks(comp.log, absSource)
    : parseVecReport(comp.log, absSource);
  const asmParser = adapter.parseAsm || parseAsmForFunction;
  const isaHint = comp.toolchain.isa || (process.arch === 'arm64' ? 'arm64' : 'x86_64');

  const fnFactsMap = new Map();
  for (const fnName of fnMap.keys()) {
    fnFactsMap.set(
      fnName,
      extractFunctionFacts({
        fnName,
        fnMap,
        structsMap,
        vecByLine,
        asmText: comp.asmText,
        srcPath: absSource,
        srcLines,
        asmParser,
        isaHint
      })
    );
  }

  let report;
  if (staticOnly) {
    report = {
      schema: 'mousetrap-ir/0.3',
      mode: 'static',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      toolchain: comp.toolchain,
      functions: [...fnFactsMap.values()].filter(f => f.found && f.fnName !== 'main'),
      structs: [...structsMap.values()]
    };
  } else {
    const exec = spawnSync(comp.exePath, [], {
      cwd: effectiveBuildDir,
      env: comp.env,
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024
    });
    if (exec.status !== 0) {
      throw new Error(`Benchmark binary failed (exit ${exec.status}):\n${exec.stderr || exec.stdout}`);
    }
    const rawMetrics = extractMetricsFromStdout(exec.stdout || '');
    if (!rawMetrics || !Array.isArray(rawMetrics.runs) || rawMetrics.runs.length === 0) {
      throw new Error('Binary ran cleanly but emitted no MouseTrap metrics JSON (use mousetrap_probe.h or --static).');
    }

    const analyzedRuns = rawMetrics.runs.map(run =>
      analyzeRun({ run, fnFactsMap, structsMap, peakBwGBs, domainCeilings, gpuPreset: resolvedPreset })
    );
    const autoDiff = analyzedRuns.length >= 2
      ? diffRuns(analyzedRuns[0], analyzedRuns[analyzedRuns.length - 1])
      : null;

    report = {
      schema: 'mousetrap-ir/0.3',
      mode: 'runtime',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      toolchain: comp.toolchain,
      peakBwGBs,
      domainCeilings,
      runs: analyzedRuns,
      diff: autoDiff
    };
  }

  if (outJsonPath) {
    const absOut = path.resolve(outJsonPath);
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, JSON.stringify(report, null, 2), 'utf8');
  }

  if (exportHtmlPath) {
    const absHtml = path.resolve(exportHtmlPath);
    fs.mkdirSync(path.dirname(absHtml), { recursive: true });
    fs.writeFileSync(absHtml, renderExportHtml(report), 'utf8');
  }

  return {
    report,
    markdown: formatFullReportMarkdown(report)
  };
}

export function runDiffFiles(baseJsonPath, headJsonPath) {
  const base = JSON.parse(fs.readFileSync(path.resolve(baseJsonPath), 'utf8'));
  const head = JSON.parse(fs.readFileSync(path.resolve(headJsonPath), 'utf8'));
  const baseRun = base.runs ? base.runs[base.runs.length - 1] : base;
  const headRun = head.runs ? head.runs[head.runs.length - 1] : head;
  const diff = diffRuns(baseRun, headRun);
  return { diff, markdown: formatDiffMarkdown(diff) };
}

/**
 * Stdio JSON-RPC 2.0 MCP Server (zero dependencies)
 */
export function startMcpServer() {
  const TOOLS = [
    {
      name: 'mousetrap_analyze',
      description: 'Analyze a C++ benchmark (.cpp), CUDA source (.cu), standalone PTX (.ptx), or Nsight Compute/Systems CSV export (.csv) and return compact mechanical bottleneck diagnosis (C5002/Clang/GCC SIMD root-cause, Multi-Domain & Dual-Roofline, Host-GPU launch/sync stalls, PCIe/NVLink overlap, 4-factor SM occupancy, and ncu/nsys hardware counters).',
      inputSchema: {
        type: 'object',
        properties: {
          sourcePath: { type: 'string', description: 'Absolute path to .cpp, .cu, .ptx, or ncu/nsys .csv file' },
          includeDirs: { type: 'array', items: { type: 'string' }, description: 'Optional extra include directories (-I)' },
          defines: { type: 'array', items: { type: 'string' }, description: 'Optional preprocessor macro defines (-D) for CUDA' },
          arch: { type: 'string', description: 'Optional target architecture (e.g. AVX2, native, sm_80, sm_86, sm_90)' },
          gpuPreset: { type: 'string', description: 'Optional GPU preset (l4, rtx4090, a100, h100, b200)' },
          blockDim: { type: 'number', description: 'Optional CUDA blockDim override for occupancy model' },
          dynamicSmemBytes: { type: 'number', description: 'Optional CUDA dynamic shared memory bytes for occupancy model' },
          ptxasLogPath: { type: 'string', description: 'Optional ptxas -v log path paired with a .ptx file' },
          ncuCsvPath: { type: 'string', description: 'Optional Nsight Compute (--csv) export path to fuse with .cu/.ptx' },
          nsysCsvPath: { type: 'string', description: 'Optional Nsight Systems (stats --format csv) export path' },
          peakBwGBs: { type: 'number', description: 'Optional host STREAM peak bandwidth reference in GB/s (default 48)' },
          exportHtmlPath: { type: 'string', description: 'Optional path to export a static HTML report' },
          outJsonPath: { type: 'string', description: 'Optional path to save IR JSON for later diffing' }
        },
        required: ['sourcePath']
      }
    },
    {
      name: 'mousetrap_static_scan',
      description: 'Compile-only static scan for C++ (.cpp) or CUDA/PTX (.cu/.ptx) returning SIMD vectorization remarks, root-cause lines, lock/atomic ASM sites, struct false-sharing layout, or PTX inference instruction mix and 4-factor SM occupancy without executing a binary.',
      inputSchema: {
        type: 'object',
        properties: {
          sourcePath: { type: 'string', description: 'Absolute path to .cpp, .cu, or .ptx file' },
          includeDirs: { type: 'array', items: { type: 'string' }, description: 'Optional extra include directories' },
          arch: { type: 'string', description: 'Optional target architecture (e.g. sm_80, sm_90)' },
          blockDim: { type: 'number', description: 'Optional CUDA blockDim override' },
          dynamicSmemBytes: { type: 'number', description: 'Optional CUDA dynamic shared memory bytes' }
        },
        required: ['sourcePath']
      }
    },
    {
      name: 'mousetrap_diff',
      description: 'Compare two saved MouseTrap IR JSON reports (base vs head) to detect wall-time speedup, bottleneck shifts, and C5001 -> C5002 vectorization regressions.',
      inputSchema: {
        type: 'object',
        properties: {
          baseJsonPath: { type: 'string' },
          headJsonPath: { type: 'string' }
        },
        required: ['baseJsonPath', 'headJsonPath']
      }
    }
  ];

  function send(msg) {
    process.stdout.write(`${JSON.stringify(msg)}\n`);
  }

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', line => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try { req = JSON.parse(trimmed); } catch { return; }
    const { id, method, params } = req;

    if (method === 'initialize') {
      send({
        jsonrpc: '2.0', id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'mousetrap', version: '0.2.0' }
        }
      });
      return;
    }
    if (method === 'notifications/initialized') return;

    if (method === 'tools/list') {
      send({ jsonrpc: '2.0', id, result: { tools: TOOLS } });
      return;
    }

    if (method === 'tools/call') {
      try {
        const name = params?.name;
        const args = params?.arguments || {};
        let text = '';
        if (name === 'mousetrap_analyze') {
          text = runAnalysis({ ...args, staticOnly: false }).markdown;
        } else if (name === 'mousetrap_static_scan') {
          text = runAnalysis({ ...args, staticOnly: true }).markdown;
        } else if (name === 'mousetrap_diff') {
          text = runDiffFiles(args.baseJsonPath, args.headJsonPath).markdown;
        } else {
          throw new Error(`Unknown tool: ${name}`);
        }
        send({ jsonrpc: '2.0', id, result: { content: [{ type: 'text', text }] } });
      } catch (err) {
        send({
          jsonrpc: '2.0', id,
          result: { isError: true, content: [{ type: 'text', text: String(err.message || err) }] }
        });
      }
      return;
    }

    if (id !== undefined) {
      send({ jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } });
    }
  });
}
