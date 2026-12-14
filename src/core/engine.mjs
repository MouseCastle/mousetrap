/**
 * mousetrap · Core Engine Orchestrator
 * Routes C/C++ (.cpp), CUDA/PTX (.cu/.ptx), Nsight (.csv), and Python (.py / Kineto .json)
 * inputs through domain-specific adapters into the normalized MouseTrap IR (`mousetrap-ir/0.3`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  selectCpuAdapter,
  isCudaSource,
  isPtxSource,
  isCsvSource,
  isPythonSource,
  isJsonSource,
  compileCuda,
  analyzePtxFile,
  analyzeNcuCsvFile,
  analyzeNsysCsvFile,
  scanPythonFile,
  resolvePythonInterpreter,
  matchPythonLut,
  analyzeKinetoTraceFile,
  isKinetoTraceObject
} from '../adapters/index.mjs';
import { diagnosePython } from '../analyzer/python-verdict.mjs';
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

export function extractMetricsFromStdout(stdoutText) {
  const m = stdoutText.match(/===MOUSETRAP_METRICS_BEGIN===([\s\S]*?)===MOUSETRAP_METRICS_END===/);
  if (m) return JSON.parse(m[1].trim());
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
  kinetoPath = null,
  pythonBin = '',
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

  // Standalone Kineto Chrome Trace JSON path (`analyze trace.json --profiler kineto` or auto-detected)
  if (isJsonSource(absSource) || profiler === 'kineto') {
    const rawText = fs.readFileSync(absSource, 'utf8');
    const parsedJson = JSON.parse(rawText.replace(/^\uFEFF/, ''));
    if (profiler === 'kineto' || isKinetoTraceObject(parsedJson)) {
      const kineto = analyzeKinetoTraceFile({ tracePath: absSource });
      const diag = diagnosePython({ sourcePath: null, scanResult: null, lutResult: null, kineto });
      const report = {
        schema: 'mousetrap-ir/0.3',
        mode: 'python',
        submode: 'kineto-only',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        gpuPreset: resolvedPreset,
        ...diag
      };
      return emitOutputs(report);
    }
    throw new Error(`Unrecognized JSON profiler format: ${absSource} (expected Kineto traceEvents JSON).`);
  }

  // Python path (`.py`):
  //   - `--static`: AST + 6-Trait Mechanical LUT (static-heuristic + uncertainty)
  //   - `--kineto <trace.json>`: Profiler-First -> AST + LUT fusion (profiler-confirmed + cold guard)
  //   - Otherwise: if script imports `mousetrap_probe`, run it to collect stage metrics + attach AST/LUT;
  //     if not probed, run static AST + LUT scan cleanly.
  if (isPythonSource(absSource)) {
    const scanResult = scanPythonFile({ sourcePath: absSource, pythonBin });
    const lutResult = matchPythonLut(scanResult);

    if (kinetoPath) {
      const kineto = analyzeKinetoTraceFile({ tracePath: path.resolve(kinetoPath) });
      const diag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, kineto });
      const report = {
        schema: 'mousetrap-ir/0.3',
        mode: 'python',
        submode: 'kineto-fused',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        kinetoPath: path.resolve(kinetoPath),
        gpuPreset: resolvedPreset,
        ...diag
      };
      return emitOutputs(report);
    }

    const srcTextPy = fs.readFileSync(absSource, 'utf8');
    const usesProbe = !staticOnly && /\bmousetrap_probe\b/.test(srcTextPy);
    if (usesProbe) {
      const py = resolvePythonInterpreter(pythonBin);
      if (!py) {
        throw new Error('Python script uses `mousetrap_probe`, but no Python 3 interpreter was found (pass --python <path>).');
      }
      const sep = process.platform === 'win32' ? ';' : ':';
      const env = {
        ...process.env,
        PYTHONDONTWRITEBYTECODE: '1',
        PYTHONIOENCODING: 'utf-8',
        PYTHONPATH: process.env.PYTHONPATH ? `${PROBE_INCLUDE_DIR}${sep}${process.env.PYTHONPATH}` : PROBE_INCLUDE_DIR
      };
      const exec = spawnSync(py.bin, [...py.prefixArgs, '-B', absSource], {
        cwd: path.dirname(absSource),
        env,
        encoding: 'utf8',
        maxBuffer: 16 * 1024 * 1024,
        windowsHide: true
      });
      if (exec.status !== 0) {
        throw new Error(`Python benchmark failed (exit ${exec.status}):\n${exec.stderr || exec.stdout}`);
      }
      const rawMetrics = extractMetricsFromStdout(exec.stdout || '');
      if (rawMetrics && Array.isArray(rawMetrics.runs) && rawMetrics.runs.length > 0) {
        const emptyMap = new Map();
        const analyzedRuns = rawMetrics.runs.map(run =>
          analyzeRun({ run, fnFactsMap: emptyMap, structsMap: emptyMap, peakBwGBs, domainCeilings, gpuPreset: resolvedPreset })
        );
        const autoDiff = analyzedRuns.length >= 2
          ? diffRuns(analyzedRuns[0], analyzedRuns[analyzedRuns.length - 1])
          : null;
        const staticDiag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, kineto: null });
        const report = {
          schema: 'mousetrap-ir/0.3',
          mode: 'runtime',
          language: 'python',
          generatedAt: new Date().toISOString(),
          sourceFile: path.basename(absSource),
          sourcePath: absSource,
          gpuPreset: resolvedPreset,
          toolchain: { compiler: 'python', version: py.version, arch: process.arch },
          peakBwGBs,
          domainCeilings,
          runs: analyzedRuns,
          diff: autoDiff,
          pythonStatic: staticDiag
        };
        return emitOutputs(report);
      }
    }

    const diag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, kineto: null });
    const report = {
      schema: 'mousetrap-ir/0.3',
      mode: 'python',
      submode: 'static',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      ...diag
    };
    return emitOutputs(report);
  }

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

  return emitOutputs(report);
}

export function runDiffFiles(baseJsonPath, headJsonPath) {
  const base = JSON.parse(fs.readFileSync(path.resolve(baseJsonPath), 'utf8'));
  const head = JSON.parse(fs.readFileSync(path.resolve(headJsonPath), 'utf8'));
  const baseRun = base.runs ? base.runs[base.runs.length - 1] : base;
  const headRun = head.runs ? head.runs[head.runs.length - 1] : head;
  const diff = diffRuns(baseRun, headRun);
  return { diff, markdown: formatDiffMarkdown(diff) };
}
