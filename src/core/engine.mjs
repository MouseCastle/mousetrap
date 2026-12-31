/**
 * mousetrap · Core Engine Orchestrator
 * Routes C/C++ (.cpp), CUDA/PTX (.cu/.ptx), Nsight (.csv), and Python (.py / Kineto .json)
 * inputs through domain-specific adapters into the normalized MouseTrap IR (`mousetrap-ir/0.4`).
 */
import fs from 'node:fs';
import os from 'node:os';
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
  isTextLogSource,
  compileCuda,
  analyzePtxFile,
  analyzeNcuCsvFile,
  analyzeNcuSourceCsvFile,
  isNcuSourceCsv,
  isNcuErrorOutput,
  analyzeNsysCsvFile,
  scanPythonFile,
  resolvePythonInterpreter,
  matchPythonLut,
  loadLutRules,
  analyzeKinetoTraceFile,
  isKinetoTraceObject,
  analyzeDynamoLogFile,
  isDynamoLogText,
  analyzeCpuProfFile,
  isScaleneJsonObject,
  isSpeedscopeJsonObject,
  isCProfileJsonObject,
  loadAccelProfile,
  analyzeAccelTraceFile,
  parseAccelIrFile,
  loadSystemProfile,
  analyzeSystemTraceFile,
  analyzeSystemMetricsFile,
  scanOrderingMarkersInFile
} from '../adapters/index.mjs';
import { diagnosePython, mergeSchemaHealth } from '../analyzer/python-verdict.mjs';
import { diagnoseAccelerator, diffAccelReports } from '../analyzer/accel-verdict.mjs';
import { analyzeSystemHarmony, diffSystemHarmony } from '../analyzer/system-harmony.mjs';
import {
  parseStructsInText,
  scanIncludedStructs,
  parseFunctions,
  parseVecReport,
  parseAsmForFunction,
  extractFunctionFacts
} from '../analyzer/compiler-facts.mjs';
import { analyzeRun, diffRuns } from '../analyzer/critical-path.mjs';
import { scanHostCudaSource, scanHostCudaFiles } from '../analyzer/host-cuda-scan.mjs';
import { analyzeSourceAffineStrides } from '../analyzer/affine-stride.mjs';
import { buildAgentPlan, evaluateCheckGate } from '../analyzer/agent-plan.mjs';
import {
  loadCompileDatabase,
  lookupCompileFlags,
  collectProjectSourceFiles,
  tokenizeShellArgs
} from './compile-db.mjs';
import { probeLiveGpuEnvironment } from './hw-probe.mjs';
import { resolveNvccToolchain } from '../adapters/native/cuda.mjs';
import { DEFAULT_PEAK_BW_GBS, DEFAULT_CEILINGS, buildDomainCeilings, resolveGpuPreset } from '../analyzer/roofline.mjs';
import { formatFullReportMarkdown, formatDiffMarkdown } from '../report/markdown.mjs';
import { renderExportHtml } from '../report/export-html.mjs';
import { buildLedgerEntry, appendLedgerEntry, DEFAULT_LEDGER_PATH } from './evidence-ledger.mjs';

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

function mergeUniqueList(a = [], b = []) {
  const out = [];
  for (const x of [...(a || []), ...(b || [])]) {
    if (x && !out.includes(x)) out.push(x);
  }
  return out;
}

function buildAdapterExtraFlags(adapterId, defines = [], stdVer = null) {
  const flags = [];
  const isMsvc = adapterId === 'msvc';
  for (const d of defines) {
    if (!d) continue;
    flags.push(isMsvc ? `/D${d}` : `-D${d}`);
  }
  if (stdVer && stdVer !== 'c++17') {
    flags.push(isMsvc ? `/std:${stdVer}` : `-std=${stdVer}`);
  }
  return flags;
}

function collectStructsFromFiles(filePaths, extraIncludeDirs = []) {
  const merged = new Map();
  for (const fp of filePaths) {
    let txt;
    try { txt = fs.readFileSync(fp, 'utf8').replace(/\r\n/g, '\n'); } catch { continue; }
    const direct = parseStructsInText(txt, path.basename(fp));
    for (const [k, v] of direct.entries()) merged.set(k, v);
    const inc = scanIncludedStructs(txt, fp, extraIncludeDirs);
    for (const [k, v] of inc.entries()) {
      if (!merged.has(k)) merged.set(k, v);
    }
  }
  return merged;
}

function compileTuStaticFacts({
  tuPath,
  adapter,
  buildDir,
  baseIncludeDirs,
  baseDefines,
  baseStd,
  arch,
  compilerPath,
  db,
  structsMap
}) {
  const dbFlags = lookupCompileFlags(db, tuPath);
  const tuIncludes = mergeUniqueList(baseIncludeDirs, dbFlags?.includeDirs || []);
  const tuDefines = mergeUniqueList(baseDefines, dbFlags?.defines || []);
  const tuStd = dbFlags?.std || baseStd;
  const extraFlags = buildAdapterExtraFlags(adapter.id, tuDefines, tuStd);

  const comp = adapter.compile({
    sourcePath: tuPath,
    buildDir,
    includeDirs: tuIncludes,
    extraFlags,
    arch: arch || (adapter.id === 'msvc' ? 'AVX2' : 'native'),
    linkExe: false,
    compilerPath
  });
  if (!comp.ok) {
    return { ok: false, error: comp.error, toolchain: comp.toolchain || null, fnFactsMap: new Map() };
  }

  const srcText = fs.readFileSync(tuPath, 'utf8').replace(/\r\n/g, '\n');
  const srcLines = srcText.split('\n');
  const fnMap = parseFunctions(srcText);
  const vecByLine = adapter.parseRemarks
    ? adapter.parseRemarks(comp.log, tuPath)
    : parseVecReport(comp.log, tuPath);
  const asmParser = adapter.parseAsm || parseAsmForFunction;
  const isaHint = comp.toolchain.isa || (process.arch === 'arm64' ? 'arm64' : 'x86_64');

  const fnFactsMap = new Map();
  for (const fnName of fnMap.keys()) {
    const facts = extractFunctionFacts({
      fnName,
      fnMap,
      structsMap,
      vecByLine,
      asmText: comp.asmText,
      srcPath: tuPath,
      srcLines,
      asmParser,
      isaHint
    });
    fnFactsMap.set(fnName, {
      ...facts,
      sourceFile: path.basename(tuPath),
      sourcePath: tuPath
    });
  }
  return { ok: true, toolchain: comp.toolchain, fnFactsMap };
}

function runLinuxPerfAutoProfile(absBin, binArgs = []) {
  if (process.platform !== 'linux') {
    return {
      ok: false,
      hotspots: [],
      warning: `\`--auto-profile\` CPU perf sampling is only available on Linux (current OS: ${process.platform}); pass --ncu-csv / --nsys-csv or use mousetrap_probe.h for runtime metrics.`
    };
  }
  const whichPerf = spawnSync('perf', ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (whichPerf.error || whichPerf.status !== 0) {
    return {
      ok: false,
      hotspots: [],
      warning: 'Linux `perf` tool not found on PATH; continuing with static TU + affine-stride + host-orchestration analysis.'
    };
  }

  const tmpPerf = path.join(os.tmpdir(), `mousetrap_perf_${process.pid}_${Date.now()}.data`);
  try {
    const rec = spawnSync(
      'perf',
      ['record', '-e', 'cycles,LLC-load-misses', '-g', '-o', tmpPerf, '--', absBin, ...binArgs],
      { cwd: path.dirname(absBin), encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 }
    );
    if (rec.status !== 0 || !fs.existsSync(tmpPerf)) {
      const msg = `${rec.stderr || rec.stdout || ''}`.trim().split(/\r?\n/).slice(0, 2).join(' ');
      return {
        ok: false,
        hotspots: [],
        warning: `Linux \`perf record\` failed or blocked by perf_event_paranoid (${msg || `exit ${rec.status}`}); continuing gracefully without perf samples.`
      };
    }

    const rep = spawnSync(
      'perf',
      ['report', '--stdio', '-i', tmpPerf, '-s', 'srcline,symbol', '--percent-limit', '1.0', '--no-children'],
      { cwd: path.dirname(absBin), encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 }
    );
    if (rep.status !== 0) {
      return {
        ok: false,
        hotspots: [],
        warning: `Linux \`perf report\` exited ${rep.status}; continuing gracefully without perf hotspots.`
      };
    }

    const hotspots = [];
    for (const ln of String(rep.stdout || '').split(/\r?\n/)) {
      const m = ln.match(/^\s*(\d+\.\d+)%\s+(\S+)\s+\[[^\]]+\]\s+(.+)$/);
      if (!m) continue;
      hotspots.push({
        overheadPct: parseFloat(m[1]),
        srcline: m[2],
        symbol: m[3].trim()
      });
      if (hotspots.length >= 16) break;
    }
    return { ok: true, hotspots, warning: null };
  } finally {
    try { if (fs.existsSync(tmpPerf)) fs.unlinkSync(tmpPerf); } catch {}
  }
}

export function runAnalysis({
  sourcePath,
  includeDirs = [],
  defines = [],
  std = 'c++17',
  buildDir = null,
  compileCommandsPath = null,
  binPath = null,
  binArgs = null,
  autoProfile = false,
  compiler = 'auto',
  compilerPath = '',
  arch = null,
  peakBwGBs = DEFAULT_PEAK_BW_GBS,
  numaBwGBs = DEFAULT_CEILINGS['numa-remote'],
  barBwGBs = DEFAULT_CEILINGS['pcie-bar'],
  vramBwGBs = null,
  nvlinkBwGBs = null,
  gpuPreset = null,
  liveHw = false,
  noLiveHw = false,
  nvidiaSmiCsv = null,
  includeSinks = false,
  blockDim = null,
  dynamicSmemBytes = 0,
  ptxasLogPath = null,
  ncuCsvPath = null,
  ncuSourceCsvPath = null,
  nsysCsvPath = null,
  kinetoPath = null,
  dynamoLogPath = null,
  scalenePath = null,
  pyspyPath = null,
  cprofilePath = null,
  accelTracePath = null,
  accelProfilePath = null,
  accelIrPath = null,
  accelIrFacts = null,
  systemTracePath = null,
  systemMetricsPath = null,
  systemProfilePath = null,
  recordLedgerPath = null,
  decisionNote = null,
  decidedBy = null,
  outcome = null,
  workloadId = null,
  profileCpu = false,
  lutPaths = [],
  pythonBin = '',
  profiler = 'auto',
  staticOnly = false,
  exportHtmlPath = null,
  outJsonPath = null
}) {
  let computedAccelAnalysis = null;
  if (accelTracePath || accelIrPath || (accelProfilePath && Array.isArray(accelIrFacts))) {
    const accelProfile = accelProfilePath ? loadAccelProfile(accelProfilePath) : null;
    const accelTimeline = accelTracePath
      ? analyzeAccelTraceFile({ tracePath: accelTracePath, profilePath: accelProfilePath, profile: accelProfile })
      : null;
    const parsedIrEnvelope = accelIrPath ? parseAccelIrFile(accelIrPath) : null;
    const mergedIrFacts = parsedIrEnvelope || accelIrFacts || [];
    computedAccelAnalysis = diagnoseAccelerator({
      timeline: accelTimeline,
      irFacts: mergedIrFacts,
      profile: accelProfile
    });
  }

  let computedSystemHarmony = null;
  if (systemTracePath || systemMetricsPath) {
    const systemProfile = systemProfilePath ? loadSystemProfile(systemProfilePath) : null;
    const normalizedSystem = systemTracePath
      ? analyzeSystemTraceFile({ tracePath: systemTracePath, profilePath: systemProfilePath, profile: systemProfile })
      : analyzeSystemMetricsFile({ metricsPath: systemMetricsPath, profilePath: systemProfilePath, profile: systemProfile });
    computedSystemHarmony = analyzeSystemHarmony({
      normalized: normalizedSystem,
      profile: systemProfile
    });
  }

  const effectiveSourcePath = sourcePath || accelTracePath || accelIrPath || accelProfilePath || systemTracePath || systemMetricsPath || systemProfilePath;
  if (!effectiveSourcePath) {
    throw new Error('Source file, directory, `--accel-trace`, `--accel-ir`, `--system-trace`, or `--system-metrics` path is required.');
  }
  const absSource = path.resolve(effectiveSourcePath);
  if (!fs.existsSync(absSource)) {
    throw new Error(`Source file or directory not found: ${absSource}`);
  }
  const isStandaloneAccel = Boolean(
    computedAccelAnalysis &&
    !computedSystemHarmony &&
    (!sourcePath ||
      (accelTracePath && path.resolve(sourcePath) === path.resolve(accelTracePath)) ||
      (accelIrPath && path.resolve(sourcePath) === path.resolve(accelIrPath)))
  );
  const isStandaloneSystemHarmony = Boolean(
    computedSystemHarmony &&
    !computedAccelAnalysis &&
    (!sourcePath ||
      (systemTracePath && path.resolve(sourcePath) === path.resolve(systemTracePath)) ||
      (systemMetricsPath && path.resolve(sourcePath) === path.resolve(systemMetricsPath)))
  );
  const sourceIsDir = fs.statSync(absSource).isDirectory();
  const effectiveBuildDir = buildDir || path.join(sourceIsDir ? absSource : path.dirname(absSource), '.mousetrap-build');
  const allIncludes = [PROBE_INCLUDE_DIR, ...includeDirs.map(d => path.resolve(d))];
  const explicitPreset = resolveGpuPreset(gpuPreset);
  const isLiveGpuRun = Boolean(
    !isStandaloneAccel && !isStandaloneSystemHarmony && (
      (isCudaSource(absSource) && !staticOnly) ||
      (binPath && (ncuCsvPath || nsysCsvPath))
    )
  );
  const shouldProbeLiveHw = Boolean(
    nvidiaSmiCsv ||
    liveHw ||
    (!noLiveHw && !staticOnly && !explicitPreset && isLiveGpuRun)
  );
  const hwCalibration = shouldProbeLiveHw
    ? probeLiveGpuEnvironment({ nvidiaSmiCsv, disabled: noLiveHw })
    : null;
  const resolvedPreset = (nvidiaSmiCsv || liveHw)
    ? (hwCalibration?.calibratedPreset || explicitPreset)
    : (explicitPreset || hwCalibration?.calibratedPreset || null);

  const domainCeilings = buildDomainCeilings({
    peakBwGBs,
    numaBwGBs,
    barBwGBs,
    vramBwGBs,
    nvlinkBwGBs,
    gpuPreset: resolvedPreset
  });
  if (hwCalibration?.effectivePcieGBs != null && hwCalibration.hwWarnings?.some(w => w.startsWith('HW_PCIE_LINK_DEGRADED'))) {
    domainCeilings['pcie-dma'] = hwCalibration.effectivePcieGBs;
  }

  const emitOutputs = (report) => {
    if (computedAccelAnalysis && !report.accelAnalysis) {
      report.accelAnalysis = computedAccelAnalysis;
    }
    if (accelProfilePath && !report.accelProfilePath) {
      report.accelProfilePath = path.resolve(accelProfilePath);
    }
    if (computedSystemHarmony && !report.systemHarmony) {
      report.systemHarmony = computedSystemHarmony;
    }
    if (systemProfilePath && !report.systemProfilePath) {
      report.systemProfilePath = path.resolve(systemProfilePath);
    }
    if (!sourceIsDir && !isStandaloneAccel && !isStandaloneSystemHarmony && !report.orderingMarkers) {
      const scannedMarkers = scanOrderingMarkersInFile(absSource);
      if (scannedMarkers.length > 0) {
        report.orderingMarkers = scannedMarkers;
      }
    }
    if (hwCalibration && !report.hwCalibration) {
      report.hwCalibration = hwCalibration;
      if (hwCalibration.hwWarnings?.length > 0) {
        report.hwWarnings = hwCalibration.hwWarnings;
      }
    }
    if (!report.agentPlan) {
      report.agentPlan = buildAgentPlan(report);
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
    if (recordLedgerPath) {
      const targetLedger = recordLedgerPath === true ? DEFAULT_LEDGER_PATH : recordLedgerPath;
      const isContractFailure =
        report.systemHarmony?.status === 'SLO_CONTRACT_VIOLATED' ||
        report.systemHarmony?.status === 'ORDERING_CONTRACT_VIOLATED' ||
        report.agentPlan?.status === 'CONTRACT_FAILED';
      const inferredExitCode = isContractFailure ? 2 : 0;
      const inferredReasons = isContractFailure
        ? (report.systemHarmony?.contractViolations || []).map(v => `${v.code}: ${v.detail}`)
        : [];
      const entry = buildLedgerEntry({
        report,
        diff: report.diff || null,
        gateExitCode: inferredExitCode,
        reasons: inferredReasons,
        outcome,
        decidedBy,
        decisionNote,
        workloadId
      });
      appendLedgerEntry(targetLedger, entry);
    }
    return { report, markdown: formatFullReportMarkdown(report) };
  };

  if (isStandaloneAccel) {
    return emitOutputs({
      schema: 'mousetrap-ir/0.4',
      mode: 'accel',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      ...(accelProfilePath ? { accelProfilePath: path.resolve(accelProfilePath) } : {}),
      schemaHealth: computedAccelAnalysis.schemaHealth,
      accelAnalysis: computedAccelAnalysis
    });
  }

  if (isStandaloneSystemHarmony) {
    return emitOutputs({
      schema: 'mousetrap-ir/0.4',
      mode: 'system-harmony',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      ...(systemProfilePath ? { systemProfilePath: path.resolve(systemProfilePath) } : {}),
      schemaHealth: computedSystemHarmony.schemaHealth,
      systemHarmony: computedSystemHarmony
    });
  }

  // Pre-built executable fusion (`--bin <exePath>`): works for single file OR multi-file project directory
  if (binPath) {
    const absBin = path.resolve(binPath);
    if (!fs.existsSync(absBin)) {
      throw new Error(`Pre-built executable not found: ${absBin}`);
    }
    const parsedBinArgs = Array.isArray(binArgs)
      ? binArgs.map(String)
      : (typeof binArgs === 'string' && binArgs.trim() ? tokenizeShellArgs(binArgs) : []);

    const exec = spawnSync(absBin, parsedBinArgs, {
      cwd: path.dirname(absBin),
      env: process.env,
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024
    });
    if (exec.error) {
      throw new Error(`Failed to execute --bin ${absBin}: ${exec.error.message}`);
    }
    if (exec.status !== 0) {
      throw new Error(`Pre-built benchmark failed (exit ${exec.status}):\n${exec.stderr || exec.stdout}`);
    }
    const rawMetrics = extractMetricsFromStdout(exec.stdout || '');
    const db = loadCompileDatabase(absSource, compileCommandsPath) ||
      (!compileCommandsPath ? loadCompileDatabase(path.dirname(absBin), null) : null);

    const collected = sourceIsDir
      ? collectProjectSourceFiles(absSource)
      : {
          cppFiles: isCudaSource(absSource) ? [] : [absSource],
          cudaFiles: isCudaSource(absSource) ? [absSource] : [],
          headerFiles: [],
          pyFiles: [],
          allCppCudaFiles: [absSource]
        };

    const dbAllIncludes = db ? mergeUniqueList(allIncludes, db.entries.flatMap(e => e.includeDirs)) : allIncludes;
    const structsMap = collectStructsFromFiles(collected.allCppCudaFiles, dbAllIncludes);
    const hostFindings = scanHostCudaFiles(collected.allCppCudaFiles, { includeSinks });
    const affineStrideFindings = collected.allCppCudaFiles.flatMap(fp => {
      try { return analyzeSourceAffineStrides(fs.readFileSync(fp, 'utf8'), fp); } catch { return []; }
    });

    // Zero-Probe Pre-Built Binary Path (`mode: 'binary-unprobed'`): binary exited 0 without `mousetrap_probe.h` JSON
    if (!rawMetrics || !Array.isArray(rawMetrics.runs) || rawMetrics.runs.length === 0) {
      const functions = [];
      const tuErrors = [];
      let toolchain = { compiler: 'static-scan', version: '0.5', arch: process.arch };

      const selectedCpp = collected.cppFiles.slice(0, 12);
      if (selectedCpp.length > 0) {
        let adapter = null;
        try { adapter = selectCpuAdapter(compiler, compilerPath); } catch (e) {
          tuErrors.push({ file: absSource, error: e.message });
        }
        if (adapter) {
          selectedCpp.forEach((tuPath, idx) => {
            const res = compileTuStaticFacts({
              tuPath,
              adapter,
              buildDir: path.join(effectiveBuildDir, `unprobed_tu_${idx}`),
              baseIncludeDirs: allIncludes,
              baseDefines: defines,
              baseStd: std,
              arch,
              compilerPath,
              db,
              structsMap
            });
            if (res.toolchain) toolchain = res.toolchain;
            if (!res.ok) {
              tuErrors.push({ file: path.basename(tuPath), error: res.error });
              return;
            }
            for (const f of res.fnFactsMap.values()) {
              if (f.found && f.fnName !== 'main') functions.push(f);
            }
          });
        }
      }

      const ncuReport = ncuCsvPath
        ? analyzeNcuCsvFile({
            csvPath: path.resolve(ncuCsvPath),
            sourceCsvPath: ncuSourceCsvPath ? path.resolve(ncuSourceCsvPath) : null,
            gpuPreset: resolvedPreset,
            arch: arch || resolvedPreset?.arch || null
          })
        : null;
      const ncuSourceOnly = (!ncuCsvPath && ncuSourceCsvPath)
        ? analyzeNcuSourceCsvFile(path.resolve(ncuSourceCsvPath))
        : null;
      const nsysReport = nsysCsvPath ? analyzeNsysCsvFile({ csvPath: path.resolve(nsysCsvPath) }) : null;

      let perfHotspots = [];
      const notes = [];
      if (autoProfile && !ncuReport && !nsysReport) {
        const perfRes = runLinuxPerfAutoProfile(absBin, parsedBinArgs);
        perfHotspots = perfRes.hotspots;
        if (!perfRes.ok && perfRes.warning) {
          notes.push(perfRes.warning);
        }
      }

      const mergedHealth = mergeSchemaHealth([
        ncuReport?.schemaHealth,
        nsysReport?.schemaHealth
      ]);
      const sourceSchemaHealth = ncuReport?.sourceSchemaHealth || ncuSourceOnly?.sourceSchemaHealth || null;
      const ncuWarnings = [
        ...(Array.isArray(ncuReport?.warnings) ? ncuReport.warnings : []),
        ...(Array.isArray(ncuSourceOnly?.warnings) ? ncuSourceOnly.warnings : [])
      ];
      const ncuUncertainty = [
        ...(Array.isArray(ncuReport?.uncertainty) ? ncuReport.uncertainty : []),
        ...(Array.isArray(ncuSourceOnly?.uncertainty) ? ncuSourceOnly.uncertainty : [])
      ];

      const report = {
        schema: 'mousetrap-ir/0.4',
        mode: 'binary-unprobed',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        binPath: absBin,
        binaryExitCode: exec.status,
        ...(db?.dbPath ? { compileCommandsPath: db.dbPath } : {}),
        gpuPreset: resolvedPreset,
        toolchain,
        functions,
        structs: [...structsMap.values()],
        hostFindings,
        summary: { suppressedSinksCount: hostFindings.suppressedSinksCount || 0 },
        affineStrideFindings,
        ...(ncuReport ? { ncu: ncuReport } : {}),
        ...(ncuSourceOnly?.ok && ncuSourceOnly.uncoalescedLines?.length ? { uncoalescedLines: ncuSourceOnly.uncoalescedLines } : {}),
        ...(sourceSchemaHealth ? { sourceSchemaHealth } : {}),
        ...(ncuWarnings.length > 0 ? { warnings: ncuWarnings } : {}),
        ...(ncuUncertainty.length > 0 ? { uncertainty: ncuUncertainty } : {}),
        ...(nsysReport ? { nsys: nsysReport } : {}),
        ...(perfHotspots.length > 0 ? { perfHotspots } : {}),
        ...(notes.length > 0 ? { notes } : {}),
        ...(mergedHealth ? { schemaHealth: mergedHealth } : {}),
        ...(tuErrors.length > 0 ? { tuErrors } : {})
      };
      return emitOutputs(report);
    }

    // Map stage IDs -> matching TU files so we compile ONLY the TUs containing probed stages
    const stageIds = new Set();
    for (const run of rawMetrics.runs) {
      for (const st of (run.stages || [])) {
        if (st?.id) stageIds.add(st.id);
      }
    }

    const matchedTus = [];
    for (const tuPath of collected.cppFiles) {
      let txt;
      try { txt = fs.readFileSync(tuPath, 'utf8').replace(/\r\n/g, '\n'); } catch { continue; }
      const fnMap = parseFunctions(txt);
      const hits = [...stageIds].filter(id => fnMap.has(id));
      if (hits.length > 0) matchedTus.push({ tuPath, hits });
    }
    // Fallback: if stage functions live in headers included by a TU, check compile_commands TUs
    if (matchedTus.length === 0 && collected.cppFiles.length > 0 && collected.cppFiles.length <= 4) {
      for (const tuPath of collected.cppFiles) matchedTus.push({ tuPath, hits: [] });
    }

    const adapter = selectCpuAdapter(compiler, compilerPath);
    const fnFactsMap = new Map();
    let toolchain = { compiler: adapter.id, version: 'unknown', arch: arch || (adapter.id === 'msvc' ? 'AVX2' : 'native') };
    const tuErrors = [];

    matchedTus.forEach(({ tuPath }, idx) => {
      const tuBuildDir = path.join(effectiveBuildDir, `bin_tu_${idx}`);
      const res = compileTuStaticFacts({
        tuPath,
        adapter,
        buildDir: tuBuildDir,
        baseIncludeDirs: allIncludes,
        baseDefines: defines,
        baseStd: std,
        arch,
        compilerPath,
        db,
        structsMap
      });
      if (res.toolchain) toolchain = res.toolchain;
      if (!res.ok) {
        tuErrors.push({ file: tuPath, error: res.error });
        return;
      }
      for (const [k, v] of res.fnFactsMap.entries()) {
        if (!fnFactsMap.has(k) || stageIds.has(k)) fnFactsMap.set(k, v);
      }
    });

    const analyzedRuns = rawMetrics.runs.map(run =>
      analyzeRun({ run, fnFactsMap, structsMap, peakBwGBs, domainCeilings, gpuPreset: resolvedPreset })
    );
    const autoDiff = analyzedRuns.length >= 2
      ? diffRuns(analyzedRuns[0], analyzedRuns[analyzedRuns.length - 1])
      : null;

    const report = {
      schema: 'mousetrap-ir/0.4',
      mode: 'runtime',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      binPath: absBin,
      ...(db?.dbPath ? { compileCommandsPath: db.dbPath } : {}),
      matchedTus: matchedTus.map(m => path.basename(m.tuPath)),
      gpuPreset: resolvedPreset,
      toolchain,
      peakBwGBs,
      domainCeilings,
      runs: analyzedRuns,
      diff: autoDiff,
      hostFindings,
      ...(hostFindings.lineagePaths?.length ? { lineagePaths: hostFindings.lineagePaths } : {}),
      ...(tuErrors.length > 0 ? { tuErrors } : {})
    };
    return emitOutputs(report);
  }

  // Multi-file project directory scan (`mousetrap analyze ./src --static` or directory target)
  if (sourceIsDir) {
    const collected = collectProjectSourceFiles(absSource);
    const db = loadCompileDatabase(absSource, compileCommandsPath);
    const dbAllIncludes = db ? mergeUniqueList(allIncludes, db.entries.flatMap(e => e.includeDirs)) : allIncludes;

    const structsMap = collectStructsFromFiles(collected.allCppCudaFiles, dbAllIncludes);
    const hostFindings = scanHostCudaFiles(collected.allCppCudaFiles, { includeSinks });
    const affineStrideFindings = collected.allCppCudaFiles.flatMap(fp => {
      try { return analyzeSourceAffineStrides(fs.readFileSync(fp, 'utf8'), fp); } catch { return []; }
    });

    const functions = [];
    const kernels = [];
    const tuErrors = [];
    let toolchain = null;

    // Select C++ TUs to statically inspect: prefer compile_commands.json entries, then files with loops
    const cppCandidates = [];
    const seenTu = new Set();
    for (const fp of collected.cppFiles) {
      if (db && lookupCompileFlags(db, fp)) {
        cppCandidates.push(fp);
        seenTu.add(fp);
      }
    }
    for (const fp of collected.cppFiles) {
      if (seenTu.has(fp)) continue;
      try {
        const txt = fs.readFileSync(fp, 'utf8');
        if (/\b(?:for|while)\s*\(/.test(txt)) {
          cppCandidates.push(fp);
          seenTu.add(fp);
        }
      } catch { /* ignore */ }
    }
    const maxTus = 12;
    const selectedCpp = cppCandidates.slice(0, maxTus);

    if (selectedCpp.length > 0) {
      let adapter = null;
      try { adapter = selectCpuAdapter(compiler, compilerPath); } catch (e) {
        tuErrors.push({ file: absSource, error: e.message });
      }
      if (adapter) {
        selectedCpp.forEach((tuPath, idx) => {
          const res = compileTuStaticFacts({
            tuPath,
            adapter,
            buildDir: path.join(effectiveBuildDir, `proj_tu_${idx}`),
            baseIncludeDirs: allIncludes,
            baseDefines: defines,
            baseStd: std,
            arch,
            compilerPath,
            db,
            structsMap
          });
          if (res.toolchain && !toolchain) toolchain = res.toolchain;
          if (!res.ok) {
            tuErrors.push({ file: path.basename(tuPath), error: res.error });
            return;
          }
          for (const f of res.fnFactsMap.values()) {
            if (f.found && f.fnName !== 'main') functions.push(f);
          }
        });
      }
    }

    // Optional CUDA `.cu` PTX/ptxas inspection when nvcc is installed
    if (collected.cudaFiles.length > 0 && resolveNvccToolchain()) {
      for (const cuPath of collected.cudaFiles.slice(0, 6)) {
        const dbFlags = lookupCompileFlags(db, cuPath);
        const cuRes = compileCuda({
          sourcePath: cuPath,
          buildDir: path.join(effectiveBuildDir, `proj_cu_${path.basename(cuPath, '.cu')}`),
          includeDirs: mergeUniqueList(allIncludes, dbFlags?.includeDirs || []),
          defines: mergeUniqueList(defines, dbFlags?.defines || []),
          std: dbFlags?.std || std,
          arch: arch || dbFlags?.arch || resolvedPreset?.arch || 'sm_86',
          compilerPath,
          blockDim,
          dynamicSmemBytes
        });
        if (cuRes.ok) {
          for (const k of cuRes.kernels) kernels.push({ ...k, sourceFile: path.basename(cuPath) });
        } else {
          tuErrors.push({ file: path.basename(cuPath), error: cuRes.error });
        }
      }
    }

    // Python files in directory (static AST + project LUT scan)
    const pythonSummaries = [];
    for (const pyPath of collected.pyFiles.slice(0, 12)) {
      try {
        const scanResult = scanPythonFile({ sourcePath: pyPath, pythonBin });
        const loadedLut = loadLutRules({ lutPaths, sourcePath: pyPath, autoDiscover: true });
        const lutResult = matchPythonLut(scanResult, loadedLut);
        const diag = diagnosePython({ sourcePath: pyPath, scanResult, lutResult, kineto: null, includeSinks });
        pythonSummaries.push({
          file: path.basename(pyPath),
          path: pyPath,
          verdict: diag.verdict,
          staticCandidateCount: diag.summary.staticCandidateCount,
          opChainCount: diag.summary.opChainCount,
          priorities: diag.priorities
        });
      } catch (e) {
        tuErrors.push({ file: path.basename(pyPath), error: e.message });
      }
    }

    const report = {
      schema: 'mousetrap-ir/0.4',
      mode: 'project-static',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      compileCommandsPath: db?.dbPath || null,
      filesScanned: {
        cpp: collected.cppFiles.length,
        cuda: collected.cudaFiles.length,
        headers: collected.headerFiles.length,
        python: collected.pyFiles.length,
        compiledTus: selectedCpp.length,
        total: collected.allCppCudaFiles.length + collected.pyFiles.length
      },
      toolchain: toolchain || { compiler: 'static-scan', version: '0.4', arch: process.arch },
      gpuPreset: resolvedPreset,
      functions,
      structs: [...structsMap.values()],
      kernels,
      hostFindings,
      lineagePaths: hostFindings.lineagePaths || [],
      summary: { suppressedSinksCount: hostFindings.suppressedSinksCount || 0 },
      affineStrideFindings,
      pythonSummaries,
      ...(tuErrors.length > 0 ? { tuErrors } : {})
    };
    return emitOutputs(report);
  }

  // Standalone JSON profiler path: Kineto Chrome Trace, Scalene JSON, py-spy Speedscope JSON, or cProfile JSON
  if (isJsonSource(absSource) || profiler === 'kineto' || profiler === 'scalene' || profiler === 'py-spy' || profiler === 'speedscope' || profiler === 'cprofile') {
    const rawText = fs.readFileSync(absSource, 'utf8');
    const parsedJson = JSON.parse(rawText.replace(/^\uFEFF/, ''));
    if (profiler === 'kineto' || (profiler === 'auto' && isKinetoTraceObject(parsedJson))) {
      const kineto = analyzeKinetoTraceFile({
        tracePath: absSource,
        gpuPreset: resolvedPreset,
        arch: arch || resolvedPreset?.arch || null
      });
      const diag = diagnosePython({ sourcePath: null, scanResult: null, lutResult: null, kineto });
      return emitOutputs({
        schema: 'mousetrap-ir/0.4',
        mode: 'python',
        submode: 'kineto-only',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        gpuPreset: resolvedPreset,
        ...diag
      });
    }
    if (profiler === 'scalene' || profiler === 'py-spy' || profiler === 'speedscope' || profiler === 'cprofile' || isScaleneJsonObject(parsedJson) || isSpeedscopeJsonObject(parsedJson) || isCProfileJsonObject(parsedJson)) {
      const cpuProf = analyzeCpuProfFile({ profPath: absSource, format: profiler === 'auto' ? 'auto' : profiler });
      const diag = diagnosePython({ sourcePath: null, scanResult: null, lutResult: null, cpuProf });
      return emitOutputs({
        schema: 'mousetrap-ir/0.4',
        mode: 'python',
        submode: `${cpuProf.profiler}-only`,
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        gpuPreset: resolvedPreset,
        ...diag
      });
    }
    throw new Error(`Unrecognized JSON profiler format: ${absSource} (expected Kineto traceEvents, Scalene JSON, py-spy Speedscope JSON, or mousetrap-cprofile/1 JSON).`);
  }

  // Standalone torch._dynamo log path (`analyze explain.txt --profiler dynamo` or auto-detected `.log`/`.txt`)
  if (profiler === 'dynamo' || (isTextLogSource(absSource) && isDynamoLogText(fs.readFileSync(absSource, 'utf8').slice(0, 8192)))) {
    const dynamo = analyzeDynamoLogFile({ logPath: absSource });
    const diag = diagnosePython({ sourcePath: null, scanResult: null, lutResult: null, dynamo });
    return emitOutputs({
      schema: 'mousetrap-ir/0.4',
      mode: 'python',
      submode: 'dynamo-only',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      ...diag
    });
  }

  // Python path (`.py`):
  //   - `--static`: AST + 6-Trait Mechanical LUT (static-heuristic + uncertainty)
  //   - `--kineto` / `--dynamo-log` / `--scalene` / `--pyspy`: Profiler-First -> AST + LUT fusion
  //   - Otherwise: if script imports `mousetrap_probe`, run it to collect stage metrics; else static scan.
  if (isPythonSource(absSource)) {
    const scanResult = scanPythonFile({ sourcePath: absSource, pythonBin });
    const loadedLut = loadLutRules({ lutPaths, sourcePath: absSource, autoDiscover: true });
    const lutResult = matchPythonLut(scanResult, loadedLut);

    if (kinetoPath || dynamoLogPath || scalenePath || pyspyPath || cprofilePath || profileCpu) {
      const kineto = kinetoPath
        ? analyzeKinetoTraceFile({
            tracePath: path.resolve(kinetoPath),
            gpuPreset: resolvedPreset,
            arch: arch || resolvedPreset?.arch || null
          })
        : null;
      const dynamo = dynamoLogPath ? analyzeDynamoLogFile({ logPath: path.resolve(dynamoLogPath) }) : null;
      let cpuProf = null;
      if (scalenePath) {
        cpuProf = analyzeCpuProfFile({ profPath: path.resolve(scalenePath), format: 'scalene' });
      } else if (pyspyPath) {
        cpuProf = analyzeCpuProfFile({ profPath: path.resolve(pyspyPath), format: 'py-spy' });
      } else if (cprofilePath) {
        cpuProf = analyzeCpuProfFile({ profPath: path.resolve(cprofilePath), format: 'cprofile' });
      } else if (profileCpu) {
        const py = resolvePythonInterpreter(pythonBin);
        if (!py) {
          throw new Error('`--profile-cpu` requires a Python 3 interpreter (pass --python <path>).');
        }
        const tmpProf = path.join(os.tmpdir(), `mousetrap_cprof_${process.pid}_${Date.now()}.json`);
        const sep = process.platform === 'win32' ? ';' : ':';
        const env = {
          ...process.env,
          PYTHONDONTWRITEBYTECODE: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTHONPATH: process.env.PYTHONPATH ? `${PROBE_INCLUDE_DIR}${sep}${process.env.PYTHONPATH}` : PROBE_INCLUDE_DIR
        };
        const runner = [
          'import os, runpy, sys',
          'out_p, sc_p = sys.argv[1], sys.argv[2]',
          'sys.argv = [sc_p]',
          'sys.path.insert(0, os.path.dirname(os.path.abspath(sc_p)))',
          'import mousetrap_probe as _mt',
          'with _mt.cprofile_capture(out_p, include_threads=True, target_files=[sc_p]):',
          '    runpy.run_path(sc_p, run_name="__main__")'
        ].join('\n');
        try {
          const exec = spawnSync(py.bin, [...py.prefixArgs, '-B', '-c', runner, tmpProf, absSource], {
            cwd: path.dirname(absSource),
            env,
            encoding: 'utf8',
            maxBuffer: 16 * 1024 * 1024,
            windowsHide: true
          });
          if (exec.status !== 0) {
            throw new Error(`Python --profile-cpu execution failed (exit ${exec.status}):\n${exec.stderr || exec.stdout}`);
          }
          cpuProf = analyzeCpuProfFile({ profPath: tmpProf, format: 'cprofile' });
        } finally {
          try { if (fs.existsSync(tmpProf)) fs.unlinkSync(tmpProf); } catch {}
        }
      }
      const diag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, kineto, dynamo, cpuProf, includeSinks });
      const report = {
        schema: 'mousetrap-ir/0.4',
        mode: 'python',
        submode: 'profiler-fused',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        ...(kinetoPath ? { kinetoPath: path.resolve(kinetoPath) } : {}),
        ...(dynamoLogPath ? { dynamoLogPath: path.resolve(dynamoLogPath) } : {}),
        ...(scalenePath ? { scalenePath: path.resolve(scalenePath) } : {}),
        ...(pyspyPath ? { pyspyPath: path.resolve(pyspyPath) } : {}),
        ...(cprofilePath ? { cprofilePath: path.resolve(cprofilePath) } : {}),
        ...(profileCpu ? { profileCpu: true } : {}),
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
        const pyDiag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, probeRuns: analyzedRuns, includeSinks });
        const report = {
          schema: 'mousetrap-ir/0.4',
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
          pythonAnalysis: pyDiag,
          pythonStatic: pyDiag
        };
        return emitOutputs(report);
      }
    }

    const diag = diagnosePython({ sourcePath: absSource, scanResult, lutResult, kineto: null, includeSinks });
    const report = {
      schema: 'mousetrap-ir/0.4',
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
    const rawHead = fs.readFileSync(absSource, 'utf8').slice(0, 4096);
    const kind = (profiler === 'ncu' || profiler === 'nsys')
      ? profiler
      : (
          isNcuSourceCsv(rawHead) ||
          isNcuErrorOutput(rawHead) ||
          (/kernel name/i.test(rawHead) && (/metric name/i.test(rawHead) || /gpu__time_duration|sm__throughput|dram(?:__|_)?throughput|hbm__throughput|l1tex__|block size|grid size/i.test(rawHead)))
            ? 'ncu'
            : 'nsys'
        );
    if (kind === 'ncu') {
      const ncu = analyzeNcuCsvFile({
        csvPath: absSource,
        sourceCsvPath: ncuSourceCsvPath ? path.resolve(ncuSourceCsvPath) : null,
        gpuPreset: resolvedPreset,
        arch: arch || resolvedPreset?.arch || null
      });
      const report = {
        schema: 'mousetrap-ir/0.4',
        mode: 'ncu',
        generatedAt: new Date().toISOString(),
        sourceFile: path.basename(absSource),
        sourcePath: absSource,
        gpuPreset: resolvedPreset,
        totalDurationUs: ncu.totalDurationUs,
        kernels: ncu.kernels,
        ...(ncu.uncoalescedLines ? { uncoalescedLines: ncu.uncoalescedLines } : {}),
        ...(ncu.sourceSchemaHealth ? { sourceSchemaHealth: ncu.sourceSchemaHealth } : {}),
        ...(Array.isArray(ncu.warnings) && ncu.warnings.length > 0 ? { warnings: ncu.warnings } : {}),
        ...(Array.isArray(ncu.uncertainty) && ncu.uncertainty.length > 0 ? { uncertainty: ncu.uncertainty } : {}),
        schemaHealth: ncu.schemaHealth
      };
      return emitOutputs(report);
    }
    const nsys = analyzeNsysCsvFile({ csvPath: absSource });
    const report = {
      schema: 'mousetrap-ir/0.4',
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
    const isPtxInput = isPtxSource(absSource) || compiler === 'ptx';
    const targetArch = arch || (isPtxInput ? explicitPreset?.arch : resolvedPreset?.arch) || null;
    const hasPreCapturedTrace = Boolean(systemTracePath || systemMetricsPath || accelTracePath);
    const canFallbackWithoutNvcc = Boolean(!isPtxInput && staticOnly && hasPreCapturedTrace);
    let cuRes;
    let nvccFallbackWarning = null;
    if (isPtxInput) {
      cuRes = analyzePtxFile({
        sourcePath: absSource,
        ptxasLogPath: ptxasLogPath ? path.resolve(ptxasLogPath) : null,
        arch: arch || null,
        blockDim,
        dynamicSmemBytes
      });
    } else if (canFallbackWithoutNvcc) {
      try {
        cuRes = compileCuda({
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
      } catch (err) {
        cuRes = { ok: false, error: err?.message || String(err) };
      }
      if (!cuRes.ok && /nvcc|not found|ENOENT|cannot find|unavailable/i.test(String(cuRes.error || ''))) {
        nvccFallbackWarning = 'nvcc unavailable on host PATH; PTX static compilation skipped while running inline-marker and trace analysis.';
        cuRes = {
          ok: true,
          toolchain: { compiler: 'nvcc-unavailable', version: 'fallback', arch: targetArch || 'sm_86' },
          kernels: [],
          ptxStatus: 'skipped-no-nvcc',
          partial: true
        };
      }
    } else {
      cuRes = compileCuda({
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
    }
    if (!cuRes.ok) throw new Error(cuRes.error);
    const ncuReport = ncuCsvPath
      ? analyzeNcuCsvFile({
          csvPath: path.resolve(ncuCsvPath),
          ptxKernels: cuRes.kernels,
          sourceCsvPath: ncuSourceCsvPath ? path.resolve(ncuSourceCsvPath) : null,
          gpuPreset: resolvedPreset,
          arch: targetArch
        })
      : null;
    const ncuSourceOnly = (!ncuCsvPath && ncuSourceCsvPath)
      ? analyzeNcuSourceCsvFile(path.resolve(ncuSourceCsvPath))
      : null;
    const nsysReport = nsysCsvPath ? analyzeNsysCsvFile({ csvPath: path.resolve(nsysCsvPath) }) : null;
    const mergedHealth = mergeSchemaHealth([ncuReport?.schemaHealth, nsysReport?.schemaHealth]);
    const sourceSchemaHealth = ncuReport?.sourceSchemaHealth || ncuSourceOnly?.sourceSchemaHealth || null;
    const ncuWarnings = [
      ...(nvccFallbackWarning ? [nvccFallbackWarning] : []),
      ...(Array.isArray(ncuReport?.warnings) ? ncuReport.warnings : []),
      ...(Array.isArray(ncuSourceOnly?.warnings) ? ncuSourceOnly.warnings : [])
    ];
    const ncuUncertainty = [
      ...(nvccFallbackWarning ? [nvccFallbackWarning] : []),
      ...(Array.isArray(ncuReport?.uncertainty) ? ncuReport.uncertainty : []),
      ...(Array.isArray(ncuSourceOnly?.uncertainty) ? ncuSourceOnly.uncertainty : [])
    ];
    const cudaSrcText = isCudaSource(absSource) ? fs.readFileSync(absSource, 'utf8') : '';
    const hostFindings = isCudaSource(absSource)
      ? scanHostCudaSource({ sourceText: cudaSrcText, filePath: absSource, includeSinks })
      : [];
    const affineStrideFindings = isCudaSource(absSource)
      ? analyzeSourceAffineStrides(cudaSrcText, absSource)
      : [];
    const report = {
      schema: 'mousetrap-ir/0.4',
      mode: 'cuda',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      toolchain: cuRes.toolchain,
      ...(cuRes.ptxStatus ? { ptxStatus: cuRes.ptxStatus } : {}),
      ...(cuRes.partial ? { partial: true } : {}),
      ...(Array.isArray(cuRes.diagnostics) && cuRes.diagnostics.length > 0 ? { diagnostics: cuRes.diagnostics } : {}),
      kernels: cuRes.kernels,
      hostFindings,
      lineagePaths: hostFindings.lineagePaths || [],
      summary: { suppressedSinksCount: hostFindings.suppressedSinksCount || 0 },
      affineStrideFindings,
      ...(mergedHealth ? { schemaHealth: mergedHealth } : {}),
      ...(sourceSchemaHealth ? { sourceSchemaHealth } : {}),
      ...(ncuWarnings.length > 0 ? { warnings: ncuWarnings } : {}),
      ...(ncuUncertainty.length > 0 ? { uncertainty: ncuUncertainty } : {}),
      ...(ncuSourceOnly?.ok && ncuSourceOnly.uncoalescedLines?.length ? { uncoalescedLines: ncuSourceOnly.uncoalescedLines } : {}),
      ...(ncuReport ? { ncu: ncuReport } : {}),
      ...(nsysReport ? { nsys: nsysReport } : {})
    };
    return emitOutputs(report);
  }

  const srcText = fs.readFileSync(absSource, 'utf8').replace(/\r\n/g, '\n');
  const srcLines = srcText.split('\n');

  const singleDb = compileCommandsPath ? loadCompileDatabase(absSource, compileCommandsPath) : loadCompileDatabase(absSource, null);
  const singleDbFlags = lookupCompileFlags(singleDb, absSource);
  const effectiveIncludes = mergeUniqueList(allIncludes, singleDbFlags?.includeDirs || []);
  const effectiveDefines = mergeUniqueList(defines, singleDbFlags?.defines || []);
  const effectiveStd = singleDbFlags?.std || std;

  const adapter = selectCpuAdapter(compiler, compilerPath);
  const comp = adapter.compile({
    sourcePath: absSource,
    buildDir: effectiveBuildDir,
    includeDirs: effectiveIncludes,
    extraFlags: buildAdapterExtraFlags(adapter.id, effectiveDefines, effectiveStd),
    arch: arch || (adapter.id === 'msvc' ? 'AVX2' : 'native'),
    linkExe: !staticOnly,
    compilerPath
  });
  if (!comp.ok) {
    throw new Error(comp.error);
  }

  const structsMap = scanIncludedStructs(srcText, absSource, effectiveIncludes);
  const hostFindings = scanHostCudaSource({ sourceText: srcText, filePath: absSource, includeSinks });
  const affineStrideFindings = analyzeSourceAffineStrides(srcText, absSource);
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
      schema: 'mousetrap-ir/0.4',
      mode: 'static',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      toolchain: comp.toolchain,
      functions: [...fnFactsMap.values()].filter(f => f.found && f.fnName !== 'main'),
      structs: [...structsMap.values()],
      hostFindings,
      lineagePaths: hostFindings.lineagePaths || [],
      summary: { suppressedSinksCount: hostFindings.suppressedSinksCount || 0 },
      affineStrideFindings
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
      schema: 'mousetrap-ir/0.4',
      mode: 'runtime',
      generatedAt: new Date().toISOString(),
      sourceFile: path.basename(absSource),
      sourcePath: absSource,
      gpuPreset: resolvedPreset,
      toolchain: comp.toolchain,
      peakBwGBs,
      domainCeilings,
      runs: analyzedRuns,
      diff: autoDiff,
      hostFindings
    };
  }

  return emitOutputs(report);
}

function extractComparableRun(ir) {
  if (!ir || typeof ir !== 'object') {
    return { id: 'unknown', wallUs: 0, stages: [], priorities: [] };
  }
  if (Array.isArray(ir.runs) && ir.runs.length > 0) {
    return ir.runs[ir.runs.length - 1];
  }
  if (Array.isArray(ir.stages)) {
    return ir;
  }

  const isPythonIr = ir.mode === 'python' || Boolean(ir.kineto || ir.cpuProfile || ir.pythonAnalysis || ir.summary?.cpuProf || ir.summary?.traceWallUs != null);
  if (isPythonIr) {
    const pyRoot = ir.pythonAnalysis || ir;
    const kinetoSum = ir.kineto?.summary || ir.kineto || pyRoot.summary || {};
    const cpuSum = ir.cpuProfile?.summary || ir.cpuProfile || pyRoot.summary?.cpuProf || {};
    const wallUs = Number(kinetoSum.traceWallUs ?? cpuSum.totalWallUs ?? 0) || 0;
    const priorities = Array.isArray(pyRoot.priorities) ? pyRoot.priorities : [];

    const hasKinetoMetrics =
      kinetoSum.traceWallUs != null ||
      kinetoSum.totalSyncUs != null ||
      kinetoSum.totalAtenCopyUs != null ||
      kinetoSum.kernelInstances != null ||
      kinetoSum.gpuBusyUs != null;

    const stages = [];
    if (hasKinetoMetrics) {
      const syncUs = Number(kinetoSum.totalSyncUs || 0);
      const copyUs = Number(kinetoSum.totalAtenCopyUs || 0);
      const gpuUs = Number(kinetoSum.gpuBusyUs ?? kinetoSum.totalGpuKernelUs ?? 0);
      const kernelInstances = Number(kinetoSum.kernelInstances || 0);
      stages.push(
        {
          id: 'cuda_sync',
          role: 'cuda_sync',
          us: syncUs,
          waitUs: syncUs,
          facts: {},
          diagnosis: { verdict: syncUs > 0 ? 'PY_IMPLICIT_GPU_SYNC' : 'CLEAN' }
        },
        {
          id: 'aten_copy',
          role: 'aten_copy',
          us: copyUs,
          facts: {},
          diagnosis: { verdict: copyUs > 0 ? 'PY_PAGEABLE_OR_HIDDEN_COPY' : 'CLEAN' }
        },
        {
          id: 'gpu_kernels',
          role: 'gpu_kernels',
          us: gpuUs,
          gpuLaunches: kernelInstances,
          facts: {},
          diagnosis: { verdict: pyRoot.verdict || priorities[0]?.verdict || 'GPU_KERNELS' }
        }
      );
    } else if (priorities.length > 0) {
      for (const p of priorities.slice(0, 5)) {
        const estUs = wallUs > 0 && p.wallSharePct != null ? +((Number(p.wallSharePct) / 100) * wallUs).toFixed(2) : 0;
        const stageId = p.target || p.func || p.verdict || 'python_hot';
        stages.push({
          id: stageId,
          role: stageId,
          us: estUs,
          facts: {},
          diagnosis: { verdict: p.verdict || '-' }
        });
      }
    }

    const syncCallsFromPriorities = priorities.some(p => typeof p.syncCalls === 'number')
      ? priorities.reduce((acc, p) => acc + Number(p.syncCalls || 0), 0)
      : null;
    const syncCalls = kinetoSum.syncCalls != null ? Number(kinetoSum.syncCalls) : syncCallsFromPriorities;
    const kernelInstances = kinetoSum.kernelInstances != null ? Number(kinetoSum.kernelInstances) : null;
    const totalSyncUs = kinetoSum.totalSyncUs != null ? Number(kinetoSum.totalSyncUs) : null;
    const totalAtenCopyUs = kinetoSum.totalAtenCopyUs != null ? Number(kinetoSum.totalAtenCopyUs) : null;
    const gpuBusyUs = kinetoSum.gpuBusyUs != null ? Number(kinetoSum.gpuBusyUs) : null;
    const verdict = pyRoot.verdict || priorities[0]?.verdict || null;
    const agentPlanStatus = ir.agentPlan?.status || null;

    return {
      id: ir.sourceFile || 'python-profile',
      name: ir.sourceFile || 'python-profile',
      wallUs,
      ...(kernelInstances != null ? { gpuLaunches: kernelInstances } : {}),
      stages,
      priorities,
      verdict,
      agentPlanStatus,
      pythonMetrics: {
        totalSyncUs,
        syncCalls,
        totalAtenCopyUs,
        kernelInstances,
        gpuBusyUs,
        verdict,
        agentPlanStatus
      },
      ...(ir.equivalence ? { equivalence: ir.equivalence } : {}),
      ...(ir.pass === false ? { pass: false } : {})
    };
  }

  if (ir.accelAnalysis) {
    const accel = ir.accelAnalysis;
    const s = accel.summary || {};
    return {
      id: ir.sourceFile || accel.profileName || 'accel',
      name: ir.sourceFile || accel.profileName || 'accel',
      wallUs: Number(s.steadyWallUs || s.traceWallUs || 0),
      stages: [],
      priorities: accel.verdict ? [{ target: accel.target?.name || accel.profileName || 'accelerator', verdict: accel.verdict }] : [],
      verdict: accel.verdict || null,
      ...(ir.equivalence ? { equivalence: ir.equivalence } : {}),
      ...(ir.pass === false ? { pass: false } : {})
    };
  }

  if (ir.systemHarmony) {
    const sys = ir.systemHarmony;
    const bn = sys.evidence?.bottleneckStage;
    return {
      id: ir.sourceFile || sys.profileName || 'system-harmony',
      name: ir.sourceFile || sys.profileName || 'system-harmony',
      wallUs: Number(sys.wallUs || 0),
      stages: [],
      priorities: bn ? [{ target: bn.id, verdict: sys.status }] : [],
      verdict: sys.status || null,
      ...(ir.equivalence ? { equivalence: ir.equivalence } : {}),
      ...(ir.pass === false ? { pass: false } : {})
    };
  }

  return {
    id: ir.sourceFile || 'report',
    name: ir.sourceFile || 'report',
    wallUs: Number(ir.wallUs || 0),
    stages: [],
    priorities: Array.isArray(ir.priorities) ? ir.priorities : [],
    ...(ir.equivalence ? { equivalence: ir.equivalence } : {}),
    ...(ir.pass === false ? { pass: false } : {})
  };
}

function attachAccelDiff(diff, baseIr, headIr) {
  if (!diff || !baseIr?.accelAnalysis || !headIr?.accelAnalysis) return diff;
  const accelMetricDiff = diffAccelReports(baseIr.accelAnalysis, headIr.accelAnalysis);
  diff.accelMetricDiff = accelMetricDiff;
  for (const r of accelMetricDiff.regressions) diff.regressions.push(r);
  for (const imp of accelMetricDiff.improvements) diff.improvements.push(imp);
  return diff;
}

function attachSystemHarmonyDiff(diff, baseIr, headIr) {
  if (!diff || !baseIr?.systemHarmony || !headIr?.systemHarmony) return diff;
  const systemHarmonyDiff = diffSystemHarmony(baseIr.systemHarmony, headIr.systemHarmony);
  diff.systemHarmonyDiff = systemHarmonyDiff;
  if (systemHarmonyDiff.contractWeakened) {
    diff.contractWeakened = true;
    const prev = Array.isArray(diff.contractWeakeningReasons) ? diff.contractWeakeningReasons : [];
    diff.contractWeakeningReasons = [...prev, ...(systemHarmonyDiff.contractWeakeningReasons || [])];
  }
  for (const r of systemHarmonyDiff.regressions) diff.regressions.push(r);
  for (const g of systemHarmonyDiff.tradeoffLedger?.gains || []) diff.improvements.push(g);
  return diff;
}

export function runDiffFiles(baseJsonPath, headJsonPath, ledgerOpts = null) {
  const base = JSON.parse(fs.readFileSync(path.resolve(baseJsonPath), 'utf8'));
  const head = JSON.parse(fs.readFileSync(path.resolve(headJsonPath), 'utf8'));
  const baseRun = extractComparableRun(base);
  const headRun = extractComparableRun(head);
  const diff = attachSystemHarmonyDiff(attachAccelDiff(diffRuns(baseRun, headRun), base, head), base, head);
  if (ledgerOpts?.recordLedgerPath) {
    const targetLedger = ledgerOpts.recordLedgerPath === true ? DEFAULT_LEDGER_PATH : ledgerOpts.recordLedgerPath;
    const entry = buildLedgerEntry({
      report: head,
      diff,
      gateExitCode: diff.regressions.length > 0 ? 2 : 0,
      reasons: diff.regressions,
      outcome: ledgerOpts.outcome || null,
      decidedBy: ledgerOpts.decidedBy || null,
      decisionNote: ledgerOpts.decisionNote || null,
      workloadId: ledgerOpts.workloadId || null
    });
    appendLedgerEntry(targetLedger, entry);
  }
  return { diff, markdown: formatDiffMarkdown(diff) };
}

export function runCheck({
  baselinePath = null,
  maxArchDefects = 0,
  allowSafetyBlocks = false,
  recordLedgerPath = null,
  decisionNote = null,
  decidedBy = null,
  outcome = null,
  workloadId = null,
  ...analyzeOpts
}) {
  const { report, markdown: baseMarkdown } = runAnalysis({ ...analyzeOpts, recordLedgerPath: null });
  let diff = null;
  if (baselinePath) {
    const absBase = path.resolve(baselinePath);
    if (!fs.existsSync(absBase)) {
      throw new Error(`Baseline IR JSON not found: ${absBase}`);
    }
    const base = JSON.parse(fs.readFileSync(absBase, 'utf8'));
    const baseRun = extractComparableRun(base);
    const headRun = extractComparableRun(report);
    if (baseRun && headRun) {
      diff = attachSystemHarmonyDiff(attachAccelDiff(diffRuns(baseRun, headRun), base, report), base, report);
    }
  }

  const gate = evaluateCheckGate({ report, diff, maxArchDefects, allowSafetyBlocks });
  let ledgerRecord = null;
  if (recordLedgerPath) {
    const targetLedger = recordLedgerPath === true ? DEFAULT_LEDGER_PATH : recordLedgerPath;
    const entry = buildLedgerEntry({
      report,
      diff,
      gateExitCode: gate.exitCode,
      reasons: gate.reasons,
      outcome,
      decidedBy,
      decisionNote,
      workloadId
    });
    ledgerRecord = appendLedgerEntry(targetLedger, entry);
  }
  const headerLines = [
    `## MouseTrap Check Gate: **${gate.pass ? 'PASS' : `FAIL (exit ${gate.exitCode})`}** | Plan Status: \`${gate.agentPlan.status}\``
  ];
  if (gate.reasons.length > 0) {
    for (const r of gate.reasons) headerLines.push(`- **Gate Failure**: ${r}`);
  }
  headerLines.push('');
  const diffMd = diff ? `${formatDiffMarkdown(diff)}\n` : '';
  const markdown = `${headerLines.join('\n')}\n${diffMd}${baseMarkdown}`;

  return {
    pass: gate.pass,
    exitCode: gate.exitCode,
    reasons: gate.reasons,
    highArchDefectCount: gate.highArchDefectCount,
    criticalKernelDefectCount: gate.criticalKernelDefectCount,
    agentPlan: gate.agentPlan,
    ...(ledgerRecord ? { ledgerEntry: ledgerRecord.entry, ledgerPath: ledgerRecord.path } : {}),
    report,
    diff,
    markdown
  };
}
