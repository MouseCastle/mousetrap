#!/usr/bin/env node
/**
 * mousetrap · Deterministic Performance Safety Gate & Cross-Layer Evidence Engine CLI (C++/CUDA/Nsight/Python)
 *
 * Commands:
 *   mousetrap analyze <file_or_dir> [options]
 *   mousetrap check <file_or_dir> [options] [--baseline <base.json>]
 *   mousetrap diff <base.json> <head.json> [--json]
 *   mousetrap mcp
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runAnalysis, runDiffFiles, runCheck } from './core/engine.mjs';
import { inspectLedger, formatLedgerMarkdown, exportLedgerHtml, DEFAULT_LEDGER_PATH } from './core/evidence-ledger.mjs';
import { startMcpServer } from './mcp/server.mjs';
import { DEFAULT_PEAK_BW_GBS } from './analyzer/roofline.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LUT_TEMPLATES_DIR = path.resolve(__dirname, '..', 'templates', 'lut');
const AGENT_TEMPLATES_DIR = path.resolve(__dirname, '..', 'templates', 'agent');
let CLI_VERSION = '0.11.0';
try {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', 'package.json'), 'utf8'));
  if (pkg?.version) CLI_VERSION = pkg.version;
} catch { /* fallback */ }

function usage() {
  console.log(`MouseTrap v${CLI_VERSION} — Deterministic Performance Safety Gate & Cross-Layer Evidence Engine (C++/CUDA/Nsight/Python · CLI + MCP)

Usage:
  node cli.mjs analyze <file_or_dir> [options]
    --compiler <name>      auto | msvc | clang | gcc | cuda | ptx
    --profiler <name>      auto | ncu | nsys | kineto | dynamo | scalene | py-spy | cprofile
    --compile-commands <p> Path to CMake compile_commands.json (auto-discovered if omitted)
    --bin <exePath>        Execute pre-built benchmark binary and fuse metrics with source TUs (zero-probe fallback supported)
    --bin-args <str>       Optional CLI arguments passed to --bin executable
    --auto-profile         On unprobed --bin on Linux, attempt perf record/report srcline fusion (graceful fallback)
    --arch <target>        e.g. AVX2, native, apple-m3, sm_80, sm_86, sm_90
    --gpu-preset <name>    l4 | rtx4090 | a100 | h100 | h100pcie | b200
    --live-hw              Query local nvidia-smi to auto-calibrate PCIe/SXM, clock throttling, & PCIe link ceilings
    --no-live-hw           Disable automatic live nvidia-smi hardware probing on GPU workloads
    --include-sinks        Include observability-guarded debug/logging/periodic sinks in findings (hidden by default)
    --include <dir>        Extra include directory (repeatable)
    --define|-D <MACRO>    Preprocessor macro define (repeatable)
    --std <ver>            C++ standard for nvcc (default c++17)
    --build-dir <dir>      Build artifacts directory
    --block-dim <N>        CUDA threads/block override for occupancy model
    --dynamic-smem <bytes> CUDA dynamic shared memory bytes for occupancy model
    --ptxas-log <file>     Optional ptxas -v log paired with a .ptx input
    --ncu-csv <file>       Optional Nsight Compute (--csv) export to fuse with .cu/.ptx/--bin
    --ncu-source-csv <f>   Optional Nsight Compute (--csv --page source) export for per-line coalescing attribution
    --nsys-csv <file>      Optional Nsight Systems (stats --format csv) export
    --kineto <file.json>   Optional PyTorch Kineto Chrome Trace JSON to fuse with .py
    --dynamo-log <file>    Optional torch._dynamo.explain() / TORCH_LOGS output to fuse with .py
    --scalene <file.json>  Optional Scalene JSON profile to fuse with .py
    --pyspy <file.json>    Optional py-spy Speedscope JSON profile to fuse with .py
    --cprofile <file.json> Optional mousetrap-cprofile/1 JSON profile to fuse with .py
    --accel-trace <json>   Optional accelerator Chrome Trace JSON ({ traceEvents } or top-level array)
    --accel-profile <json> Optional declarative accelerator profile JSON (mousetrap-accel/1)
    --accel-ir <file>      Optional accelerator IR text/JSON (.mlir, .hlo, or mousetrap-accel-ir/1 .json)
    --system-trace <json>  Optional multi-PID/TID system Chrome Trace JSON for System Harmony analysis
    --system-metrics <j>   Optional pre-aggregated system metrics JSON (mousetrap-system-metrics/1)
    --system-profile <j>   Optional declarative system topology & SLO profile JSON (mousetrap-system/1)
    --record-ledger [p]    Opt-in: append compact 6-block record to NDJSON ledger (default ${DEFAULT_LEDGER_PATH})
    --decision-note <txt>  Optional decision rationale stored in ledger judgment.decisionNote
    --decided-by <who>     Optional ledger decider: machine | human | agent
    --outcome <status>     Optional ledger outcome: baseline | accepted | rejected_by_gate | rejected_by_tradeoff
    --workload-id <id>     Optional explicit workload fingerprint seed for ledger comparability
    --profile-cpu          Run .py under zero-dependency stdlib cProfile and fuse with AST + LUT
    --lut <file.json>      Declarative project LUT JSON file (repeatable; auto-discovers .mousetrap.lut.json)
    --python <path>        Optional Python 3 interpreter path for .py AST scan / execution
    --static               Static scan only (no execution)
    --peak-bw <GB/s>       Host DRAM peak BW reference (default ${DEFAULT_PEAK_BW_GBS})
    --numa-bw <GB/s>       Cross-NUMA remote BW reference (default 24)
    --bar-bw <GB/s>        PCIe BAR/DMA BW reference (default 12)
    --vram-bw <GB/s>       Device VRAM/HBM peak BW reference
    --nvlink-bw <GB/s>     NVLink peak BW reference
    --out <file.json>      Save full structured IR JSON
    --export-html <file>   Export static single-file HTML report
    --json                 Print IR JSON to stdout instead of Markdown

  node cli.mjs check <file_or_dir> [analyze options] [--baseline <base.json>] [--max-arch-defects <N=0>] [--json]
    Exits: 0 = pass | 1 = NO_USABLE_EVIDENCE / incomplete schema / safety block | 2 = SEMANTIC_DRIFT, CONTRACT_WEAKENED, or regression vs --baseline | 3 = high-severity arch defect exceeded
  node cli.mjs diff <base.json> <head.json> [--json] [--record-ledger [path]] [--outcome <o>] [--decision-note <txt>]
  node cli.mjs ledger [path] [--json] [--export-html <out.html>]
  node cli.mjs init-lut [outPath] [--template minimal|pytorch|data-etl] [--force]
  node cli.mjs init-agent [targetDir] [--domain cpp-cuda|python|mixed] [--with-bench] [--force]
  node cli.mjs mcp         Start stdio JSON-RPC 2.0 MCP server`);
}

function parseAnalyzeFlags(argv, startIdx) {
  const opts = {
    includeDirs: [],
    defines: [],
    std: 'c++17',
    buildDir: null,
    compileCommandsPath: null,
    binPath: null,
    binArgs: null,
    autoProfile: false,
    compiler: 'auto',
    profiler: 'auto',
    arch: null,
    gpuPreset: null,
    liveHw: false,
    noLiveHw: false,
    includeSinks: false,
    staticOnly: false,
    peakBwGBs: DEFAULT_PEAK_BW_GBS,
    numaBwGBs: 24.0,
    barBwGBs: 12.0,
    vramBwGBs: null,
    nvlinkBwGBs: null,
    blockDim: null,
    dynamicSmemBytes: 0,
    ptxasLogPath: null,
    ncuCsvPath: null,
    ncuSourceCsvPath: null,
    nsysCsvPath: null,
    kinetoPath: null,
    dynamoLogPath: null,
    scalenePath: null,
    pyspyPath: null,
    cprofilePath: null,
    accelTracePath: null,
    accelProfilePath: null,
    accelIrPath: null,
    systemTracePath: null,
    systemMetricsPath: null,
    systemProfilePath: null,
    recordLedgerPath: null,
    decisionNote: null,
    decidedBy: null,
    outcome: null,
    workloadId: null,
    profileCpu: false,
    lutPaths: [],
    pythonBin: '',
    outJsonPath: null,
    exportHtmlPath: null,
    baselinePath: null,
    maxArchDefects: 0,
    allowSafetyBlocks: false,
    asJson: false
  };

  for (let i = startIdx; i < argv.length; i++) {
    const a = argv[i];
    if ((a === '--include' || a === '-I') && argv[i + 1]) opts.includeDirs.push(argv[++i]);
    else if ((a === '--define' || a === '-D') && argv[i + 1]) opts.defines.push(argv[++i]);
    else if (a === '--std' && argv[i + 1]) opts.std = argv[++i];
    else if (a === '--compiler' && argv[i + 1]) opts.compiler = argv[++i];
    else if (a === '--profiler' && argv[i + 1]) opts.profiler = argv[++i];
    else if (a === '--arch' && argv[i + 1]) opts.arch = argv[++i];
    else if (a === '--gpu-preset' && argv[i + 1]) opts.gpuPreset = argv[++i];
    else if (a === '--live-hw') opts.liveHw = true;
    else if (a === '--no-live-hw') opts.noLiveHw = true;
    else if (a === '--include-sinks') opts.includeSinks = true;
    else if (a === '--build-dir' && argv[i + 1]) opts.buildDir = argv[++i];
    else if (a === '--compile-commands' && argv[i + 1]) opts.compileCommandsPath = argv[++i];
    else if (a === '--bin' && argv[i + 1]) opts.binPath = argv[++i];
    else if (a === '--bin-args' && argv[i + 1]) opts.binArgs = argv[++i];
    else if (a === '--auto-profile') opts.autoProfile = true;
    else if (a === '--static') opts.staticOnly = true;
    else if (a === '--peak-bw' && argv[i + 1]) opts.peakBwGBs = parseFloat(argv[++i]);
    else if (a === '--numa-bw' && argv[i + 1]) opts.numaBwGBs = parseFloat(argv[++i]);
    else if (a === '--bar-bw' && argv[i + 1]) opts.barBwGBs = parseFloat(argv[++i]);
    else if (a === '--vram-bw' && argv[i + 1]) opts.vramBwGBs = parseFloat(argv[++i]);
    else if (a === '--nvlink-bw' && argv[i + 1]) opts.nvlinkBwGBs = parseFloat(argv[++i]);
    else if (a === '--block-dim' && argv[i + 1]) opts.blockDim = parseInt(argv[++i], 10);
    else if (a === '--dynamic-smem' && argv[i + 1]) opts.dynamicSmemBytes = parseInt(argv[++i], 10);
    else if (a === '--ptxas-log' && argv[i + 1]) opts.ptxasLogPath = argv[++i];
    else if (a === '--ncu-csv' && argv[i + 1]) opts.ncuCsvPath = argv[++i];
    else if (a === '--ncu-source-csv' && argv[i + 1]) opts.ncuSourceCsvPath = argv[++i];
    else if (a === '--nsys-csv' && argv[i + 1]) opts.nsysCsvPath = argv[++i];
    else if (a === '--kineto' && argv[i + 1]) opts.kinetoPath = argv[++i];
    else if (a === '--dynamo-log' && argv[i + 1]) opts.dynamoLogPath = argv[++i];
    else if (a === '--scalene' && argv[i + 1]) opts.scalenePath = argv[++i];
    else if ((a === '--pyspy' || a === '--py-spy') && argv[i + 1]) opts.pyspyPath = argv[++i];
    else if (a === '--cprofile' && argv[i + 1]) opts.cprofilePath = argv[++i];
    else if (a === '--accel-trace' && argv[i + 1]) opts.accelTracePath = argv[++i];
    else if (a === '--accel-profile' && argv[i + 1]) opts.accelProfilePath = argv[++i];
    else if (a === '--accel-ir' && argv[i + 1]) opts.accelIrPath = argv[++i];
    else if (a === '--system-trace' && argv[i + 1]) opts.systemTracePath = argv[++i];
    else if (a === '--system-metrics' && argv[i + 1]) opts.systemMetricsPath = argv[++i];
    else if (a === '--system-profile' && argv[i + 1]) opts.systemProfilePath = argv[++i];
    else if (a === '--record-ledger') {
      if (argv[i + 1] && !argv[i + 1].startsWith('-')) opts.recordLedgerPath = argv[++i];
      else opts.recordLedgerPath = DEFAULT_LEDGER_PATH;
    }
    else if (a === '--decision-note' && argv[i + 1]) opts.decisionNote = argv[++i];
    else if (a === '--decided-by' && argv[i + 1]) opts.decidedBy = argv[++i];
    else if (a === '--outcome' && argv[i + 1]) opts.outcome = argv[++i];
    else if (a === '--workload-id' && argv[i + 1]) opts.workloadId = argv[++i];
    else if (a === '--profile-cpu') opts.profileCpu = true;
    else if (a === '--lut' && argv[i + 1]) opts.lutPaths.push(argv[++i]);
    else if (a === '--python' && argv[i + 1]) opts.pythonBin = argv[++i];
    else if (a === '--out' && argv[i + 1]) opts.outJsonPath = argv[++i];
    else if (a === '--export-html' && argv[i + 1]) opts.exportHtmlPath = argv[++i];
    else if (a === '--baseline' && argv[i + 1]) opts.baselinePath = argv[++i];
    else if (a === '--max-arch-defects' && argv[i + 1]) opts.maxArchDefects = parseInt(argv[++i], 10);
    else if (a === '--allow-safety-blocks') opts.allowSafetyBlocks = true;
    else if (a === '--json') opts.asJson = true;
  }
  return opts;
}

const args = process.argv.slice(2);
const cmd = args[0];

if (!cmd || cmd === '-h' || cmd === '--help') {
  usage();
  process.exit(0);
}

try {
  if (cmd === 'mcp') {
    startMcpServer();
  } else if (cmd === 'init-lut') {
    let outPath = '.mousetrap.lut.json';
    let templateName = 'minimal';
    let force = false;
    for (let i = 1; i < args.length; i++) {
      const a = args[i];
      if (a === '--template' && args[i + 1]) templateName = args[++i];
      else if (a === '--force') force = true;
      else if (!a.startsWith('-')) outPath = a;
    }
    const tplPath = path.join(LUT_TEMPLATES_DIR, `${templateName}.lut.json`);
    if (!fs.existsSync(tplPath)) {
      const avail = fs.existsSync(LUT_TEMPLATES_DIR)
        ? fs.readdirSync(LUT_TEMPLATES_DIR).filter(f => f.endsWith('.lut.json')).map(f => f.replace(/\.lut\.json$/, ''))
        : [];
      throw new Error(`Unknown LUT template "${templateName}" (available: ${avail.join(', ')})`);
    }
    const absOut = path.resolve(outPath);
    if (fs.existsSync(absOut) && !force) {
      throw new Error(`Target LUT file already exists: ${absOut} (pass --force to overwrite)`);
    }
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.copyFileSync(tplPath, absOut);
    console.log(`[mousetrap] Created ${absOut} from template "${templateName}" (see docs/LUT_GUIDE.md).`);
  } else if (cmd === 'init-agent') {
    let targetDir = '.';
    let domain = 'mixed';
    let withBench = false;
    let force = false;
    for (let i = 1; i < args.length; i++) {
      const a = args[i];
      if (a === '--domain' && args[i + 1]) domain = args[++i];
      else if (a === '--with-bench') withBench = true;
      else if (a === '--force') force = true;
      else if (!a.startsWith('-')) targetDir = a;
    }
    const validDomains = new Set(['cpp-cuda', 'python', 'mixed']);
    if (!validDomains.has(domain)) {
      throw new Error(`Unknown --domain "${domain}" (expected: cpp-cuda | python | mixed)`);
    }
    const absTarget = path.resolve(targetDir);
    const skillDest = path.join(absTarget, '.agents', 'skills', 'mousetrap-workflow', 'SKILL.md');
    if (fs.existsSync(skillDest) && !force) {
      throw new Error(`Skill file already exists: ${skillDest} (pass --force to overwrite)`);
    }
    const tplSkillPath = path.join(AGENT_TEMPLATES_DIR, 'SKILL.md');
    let skillContent = fs.readFileSync(tplSkillPath, 'utf8');
    const domainFocusNote = domain === 'cpp-cuda'
      ? 'Primary focus: C++ / CUDA host-device orchestration, SIMD vectorization, PTX/NCU/NSYS, and `mousetrap_probe.h`.'
      : (domain === 'python'
        ? 'Primary focus: Python profiler-first (`--profile-cpu`, `--kineto`, `--scalene`, `--dynamo-log`), declarative `.mousetrap.lut.json`, and `mousetrap_probe.py`.'
        : 'Primary focus: Mixed C++/CUDA + Python pipelines using `mousetrap check`, `mousetrap analyze`, and `mousetrap diff`.');
    skillContent = skillContent.replace('{{DOMAIN_FOCUS}}', domainFocusNote);
    fs.mkdirSync(path.dirname(skillDest), { recursive: true });
    fs.writeFileSync(skillDest, skillContent, 'utf8');
    console.log(`[mousetrap] Created ${skillDest} (domain: ${domain}).`);

    if (withBench) {
      const benchDest = path.join(absTarget, 'bench', 'mousetrap_smoke.cpp');
      if (fs.existsSync(benchDest) && !force) {
        throw new Error(`Smoke benchmark already exists: ${benchDest} (pass --force to overwrite)`);
      }
      const tplBenchPath = path.join(AGENT_TEMPLATES_DIR, 'mousetrap_smoke.cpp');
      fs.mkdirSync(path.dirname(benchDest), { recursive: true });
      fs.copyFileSync(tplBenchPath, benchDest);
      console.log(`[mousetrap] Created ${benchDest}.`);
    }
  } else if (cmd === 'check') {
    const hasPositional = Boolean(args[1] && !args[1].startsWith('-'));
    const sourcePath = hasPositional ? args[1] : null;
    const { asJson, ...opts } = parseAnalyzeFlags(args, hasPositional ? 2 : 1);
    if (!sourcePath && !opts.accelTracePath && !opts.accelIrPath && !opts.systemTracePath && !opts.systemMetricsPath) { usage(); process.exit(1); }
    const res = runCheck({ sourcePath, ...opts });
    if (asJson) {
      console.log(JSON.stringify({
        pass: res.pass,
        exitCode: res.exitCode,
        reasons: res.reasons,
        highArchDefectCount: res.highArchDefectCount,
        criticalKernelDefectCount: res.criticalKernelDefectCount,
        agentPlan: res.agentPlan,
        diff: res.diff
      }, null, 2));
    } else {
      console.log(res.markdown);
    }
    process.exitCode = res.exitCode;
  } else if (cmd === 'diff') {
    const base = args[1];
    const head = args[2];
    if (!base || !head) { usage(); process.exit(1); }
    const { asJson, recordLedgerPath, decisionNote, decidedBy, outcome, workloadId } = parseAnalyzeFlags(args, 3);
    const { diff, markdown } = runDiffFiles(base, head, {
      recordLedgerPath,
      decisionNote,
      decidedBy,
      outcome,
      workloadId
    });
    console.log(asJson ? JSON.stringify(diff, null, 2) : markdown);
    if (diff.regressions.length > 0) process.exitCode = 2;
  } else if (cmd === 'ledger') {
    let ledgerPath = DEFAULT_LEDGER_PATH;
    let asJson = false;
    let exportHtmlPath = null;
    for (let i = 1; i < args.length; i++) {
      const a = args[i];
      if (a === '--json') asJson = true;
      else if (a === '--export-html' && args[i + 1]) exportHtmlPath = args[++i];
      else if (!a.startsWith('-')) ledgerPath = a;
    }
    const view = inspectLedger(ledgerPath, { cwd: process.cwd() });
    if (exportHtmlPath) {
      const absHtml = path.resolve(exportHtmlPath);
      fs.mkdirSync(path.dirname(absHtml), { recursive: true });
      fs.writeFileSync(absHtml, exportLedgerHtml(view), 'utf8');
    }
    console.log(asJson ? JSON.stringify(view, null, 2) : formatLedgerMarkdown(view));
  } else if (cmd === 'analyze') {
    const hasPositional = Boolean(args[1] && !args[1].startsWith('-'));
    const sourcePath = hasPositional ? args[1] : null;
    const { asJson, baselinePath: _b, maxArchDefects: _m, ...opts } = parseAnalyzeFlags(args, hasPositional ? 2 : 1);
    if (!sourcePath && !opts.accelTracePath && !opts.accelIrPath && !opts.systemTracePath && !opts.systemMetricsPath) { usage(); process.exit(1); }
    const { report, markdown } = runAnalysis({ sourcePath, ...opts });
    console.log(asJson ? JSON.stringify(report, null, 2) : markdown);
  } else {
    console.error(`Unknown command: ${cmd}`);
    usage();
    process.exit(1);
  }
} catch (err) {
  console.error(`[mousetrap] ERROR: ${err.message || err}`);
  process.exit(1);
}
