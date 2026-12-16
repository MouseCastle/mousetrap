#!/usr/bin/env node
/**
 * mousetrap · Mechanical C++ Bottleneck Analysis Engine CLI
 *
 * Commands:
 *   mousetrap analyze <file.cpp> [--include <dir>] [--static] [--peak-bw <GB/s>]
 *                                [--out <ir.json>] [--export-html <report.html>] [--json]
 *   mousetrap diff <base.json> <head.json> [--json]
 *   mousetrap mcp
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runAnalysis, runDiffFiles } from './core/engine.mjs';
import { startMcpServer } from './mcp/server.mjs';
import { DEFAULT_PEAK_BW_GBS } from './analyzer/roofline.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LUT_TEMPLATES_DIR = path.resolve(__dirname, '..', 'templates', 'lut');

function usage() {
  console.log(`MouseTrap v0.3 — Cross-Platform Mechanical C++/CUDA/Nsight/Python Bottleneck Engine (CLI + MCP)

Usage:
  node cli.mjs analyze <file_or_dir> [options]
    --compiler <name>      auto | msvc | clang | gcc | cuda | ptx
    --profiler <name>      auto | ncu | nsys | kineto | dynamo | scalene | py-spy | cprofile
    --compile-commands <p> Path to CMake compile_commands.json (auto-discovered if omitted)
    --bin <exePath>        Execute pre-built benchmark binary and fuse metrics with source TUs
    --bin-args <str>       Optional CLI arguments passed to --bin executable
    --arch <target>        e.g. AVX2, native, apple-m3, sm_80, sm_86, sm_90
    --gpu-preset <name>    l4 | rtx4090 | a100 | h100 | b200
    --include <dir>        Extra include directory (repeatable)
    --define|-D <MACRO>    Preprocessor macro define (repeatable)
    --std <ver>            C++ standard for nvcc (default c++17)
    --build-dir <dir>      Build artifacts directory
    --block-dim <N>        CUDA threads/block override for occupancy model
    --dynamic-smem <bytes> CUDA dynamic shared memory bytes for occupancy model
    --ptxas-log <file>     Optional ptxas -v log paired with a .ptx input
    --ncu-csv <file>       Optional Nsight Compute (--csv) export to fuse with .cu/.ptx
    --nsys-csv <file>      Optional Nsight Systems (stats --format csv) export
    --kineto <file.json>   Optional PyTorch Kineto Chrome Trace JSON to fuse with .py
    --dynamo-log <file>    Optional torch._dynamo.explain() / TORCH_LOGS output to fuse with .py
    --scalene <file.json>  Optional Scalene JSON profile to fuse with .py
    --pyspy <file.json>    Optional py-spy Speedscope JSON profile to fuse with .py
    --cprofile <file.json> Optional mousetrap-cprofile/1 JSON profile to fuse with .py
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

  node cli.mjs diff <base.json> <head.json> [--json]
  node cli.mjs init-lut [outPath] [--template minimal|pytorch|data-etl] [--force]
  node cli.mjs mcp         Start stdio JSON-RPC 2.0 MCP server`);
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
  } else if (cmd === 'diff') {
    const base = args[1];
    const head = args[2];
    if (!base || !head) { usage(); process.exit(1); }
    const asJson = args.includes('--json');
    const { diff, markdown } = runDiffFiles(base, head);
    console.log(asJson ? JSON.stringify(diff, null, 2) : markdown);
    if (diff.regressions.length > 0) process.exitCode = 2;
  } else if (cmd === 'analyze') {
    const sourcePath = args[1];
    if (!sourcePath) { usage(); process.exit(1); }
    const includeDirs = [];
    const defines = [];
    let std = 'c++17';
    let buildDir = null;
    let compileCommandsPath = null;
    let binPath = null;
    let binArgs = null;
    let compiler = 'auto';
    let profiler = 'auto';
    let arch = null;
    let gpuPreset = null;
    let staticOnly = false;
    let peakBwGBs = DEFAULT_PEAK_BW_GBS;
    let numaBwGBs = 24.0;
    let barBwGBs = 12.0;
    let vramBwGBs = null;
    let nvlinkBwGBs = null;
    let blockDim = null;
    let dynamicSmemBytes = 0;
    let ptxasLogPath = null;
    let ncuCsvPath = null;
    let nsysCsvPath = null;
    let kinetoPath = null;
    let dynamoLogPath = null;
    let scalenePath = null;
    let pyspyPath = null;
    let cprofilePath = null;
    let profileCpu = false;
    const lutPaths = [];
    let pythonBin = '';
    let outJsonPath = null;
    let exportHtmlPath = null;
    let asJson = false;

    for (let i = 2; i < args.length; i++) {
      const a = args[i];
      if ((a === '--include' || a === '-I') && args[i + 1]) includeDirs.push(args[++i]);
      else if ((a === '--define' || a === '-D') && args[i + 1]) defines.push(args[++i]);
      else if (a === '--std' && args[i + 1]) std = args[++i];
      else if (a === '--compiler' && args[i + 1]) compiler = args[++i];
      else if (a === '--profiler' && args[i + 1]) profiler = args[++i];
      else if (a === '--arch' && args[i + 1]) arch = args[++i];
      else if (a === '--gpu-preset' && args[i + 1]) gpuPreset = args[++i];
      else if (a === '--build-dir' && args[i + 1]) buildDir = args[++i];
      else if (a === '--compile-commands' && args[i + 1]) compileCommandsPath = args[++i];
      else if (a === '--bin' && args[i + 1]) binPath = args[++i];
      else if (a === '--bin-args' && args[i + 1]) binArgs = args[++i];
      else if (a === '--static') staticOnly = true;
      else if (a === '--peak-bw' && args[i + 1]) peakBwGBs = parseFloat(args[++i]);
      else if (a === '--numa-bw' && args[i + 1]) numaBwGBs = parseFloat(args[++i]);
      else if (a === '--bar-bw' && args[i + 1]) barBwGBs = parseFloat(args[++i]);
      else if (a === '--vram-bw' && args[i + 1]) vramBwGBs = parseFloat(args[++i]);
      else if (a === '--nvlink-bw' && args[i + 1]) nvlinkBwGBs = parseFloat(args[++i]);
      else if (a === '--block-dim' && args[i + 1]) blockDim = parseInt(args[++i], 10);
      else if (a === '--dynamic-smem' && args[i + 1]) dynamicSmemBytes = parseInt(args[++i], 10);
      else if (a === '--ptxas-log' && args[i + 1]) ptxasLogPath = args[++i];
      else if (a === '--ncu-csv' && args[i + 1]) ncuCsvPath = args[++i];
      else if (a === '--nsys-csv' && args[i + 1]) nsysCsvPath = args[++i];
      else if (a === '--kineto' && args[i + 1]) kinetoPath = args[++i];
      else if (a === '--dynamo-log' && args[i + 1]) dynamoLogPath = args[++i];
      else if (a === '--scalene' && args[i + 1]) scalenePath = args[++i];
      else if ((a === '--pyspy' || a === '--py-spy') && args[i + 1]) pyspyPath = args[++i];
      else if (a === '--cprofile' && args[i + 1]) cprofilePath = args[++i];
      else if (a === '--profile-cpu') profileCpu = true;
      else if (a === '--lut' && args[i + 1]) lutPaths.push(args[++i]);
      else if (a === '--python' && args[i + 1]) pythonBin = args[++i];
      else if (a === '--out' && args[i + 1]) outJsonPath = args[++i];
      else if (a === '--export-html' && args[i + 1]) exportHtmlPath = args[++i];
      else if (a === '--json') asJson = true;
    }

    const { report, markdown } = runAnalysis({
      sourcePath,
      includeDirs,
      defines,
      std,
      buildDir,
      compileCommandsPath,
      binPath,
      binArgs,
      compiler,
      profiler,
      arch,
      gpuPreset,
      peakBwGBs,
      numaBwGBs,
      barBwGBs,
      vramBwGBs,
      nvlinkBwGBs,
      blockDim,
      dynamicSmemBytes,
      ptxasLogPath,
      ncuCsvPath,
      nsysCsvPath,
      kinetoPath,
      dynamoLogPath,
      scalenePath,
      pyspyPath,
      cprofilePath,
      profileCpu,
      lutPaths,
      pythonBin,
      staticOnly,
      exportHtmlPath,
      outJsonPath
    });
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
