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
import { runAnalysis, runDiffFiles, startMcpServer } from './mcp/server.mjs';
import { DEFAULT_PEAK_BW_GBS } from './analyzer/roofline.mjs';

function usage() {
  console.log(`MouseTrap v0.2 — Cross-Platform Mechanical C++/CUDA Bottleneck Engine (CLI + MCP)

Usage:
  node cli.mjs analyze <file.cpp|file.cu|file.ptx> [options]
    --compiler <name>      auto | msvc | clang | gcc | cuda | ptx
    --arch <target>        e.g. AVX2, native, apple-m3, sm_80, sm_86, sm_90
    --include <dir>        Extra include directory (repeatable)
    --define|-D <MACRO>    Preprocessor macro define (repeatable)
    --std <ver>            C++ standard for nvcc (default c++17)
    --build-dir <dir>      Build artifacts directory
    --block-dim <N>        CUDA threads/block override for occupancy model
    --dynamic-smem <bytes> CUDA dynamic shared memory bytes for occupancy model
    --ptxas-log <file>     Optional ptxas -v log paired with a .ptx input
    --static               Compile-only static scan (no execution)
    --peak-bw <GB/s>       Host DRAM peak BW reference (default ${DEFAULT_PEAK_BW_GBS})
    --numa-bw <GB/s>       Cross-NUMA remote BW reference (default 24)
    --bar-bw <GB/s>        PCIe BAR/DMA BW reference (default 12)
    --out <file.json>      Save full structured IR JSON
    --export-html <file>   Export static single-file HTML report
    --json                 Print IR JSON to stdout instead of Markdown

  node cli.mjs diff <base.json> <head.json> [--json]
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
    let compiler = 'auto';
    let arch = null;
    let staticOnly = false;
    let peakBwGBs = DEFAULT_PEAK_BW_GBS;
    let numaBwGBs = 24.0;
    let barBwGBs = 12.0;
    let blockDim = null;
    let dynamicSmemBytes = 0;
    let ptxasLogPath = null;
    let outJsonPath = null;
    let exportHtmlPath = null;
    let asJson = false;

    for (let i = 2; i < args.length; i++) {
      const a = args[i];
      if ((a === '--include' || a === '-I') && args[i + 1]) includeDirs.push(args[++i]);
      else if ((a === '--define' || a === '-D') && args[i + 1]) defines.push(args[++i]);
      else if (a === '--std' && args[i + 1]) std = args[++i];
      else if (a === '--compiler' && args[i + 1]) compiler = args[++i];
      else if (a === '--arch' && args[i + 1]) arch = args[++i];
      else if (a === '--build-dir' && args[i + 1]) buildDir = args[++i];
      else if (a === '--static') staticOnly = true;
      else if (a === '--peak-bw' && args[i + 1]) peakBwGBs = parseFloat(args[++i]);
      else if (a === '--numa-bw' && args[i + 1]) numaBwGBs = parseFloat(args[++i]);
      else if (a === '--bar-bw' && args[i + 1]) barBwGBs = parseFloat(args[++i]);
      else if (a === '--block-dim' && args[i + 1]) blockDim = parseInt(args[++i], 10);
      else if (a === '--dynamic-smem' && args[i + 1]) dynamicSmemBytes = parseInt(args[++i], 10);
      else if (a === '--ptxas-log' && args[i + 1]) ptxasLogPath = args[++i];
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
      compiler,
      arch,
      peakBwGBs,
      numaBwGBs,
      barBwGBs,
      blockDim,
      dynamicSmemBytes,
      ptxasLogPath,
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
