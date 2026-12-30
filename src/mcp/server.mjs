/**
 * mousetrap · Zero-Dependency Stdio MCP Server (JSON-RPC 2.0)
 * Supports both newline-delimited JSON-RPC (NDJSON) and header-order-independent
 * Content-Length framing (with Windows UTF-8 BOM stripping).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runAnalysis, runDiffFiles, runCheck } from '../core/engine.mjs';
import { inspectLedger, formatLedgerMarkdown, DEFAULT_LEDGER_PATH } from '../core/evidence-ledger.mjs';

export { runAnalysis, runDiffFiles, runCheck, inspectLedger };

const __dirname = path.dirname(fileURLToPath(import.meta.url));
let SERVER_VERSION = '0.10.0';
try {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', '..', 'package.json'), 'utf8'));
  if (pkg?.version) SERVER_VERSION = pkg.version;
} catch { /* fallback */ }

export const TOOLS = [
  {
    name: 'mousetrap_analyze',
    description: 'Fuse cross-layer CPU/GPU evidence across C/C++ (.cpp), CUDA/PTX (.cu/.ptx), Nsight Compute/Systems CSV (.csv), Python scripts/traces (.py/.json), or multi-file projects into Markdown and agentPlan v2. Surfaces ranked bottlenecks alongside negative safetyBlocks (BLOCK_DEFENSIVE_COPY, BLOCK_LIVE_OUT_ALIAS, runtime pointer/slot-clobber guards) and honest abstention (VERIFY_CAUSE / VERIFY_SCHEMA) when evidence is incomplete.',
    inputSchema: {
      type: 'object',
      properties: {
        sourcePath: { type: 'string', description: 'Absolute path to .cpp, .cu, .ptx, .csv, .py, Kineto .json file, or multi-file project directory' },
        compileCommandsPath: { type: 'string', description: 'Optional path to CMake compile_commands.json (auto-discovered if omitted)' },
        binPath: { type: 'string', description: 'Optional pre-built executable path (with or without mousetrap_probe.h) to fuse with source TUs' },
        binArgs: { type: 'string', description: 'Optional command-line arguments string passed to binPath' },
        autoProfile: { type: 'boolean', description: 'Optional: on unprobed Linux --bin, attempt perf record/report srcline fusion (graceful fallback)' },
        includeDirs: { type: 'array', items: { type: 'string' }, description: 'Optional extra include directories (-I)' },
        defines: { type: 'array', items: { type: 'string' }, description: 'Optional preprocessor macro defines (-D) for CUDA' },
        arch: { type: 'string', description: 'Optional target architecture (e.g. AVX2, native, sm_80, sm_86, sm_90)' },
        gpuPreset: { type: 'string', description: 'Optional GPU preset (l4, rtx4090, a100, h100, h100pcie, b200)' },
        liveHw: { type: 'boolean', description: 'Optional: query local nvidia-smi to auto-calibrate PCIe/SXM VRAM, clock-throttled compute, & PCIe link ceilings' },
        noLiveHw: { type: 'boolean', description: 'Optional: disable automatic live nvidia-smi hardware probing' },
        includeSinks: { type: 'boolean', description: 'Optional: include observability-guarded debug/logging/periodic sinks in findings (default false)' },
        blockDim: { type: 'number', description: 'Optional CUDA blockDim override for occupancy model' },
        dynamicSmemBytes: { type: 'number', description: 'Optional CUDA dynamic shared memory bytes for occupancy model' },
        ptxasLogPath: { type: 'string', description: 'Optional ptxas -v log path paired with a .ptx file' },
        ncuCsvPath: { type: 'string', description: 'Optional Nsight Compute (--csv) export path to fuse with .cu/.ptx/--bin' },
        ncuSourceCsvPath: { type: 'string', description: 'Optional Nsight Compute (--csv --page source) export path for line-level coalescing attribution' },
        nsysCsvPath: { type: 'string', description: 'Optional Nsight Systems (stats --format csv) export path' },
        kinetoPath: { type: 'string', description: 'Optional PyTorch Kineto Chrome Trace JSON path to fuse with a .py file' },
        dynamoLogPath: { type: 'string', description: 'Optional torch._dynamo.explain() / TORCH_LOGS file path to fuse with a .py file' },
        scalenePath: { type: 'string', description: 'Optional Scalene JSON profile path to fuse with a .py file' },
        pyspyPath: { type: 'string', description: 'Optional py-spy Speedscope JSON profile path to fuse with a .py file' },
        cprofilePath: { type: 'string', description: 'Optional mousetrap-cprofile/1 JSON profile path to fuse with a .py file' },
        accelTracePath: { type: 'string', description: 'Optional accelerator Chrome Trace JSON path ({ traceEvents } or top-level array)' },
        accelProfilePath: { type: 'string', description: 'Optional declarative accelerator profile JSON path (mousetrap-accel/1)' },
        accelIrPath: { type: 'string', description: 'Optional accelerator IR file path (.mlir, .hlo, or mousetrap-accel-ir/1 .json)' },
        systemTracePath: { type: 'string', description: 'Optional multi-PID/TID system Chrome Trace JSON path for System Harmony analysis' },
        systemMetricsPath: { type: 'string', description: 'Optional pre-aggregated system metrics JSON path (mousetrap-system-metrics/1)' },
        systemProfilePath: { type: 'string', description: 'Optional declarative system topology & SLO profile JSON path (mousetrap-system/1)' },
        profileCpu: { type: 'boolean', description: 'If true on a .py input, execute under zero-dependency stdlib cProfile and fuse with Python AST + LUT' },
        lutPaths: { type: 'array', items: { type: 'string' }, description: 'Optional project LUT JSON file paths (mousetrap-lut/1); auto-discovers .mousetrap.lut.json if omitted' },
        pythonBin: { type: 'string', description: 'Optional Python interpreter path for AST scanning / execution' },
        peakBwGBs: { type: 'number', description: 'Optional host STREAM peak bandwidth reference in GB/s (default 48)' },
        exportHtmlPath: { type: 'string', description: 'Optional path to export a static HTML report' },
        outJsonPath: { type: 'string', description: 'Optional path to save IR JSON for later diffing' }
      },
      required: ['sourcePath']
    }
  },
  {
    name: 'mousetrap_static_scan',
    description: 'Run compile-only or static analysis on C/C++ (.cpp), CUDA/PTX (.cu/.ptx), Python (.py AST + declarative project LUT), or project directories without executing the workload. Surfaces compiler vectorization remarks, PTX register/occupancy facts, host-device sync/transfer anti-patterns, and negative safetyBlocks (BLOCK_DEFENSIVE_COPY, BLOCK_LIVE_OUT_ALIAS, BLOCK_LOOP_SLOT_CLOBBER) kept strictly distinct from runtime-confirmed causes.',
    inputSchema: {
      type: 'object',
      properties: {
        sourcePath: { type: 'string', description: 'Absolute path to .cpp, .cu, .ptx, .py file, or multi-file project directory' },
        compileCommandsPath: { type: 'string', description: 'Optional path to CMake compile_commands.json (auto-discovered if omitted)' },
        includeDirs: { type: 'array', items: { type: 'string' }, description: 'Optional extra include directories' },
        arch: { type: 'string', description: 'Optional target architecture (e.g. sm_80, sm_90)' },
        blockDim: { type: 'number', description: 'Optional CUDA blockDim override' },
        dynamicSmemBytes: { type: 'number', description: 'Optional CUDA dynamic shared memory bytes' },
        lutPaths: { type: 'array', items: { type: 'string' }, description: 'Optional project LUT JSON file paths (mousetrap-lut/1); auto-discovers .mousetrap.lut.json if omitted' },
        includeSinks: { type: 'boolean', description: 'Optional: include observability-guarded debug/logging/periodic sinks (default false)' },
        pythonBin: { type: 'string', description: 'Optional Python interpreter path for .py AST scan' }
      },
      required: ['sourcePath']
    }
  },
  {
    name: 'mousetrap_diff',
    description: 'Compare two saved MouseTrap IR JSON snapshots (base vs head) to verify optimization results, measure wall-time speedup, detect bottleneck shifts or performance/vectorization regressions (including C5001 -> C5002 and silent fusion regressions), and enforce both runtime semantic equivalence (SEMANTIC_DRIFT) and anti-bypass contract integrity (CONTRACT_WEAKENED).',
    inputSchema: {
      type: 'object',
      properties: {
        baseJsonPath: { type: 'string' },
        headJsonPath: { type: 'string' }
      },
      required: ['baseJsonPath', 'headJsonPath']
    }
  },
  {
    name: 'mousetrap_check',
    description: 'Deterministic performance safety gate validating candidates against Roofline, Host-Device defects, negative safetyBlocks, performance regressions, runtime semantic equivalence (SEMANTIC_DRIFT), and anti-bypass contract checks (CONTRACT_WEAKENED). Returns structured { pass, exitCode, reasons, agentPlan, markdown } (exit 0 = pass, 1 = NO_USABLE_EVIDENCE/incomplete schema/safety block, 2 = SEMANTIC_DRIFT / CONTRACT_WEAKENED / regression, 3 = high-severity arch defect exceeded).',
    inputSchema: {
      type: 'object',
      properties: {
        sourcePath: { type: 'string', description: 'Absolute path to source file or project directory' },
        staticOnly: { type: 'boolean', description: 'If true, run static/project-static check without executing' },
        compileCommandsPath: { type: 'string', description: 'Optional path to CMake compile_commands.json' },
        binPath: { type: 'string', description: 'Optional pre-built executable path (with or without mousetrap_probe.h)' },
        binArgs: { type: 'string', description: 'Optional CLI arguments string passed to binPath' },
        autoProfile: { type: 'boolean', description: 'Optional: attempt Linux perf srcline sampling on unprobed --bin' },
        ncuCsvPath: { type: 'string', description: 'Optional Nsight Compute CSV path' },
        ncuSourceCsvPath: { type: 'string', description: 'Optional Nsight Compute --page source CSV path' },
        accelTracePath: { type: 'string', description: 'Optional accelerator Chrome Trace JSON path' },
        accelProfilePath: { type: 'string', description: 'Optional declarative accelerator profile JSON path (mousetrap-accel/1)' },
        accelIrPath: { type: 'string', description: 'Optional accelerator IR file path (.mlir, .hlo, or mousetrap-accel-ir/1 .json)' },
        systemTracePath: { type: 'string', description: 'Optional multi-PID/TID system Chrome Trace JSON path for System Harmony analysis' },
        systemMetricsPath: { type: 'string', description: 'Optional pre-aggregated system metrics JSON path (mousetrap-system-metrics/1)' },
        systemProfilePath: { type: 'string', description: 'Optional declarative system topology & SLO profile JSON path (mousetrap-system/1)' },
        gpuPreset: { type: 'string', description: 'Optional GPU preset (l4, rtx4090, a100, h100, h100pcie, b200)' },
        liveHw: { type: 'boolean', description: 'Optional: auto-calibrate hardware roofline ceilings via local nvidia-smi' },
        noLiveHw: { type: 'boolean', description: 'Optional: disable automatic live nvidia-smi probing' },
        includeSinks: { type: 'boolean', description: 'Optional: include observability-guarded debug/logging/periodic sinks (default false)' },
        baselinePath: { type: 'string', description: 'Optional baseline IR JSON path to gate against regressions / SEMANTIC_DRIFT' },
        maxArchDefects: { type: 'number', description: 'Maximum allowed high-severity host-device architecture defects (default 0)' },
        includeDirs: { type: 'array', items: { type: 'string' } },
        lutPaths: { type: 'array', items: { type: 'string' } }
      },
      required: ['sourcePath']
    }
  },
  {
    name: 'mousetrap_ledger_status',
    description: 'Read-only inspection of the Time-Axis System Evidence Ledger (mousetrap-ledger/1 NDJSON). Returns active invariants, rejected dead-end paths (negative evidence), freshness (SHA-256), comparability, timeline, and residual uncertainty so coding agents avoid repeating rejected optimizations.',
    inputSchema: {
      type: 'object',
      properties: {
        ledgerPath: { type: 'string', description: `Optional path to evidence-ledger.jsonl (default: ${DEFAULT_LEDGER_PATH})` },
        cwd: { type: 'string', description: 'Optional base working directory for resolving relative paths and SHA-256 freshness checks' }
      }
    }
  }
];

export function startMcpServer() {
  let useContentLength = false;
  let buffer = Buffer.alloc(0);

  function send(msg) {
    const json = JSON.stringify(msg);
    if (useContentLength) {
      const byteLen = Buffer.byteLength(json, 'utf8');
      process.stdout.write(`Content-Length: ${byteLen}\r\n\r\n${json}`);
    } else {
      process.stdout.write(`${json}\n`);
    }
  }

  function handleMessage(req) {
    if (!req || typeof req !== 'object') return;
    const { id, method, params } = req;

    if (method === 'initialize') {
      send({
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: params?.protocolVersion || '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'mousetrap', version: SERVER_VERSION }
        }
      });
      return;
    }
    if (method === 'notifications/initialized' || method === 'notifications/cancelled') return;
    if (method === 'ping') {
      if (id !== undefined) send({ jsonrpc: '2.0', id, result: {} });
      return;
    }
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
        } else if (name === 'mousetrap_check') {
          const res = runCheck(args);
          text = JSON.stringify({
            pass: res.pass,
            exitCode: res.exitCode,
            reasons: res.reasons,
            agentPlan: res.agentPlan,
            ...(res.report?.lineagePaths?.length ? { lineagePaths: res.report.lineagePaths } : {}),
            markdown: res.markdown
          }, null, 2);
        } else if (name === 'mousetrap_ledger_status') {
          const view = inspectLedger(args.ledgerPath || DEFAULT_LEDGER_PATH, { cwd: args.cwd || process.cwd() });
          text = JSON.stringify({
            ...view,
            markdown: formatLedgerMarkdown(view)
          }, null, 2);
        } else {
          throw new Error(`Unknown tool: ${name}`);
        }
        send({ jsonrpc: '2.0', id, result: { content: [{ type: 'text', text }] } });
      } catch (err) {
        send({
          jsonrpc: '2.0',
          id,
          result: { isError: true, content: [{ type: 'text', text: String(err.message || err) }] }
        });
      }
      return;
    }

    if (id !== undefined) {
      send({ jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } });
    }
  }

  function dispatchRaw(rawJson) {
    let req;
    try { req = JSON.parse(rawJson); } catch { return; }
    handleMessage(req);
  }

  function drainBuffer() {
    while (buffer.length > 0) {
      let start = 0;
      if (buffer.length >= 3 && buffer[0] === 0xef && buffer[1] === 0xbb && buffer[2] === 0xbf) {
        start = 3;
      }
      while (
        start < buffer.length &&
        (buffer[start] === 0x0d || buffer[start] === 0x0a || buffer[start] === 0x20 || buffer[start] === 0x09)
      ) start++;
      if (start > 0) buffer = buffer.subarray(start);
      if (buffer.length === 0) return;

      const firstByte = buffer[0];
      if (firstByte === 0x7b /* '{' */ || firstByte === 0x5b /* '[' */) {
        const nlIdx = buffer.indexOf(0x0a);
        if (nlIdx === -1) return;
        const line = buffer.subarray(0, nlIdx).toString('utf8').trim();
        buffer = buffer.subarray(nlIdx + 1);
        if (line) dispatchRaw(line);
        continue;
      }

      const sepIdx = buffer.indexOf('\r\n\r\n');
      const altSepIdx = sepIdx === -1 ? buffer.indexOf('\n\n') : -1;
      const headerEnd = sepIdx !== -1 ? sepIdx : altSepIdx;
      const sepLen = sepIdx !== -1 ? 4 : 2;
      if (headerEnd === -1) return;

      const headerStr = buffer.subarray(0, headerEnd).toString('ascii');
      const m = headerStr.match(/(?:^|\r?\n)Content-Length:\s*(\d+)/i);
      if (!m) {
        buffer = buffer.subarray(headerEnd + sepLen);
        continue;
      }
      useContentLength = true;
      const len = Number(m[1]);
      const totalNeeded = headerEnd + sepLen + len;
      if (buffer.length < totalNeeded) return;

      const body = buffer.subarray(headerEnd + sepLen, totalNeeded).toString('utf8');
      buffer = buffer.subarray(totalNeeded);
      dispatchRaw(body);
    }
  }

  process.stdin.on('data', chunk => {
    buffer = Buffer.concat([buffer, chunk]);
    drainBuffer();
  });
  process.stdin.on('end', () => {
    if (buffer.length > 0) {
      const rem = buffer.toString('utf8').replace(/^\uFEFF/, '').trim();
      if (rem.startsWith('{') || rem.startsWith('[')) dispatchRaw(rem);
    }
  });
}
