/**
 * mousetrap · Cross-Platform Compiler Auto-Router
 * Selects the optimal compiler for Windows (MSVC / Clang), Linux (Clang / GCC),
 * macOS (Apple Clang ARM64/x86_64), and CUDA (.cu -> nvcc), or honors explicit `--compiler`.
 */
import path from 'node:path';
import { compileMsvc, resolveMsvcToolchain } from './native/msvc.mjs';
import { compileClang, resolveClangToolchain, parseClangRemarks, parseUnixAsmForFunction } from './native/clang.mjs';
import { compileGcc, resolveGccToolchain, parseGccRemarks } from './native/gcc.mjs';
import { compileCuda, analyzePtxFile, analyzePtxText } from './native/cuda.mjs';
import { analyzeNcuCsvFile, analyzeNcuSourceCsvFile, parseNcuCsv, parseNcuCsvDetailed, parseNcuSourceCsv, isNcuSourceCsv, isNcuErrorOutput, fusePtxAndNcu } from './native/ncu.mjs';
import { analyzeNsysCsvFile, parseNsysStatsCsv } from './native/nsys.mjs';
import { scanPythonFile, resolvePythonInterpreter, fallbackJsPythonScan } from './python/ast-scan.mjs';
import {
  matchPythonLut,
  loadLutRules,
  validateLutDocument,
  discoverProjectLutFiles,
  LUT_SCHEMA_VERSION,
  VALID_TRAITS,
  VALID_MATCH_KEYS
} from './python/lut.mjs';
import { parseKinetoTrace, analyzeKinetoTraceFile, isKinetoTraceObject } from './python/kineto.mjs';
import { parseDynamoLog, analyzeDynamoLogFile, isDynamoLogText } from './python/dynamo.mjs';
import {
  parseScaleneJson,
  parseSpeedscopeJson,
  parseCProfileJson,
  analyzeCpuProfFile,
  isScaleneJsonObject,
  isSpeedscopeJsonObject,
  isCProfileJsonObject
} from './python/cpu-prof.mjs';
import {
  ACCEL_PROFILE_SCHEMA_VERSION,
  VALID_TARGET_KINDS,
  VALID_LANES,
  VALID_MATCHER_KEYS,
  validateAccelProfile,
  loadAccelProfile
} from './accel/profile.mjs';
import {
  ACCEL_IR_SCHEMA_VERSION,
  VALID_IR_OP_KINDS,
  VALID_IR_MEM_SPACES,
  normalizeAccelIrFacts,
  registerAccelIrAdapter,
  findAccelIrAdapter,
  listAccelIrAdapters
} from './accel/ir-contract.mjs';
import {
  mergeIntervals,
  totalSpan,
  intersectionSpan,
  parseAccelChromeTrace,
  analyzeAccelTraceFile
} from './accel/chrome-trace.mjs';
import {
  parseMlirText,
  parseHloText,
  parseAccelIrFile
} from './accel/text-ir.mjs';
import {
  SYSTEM_PROFILE_SCHEMA_VERSION,
  VALID_STAGE_KINDS,
  VALID_TRANSPORTS,
  VALID_DROP_POLICIES,
  VALID_SUB_ROLES,
  VALID_ORDERING_KINDS,
  VALID_ORDERING_MECHANISMS,
  validateSystemProfile,
  loadSystemProfile
} from './system/profile.mjs';
import {
  SYSTEM_METRICS_SCHEMA_VERSION,
  parseSystemChromeTrace,
  parseSystemMetricsJson,
  analyzeSystemTraceFile,
  analyzeSystemMetricsFile
} from './system/harmony-trace.mjs';
import {
  isOrderMarkerScannableFile,
  scanOrderingMarkersInText,
  scanOrderingMarkersInFile
} from './system/order-markers.mjs';

export function selectCpuAdapter(explicitCompiler = 'auto', compilerPath = '') {
  const want = String(explicitCompiler || 'auto').toLowerCase();

  if (want === 'msvc') return { id: 'msvc', compile: compileMsvc };
  if (want === 'clang' || want === 'apple-clang') {
    return { id: 'clang', compile: compileClang, parseRemarks: parseClangRemarks, parseAsm: parseUnixAsmForFunction };
  }
  if (want === 'gcc') {
    return { id: 'gcc', compile: compileGcc, parseRemarks: parseGccRemarks, parseAsm: parseUnixAsmForFunction };
  }

  // Auto-detect by OS
  if (process.platform === 'win32') {
    try { resolveMsvcToolchain(compilerPath); return { id: 'msvc', compile: compileMsvc }; } catch {}
    if (resolveClangToolchain(compilerPath)) {
      return { id: 'clang', compile: compileClang, parseRemarks: parseClangRemarks, parseAsm: parseUnixAsmForFunction };
    }
    if (resolveGccToolchain(compilerPath)) {
      return { id: 'gcc', compile: compileGcc, parseRemarks: parseGccRemarks, parseAsm: parseUnixAsmForFunction };
    }
  } else if (process.platform === 'darwin') {
    if (resolveClangToolchain(compilerPath)) {
      return { id: 'clang', compile: compileClang, parseRemarks: parseClangRemarks, parseAsm: parseUnixAsmForFunction };
    }
    if (resolveGccToolchain(compilerPath)) {
      return { id: 'gcc', compile: compileGcc, parseRemarks: parseGccRemarks, parseAsm: parseUnixAsmForFunction };
    }
  } else {
    // Linux: prefer Clang (richest -Rpass-analysis) then GCC
    if (resolveClangToolchain(compilerPath)) {
      return { id: 'clang', compile: compileClang, parseRemarks: parseClangRemarks, parseAsm: parseUnixAsmForFunction };
    }
    if (resolveGccToolchain(compilerPath)) {
      return { id: 'gcc', compile: compileGcc, parseRemarks: parseGccRemarks, parseAsm: parseUnixAsmForFunction };
    }
  }

  throw new Error('No supported C++ compiler found (checked msvc, clang++, g++). Pass --compiler or install a toolchain.');
}

export function isCudaSource(sourcePath) {
  const ext = path.extname(sourcePath).toLowerCase();
  return ext === '.cu' || ext === '.cuh';
}

export function isPtxSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.ptx';
}

export function isCsvSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.csv';
}

export function isPythonSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.py';
}

export function isJsonSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.json';
}

export function isTextLogSource(sourcePath) {
  const ext = path.extname(sourcePath).toLowerCase();
  return ext === '.log' || ext === '.txt';
}

export {
  compileCuda,
  analyzePtxFile,
  analyzePtxText,
  analyzeNcuCsvFile,
  analyzeNcuSourceCsvFile,
  parseNcuCsv,
  parseNcuCsvDetailed,
  parseNcuSourceCsv,
  isNcuSourceCsv,
  isNcuErrorOutput,
  fusePtxAndNcu,
  analyzeNsysCsvFile,
  parseNsysStatsCsv,
  scanPythonFile,
  resolvePythonInterpreter,
  fallbackJsPythonScan,
  matchPythonLut,
  loadLutRules,
  validateLutDocument,
  discoverProjectLutFiles,
  LUT_SCHEMA_VERSION,
  VALID_TRAITS,
  VALID_MATCH_KEYS,
  parseKinetoTrace,
  analyzeKinetoTraceFile,
  isKinetoTraceObject,
  parseDynamoLog,
  analyzeDynamoLogFile,
  isDynamoLogText,
  parseScaleneJson,
  parseSpeedscopeJson,
  parseCProfileJson,
  analyzeCpuProfFile,
  isScaleneJsonObject,
  isSpeedscopeJsonObject,
  isCProfileJsonObject,
  ACCEL_PROFILE_SCHEMA_VERSION,
  VALID_TARGET_KINDS,
  VALID_LANES,
  VALID_MATCHER_KEYS,
  validateAccelProfile,
  loadAccelProfile,
  ACCEL_IR_SCHEMA_VERSION,
  VALID_IR_OP_KINDS,
  VALID_IR_MEM_SPACES,
  normalizeAccelIrFacts,
  registerAccelIrAdapter,
  findAccelIrAdapter,
  listAccelIrAdapters,
  mergeIntervals,
  totalSpan,
  intersectionSpan,
  parseAccelChromeTrace,
  analyzeAccelTraceFile,
  parseMlirText,
  parseHloText,
  parseAccelIrFile,
  SYSTEM_PROFILE_SCHEMA_VERSION,
  VALID_STAGE_KINDS,
  VALID_TRANSPORTS,
  VALID_DROP_POLICIES,
  VALID_SUB_ROLES,
  VALID_ORDERING_KINDS,
  VALID_ORDERING_MECHANISMS,
  validateSystemProfile,
  loadSystemProfile,
  SYSTEM_METRICS_SCHEMA_VERSION,
  parseSystemChromeTrace,
  parseSystemMetricsJson,
  analyzeSystemTraceFile,
  analyzeSystemMetricsFile,
  isOrderMarkerScannableFile,
  scanOrderingMarkersInText,
  scanOrderingMarkersInFile
};
