/**
 * mousetrap · Cross-Platform Compiler Auto-Router
 * Selects the optimal compiler for Windows (MSVC / Clang), Linux (Clang / GCC),
 * macOS (Apple Clang ARM64/x86_64), and CUDA (.cu -> nvcc), or honors explicit `--compiler`.
 */
import path from 'node:path';
import { compileMsvc, resolveMsvcToolchain } from './msvc.mjs';
import { compileClang, resolveClangToolchain, parseClangRemarks, parseUnixAsmForFunction } from './clang.mjs';
import { compileGcc, resolveGccToolchain, parseGccRemarks } from './gcc.mjs';
import { compileCuda, analyzePtxFile, analyzePtxText } from './cuda.mjs';
import { analyzeNcuCsvFile, parseNcuCsv, fusePtxAndNcu } from './ncu.mjs';
import { analyzeNsysCsvFile, parseNsysStatsCsv } from './nsys.mjs';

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
  return path.extname(sourcePath).toLowerCase() === '.cu';
}

export function isPtxSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.ptx';
}

export function isCsvSource(sourcePath) {
  return path.extname(sourcePath).toLowerCase() === '.csv';
}

export {
  compileCuda,
  analyzePtxFile,
  analyzePtxText,
  analyzeNcuCsvFile,
  parseNcuCsv,
  fusePtxAndNcu,
  analyzeNsysCsvFile,
  parseNsysStatsCsv
};
