/**
 * mousetrap · Standard Open Compiler Text IR Adapters (MLIR & HLO)
 *
 * Parses standard MLIR (`linalg`/`math`/`memref`/`tosa`/`affine`) and HLO text IR
 * into neutral `mousetrap-accel-ir/1` facts (`AccelIrFact[]`) and registers both
 * adapters in `ir-contract.mjs` with zero hardcoded vendor or SDK names.
 */
import fs from 'node:fs';
import path from 'node:path';
import {
  ACCEL_IR_SCHEMA_VERSION,
  normalizeAccelIrFacts,
  registerAccelIrAdapter,
  findAccelIrAdapter
} from './ir-contract.mjs';

const DTYPE_BYTES = {
  i1: 1,
  pred: 1,
  i8: 1,
  si8: 1,
  ui8: 1,
  s8: 1,
  u8: 1,
  f8: 1,
  i16: 2,
  si16: 2,
  ui16: 2,
  s16: 2,
  u16: 2,
  f16: 2,
  bf16: 2,
  i32: 4,
  si32: 4,
  ui32: 4,
  s32: 4,
  u32: 4,
  f32: 4,
  i64: 8,
  si64: 8,
  ui64: 8,
  s64: 8,
  u64: 8,
  f64: 8
};

function computeStaticTensorBytes(dims, dtype) {
  const elemBytes = DTYPE_BYTES[String(dtype || '').toLowerCase()];
  if (!elemBytes || !Array.isArray(dims) || dims.length === 0) return null;
  let elems = 1;
  for (const d of dims) {
    if (!Number.isInteger(d) || d <= 0) return null;
    elems *= d;
  }
  return elems * elemBytes;
}

/**
 * Parse MLIR text (`linalg`, `math`, `memref`, `tosa`, `affine`) into neutral IR facts.
 */
export function parseMlirText(text, origin = '<mlir>') {
  const lines = String(text || '').split(/\r?\n/);
  const baseName = path.basename(origin);
  const rawFacts = [];

  const memrefRe = /memref<([0-9x?]+)x([a-z0-9]+)(?:\s*,\s*([^>]+))?>/gi;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('//')) continue;

    let opKind = null;
    let opName = null;
    if (/\blinalg\.(?:batch_)?matmul\b|\blinalg\.conv_[a-z0-9_]+\b/i.test(trimmed)) {
      opKind = 'matrix';
      opName = trimmed.match(/\b(linalg\.(?:batch_)?matmul|linalg\.conv_[a-z0-9_]+)\b/i)?.[1] || 'linalg.matrix';
    } else if (/\b(?:math\.(?:exp|rsqrt|tanh|erf)|linalg\.reduce|tosa\.softmax)\b/i.test(trimmed)) {
      opKind = 'special_fn';
      opName = trimmed.match(/\b(math\.(?:exp|rsqrt|tanh|erf)|linalg\.reduce|tosa\.softmax)\b/i)?.[1] || 'special_fn';
    } else if (/\b(?:memref\.spill|spill)\b/i.test(trimmed)) {
      opKind = 'spill';
      opName = trimmed.match(/\b(memref\.spill|[a-z0-9_.]*spill[a-z0-9_.]*)\b/i)?.[1] || 'spill';
    } else if (/\b(?:memref\.copy|memref\.dma_start|affine\.dma_start)\b/i.test(trimmed)) {
      opKind = 'dma';
      opName = trimmed.match(/\b(memref\.copy|memref\.dma_start|affine\.dma_start)\b/i)?.[1] || 'dma';
    }

    if (!opKind) continue;

    let totalBytes = 0;
    let maxTensorBytes = null;
    let hasSramSpace = false;
    let hasDramSpace = false;

    memrefRe.lastIndex = 0;
    let m;
    while ((m = memrefRe.exec(trimmed)) !== null) {
      const dimParts = m[1].split('x').map(s => (/^\d+$/.test(s) ? parseInt(s, 10) : null));
      const dtype = m[2];
      const addrMeta = m[3] ? m[3].trim() : '';
      const sz = dimParts.every(d => d != null) ? computeStaticTensorBytes(dimParts, dtype) : null;
      if (sz != null) {
        totalBytes += sz;
        maxTensorBytes = maxTensorBytes == null ? sz : Math.max(maxTensorBytes, sz);
      }
      const spaceMatch = addrMeta.match(/(?:^|,\s*)(\d+)\s*$/);
      if (spaceMatch) {
        const spaceId = parseInt(spaceMatch[1], 10);
        if (spaceId > 0) hasSramSpace = true;
        else hasDramSpace = true;
      } else {
        hasDramSpace = true;
      }
    }

    const memSpace = opKind === 'spill'
      ? 'dram'
      : (hasSramSpace && !hasDramSpace ? 'sram' : (hasDramSpace ? 'dram' : 'unknown'));

    rawFacts.push({
      opKind,
      memSpace,
      bytes: maxTensorBytes,
      workingSetBytes: totalBytes > 0 ? totalBytes : null,
      durationUs: null,
      name: opName,
      sourceLoc: `${baseName}:L${i + 1}`
    });
  }

  return {
    schemaVersion: ACCEL_IR_SCHEMA_VERSION,
    format: 'mlir',
    facts: normalizeAccelIrFacts(rawFacts)
  };
}

/**
 * Parse HLO text IR (`dot`, `convolution`, `exponential`, `rsqrt`, `reduce`, `tanh`, `copy`, `all-reduce`, `async-start`)
 * into neutral IR facts.
 */
export function parseHloText(text, origin = '<hlo>') {
  const lines = String(text || '').split(/\r?\n/);
  const baseName = path.basename(origin);
  const rawFacts = [];

  const tensorRe = /\b(f16|bf16|f32|f64|s8|u8|s16|u16|s32|u32|s64|u64|pred)\[([0-9,\s]+)\]/gi;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('//') || trimmed.startsWith('#')) continue;

    let opKind = null;
    let opName = null;
    if (/\bspill\b/i.test(trimmed) && /=/.test(trimmed)) {
      opKind = 'spill';
      opName = trimmed.match(/^([%\w.-]+)\s*=/)?.[1] || 'spill';
    } else if (/=.*\b(dot|convolution)\s*\(/i.test(trimmed)) {
      opKind = 'matrix';
      opName = trimmed.match(/\b(dot|convolution)\s*\(/i)?.[1] || 'dot';
    } else if (/=.*\b(exponential|rsqrt|reduce|tanh)\s*\(/i.test(trimmed)) {
      opKind = 'special_fn';
      opName = trimmed.match(/\b(exponential|rsqrt|reduce|tanh)\s*\(/i)?.[1] || 'special_fn';
    } else if (/=.*\b(copy|all-reduce|async-start)\s*\(/i.test(trimmed)) {
      opKind = 'dma';
      opName = trimmed.match(/\b(copy|all-reduce|async-start)\s*\(/i)?.[1] || 'dma';
    }

    if (!opKind) continue;

    let totalBytes = 0;
    let maxTensorBytes = null;
    tensorRe.lastIndex = 0;
    let m;
    while ((m = tensorRe.exec(trimmed)) !== null) {
      const dtype = m[1];
      const dims = m[2].split(',').map(s => parseInt(s.trim(), 10)).filter(n => Number.isInteger(n) && n > 0);
      const sz = computeStaticTensorBytes(dims, dtype);
      if (sz != null) {
        totalBytes += sz;
        maxTensorBytes = maxTensorBytes == null ? sz : Math.max(maxTensorBytes, sz);
      }
    }

    let memSpace = 'unknown';
    if (opKind === 'spill' || /memory_space\s*=\s*0|\boff-chip\b|\bdram\b/i.test(trimmed)) {
      memSpace = 'dram';
    } else if (/\bhbm\b/i.test(trimmed)) {
      memSpace = 'hbm';
    } else if (/memory_space\s*=\s*[1-9]\d*|\bon-chip\b|\bsram\b/i.test(trimmed)) {
      memSpace = 'sram';
    }

    rawFacts.push({
      opKind,
      memSpace,
      bytes: maxTensorBytes,
      workingSetBytes: totalBytes > 0 ? totalBytes : null,
      durationUs: null,
      name: opName,
      sourceLoc: `${baseName}:L${i + 1}`
    });
  }

  return {
    schemaVersion: ACCEL_IR_SCHEMA_VERSION,
    format: 'hlo',
    facts: normalizeAccelIrFacts(rawFacts)
  };
}

// Register built-in text IR adapters in ir-contract.mjs
registerAccelIrAdapter({
  id: 'mlir-text',
  match: (filePath, content = '') => (
    path.extname(String(filePath || '')).toLowerCase() === '.mlir' ||
    /\b(?:linalg\.(?:batch_)?matmul|memref\.dma_start|memref<[^>]+>)\b/.test(String(content || ''))
  ),
  parse: (filePath, content) => parseMlirText(content, filePath)
});

registerAccelIrAdapter({
  id: 'hlo-text',
  match: (filePath, content = '') => (
    path.extname(String(filePath || '')).toLowerCase() === '.hlo' ||
    /\bHloModule\b|=\s*(?:f16|bf16|f32|s8)\[/.test(String(content || ''))
  ),
  parse: (filePath, content) => parseHloText(content, filePath)
});

/**
 * Load and parse an accelerator IR file (`.mlir`, `.hlo`, or JSON `mousetrap-accel-ir/1`).
 */
export function parseAccelIrFile(irPath) {
  const abs = path.resolve(irPath);
  if (!fs.existsSync(abs)) {
    throw new Error(`Accelerator IR file not found: ${abs}`);
  }
  const content = fs.readFileSync(abs, 'utf8');
  if (path.extname(abs).toLowerCase() === '.json') {
    const parsed = JSON.parse(content);
    return {
      schemaVersion: ACCEL_IR_SCHEMA_VERSION,
      format: 'json',
      facts: normalizeAccelIrFacts(parsed)
    };
  }
  const adapter = findAccelIrAdapter(abs, content);
  if (!adapter) {
    throw new Error(`Unrecognized accelerator IR file format: ${abs} (expected .mlir, .hlo, or mousetrap-accel-ir/1 .json).`);
  }
  return adapter.parse(abs, content);
}
