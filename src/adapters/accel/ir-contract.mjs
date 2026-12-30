/**
 * mousetrap · Pluggable Low-Level Accelerator IR/ASM Fact Contract (mousetrap-accel-ir/1)
 *
 * Neutral fact schema and lightweight adapter registry so future low-level IR/ASM parsers
 * can plug into the same deterministic accelerator verdict engine without coupling to core.
 */

export const ACCEL_IR_SCHEMA_VERSION = 'mousetrap-accel-ir/1';

export const VALID_IR_OP_KINDS = new Set([
  'matrix',
  'special_fn',
  'dma',
  'spill',
  'host_fallback',
  'compile',
  'sync'
]);

export const VALID_IR_MEM_SPACES = new Set([
  'sram',
  'dram',
  'hbm',
  'host',
  'unknown'
]);

function normOptionalNonNegNum(val, label, idx) {
  if (val === undefined || val === null) return null;
  if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) {
    throw new Error(`Invalid accel IR fact[${idx}]: ${label} must be a non-negative finite number or null.`);
  }
  return val;
}

/**
 * Normalize and validate an array (or `{ schemaVersion, facts }` envelope) of low-level IR facts.
 */
export function normalizeAccelIrFacts(rawFacts) {
  if (rawFacts == null) return [];
  let list = rawFacts;
  if (!Array.isArray(rawFacts)) {
    if (typeof rawFacts === 'object' && Array.isArray(rawFacts.facts)) {
      if (rawFacts.schemaVersion && rawFacts.schemaVersion !== ACCEL_IR_SCHEMA_VERSION) {
        throw new Error(
          `Invalid accel IR envelope: schemaVersion must be "${ACCEL_IR_SCHEMA_VERSION}", got "${rawFacts.schemaVersion}".`
        );
      }
      list = rawFacts.facts;
    } else {
      throw new Error('normalizeAccelIrFacts expects an array of facts or a { facts: [...] } object.');
    }
  }

  return list.map((raw, idx) => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new Error(`Invalid accel IR fact[${idx}]: expected an object.`);
    }
    const opKind = String(raw.opKind || '').trim();
    if (!VALID_IR_OP_KINDS.has(opKind)) {
      throw new Error(
        `Invalid accel IR fact[${idx}]: opKind "${opKind}" is not supported. ` +
        `Allowed: ${[...VALID_IR_OP_KINDS].join(', ')}.`
      );
    }
    const memSpace = raw.memSpace == null ? 'unknown' : String(raw.memSpace).trim();
    if (!VALID_IR_MEM_SPACES.has(memSpace)) {
      throw new Error(
        `Invalid accel IR fact[${idx}]: memSpace "${memSpace}" is not supported. ` +
        `Allowed: ${[...VALID_IR_MEM_SPACES].join(', ')}.`
      );
    }
    const name = typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : `${opKind}#${idx}`;
    const sourceLoc = raw.sourceLoc == null ? null : String(raw.sourceLoc).trim() || null;

    return {
      opKind,
      memSpace,
      bytes: normOptionalNonNegNum(raw.bytes, 'bytes', idx),
      workingSetBytes: normOptionalNonNegNum(raw.workingSetBytes, 'workingSetBytes', idx),
      durationUs: normOptionalNonNegNum(raw.durationUs, 'durationUs', idx),
      name,
      sourceLoc
    };
  });
}

// Lightweight adapter registry
const _adapters = new Map();

export function registerAccelIrAdapter(adapter) {
  if (!adapter || typeof adapter !== 'object') {
    throw new Error('registerAccelIrAdapter requires an adapter object.');
  }
  const id = String(adapter.id || '').trim();
  if (!id) throw new Error('registerAccelIrAdapter: adapter.id must be a non-empty string.');
  if (typeof adapter.match !== 'function' || typeof adapter.parse !== 'function') {
    throw new Error(`registerAccelIrAdapter("${id}"): adapter must define match() and parse() functions.`);
  }
  _adapters.set(id, adapter);
  return adapter;
}

export function findAccelIrAdapter(filePath, content = '') {
  for (const adapter of _adapters.values()) {
    try {
      if (adapter.match(filePath, content)) return adapter;
    } catch {
      // ignore failing matcher
    }
  }
  return null;
}

export function listAccelIrAdapters() {
  return [..._adapters.keys()];
}
