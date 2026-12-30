/**
 * mousetrap · Declarative Accelerator Profile Loader & Validator (mousetrap-accel/1)
 *
 * Strictly zero hardcoded vendor, chip, runtime, or SDK names in core.
 * All runtime/profiler event-to-lane mappings live in external declarative JSON profiles.
 */
import fs from 'node:fs';
import path from 'node:path';

export const ACCEL_PROFILE_SCHEMA_VERSION = 'mousetrap-accel/1';

export const VALID_TARGET_KINDS = new Set([
  'gpu',
  'npu',
  'tpu',
  'lpu',
  'fpga',
  'custom'
]);

export const VALID_LANES = [
  'matrix_compute',
  'special_fn',
  'dma_dram_sram',
  'dma_h2d',
  'dma_d2h',
  'host_fallback',
  'compile_or_capture',
  'sync_wait'
];

const VALID_LANE_SET = new Set(VALID_LANES);

export const POSITIVE_MATCHER_KEYS = new Set([
  'catRegex',
  'nameRegex',
  'providerRegex',
  'opNameRegex',
  'pidRegex',
  'tidRegex'
]);

export const NEGATIVE_MATCHER_KEYS = new Set([
  'excludeCatRegex',
  'excludeNameRegex',
  'excludeProviderRegex',
  'excludeOpNameRegex'
]);

export const VALID_MATCHER_KEYS = new Set([
  ...POSITIVE_MATCHER_KEYS,
  ...NEGATIVE_MATCHER_KEYS
]);

export const VALID_TARGET_KEYS = new Set([
  'kind',
  'name',
  'sramBytes',
  'dramBandwidthGBs',
  'peakMatrixFlops',
  'peakSfuFlops',
  'tileAlignDims',
  'dmaAlignBytes',
  'dmaBoundaryBytes',
  'ptrAlignBytes'
]);

export const VALID_FIELD_MAPPING_KEYS = new Set([
  'providerArgKey',
  'opNameArgKey',
  'bytesArgKey',
  'workingSetBytesArgKey',
  'memSpaceArgKey',
  'spillArgKey'
]);

const VALID_TOP_LEVEL_KEYS = new Set([
  'schemaVersion',
  'name',
  'description',
  'target',
  'traceMapping',
  'fieldMapping'
]);

const POSITIVE_TARGET_NUM_KEYS = [
  'sramBytes',
  'dramBandwidthGBs',
  'peakMatrixFlops',
  'peakSfuFlops',
  'dmaAlignBytes',
  'dmaBoundaryBytes',
  'ptrAlignBytes'
];

function assertPositiveNumber(val, label, origin) {
  if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
    throw new Error(`Invalid accel profile (${origin}): ${label} must be a positive finite number.`);
  }
}

function compileMatcherObject(matcher, lane, idx, origin) {
  if (!matcher || typeof matcher !== 'object' || Array.isArray(matcher)) {
    throw new Error(`Invalid accel profile (${origin}): traceMapping.${lane}[${idx}] must be an object.`);
  }
  const keys = Object.keys(matcher);
  if (keys.length === 0) {
    throw new Error(`Invalid accel profile (${origin}): traceMapping.${lane}[${idx}] must not be empty.`);
  }
  let hasPositiveKey = false;
  const compiled = {};
  for (const k of keys) {
    if (!VALID_MATCHER_KEYS.has(k)) {
      throw new Error(
        `Invalid accel profile (${origin}): unknown matcher key "${k}" in traceMapping.${lane}[${idx}]. ` +
        `Allowed keys: ${[...VALID_MATCHER_KEYS].join(', ')}.`
      );
    }
    if (POSITIVE_MATCHER_KEYS.has(k)) hasPositiveKey = true;
    const raw = matcher[k];
    if (typeof raw !== 'string' || raw.trim().length === 0) {
      throw new Error(`Invalid accel profile (${origin}): traceMapping.${lane}[${idx}].${k} must be a non-empty regex string.`);
    }
    try {
      compiled[k] = new RegExp(raw, 'i');
    } catch (err) {
      throw new Error(`Invalid accel profile (${origin}): invalid regex in traceMapping.${lane}[${idx}].${k} ("${raw}"): ${err.message}`);
    }
  }
  if (!hasPositiveKey) {
    throw new Error(
      `Invalid accel profile (${origin}): traceMapping.${lane}[${idx}] must include at least one positive matcher key (${[...POSITIVE_MATCHER_KEYS].join(', ')}); exclude-only matchers are not allowed.`
    );
  }
  return compiled;
}

/**
 * Strictly validate and normalize a `mousetrap-accel/1` profile document.
 */
export function validateAccelProfile(doc, origin = '<inline>') {
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error(`Invalid accel profile (${origin}): root must be a JSON object.`);
  }
  for (const k of Object.keys(doc)) {
    if (!VALID_TOP_LEVEL_KEYS.has(k)) {
      throw new Error(
        `Invalid accel profile (${origin}): unknown top-level key "${k}". ` +
        `Allowed keys: ${[...VALID_TOP_LEVEL_KEYS].join(', ')}.`
      );
    }
  }
  if (doc.schemaVersion !== ACCEL_PROFILE_SCHEMA_VERSION) {
    throw new Error(
      `Invalid accel profile (${origin}): schemaVersion must be "${ACCEL_PROFILE_SCHEMA_VERSION}", got "${doc.schemaVersion}".`
    );
  }

  // Validate target
  if (!doc.target || typeof doc.target !== 'object' || Array.isArray(doc.target)) {
    throw new Error(`Invalid accel profile (${origin}): "target" object is required.`);
  }
  for (const k of Object.keys(doc.target)) {
    if (!VALID_TARGET_KEYS.has(k)) {
      throw new Error(
        `Invalid accel profile (${origin}): unknown target key "${k}". ` +
        `Allowed keys: ${[...VALID_TARGET_KEYS].join(', ')}.`
      );
    }
  }
  if (!VALID_TARGET_KINDS.has(doc.target.kind)) {
    throw new Error(
      `Invalid accel profile (${origin}): target.kind must be one of ${[...VALID_TARGET_KINDS].join(', ')}.`
    );
  }
  if (doc.target.name !== undefined && (typeof doc.target.name !== 'string' || !doc.target.name.trim())) {
    throw new Error(`Invalid accel profile (${origin}): target.name must be a non-empty string.`);
  }
  for (const numKey of POSITIVE_TARGET_NUM_KEYS) {
    if (doc.target[numKey] !== undefined) {
      assertPositiveNumber(doc.target[numKey], `target.${numKey}`, origin);
    }
  }
  if (doc.target.tileAlignDims !== undefined) {
    if (!Array.isArray(doc.target.tileAlignDims) || doc.target.tileAlignDims.length === 0) {
      throw new Error(`Invalid accel profile (${origin}): target.tileAlignDims must be a non-empty array of positive integers.`);
    }
    for (let i = 0; i < doc.target.tileAlignDims.length; i++) {
      const d = doc.target.tileAlignDims[i];
      if (!Number.isInteger(d) || d <= 0) {
        throw new Error(`Invalid accel profile (${origin}): target.tileAlignDims[${i}] must be a positive integer.`);
      }
    }
  }

  // Validate traceMapping
  if (!doc.traceMapping || typeof doc.traceMapping !== 'object' || Array.isArray(doc.traceMapping)) {
    throw new Error(`Invalid accel profile (${origin}): "traceMapping" object is required.`);
  }
  const mappedLanes = Object.keys(doc.traceMapping);
  if (mappedLanes.length === 0) {
    throw new Error(`Invalid accel profile (${origin}): "traceMapping" must map at least one execution lane.`);
  }
  const compiledMapping = {};
  for (const lane of mappedLanes) {
    if (!VALID_LANE_SET.has(lane)) {
      throw new Error(
        `Invalid accel profile (${origin}): unknown lane "${lane}" in traceMapping. ` +
        `Allowed lanes: ${VALID_LANES.join(', ')}.`
      );
    }
    const spec = doc.traceMapping[lane];
    const list = Array.isArray(spec) ? spec : [spec];
    if (list.length === 0) {
      throw new Error(`Invalid accel profile (${origin}): traceMapping.${lane} array must not be empty.`);
    }
    compiledMapping[lane] = list.map((m, idx) => compileMatcherObject(m, lane, idx, origin));
  }

  // Validate optional fieldMapping
  const fieldMapping = {};
  if (doc.fieldMapping !== undefined) {
    if (!doc.fieldMapping || typeof doc.fieldMapping !== 'object' || Array.isArray(doc.fieldMapping)) {
      throw new Error(`Invalid accel profile (${origin}): "fieldMapping" must be an object.`);
    }
    for (const [k, v] of Object.entries(doc.fieldMapping)) {
      if (!VALID_FIELD_MAPPING_KEYS.has(k)) {
        throw new Error(
          `Invalid accel profile (${origin}): unknown fieldMapping key "${k}". ` +
          `Allowed keys: ${[...VALID_FIELD_MAPPING_KEYS].join(', ')}.`
        );
      }
      if (typeof v !== 'string' || !v.trim()) {
        throw new Error(`Invalid accel profile (${origin}): fieldMapping.${k} must be a non-empty string.`);
      }
      fieldMapping[k] = v.trim();
    }
  }

  return {
    schemaVersion: ACCEL_PROFILE_SCHEMA_VERSION,
    name: doc.name || doc.target.name || `${doc.target.kind}-profile`,
    description: doc.description || null,
    origin,
    target: { ...doc.target },
    traceMapping: doc.traceMapping,
    compiledMapping,
    fieldMapping
  };
}

export function loadAccelProfile(profilePath) {
  const abs = path.resolve(profilePath);
  if (!fs.existsSync(abs)) {
    throw new Error(`Accelerator profile not found: ${abs}`);
  }
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(abs, 'utf8'));
  } catch (err) {
    throw new Error(`Failed to parse accelerator profile JSON (${abs}): ${err.message}`);
  }
  return validateAccelProfile(parsed, abs);
}
