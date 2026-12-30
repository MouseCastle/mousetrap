/**
 * mousetrap · Declarative System Topology & Optional SLO Contract (mousetrap-system/1)
 *
 * Strictly zero hardcoded middleware, vendor, or framework names in core.
 * Validates DAG acyclicity, unique stage IDs, channel transport metadata, optional
 * explicit SLO contracts, and trace-mapping matchers.
 */
import fs from 'node:fs';
import path from 'node:path';

export const SYSTEM_PROFILE_SCHEMA_VERSION = 'mousetrap-system/1';

export const VALID_STAGE_KINDS = new Set([
  'cpu',
  'gpu',
  'npu',
  'tpu',
  'lpu',
  'ipc',
  'io'
]);

export const VALID_TRANSPORTS = new Set([
  'in-proc-queue',
  'shm',
  'dma-buf',
  'cuda-ipc',
  'socket',
  'pipe',
  'custom'
]);

export const VALID_DROP_POLICIES = new Set([
  'none',
  'drop-oldest',
  'drop-newest',
  'reject-ingress'
]);

export const VALID_SUB_ROLES = new Set([
  'service',
  'queue_wait',
  'lock_wait',
  'ipc_serialize',
  'ipc_transfer',
  'noise_worker',
  'lifecycle_teardown'
]);

export const VALID_ORDERING_KINDS = new Set([
  'happens_before',
  'monotonic_seq',
  'mutual_exclusion'
]);

export const VALID_ORDERING_MECHANISMS = new Set([
  'none',
  'mutex',
  'cv',
  'atomic',
  'spsc_ring',
  'reorder_buffer',
  'channel'
]);

const POSITIVE_REGEX_KEYS = ['pidRegex', 'tidRegex', 'catRegex', 'nameRegex'];
const NEGATIVE_REGEX_KEYS = ['excludeCatRegex', 'excludeNameRegex'];
const VALID_TRACE_MAP_KEYS = new Set([
  'stageId',
  'subRole',
  ...POSITIVE_REGEX_KEYS,
  ...NEGATIVE_REGEX_KEYS
]);

const VALID_TOP_KEYS = new Set([
  'schemaVersion',
  'name',
  'description',
  'host',
  'sloContract',
  'orderingContracts',
  'stages',
  'traceMapping'
]);

const VALID_ORDERING_KEYS = new Set([
  'id',
  'kind',
  'beforeStage',
  'afterStage',
  'stage',
  'stageA',
  'stageB',
  'mechanism',
  'fragileMarginUs'
]);

const VALID_HOST_KEYS = new Set([
  'physicalCores',
  'dramBandwidthGBs',
  'pcieBandwidthGBs',
  'unifiedMemory'
]);

const VALID_SLO_KEYS = new Set([
  'maxP99Us',
  'minHeadroomPct',
  'dropPolicy'
]);

const VALID_STAGE_KEYS = new Set([
  'id',
  'role',
  'kind',
  'process',
  'thread',
  'outputCritical',
  'dependsOn',
  'channelOut'
]);

const VALID_CHANNEL_KEYS = new Set([
  'transport',
  'zeroCopy',
  'queueCapacity'
]);

function assertPositiveFinite(val, label, origin) {
  if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
    throw new Error(`Invalid system profile (${origin}): ${label} must be a positive finite number.`);
  }
}

function checkUnknownKeys(obj, validSet, context, origin) {
  for (const k of Object.keys(obj)) {
    if (!validSet.has(k)) {
      throw new Error(
        `Invalid system profile (${origin}): unknown key "${k}" in ${context}. ` +
        `Allowed keys: ${[...validSet].join(', ')}.`
      );
    }
  }
}

function detectDagCycle(stages) {
  // 0 = unvisited, 1 = visiting, 2 = visited
  const color = new Map();
  const byId = new Map(stages.map(s => [s.id, s]));

  function dfs(id, trail) {
    color.set(id, 1);
    const st = byId.get(id);
    for (const dep of (st?.dependsOn || [])) {
      const c = color.get(dep) || 0;
      if (c === 1) {
        return [...trail, dep];
      }
      if (c === 0) {
        const cyc = dfs(dep, [...trail, dep]);
        if (cyc) return cyc;
      }
    }
    color.set(id, 2);
    return null;
  }

  for (const s of stages) {
    if ((color.get(s.id) || 0) === 0) {
      const cyc = dfs(s.id, [s.id]);
      if (cyc) return cyc;
    }
  }
  return null;
}

/**
 * Strictly validate and compile a `mousetrap-system/1` profile document.
 */
export function validateSystemProfile(doc, origin = '<inline>') {
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error(`Invalid system profile (${origin}): root must be a JSON object.`);
  }
  checkUnknownKeys(doc, VALID_TOP_KEYS, 'root', origin);

  if (doc.schemaVersion !== SYSTEM_PROFILE_SCHEMA_VERSION) {
    throw new Error(
      `Invalid system profile (${origin}): schemaVersion must be "${SYSTEM_PROFILE_SCHEMA_VERSION}", got "${doc.schemaVersion}".`
    );
  }

  // Optional host metadata
  const host = {};
  if (doc.host !== undefined) {
    if (!doc.host || typeof doc.host !== 'object' || Array.isArray(doc.host)) {
      throw new Error(`Invalid system profile (${origin}): "host" must be an object.`);
    }
    checkUnknownKeys(doc.host, VALID_HOST_KEYS, 'host', origin);
    if (doc.host.physicalCores !== undefined) {
      if (!Number.isInteger(doc.host.physicalCores) || doc.host.physicalCores <= 0) {
        throw new Error(`Invalid system profile (${origin}): host.physicalCores must be a positive integer.`);
      }
      host.physicalCores = doc.host.physicalCores;
    }
    if (doc.host.dramBandwidthGBs !== undefined) {
      assertPositiveFinite(doc.host.dramBandwidthGBs, 'host.dramBandwidthGBs', origin);
      host.dramBandwidthGBs = doc.host.dramBandwidthGBs;
    }
    if (doc.host.pcieBandwidthGBs !== undefined) {
      assertPositiveFinite(doc.host.pcieBandwidthGBs, 'host.pcieBandwidthGBs', origin);
      host.pcieBandwidthGBs = doc.host.pcieBandwidthGBs;
    }
    if (doc.host.unifiedMemory !== undefined) {
      if (typeof doc.host.unifiedMemory !== 'boolean') {
        throw new Error(`Invalid system profile (${origin}): host.unifiedMemory must be a boolean.`);
      }
      host.unifiedMemory = doc.host.unifiedMemory;
    }
  }

  // Optional explicit SLO contract (hard-gated ONLY for explicitly declared clauses)
  let sloContract = null;
  if (doc.sloContract !== undefined && doc.sloContract !== null) {
    if (typeof doc.sloContract !== 'object' || Array.isArray(doc.sloContract)) {
      throw new Error(`Invalid system profile (${origin}): "sloContract" must be an object.`);
    }
    checkUnknownKeys(doc.sloContract, VALID_SLO_KEYS, 'sloContract', origin);
    const normSlo = {};
    if (doc.sloContract.maxP99Us !== undefined) {
      assertPositiveFinite(doc.sloContract.maxP99Us, 'sloContract.maxP99Us', origin);
      normSlo.maxP99Us = doc.sloContract.maxP99Us;
    }
    if (doc.sloContract.minHeadroomPct !== undefined) {
      const mh = doc.sloContract.minHeadroomPct;
      if (typeof mh !== 'number' || !Number.isFinite(mh) || mh < 0 || mh > 100) {
        throw new Error(`Invalid system profile (${origin}): sloContract.minHeadroomPct must be between 0 and 100.`);
      }
      normSlo.minHeadroomPct = mh;
    }
    if (doc.sloContract.dropPolicy !== undefined) {
      if (!VALID_DROP_POLICIES.has(doc.sloContract.dropPolicy)) {
        throw new Error(
          `Invalid system profile (${origin}): sloContract.dropPolicy must be one of ${[...VALID_DROP_POLICIES].join(', ')}.`
        );
      }
      normSlo.dropPolicy = doc.sloContract.dropPolicy;
    }
    if (Object.keys(normSlo).length > 0) sloContract = normSlo;
  }

  // Required stages[]
  if (!Array.isArray(doc.stages) || doc.stages.length === 0) {
    throw new Error(`Invalid system profile (${origin}): "stages" must be a non-empty array.`);
  }
  const seenIds = new Set();
  const stages = [];
  for (let i = 0; i < doc.stages.length; i++) {
    const raw = doc.stages[i];
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new Error(`Invalid system profile (${origin}): stages[${i}] must be an object.`);
    }
    checkUnknownKeys(raw, VALID_STAGE_KEYS, `stages[${i}]`, origin);
    const id = typeof raw.id === 'string' ? raw.id.trim() : '';
    if (!id) {
      throw new Error(`Invalid system profile (${origin}): stages[${i}].id must be a non-empty string.`);
    }
    if (seenIds.has(id)) {
      throw new Error(`Invalid system profile (${origin}): duplicate stage id "${id}".`);
    }
    seenIds.add(id);

    if (!VALID_STAGE_KINDS.has(raw.kind)) {
      throw new Error(
        `Invalid system profile (${origin}): stages[${i}].kind ("${raw.kind}") must be one of ${[...VALID_STAGE_KINDS].join(', ')}.`
      );
    }

    const outputCritical = raw.outputCritical === undefined ? true : raw.outputCritical;
    if (typeof outputCritical !== 'boolean') {
      throw new Error(`Invalid system profile (${origin}): stages[${i}].outputCritical must be a boolean.`);
    }

    const dependsOn = raw.dependsOn === undefined ? [] : raw.dependsOn;
    if (!Array.isArray(dependsOn) || dependsOn.some(d => typeof d !== 'string' || !d.trim())) {
      throw new Error(`Invalid system profile (${origin}): stages[${i}].dependsOn must be an array of non-empty stage IDs.`);
    }

    let channelOut = null;
    if (raw.channelOut !== undefined && raw.channelOut !== null) {
      if (typeof raw.channelOut !== 'object' || Array.isArray(raw.channelOut)) {
        throw new Error(`Invalid system profile (${origin}): stages[${i}].channelOut must be an object.`);
      }
      checkUnknownKeys(raw.channelOut, VALID_CHANNEL_KEYS, `stages[${i}].channelOut`, origin);
      if (!VALID_TRANSPORTS.has(raw.channelOut.transport)) {
        throw new Error(
          `Invalid system profile (${origin}): stages[${i}].channelOut.transport must be one of ${[...VALID_TRANSPORTS].join(', ')}.`
        );
      }
      if (raw.channelOut.zeroCopy !== undefined && typeof raw.channelOut.zeroCopy !== 'boolean') {
        throw new Error(`Invalid system profile (${origin}): stages[${i}].channelOut.zeroCopy must be a boolean.`);
      }
      if (raw.channelOut.queueCapacity !== undefined && raw.channelOut.queueCapacity !== null) {
        if (!Number.isInteger(raw.channelOut.queueCapacity) || raw.channelOut.queueCapacity <= 0) {
          throw new Error(`Invalid system profile (${origin}): stages[${i}].channelOut.queueCapacity must be a positive integer or null.`);
        }
      }
      channelOut = {
        transport: raw.channelOut.transport,
        zeroCopy: raw.channelOut.zeroCopy === true,
        queueCapacity: raw.channelOut.queueCapacity === undefined ? null : raw.channelOut.queueCapacity
      };
    }

    stages.push({
      id,
      role: typeof raw.role === 'string' && raw.role.trim() ? raw.role.trim() : id,
      kind: raw.kind,
      process: typeof raw.process === 'string' && raw.process.trim() ? raw.process.trim() : null,
      thread: typeof raw.thread === 'string' && raw.thread.trim() ? raw.thread.trim() : null,
      outputCritical,
      dependsOn: dependsOn.map(d => d.trim()),
      channelOut
    });
  }

  // Validate dependsOn references exist
  for (const s of stages) {
    for (const dep of s.dependsOn) {
      if (!seenIds.has(dep)) {
        throw new Error(`Invalid system profile (${origin}): stage "${s.id}" dependsOn unknown stage "${dep}".`);
      }
    }
  }

  // Validate DAG has no cycles
  const cycle = detectDagCycle(stages);
  if (cycle) {
    throw new Error(`Invalid system profile (${origin}): stage dependency graph contains a cycle (${cycle.join(' -> ')}).`);
  }

  // Optional traceMapping[]
  const compiledTraceMapping = [];
  const teardownStageIds = new Set();
  if (doc.traceMapping !== undefined) {
    if (!Array.isArray(doc.traceMapping)) {
      throw new Error(`Invalid system profile (${origin}): "traceMapping" must be an array.`);
    }
    for (let i = 0; i < doc.traceMapping.length; i++) {
      const m = doc.traceMapping[i];
      if (!m || typeof m !== 'object' || Array.isArray(m)) {
        throw new Error(`Invalid system profile (${origin}): traceMapping[${i}] must be an object.`);
      }
      checkUnknownKeys(m, VALID_TRACE_MAP_KEYS, `traceMapping[${i}]`, origin);
      const subRole = String(m.subRole || '').trim();
      if (!VALID_SUB_ROLES.has(subRole)) {
        throw new Error(
          `Invalid system profile (${origin}): traceMapping[${i}].subRole ("${subRole}") must be one of ${[...VALID_SUB_ROLES].join(', ')}.`
        );
      }
      const stageId = typeof m.stageId === 'string' ? m.stageId.trim() : '';
      if (!stageId) {
        throw new Error(`Invalid system profile (${origin}): traceMapping[${i}].stageId must be a non-empty string.`);
      }
      if (subRole === 'lifecycle_teardown') {
        teardownStageIds.add(stageId);
      } else if (subRole !== 'noise_worker' && !seenIds.has(stageId)) {
        throw new Error(`Invalid system profile (${origin}): traceMapping[${i}].stageId "${stageId}" does not match any declared stage.`);
      }

      const compiled = { stageId, subRole };
      let hasPositive = false;
      for (const rk of [...POSITIVE_REGEX_KEYS, ...NEGATIVE_REGEX_KEYS]) {
        if (m[rk] === undefined) continue;
        if (typeof m[rk] !== 'string' || !m[rk].trim()) {
          throw new Error(`Invalid system profile (${origin}): traceMapping[${i}].${rk} must be a non-empty regex string.`);
        }
        if (POSITIVE_REGEX_KEYS.includes(rk)) hasPositive = true;
        try {
          compiled[rk] = new RegExp(m[rk], 'i');
        } catch (err) {
          throw new Error(`Invalid system profile (${origin}): invalid regex in traceMapping[${i}].${rk}: ${err.message}`);
        }
      }
      if (!hasPositive) {
        throw new Error(
          `Invalid system profile (${origin}): traceMapping[${i}] must specify at least one positive matcher (${POSITIVE_REGEX_KEYS.join(', ')}).`
        );
      }
      compiledTraceMapping.push(compiled);
    }
  }

  // Optional orderingContracts[]
  const orderingContracts = [];
  if (doc.orderingContracts !== undefined) {
    if (!Array.isArray(doc.orderingContracts)) {
      throw new Error(`Invalid system profile (${origin}): "orderingContracts" must be an array.`);
    }
    const seenContractIds = new Set();
    for (let i = 0; i < doc.orderingContracts.length; i++) {
      const c = doc.orderingContracts[i];
      if (!c || typeof c !== 'object' || Array.isArray(c)) {
        throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}] must be an object.`);
      }
      checkUnknownKeys(c, VALID_ORDERING_KEYS, `orderingContracts[${i}]`, origin);
      const id = typeof c.id === 'string' ? c.id.trim() : '';
      if (!id) {
        throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].id must be a non-empty string.`);
      }
      if (seenContractIds.has(id)) {
        throw new Error(`Invalid system profile (${origin}): duplicate orderingContract id "${id}".`);
      }
      seenContractIds.add(id);

      if (!VALID_ORDERING_KINDS.has(c.kind)) {
        throw new Error(
          `Invalid system profile (${origin}): orderingContracts[${i}].kind ("${c.kind}") must be one of ${[...VALID_ORDERING_KINDS].join(', ')}.`
        );
      }

      const mechanism = c.mechanism === undefined ? 'none' : String(c.mechanism).trim();
      if (!VALID_ORDERING_MECHANISMS.has(mechanism)) {
        throw new Error(
          `Invalid system profile (${origin}): orderingContracts[${i}].mechanism ("${mechanism}") must be one of ${[...VALID_ORDERING_MECHANISMS].join(', ')}.`
        );
      }

      let fragileMarginUs = 200;
      if (c.fragileMarginUs !== undefined) {
        assertPositiveFinite(c.fragileMarginUs, `orderingContracts[${i}].fragileMarginUs`, origin);
        fragileMarginUs = c.fragileMarginUs;
      }

      const norm = { id, kind: c.kind, mechanism, fragileMarginUs };
      if (c.kind === 'happens_before') {
        const beforeStage = typeof c.beforeStage === 'string' ? c.beforeStage.trim() : '';
        const afterStage = typeof c.afterStage === 'string' ? c.afterStage.trim() : '';
        if (!beforeStage || !seenIds.has(beforeStage)) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].beforeStage "${beforeStage}" must reference a declared stage.`);
        }
        if (!afterStage || !seenIds.has(afterStage)) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].afterStage "${afterStage}" must reference a declared stage.`);
        }
        if (beforeStage === afterStage) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}] beforeStage and afterStage must be distinct.`);
        }
        norm.beforeStage = beforeStage;
        norm.afterStage = afterStage;
      } else if (c.kind === 'monotonic_seq') {
        const stage = typeof c.stage === 'string' ? c.stage.trim() : '';
        if (!stage || !seenIds.has(stage)) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].stage "${stage}" must reference a declared stage.`);
        }
        norm.stage = stage;
      } else if (c.kind === 'mutual_exclusion') {
        const stageA = typeof c.stageA === 'string' ? c.stageA.trim() : '';
        const stageB = typeof c.stageB === 'string' ? c.stageB.trim() : '';
        const validA = seenIds.has(stageA) || teardownStageIds.has(stageA);
        const validB = seenIds.has(stageB) || teardownStageIds.has(stageB);
        if (!stageA || !validA) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].stageA "${stageA}" must reference a declared stage or lifecycle_teardown mapping.`);
        }
        if (!stageB || !validB) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}].stageB "${stageB}" must reference a declared stage or lifecycle_teardown mapping.`);
        }
        if (stageA === stageB) {
          throw new Error(`Invalid system profile (${origin}): orderingContracts[${i}] stageA and stageB must be distinct.`);
        }
        norm.stageA = stageA;
        norm.stageB = stageB;
      }
      orderingContracts.push(norm);
    }
  }

  return {
    schemaVersion: SYSTEM_PROFILE_SCHEMA_VERSION,
    name: typeof doc.name === 'string' && doc.name.trim() ? doc.name.trim() : 'system-profile',
    description: doc.description || null,
    origin,
    host,
    sloContract,
    orderingContracts,
    stages,
    stageMap: new Map(stages.map(s => [s.id, s])),
    traceMapping: doc.traceMapping || [],
    compiledTraceMapping
  };
}

export function loadSystemProfile(profilePath) {
  const abs = path.resolve(profilePath);
  if (!fs.existsSync(abs)) {
    throw new Error(`System profile not found: ${abs}`);
  }
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(abs, 'utf8'));
  } catch (err) {
    throw new Error(`Failed to parse system profile JSON (${abs}): ${err.message}`);
  }
  return validateSystemProfile(parsed, abs);
}
