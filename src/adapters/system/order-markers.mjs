/**
 * mousetrap · Static Inline Ordering Marker Scanner (`@mousetrap:order(...)`)
 *
 * Scans C/C++/CUDA (`// @mousetrap:order(...)`) and Python (`# @mousetrap:order(...)`)
 * source comments for explicit concurrency/ordering invariants so coding agents see them
 * immediately in `agentPlan.safetyBlocks[]` (`rule: 'ORDERING_CONTRACT_MARKER'`).
 *
 * Strictly zero external dependencies and zero hardcoded middleware/vendor names.
 */
import fs from 'node:fs';
import path from 'node:path';

const MARKER_LINE_RE = /(?:\/\/|#)\s*@mousetrap:order\s*\(([^)]*)\)/;
const SHORTHAND_HB_RE = /^happens_before\s*:\s*([^\s,->]+)\s*->\s*([^\s,]+)$/i;
const SHORTHAND_MX_RE = /^mutual_exclusion\s*:\s*([^\s,<->]+)\s*<->\s*([^\s,]+)$/i;
const SHORTHAND_MS_RE = /^monotonic_seq\s*:\s*([^\s,]+)$/i;
const KV_PAIR_RE = /^([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|:)\s*(?:"([^"]*)"|'([^']*)'|(.+))$/;

const SOURCE_EXTS = new Set(['.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.hh', '.cu', '.cuh', '.py']);

function splitMarkerParts(body) {
  const parts = [];
  let cur = '';
  let quote = null;
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (quote) {
      cur += ch;
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
    } else if (ch === ',') {
      if (cur.trim()) parts.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

export function isOrderMarkerScannableFile(filePath) {
  if (!filePath || typeof filePath !== 'string') return false;
  return SOURCE_EXTS.has(path.extname(filePath).toLowerCase());
}

/**
 * Scan source text for inline `@mousetrap:order(...)` markers.
 */
export function scanOrderingMarkersInText(sourceText, filePath = '<inline>') {
  if (!sourceText || typeof sourceText !== 'string') return [];
  const lines = sourceText.replace(/\r\n/g, '\n').split('\n');
  const basename = path.basename(filePath);
  const markers = [];

  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(MARKER_LINE_RE);
    if (!m) continue;
    const body = m[1] || '';
    const attrs = {};
    const parts = splitMarkerParts(body);

    for (const part of parts) {
      const hb = part.match(SHORTHAND_HB_RE);
      if (hb) {
        attrs.kind = 'happens_before';
        attrs.before = hb[1].trim();
        attrs.after = hb[2].trim();
        continue;
      }
      const mx = part.match(SHORTHAND_MX_RE);
      if (mx) {
        attrs.kind = 'mutual_exclusion';
        attrs.a = mx[1].trim();
        attrs.b = mx[2].trim();
        continue;
      }
      const ms = part.match(SHORTHAND_MS_RE);
      if (ms) {
        attrs.kind = 'monotonic_seq';
        attrs.stage = ms[1].trim();
        continue;
      }
      const kv = part.match(KV_PAIR_RE);
      if (kv) {
        const key = kv[1].trim();
        const val = (kv[2] ?? kv[3] ?? kv[4] ?? '').trim();
        attrs[key] = val;
      }
    }

    const kind = attrs.kind || 'unspecified';
    const parseWarning = kind === 'unspecified'
      ? 'Unrecognized @mousetrap:order(...) syntax; use key=value or shorthand like "happens_before: A -> B, mechanism: spsc_ring".'
      : null;

    markers.push({
      file: filePath,
      basename,
      line: i + 1,
      kind,
      ...(attrs.before ? { before: attrs.before } : {}),
      ...(attrs.after ? { after: attrs.after } : {}),
      ...(attrs.stage ? { stage: attrs.stage } : {}),
      ...(attrs.a ? { a: attrs.a } : {}),
      ...(attrs.b ? { b: attrs.b } : {}),
      ...(attrs.mechanism ? { mechanism: attrs.mechanism } : {}),
      ...(attrs.note ? { note: attrs.note } : {}),
      ...(parseWarning ? { parseWarning } : {}),
      raw: m[0].trim()
    });
  }

  return markers;
}

/**
 * Scan a file on disk for `@mousetrap:order(...)` markers.
 */
export function scanOrderingMarkersInFile(filePath) {
  if (!isOrderMarkerScannableFile(filePath)) return [];
  try {
    const abs = path.resolve(filePath);
    if (!fs.existsSync(abs) || fs.statSync(abs).isDirectory()) return [];
    const txt = fs.readFileSync(abs, 'utf8');
    return scanOrderingMarkersInText(txt, abs);
  } catch {
    return [];
  }
}
