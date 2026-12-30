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
const KV_RE = /([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,\s)]+))/g;

const SOURCE_EXTS = new Set(['.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.hh', '.cu', '.cuh', '.py']);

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
    KV_RE.lastIndex = 0;
    let kv;
    while ((kv = KV_RE.exec(body)) !== null) {
      const key = kv[1].trim();
      const val = (kv[2] ?? kv[3] ?? kv[4] ?? '').trim();
      attrs[key] = val;
    }

    const kind = attrs.kind || 'unspecified';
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
