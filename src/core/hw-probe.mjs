/**
 * mousetrap · Zero-Permission Live Hardware Roofline Auto-Calibration (v0.6)
 *
 * Queries `nvidia-smi` (non-fatal, memoized, short timeout, zero root/counter permissions)
 * to auto-disambiguate GPU variants (e.g. H100 PCIe 2000 GB/s vs H100 SXM 3350 GB/s),
 * scale effective compute TFLOPS when clocks are thermally/power throttled (<= 85% max SM clock),
 * and scale PCIe DMA ceilings when link generation or width is degraded.
 */
import { spawnSync } from 'node:child_process';
import { GPU_PRESETS } from '../analyzer/roofline.mjs';

const PCIE_GBS_PER_LANE = {
  1: 0.20,
  2: 0.40,
  3: 0.95,
  4: 1.5625, // Gen4 x8 = 12.5 GB/s, Gen4 x16 = 25.0 GB/s
  5: 3.25,   // Gen5 x8 = 26.0 GB/s, Gen5 x16 = 52.0 GB/s
  6: 6.50
};

let _liveCacheLoaded = false;
let _liveCacheValue = null;

function parseNumField(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (!s || /^\[?n\/?a\]?$/i.test(s) || /^not supported$/i.test(s)) return null;
  const m = s.match(/-?\d+(?:\.\d+)?/);
  return m ? Number(m[0]) : null;
}

function matchPresetFromGpuName(gpuName) {
  const n = String(gpuName || '').trim();
  if (/B200/i.test(n)) return { id: 'b200', preset: { ...GPU_PRESETS.b200 } };
  if (/H100/i.test(n)) {
    if (/\bNVL\b/i.test(n)) {
      return {
        id: 'h100nvl',
        preset: {
          ...GPU_PRESETS.h100,
          name: 'NVIDIA H100 NVL (94GB)',
          vramGBs: 3900,
          nvlinkGBs: 600,
          pcieGBs: 52
        }
      };
    }
    if (/PCIE/i.test(n)) {
      return { id: 'h100pcie', preset: { ...GPU_PRESETS.h100pcie } };
    }
    return { id: 'h100', preset: { ...GPU_PRESETS.h100 } };
  }
  if (/A100/i.test(n)) {
    if (/PCIE/i.test(n)) {
      const is40 = /40GB/i.test(n);
      return {
        id: 'a100pcie',
        preset: {
          ...GPU_PRESETS.a100,
          name: is40 ? 'NVIDIA A100 40GB PCIe' : 'NVIDIA A100 80GB PCIe',
          vramGBs: is40 ? 1555 : 1935,
          nvlinkGBs: null,
          pcieGBs: 25
        }
      };
    }
    return { id: 'a100', preset: { ...GPU_PRESETS.a100 } };
  }
  if (/4090/i.test(n)) return { id: 'rtx4090', preset: { ...GPU_PRESETS.rtx4090 } };
  if (/\bL4\b/i.test(n)) return { id: 'l4', preset: { ...GPU_PRESETS.l4 } };
  return {
    id: 'live-gpu',
    preset: {
      name: n || 'NVIDIA GPU',
      arch: 'sm_86',
      numSms: null,
      l2CacheMB: 32,
      vramGBs: 900,
      nvlinkGBs: null,
      pcieGBs: 25,
      simtFp32Tflops: 35.0,
      tensorFp16Tflops: 165.0
    }
  };
}

/**
 * Parse a single-GPU CSV line from:
 *   nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks_event_reasons.active --format=csv,noheader,nounits
 */
export function parseNvidiaSmiCsv(csvText) {
  const lines = String(csvText || '')
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return null;

  const cols = lines[0].split(',').map(c => c.trim());
  if (cols.length < 7) return null;

  const gpuName = cols[0];
  const currentSmClockMHz = parseNumField(cols[1]);
  const maxSmClockMHz = parseNumField(cols[2]);
  const pcieGenCurrent = parseNumField(cols[3]);
  const pcieGenMax = parseNumField(cols[4]);
  const pcieWidthCurrent = parseNumField(cols[5]);
  const pcieWidthMax = parseNumField(cols[6]);
  const throttleReasons = cols.slice(7).join(', ').trim() || null;

  const { id: matchedPresetId, preset } = matchPresetFromGpuName(gpuName);
  const calibratedPreset = { id: matchedPresetId, ...preset, liveGpuName: gpuName };
  const hwWarnings = [];

  // 1. Scale effective compute ceilings when SM clock is throttled <= 85% of max
  let clockRatio = 1.0;
  if (currentSmClockMHz != null && maxSmClockMHz != null && maxSmClockMHz > 0 && currentSmClockMHz > 0) {
    clockRatio = +(currentSmClockMHz / maxSmClockMHz).toFixed(4);
    if (clockRatio <= 0.85) {
      calibratedPreset.simtFp32Tflops = +(calibratedPreset.simtFp32Tflops * clockRatio).toFixed(2);
      calibratedPreset.tensorFp16Tflops = +(calibratedPreset.tensorFp16Tflops * clockRatio).toFixed(2);
      const reasonNote = throttleReasons && !/^0x0+$/i.test(throttleReasons) && !/^none$/i.test(throttleReasons)
        ? ` (${throttleReasons})`
        : '';
      hwWarnings.push(
        `HW_CLOCK_THROTTLED: ${gpuName} SM clock is ${currentSmClockMHz}/${maxSmClockMHz} MHz (${(clockRatio * 100).toFixed(1)}% of max)${reasonNote}; compute TFLOPS ceilings scaled to ${calibratedPreset.simtFp32Tflops} FP32 / ${calibratedPreset.tensorFp16Tflops} Tensor FP16.`
      );
    }
  }

  // 2. Scale PCIe DMA ceiling when link generation or lane width is degraded
  let effectivePcieGBs = calibratedPreset.pcieGBs;
  const perLane = pcieGenCurrent != null ? (PCIE_GBS_PER_LANE[Math.round(pcieGenCurrent)] ?? 1.5625) : null;
  if (perLane != null && pcieWidthCurrent != null && pcieWidthCurrent > 0) {
    effectivePcieGBs = +(perLane * pcieWidthCurrent).toFixed(1);
    const isDegraded = (pcieGenMax != null && pcieGenCurrent < pcieGenMax) ||
      (pcieWidthMax != null && pcieWidthCurrent < pcieWidthMax);
    if (isDegraded) {
      calibratedPreset.pcieGBs = effectivePcieGBs;
      hwWarnings.push(
        `HW_PCIE_LINK_DEGRADED: PCIe link running at Gen${pcieGenCurrent} x${pcieWidthCurrent} (~${effectivePcieGBs} GB/s) vs max Gen${pcieGenMax ?? '?'} x${pcieWidthMax ?? '?'}; pcie-dma ceiling scaled to ${effectivePcieGBs} GB/s.`
      );
    }
  }

  return {
    ok: true,
    source: 'nvidia-smi',
    gpuName,
    matchedPresetId,
    currentSmClockMHz,
    maxSmClockMHz,
    clockRatio,
    pcieGenCurrent,
    pcieGenMax,
    pcieWidthCurrent,
    pcieWidthMax,
    effectivePcieGBs,
    throttleReasons,
    calibratedPreset,
    hwWarnings
  };
}

/**
 * Optionally probe local NVIDIA GPU environment via `nvidia-smi` (non-fatal, memoized).
 * Pass `nvidiaSmiCsv` for deterministic offline calibration or unit tests.
 */
export function probeLiveGpuEnvironment({
  nvidiaSmiCsv = null,
  disabled = false,
  timeoutMs = 500
} = {}) {
  if (disabled) return null;
  if (typeof nvidiaSmiCsv === 'string' && nvidiaSmiCsv.trim()) {
    return parseNvidiaSmiCsv(nvidiaSmiCsv);
  }
  if (_liveCacheLoaded) return _liveCacheValue;
  _liveCacheLoaded = true;
  try {
    const res = spawnSync(
      'nvidia-smi',
      [
        '--query-gpu=name,clocks.current.sm,clocks.max.sm,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks_event_reasons.active',
        '--format=csv,noheader,nounits'
      ],
      {
        encoding: 'utf8',
        timeout: timeoutMs,
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe']
      }
    );
    if (!res.error && res.status === 0 && res.stdout && res.stdout.trim()) {
      _liveCacheValue = parseNvidiaSmiCsv(res.stdout);
      return _liveCacheValue;
    }
  } catch {
    // Non-fatal: nvidia-smi unavailable or timed out
  }
  _liveCacheValue = null;
  return null;
}

export function resetLiveHwProbeCache() {
  _liveCacheLoaded = false;
  _liveCacheValue = null;
}
