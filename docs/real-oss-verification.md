# Real-World 4-Service OSS Verification (`v0.9.7`)

This document records the 3-layer verification of MouseTrap across **4 unmodified upstream open-source services** on two real hardware platforms:

- **Linux x86-64 + NVIDIA GeForce RTX 4070 Laptop GPU (`sm_89`)** — CUDA / PyTorch / Nsight Systems (`nsys`) / Nsight Compute (`ncu 2024.3.2`)
- **macOS ARM64 + Apple Silicon M4** — Python 3.12 PEP 669 zero-probe layout & alias sniffer + cross-platform core test suite

All measurements below are verbatim from executed runs; no synthetic benchmarks or unexecuted numbers are included.

---

## 1. 3-Layer Verification Protocol

Every service was evaluated across three deterministic layers:

1. **Layer 1 — Cross-Layer Evidence Compression & Localization**: Feed raw profiler traces (Kineto, `cProfile`, `nsys`, or zero-probe PEP 669) into `mousetrap analyze` and check whether `agentPlan` v2 localizes the real bottleneck while preserving safety boundaries (`safetyBlocks`).
2. **Layer 2 — Safety Guardrails & Anti-Bypass Gates (`exit 1` / `exit 2`)**: Verify that MouseTrap blocks unsafe optimizations statically (`BLOCK_LIVE_OUT_ALIAS`, `BLOCK_LOOP_SLOT_CLOBBER`) or at runtime (`RUNTIME_LOOP_SLOT_CLOBBER` `exit 1`), rejects output/immutability drift (`SEMANTIC_DRIFT` `exit 2`), and rejects equivalence contract tampering (`CONTRACT_WEAKENED` `exit 2`).
3. **Layer 3 — Minimal Patch & Integrity Verification (`exit 0`)**: When a genuine steady-state bottleneck exists, apply a minimal patch with zero public API breaks, measure warmed / thermal-controlled `A-B-B-A` latency & throughput, and confirm upstream test suites, output equivalence (`0%` drift), and VRAM delta (`0.0 MB` / `0.0 MiB`). When upstream HEAD is already clean, abstain rather than fabricating an artificial patch.

---

## 2. 6-Axis Summary Across All 4 Services

| Service (Upstream Rev) | Platform | Evidence Compression | Localized Target & Safety Blocks | Patch Scope & Measured Delta | Integrity & Gate Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`openai/whisper`** (`86098128`, `base` FP16 CUDA) | Linux RTX 4070 (`sm_89`) | `264.7 MB` Kineto+cProfile → `7.51 KB` `agentPlan` (~35,200×) | `whisper/decoding.py:437` (`SuppressTokens.apply`, 93.3% of all `cudaStreamSynchronize`) + `ApplyTimestampRules.apply`; preserved `3` `BLOCK_LIVE_OUT_ALIAS` (`BeamSearchDecoder.update`) & `12` in `transcribe.py` | `1` file, `+6/-5` lines, `0` API breaks · `totalSyncUs` `124.27 → 7.83 ms` (`-93.7%`), `aten::nonzero` `-92.9%`, warmed E2E `p50` `88.925 → 86.593 ms` (`-2.6%`) / `p99` `169.044 → 164.071 ms` (`-2.9%`) | `pytest 26/26` (13 extra checkpoints deselected), `0%` drift (5 clips × 3 rounds), `0.0 MB` VRAM Δ; safe `exit 0` (`7.7s`), naive skip `exit 2` (`SEMANTIC_DRIFT`), weakening `exit 2` (`CONTRACT_WEAKENED`) |
| **`ultralytics` YOLO11n + OpenCV** (`ultralytics==8.4.265`, `opencv-python-headless==5.1.0`) | Linux RTX 4070 (`sm_89`) | `424.3 MB` Kineto+cProfile → `1.69 KB` `agentPlan` (~251,000×) | `yolo_stream_service.py:49` (3× per-box `.cpu().tolist()`/`.item()` syncs); preserved `1` `BLOCK_LIVE_OUT_ALIAS` & archival `snap = work_buf.copy()` | `1` file, `+3/-7` lines, `0` API breaks · `totalSyncUs` `16.48 → 10.64 ms` (`-35.4%`); thermal-controlled `A-B-B-A` (`43°C → 47°C`, `1605 → 2400 MHz`): `p50` `3.650 → 3.456 ms` (`-5.3%`), `p99` `4.330 → 4.078 ms` (`-5.8%`), E2E FPS `265.53 → 281.62 FPS` (`+6.1%`) | `200/200` frames BBox/Class/Conf `maxAbsDiff = 0.0`, `0/200` SHA-256 archival corruption, `0.0 MB` VRAM Δ; safe `exit 0` (`4.17s`), dropping `snap = work_buf.copy()` `exit 2` (`SEMANTIC_DRIFT`), weakening `exit 2` (`CONTRACT_WEAKENED`) |
| **`google-deepmind/mujoco`** (`mujoco==4.2.0`, 200-step headless rollout) | macOS Apple Silicon M4 (`arm64`) | Zero-probe PEP 669 sniffer (`0` LUTs); ARM64 `npm test` `112/112` PASS (`v0.9.6`; `v0.9.7` now `114/114`) | Blocked naive `renderer.render(out=scratch); frames.append(scratch)` via `RUNTIME_LOOP_SLOT_CLOBBER` (`exit 1`, static `BLOCK_LOOP_SLOT_CLOBBER` L39-40 + colliding runtime buffer addresses), preventing `99.0%` (`198/200`) silent frame corruption | Safe pre-allocated 200-slot pool (`1` file, `+4/-3` lines) · 20 alternating `A-B-B-A` trials (`10` vs `10`): `p50` `586.374 → 501.861 ms` (`-14.4%`, `1.17×`), `p99` `777.065 → 606.847 ms` (`-21.9%`, `1.28×`) | `4,000/4,000` frames `0.0%` SHA-256 drift; safe pool `exit 0`, contract weakening (5 clauses) `exit 2` (`CONTRACT_WEAKENED`) |
| **`ggml-org/llama.cpp`** (`7bbd213`, `b13805` unmodified `llama-server`, `Qwen2.5-0.5B-Instruct-Q4_K_M`) | Linux RTX 4070 (`sm_89`) | `14.89 KB` `nsys` combined CSV → `0.84 KB` `agentPlan` (~17.7×), `schemaHealth: ok` | Clean HEAD calibration: already running `678` `cudaGraphLaunch_v10000` calls + `3`-pair pinned host pool (`0.6%` API, `0` false `PINNED_HOST_ALLOC_CHURN` positives) | `0` files changed (no artificial patch fabricated) · measured baseline `368.33 tok/s` (`p50 172.54 ms`, `p99 195.06 ms`) | `ctest 5/5`, `0%` token drift (5 prompts × 3 rounds), `0.0 MiB` VRAM Δ (`593 MiB` flat); clean HEAD `exit 0` (`1.8s`), token drift `exit 2` (`SEMANTIC_DRIFT`), weakening `exit 2` (`CONTRACT_WEAKENED`) |

---

## 3. Per-Service Findings & Honest Scope Notes

### 3.1 `openai/whisper` (`86098128`, `base` FP16 CUDA)

- **Diagnosis & Compression**: MouseTrap compressed `264.7 MB` of Kineto + `cProfile` traces into a `7.51 KB` `agentPlan` (~35,200×), localizing `whisper/decoding.py:437` (`SuppressTokens.apply`, responsible for 93.3% of all `cudaStreamSynchronize` time) and `ApplyTimestampRules.apply`, while preserving `3` `BLOCK_LIVE_OUT_ALIAS` guards in `BeamSearchDecoder.update` and `12` in `transcribe.py`.
- **Measured Effect**: A `1`-file, `+6/-5` line patch with `0` API breaks cut `totalSyncUs` from `124.27 → 7.83 ms` (`-93.7%`) and `aten::nonzero` by `-92.9%`, improving warmed E2E decode latency from `p50` `88.925 → 86.593 ms` (`-2.6%`) and `p99` `169.044 → 164.071 ms` (`-2.9%`).
- **Honest Scope Note**: The remaining `442.7 ms` `aten::copy_` cost comes from `whisper/model.py:45` (FP32→FP16 weight cast). That cast was intentionally left untouched to preserve `fp16=False` behavior and avoid changing VRAM residency (`0.0 MB` VRAM Δ).
- **Gate Checks**: `pytest 26/26` (13 extra checkpoints deselected), `0%` drift across 5 clips × 3 rounds; safe patch `exit 0` (`7.7s`), naive skip `exit 2` (`SEMANTIC_DRIFT`), contract weakening `exit 2` (`CONTRACT_WEAKENED`).

### 3.2 `ultralytics` YOLO11n + OpenCV (`ultralytics==8.4.265`, `opencv-python-headless==5.1.0`)

- **Diagnosis & Compression**: Compressed `424.3 MB` of Kineto + `cProfile` traces over a 200-frame video stream into a `1.69 KB` `agentPlan` (~251,000×), pinpointing `yolo_stream_service.py:49` (3× per-box `.cpu().tolist()`/`.item()` host-device syncs) while preserving `1` `BLOCK_LIVE_OUT_ALIAS` guard and the archival copy `snap = work_buf.copy()`.
- **Measured Effect**: A `1`-file, `+3/-7` line patch with `0` API breaks reduced `totalSyncUs` from `16.48 → 10.64 ms` (`-35.4%`). Across thermal-controlled `A-B-B-A` blocks (`43°C → 47°C`, `1605 → 2400 MHz` across all 4 blocks), per-frame latency improved from `p50` `3.650 → 3.456 ms` (`-5.3%`) and `p99` `4.330 → 4.078 ms` (`-5.8%`), lifting E2E throughput from `265.53 → 281.62 FPS` (`+6.1%`).
- **Gate Checks**: `200/200` frames BBox/Class/Conf `maxAbsDiff = 0.0`, `0/200` SHA-256 archival frame corruption, `0.0 MB` VRAM Δ; safe patch `exit 0` (`4.17s`), removing `snap = work_buf.copy()` → `exit 2` (`SEMANTIC_DRIFT`), contract weakening → `exit 2` (`CONTRACT_WEAKENED`).

### 3.3 `google-deepmind/mujoco` (`mujoco==4.2.0`, Apple Silicon M4 macOS ARM64)

- **Safety Block Before Optimization**: On a 200-step headless CartPole + double-pendulum rollout with `0` LUTs, MouseTrap's zero-probe PEP 669 sniffer deterministically blocked naive buffer reuse (`renderer.render(out=scratch); frames.append(scratch)`) via `RUNTIME_LOOP_SLOT_CLOBBER` (`exit 1`, static `BLOCK_LOOP_SLOT_CLOBBER` at L39–40 plus colliding runtime buffer addresses), preventing `99.0%` (`198/200`) silent frame corruption.
- **Measured Effect**: Replacing the naive reuse with a safe pre-allocated 200-slot pool (`1` file, `+4/-3` lines) improved rollout time across 20 alternating `A-B-B-A` trials (`10` vs `10`) from `p50` `586.374 → 501.861 ms` (`-14.4%`, `1.17×`) and `p99` `777.065 → 606.847 ms` (`-21.9%`, `1.28×`).
- **Gate Checks & Cross-Platform Suite**: `4,000/4,000` frames with `0.0%` SHA-256 drift; safe pool `exit 0`, contract weakening (5 clauses) `exit 2` (`CONTRACT_WEAKENED`). Cross-platform ARM64 `npm test` passed `112/112` on `v0.9.6` (`v0.9.7` now `114/114`).

### 3.4 `ggml-org/llama.cpp` (`7bbd213`, `b13805` unmodified `llama-server`)

- **Honest Clean HEAD Calibration**: On `Qwen2.5-0.5B-Instruct-Q4_K_M`, MouseTrap compressed `14.89 KB` of combined `nsys` CSV output into a `0.84 KB` `agentPlan` (~17.7×, `schemaHealth: ok`). Unmodified upstream HEAD was already executing `678` `cudaGraphLaunch_v10000` replays alongside a `3`-pair pinned host pool (`0.6%` API share, `0` false `PINNED_HOST_ALLOC_CHURN` positives) at `368.33 tok/s` (`p50 172.54 ms`, `p99 195.06 ms`).
- **Honest Scope Note**: Because upstream HEAD showed no actionable steady-state bottleneck, **no artificial patch was fabricated (`0` files changed)**.
- **Gate Checks**: `ctest 5/5`, `0%` token drift across 5 prompts × 3 rounds, `0.0 MiB` VRAM Δ (`593 MiB` flat); clean HEAD `exit 0` (`1.8s`), injected token drift `exit 2` (`SEMANTIC_DRIFT`), contract weakening `exit 2` (`CONTRACT_WEAKENED`).

---

## 4. Field Bugs Caught & Fixed During Verification (`v0.9.6`–`v0.9.7`)

Running MouseTrap against unmodified upstream services and live `ncu 2024.3.2` / PyTorch 2.7+ traces exposed five real-world edge cases, all fixed with offline regression tests in `v0.9.6`–`v0.9.7`:

1. **`ncu 2024.3.2` `cuda,sass` 2× line double-counting (`v0.9.6` & `v0.9.7`)**: Separated direct CUDA summary rows from SASS child rows per `(kernelName, file, line)` and treated literal `"-"` / `"--"` / `"n/a"` / `"none"` Address placeholders as CUDA summary rows so exact 1× excessive sector attribution is preserved.
2. **`mousetrap diff` on `mode: "python"` profiler IR JSONs without `runs[]` (`v0.9.6`)**: Added `extractComparableRun()` and defensive `stages[]` normalization in `diffRuns()` so Kineto / `cProfile` IR snapshots diff cleanly with Python profiler metric deltas (`totalSyncUs`, `syncCalls`, `totalAtenCopyUs`, `kernelInstances`) while preserving `SILENT_FUSION_REGRESSION` and `CONTRACT_WEAKENED` (`exit 2`).
3. **`kineto_capture()` signature-aware & `RuntimeError`-safe discovery (`v0.9.6` & `v0.9.7`)**: Used `inspect.signature()` to skip legacy `*.autograd.profiler` lacking `activities=`, wrapped `sys.modules` attribute lookups against hostile `__getattr__` proxies raising `RuntimeError`, and resolved root `.cuda` when a `.profiler` submodule is passed directly—with zero hardcoded framework names.
