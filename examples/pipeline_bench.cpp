/**
 * Blind renamed test (zero names shared with any sample) to verify 100% generic mechanical diagnosis:
 *   - gamma_reduce_slow : C5002:1105 FP reduction root-cause locator (`total_energy += ...`)
 *   - gamma_scale_fast  : C5001 AVX2 8/8 vectorized memory-BW bound
 *   - delta_aos_walk    : AoS struct stride (32B) cache-line waste (13% util)
 *   - UnalignedBus      : False sharing (std::atomic gap < 64B)
 */
#include <atomic>
#include <cassert>
#include <cstdint>
#include <vector>
#include "mousetrap_probe.h"

struct UnalignedBus {
    std::atomic<uint32_t> prod_idx{0};
    std::atomic<uint32_t> cons_idx{0};
};

struct HeavyVoxel {
    float val;
    float pad1, pad2, pad3, pad4, pad5, pad6, pad7;
};

MT_NOINLINE float gamma_reduce_slow(
    float* MT_RESTRICT dst, const float* MT_RESTRICT src, const float* MT_RESTRICT gain, int n) {
    float total_energy = 0.0f;
    for (int k = 0; k < n; ++k) {
        float v = src[k] * gain[k] + 0.5f;
        total_energy += v;
        dst[k] = v + total_energy * 1e-4f;
    }
    return total_energy;
}

MT_NOINLINE void gamma_scale_fast(
    float* MT_RESTRICT dst, const float* MT_RESTRICT src, const float* MT_RESTRICT gain, int n) {
    for (int k = 0; k < n; ++k) {
        dst[k] = src[k] * gain[k] + 0.5f;
    }
}

MT_NOINLINE void delta_aos_walk(
    float* MT_RESTRICT out, const HeavyVoxel* MT_RESTRICT voxels, int n) {
    for (int k = 0; k < n; ++k) {
        out[k] = voxels[k].val * 2.0f;
    }
}

int main() {
    constexpr int kN = 131072;
    constexpr int kWarmup = 8;
    constexpr int kMeasure = 32;
    const uint64_t kBytes3 = static_cast<uint64_t>(kN) * sizeof(float) * 3;
    const uint64_t kBytesAos = static_cast<uint64_t>(kN) * (sizeof(HeavyVoxel) + sizeof(float));

    std::vector<float> a(kN, 1.25f), b(kN, 0.75f), c(kN, 0.0f), d(kN, 0.0f);
    std::vector<HeavyVoxel> vox(kN);
    for (int i = 0; i < kN; ++i) vox[i].val = static_cast<float>(i % 17);

    volatile float sink = 0.0f;
    {
        mousetrap::Run run("Blind_Before_ReductionAndAoS", kWarmup, kMeasure, kN);
        auto& s1 = run.stage("Stage1 · Reduce", "gamma_reduce_slow", "T1");
        auto& s2 = run.stage("Stage2 · AoSWalk", "delta_aos_walk", "T1");
        for (int it = 0; it < kWarmup + kMeasure; ++it) {
            if (it == kWarmup) run.mark_measure_start();
            bool rec = it >= kWarmup;
            { auto w = s1.work_scope(rec, kBytes3); sink = gamma_reduce_slow(c.data(), a.data(), b.data(), kN); }
            { auto w = s2.work_scope(rec, kBytesAos); delta_aos_walk(d.data(), vox.data(), kN); }
        }
        run.finish(sink > 0.0f);
    }
    {
        mousetrap::Run run("Blind_After_Vectorized", kWarmup, kMeasure, kN);
        auto& s1 = run.stage("Stage1 · ScaleFast", "gamma_scale_fast", "T1");
        for (int it = 0; it < kWarmup + kMeasure; ++it) {
            if (it == kWarmup) run.mark_measure_start();
            bool rec = it >= kWarmup;
            { auto w = s1.work_scope(rec, kBytes3); gamma_scale_fast(c.data(), a.data(), b.data(), kN); }
        }
        run.finish(c[0] > 0.0f);
    }
    mousetrap::emit_json();
    return 0;
}
