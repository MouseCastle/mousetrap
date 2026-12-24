#pragma once
/**
 * mousetrap_probe.h — Cross-platform (Windows/Linux/macOS), single-header C++17 probe for MouseTrap
 *
 * Portable macros:
 *   MT_NOINLINE   -> __declspec(noinline) on MSVC, __attribute__((noinline)) on GCC/Clang
 *
 * Extensible hardware-topology slots (zero overhead when unused):
 *   stage.set_domain("host-dram" | "numa-remote" | "pcie-bar" | "pcie-dma" | "device-vram" | "unified")
 *   stage.set_numa(exec_node, data_node)
 *   stage.work_scope(active, logical_bytes, bar_dma_bytes)
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER)
  #define MT_NOINLINE __declspec(noinline)
  #define MT_RESTRICT __restrict
#else
  #define MT_NOINLINE __attribute__((noinline))
  #define MT_RESTRICT __restrict__
#endif

#ifdef MOUSETRAP_ENABLE_CUDA
#include <cuda_runtime.h>
#include <memory>
#endif

namespace mousetrap {

using Clock = std::chrono::steady_clock;

inline double us_since(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

inline uint64_t ns_since(Clock::time_point a, Clock::time_point b) {
    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    return dt > 0 ? static_cast<uint64_t>(dt) : 0ULL;
}

// Copyable lock-free atomic uint64 wrapper so shared StageMeter stays race-free across worker threads
// while preserving value-copy semantics for RunSnapshot.
// NOTE (microbenchmark hygiene): Prefer one StageMeter per thread in hot loops to avoid 64B cache-line
// bouncing on `fetch_add`; sharing a single StageMeter across workers is a safe atomic fallback.
struct AtomicU64 {
    std::atomic<uint64_t> val{0};
    AtomicU64() = default;
    explicit AtomicU64(uint64_t init) : val(init) {}
    AtomicU64(const AtomicU64& o) : val(o.val.load(std::memory_order_relaxed)) {}
    AtomicU64& operator=(const AtomicU64& o) {
        val.store(o.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }
    void add(uint64_t delta) { val.fetch_add(delta, std::memory_order_relaxed); }
    uint64_t load() const { return val.load(std::memory_order_relaxed); }
};

struct StageMeter {
    std::string role;
    std::string fn;
    std::string thread;
    std::string channelOut;
    std::string memoryDomain = "host-dram";
    std::vector<std::string> depends_on_stages;
    int numaNode = -1;
    int dataNumaNode = -1;
    double compute_us = 0.0;
    double wait_us = 0.0;
    double host_launch_us = 0.0;
    double gpu_kernel_us = 0.0;
    double sync_wait_us = 0.0;
    double transfer_us = 0.0;
    double exposed_transfer_us = 0.0;
    double cuda_flush_us = 0.0;
    uint64_t bytes_total = 0;
    uint64_t bar_bytes_total = 0;
    uint64_t flops_total = 0;
    uint64_t work_calls = 0;
    uint64_t wait_calls = 0;
    uint64_t cuda_error_count = 0;
    uint64_t cuda_dropped_events = 0;
    uint64_t cuda_pool_growths = 0;
    int cuda_last_error = 0;
    bool has_wait = false;
    bool has_gpu_timing = false;
    bool has_transfer_timing = false;
    bool uses_tensor_core = false;
    AtomicU64 atomic_compute_ns;
    AtomicU64 atomic_wait_ns;
    AtomicU64 atomic_bytes;
    AtomicU64 atomic_bar_bytes;
    AtomicU64 atomic_work_calls;
    AtomicU64 atomic_wait_calls;

    void finalize_atomic_totals() {
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t c_ns = atomic_compute_ns.load();
        const uint64_t w_ns = atomic_wait_ns.load();
        if (c_ns > 0) compute_us += static_cast<double>(c_ns) * 1e-3;
        if (w_ns > 0) wait_us += static_cast<double>(w_ns) * 1e-3;
        bytes_total += atomic_bytes.load();
        bar_bytes_total += atomic_bar_bytes.load();
        work_calls += atomic_work_calls.load();
        wait_calls += atomic_wait_calls.load();
        atomic_compute_ns = AtomicU64(0);
        atomic_wait_ns = AtomicU64(0);
        atomic_bytes = AtomicU64(0);
        atomic_bar_bytes = AtomicU64(0);
        atomic_work_calls = AtomicU64(0);
        atomic_wait_calls = AtomicU64(0);
    }

    StageMeter& depends_on(std::string stage_id) {
        if (!stage_id.empty()) {
            depends_on_stages.push_back(std::move(stage_id));
        }
        return *this;
    }

    StageMeter& set_domain(std::string domain) {
        memoryDomain = std::move(domain);
        return *this;
    }

    StageMeter& set_numa(int exec_node, int data_node = -1) {
        numaNode = exec_node;
        dataNumaNode = (data_node >= 0) ? data_node : exec_node;
        if (exec_node >= 0 && dataNumaNode >= 0 && exec_node != dataNumaNode && memoryDomain == "host-dram") {
            memoryDomain = "numa-remote";
        }
        return *this;
    }

    struct WorkScope {
        StageMeter* m;
        bool active;
        uint64_t bytes;
        uint64_t bar_bytes;
        Clock::time_point t0;
        WorkScope(StageMeter* meter, bool enabled, uint64_t logical_bytes, uint64_t pcie_bar_bytes)
            : m(meter), active(enabled), bytes(logical_bytes), bar_bytes(pcie_bar_bytes),
              t0(enabled ? Clock::now() : Clock::time_point{}) {}
        ~WorkScope() {
            if (active) {
                m->atomic_compute_ns.add(ns_since(t0, Clock::now()));
                if (bytes) m->atomic_bytes.add(bytes);
                if (bar_bytes) m->atomic_bar_bytes.add(bar_bytes);
                m->atomic_work_calls.add(1);
            }
        }
        WorkScope(const WorkScope&) = delete;
        WorkScope& operator=(const WorkScope&) = delete;
    };

    struct WaitScope {
        StageMeter* m;
        bool active;
        Clock::time_point t0;
        WaitScope(StageMeter* meter, bool enabled)
            : m(meter), active(enabled),
              t0(enabled ? Clock::now() : Clock::time_point{}) {
            m->has_wait = true;
        }
        ~WaitScope() {
            if (active) {
                m->atomic_wait_ns.add(ns_since(t0, Clock::now()));
                m->atomic_wait_calls.add(1);
            }
        }
        WaitScope(const WaitScope&) = delete;
        WaitScope& operator=(const WaitScope&) = delete;
    };

    WorkScope work_scope(bool active = true, uint64_t logical_bytes = 0, uint64_t pcie_bar_bytes = 0) {
        return WorkScope(this, active, logical_bytes, pcie_bar_bytes);
    }

    WaitScope wait_scope(bool active = true) {
        return WaitScope(this, active);
    }

    void record_work(double us, uint64_t logical_bytes = 0, uint64_t pcie_bar_bytes = 0) {
        compute_us += us;
        bytes_total += logical_bytes;
        bar_bytes_total += pcie_bar_bytes;
        work_calls += 1;
    }

    void record_wait(double us) {
        has_wait = true;
        wait_us += us;
        wait_calls += 1;
    }

    void record_gpu_launch(double launch_us, double kernel_us, double sync_us = 0.0, uint64_t logical_bytes = 0, uint64_t flops = 0, bool tensor_core = false) {
        has_gpu_timing = true;
        host_launch_us += launch_us;
        gpu_kernel_us += kernel_us;
        sync_wait_us += sync_us;
        compute_us += launch_us + kernel_us + sync_us;
        bytes_total += logical_bytes;
        flops_total += flops;
        uses_tensor_core = uses_tensor_core || tensor_core;
        work_calls += 1;
    }

    void record_transfer(double total_transfer_us, double exposed_us, uint64_t transfer_bytes = 0) {
        has_transfer_timing = true;
        transfer_us += total_transfer_us;
        exposed_transfer_us += exposed_us;
        bytes_total += transfer_bytes;
    }

#ifdef MOUSETRAP_ENABLE_CUDA
    void note_cuda_error(cudaError_t err) {
        if (err == cudaSuccess) return;
        cuda_error_count += 1;
        cuda_last_error = static_cast<int>(err);
    }

    struct CudaEventPair {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        double launch_us = 0.0;
        uint64_t bytes = 0;
        uint64_t flops = 0;
        bool tensor_core = false;
        bool start_recorded = false;
        bool stop_recorded = false;
    };

    struct CudaEventPool {
        std::vector<CudaEventPair> pairs;
        size_t active_count = 0;
        bool reserved_explicitly = false;
        uint64_t dynamic_growths = 0;
        uint64_t error_count = 0;
        int last_error = 0;

        bool allocate_pair(CudaEventPair& out) {
            cudaError_t e1 = cudaEventCreate(&out.start);
            if (e1 != cudaSuccess) {
                error_count++;
                last_error = static_cast<int>(e1);
                out.start = nullptr;
                return false;
            }
            cudaError_t e2 = cudaEventCreate(&out.stop);
            if (e2 != cudaSuccess) {
                error_count++;
                last_error = static_cast<int>(e2);
                cudaEventDestroy(out.start);
                out.start = nullptr;
                out.stop = nullptr;
                return false;
            }
            return true;
        }

        void reserve(size_t n) {
            reserved_explicitly = true;
            if (n <= pairs.size()) return;
            pairs.reserve(n);
            while (pairs.size() < n) {
                CudaEventPair p{};
                if (!allocate_pair(p)) break;
                pairs.push_back(p);
            }
        }

        size_t acquire_index(bool& ok) {
            ok = true;
            if (active_count >= pairs.size()) {
                CudaEventPair p{};
                if (!allocate_pair(p)) {
                    ok = false;
                    return 0;
                }
                if (reserved_explicitly) dynamic_growths++;
                pairs.push_back(p);
            }
            auto& slot = pairs[active_count];
            slot.launch_us = 0.0;
            slot.bytes = 0;
            slot.flops = 0;
            slot.tensor_core = false;
            slot.start_recorded = false;
            slot.stop_recorded = false;
            return active_count++;
        }

        ~CudaEventPool() {
            for (auto& p : pairs) {
                // Guard against runtime teardown errors (e.g. cudaErrorCudartUnloading)
                if (p.start) (void)cudaEventDestroy(p.start);
                if (p.stop) (void)cudaEventDestroy(p.stop);
            }
        }
    };

    std::shared_ptr<CudaEventPool> cuda_pool_;

    // Pre-allocate reusable CUDA events before a measured async loop so hot iterations do zero event creation.
    void reserve_cuda_events(size_t count) {
        if (!cuda_pool_) cuda_pool_ = std::make_shared<CudaEventPool>();
        cuda_pool_->reserve(count);
    }

    // Drain all deferred async CUDA event pairs, compute elapsed GPU times in batch, and recycle the pool.
    // Measures flush wall time separately and never fabricates 0.0 us on failed/unrecorded events.
    void flush_cuda_events() {
        if (!cuda_pool_ || cuda_pool_->active_count == 0) return;
        const auto flush_t0 = Clock::now();
        const size_t n = cuda_pool_->active_count;
        for (size_t i = 0; i < n; ++i) {
            const auto& p = cuda_pool_->pairs[i];
            if (!p.start_recorded || !p.stop_recorded) {
                cuda_dropped_events += 1;
                continue;
            }
            cudaError_t se = cudaEventSynchronize(p.stop);
            if (se != cudaSuccess) {
                note_cuda_error(se);
                cuda_dropped_events += 1;
                continue;
            }
            float gpu_ms = 0.0f;
            cudaError_t ee = cudaEventElapsedTime(&gpu_ms, p.start, p.stop);
            if (ee != cudaSuccess || !std::isfinite(gpu_ms) || gpu_ms < 0.0f) {
                note_cuda_error(ee);
                cuda_dropped_events += 1;
                continue;
            }
            const double gpu_us = static_cast<double>(gpu_ms) * 1000.0;
            record_gpu_launch(p.launch_us, gpu_us, 0.0, p.bytes, p.flops, p.tensor_core);
        }
        cuda_pool_growths += cuda_pool_->dynamic_growths;
        cuda_pool_->dynamic_growths = 0;
        cuda_error_count += cuda_pool_->error_count;
        if (cuda_pool_->last_error != 0) cuda_last_error = cuda_pool_->last_error;
        cuda_pool_->error_count = 0;
        cuda_pool_->active_count = 0;
        cuda_flush_us += us_since(flush_t0, Clock::now());
    }

    // Synchronous per-kernel scope (convenient for isolated single-kernel microbenchmarks; serializes streams).
    struct CudaEventScope {
        StageMeter* m;
        cudaStream_t stream;
        bool active;
        bool armed = false;
        uint64_t bytes;
        uint64_t flops;
        bool tensor_core;
        Clock::time_point host_t0;
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        CudaEventScope(StageMeter* meter, cudaStream_t s, bool enabled = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false)
            : m(meter), stream(s), active(enabled), bytes(logical_bytes), flops(op_flops), tensor_core(tc),
              host_t0{} {
            if (active && m) {
                // Skip event timing cleanly if the stream is currently under CUDA Graph capture
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
                    m->cuda_dropped_events += 1;
                    return;
                }
                cudaError_t e1 = cudaEventCreate(&ev_start);
                cudaError_t e2 = (e1 == cudaSuccess) ? cudaEventCreate(&ev_stop) : e1;
                cudaError_t e3 = (e2 == cudaSuccess) ? cudaEventRecord(ev_start, stream) : e2;
                if (e3 != cudaSuccess) {
                    m->note_cuda_error(e3);
                    m->cuda_dropped_events += 1;
                    if (ev_start) { (void)cudaEventDestroy(ev_start); ev_start = nullptr; }
                    if (ev_stop) { (void)cudaEventDestroy(ev_stop); ev_stop = nullptr; }
                    return;
                }
                armed = true;
                // Start host launch timer AFTER event creation/record so hostLaunchUs excludes probe overhead.
                host_t0 = Clock::now();
            }
        }
        ~CudaEventScope() {
            if (active && armed && m) {
                double launch_us = us_since(host_t0, Clock::now());
                cudaError_t er = cudaEventRecord(ev_stop, stream);
                auto sync_t0 = Clock::now();
                cudaError_t es = (er == cudaSuccess) ? cudaEventSynchronize(ev_stop) : er;
                double wall_sync_us = us_since(sync_t0, Clock::now());
                float gpu_ms = 0.0f;
                cudaError_t ee = (es == cudaSuccess) ? cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop) : es;
                (void)cudaEventDestroy(ev_start);
                (void)cudaEventDestroy(ev_stop);
                if (ee != cudaSuccess || !std::isfinite(gpu_ms) || gpu_ms < 0.0f) {
                    m->note_cuda_error(ee);
                    m->cuda_dropped_events += 1;
                    return;
                }
                double gpu_us = static_cast<double>(gpu_ms) * 1000.0;
                // Exclude GPU kernel execution from syncWaitUs so compute_us does not double-count gpu_us.
                double extra_sync_us = (wall_sync_us > gpu_us) ? (wall_sync_us - gpu_us) : 0.0;
                m->record_gpu_launch(launch_us, gpu_us, extra_sync_us, bytes, flops, tensor_core);
            }
        }
        CudaEventScope(const CudaEventScope&) = delete;
        CudaEventScope& operator=(const CudaEventScope&) = delete;
    };

    // Non-serializing deferred scope for async multi-stream pipelines: records pooled events without
    // calling cudaEventSynchronize inside the loop; Run::finish() (or flush_cuda_events()) aggregates in batch.
    struct CudaAsyncEventScope {
        StageMeter* m;
        cudaStream_t stream;
        bool active;
        bool armed = false;
        size_t pair_idx = 0;
        Clock::time_point host_t0{};
        CudaAsyncEventScope(StageMeter* meter, cudaStream_t s, bool enabled = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false)
            : m(meter), stream(s), active(enabled) {
            if (active && m) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
                    m->cuda_dropped_events += 1;
                    return;
                }
                if (!m->cuda_pool_) m->cuda_pool_ = std::make_shared<CudaEventPool>();
                bool acquired = false;
                pair_idx = m->cuda_pool_->acquire_index(acquired);
                if (!acquired) {
                    m->cuda_dropped_events += 1;
                    return;
                }
                auto& p = m->cuda_pool_->pairs[pair_idx];
                p.bytes = logical_bytes;
                p.flops = op_flops;
                p.tensor_core = tc;
                cudaError_t er = cudaEventRecord(p.start, stream);
                if (er != cudaSuccess) {
                    m->note_cuda_error(er);
                    m->cuda_dropped_events += 1;
                    return;
                }
                p.start_recorded = true;
                armed = true;
                host_t0 = Clock::now();
            }
        }
        ~CudaAsyncEventScope() {
            if (active && armed && m && m->cuda_pool_ && pair_idx < m->cuda_pool_->pairs.size()) {
                auto& p = m->cuda_pool_->pairs[pair_idx];
                p.launch_us = us_since(host_t0, Clock::now());
                cudaError_t er = cudaEventRecord(p.stop, stream);
                if (er == cudaSuccess) {
                    p.stop_recorded = true;
                } else {
                    m->note_cuda_error(er);
                }
            }
        }
        CudaAsyncEventScope(const CudaAsyncEventScope&) = delete;
        CudaAsyncEventScope& operator=(const CudaAsyncEventScope&) = delete;
    };

    CudaEventScope cuda_scope(cudaStream_t s = nullptr, bool active = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false) {
        return CudaEventScope(this, s, active, logical_bytes, op_flops, tc);
    }

    CudaAsyncEventScope cuda_async_scope(cudaStream_t s = nullptr, bool active = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false) {
        return CudaAsyncEventScope(this, s, active, logical_bytes, op_flops, tc);
    }
#endif
};

struct EquivalenceViolation {
    int case_index = 0;
    std::string code;
    std::string detail;
};

struct EquivalenceReport {
    bool attached = false;
    bool pass = true;
    int cases_tested = 0;
    int cases_passed = 0;
    int repeat_runs = 1;
    bool unordered = false;
    double rtol = 1e-5;
    double atol = 1e-6;
    bool input_immutability_checked = false;
    int input_mutation_violations = 0;
    double max_abs_diff = 0.0;
    double max_rel_diff = 0.0;
    std::vector<EquivalenceViolation> violations;
};

inline uint64_t fnv1a_64(const void* data, size_t byte_len, uint64_t seed = 14695981039346656037ULL) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < byte_len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename T>
inline uint64_t snapshot_buffer_hash(const T* ptr, size_t count) {
    uint64_t h = fnv1a_64(&count, sizeof(count));
    if (ptr && count > 0) {
        h = fnv1a_64(ptr, count * sizeof(T), h);
    }
    return h;
}

template <typename T>
inline uint64_t snapshot_buffer_hash(const std::vector<T>& buf) {
    return snapshot_buffer_hash(buf.data(), buf.size());
}

namespace detail {

template <typename T>
inline bool compare_buffers_into(
    const T* base,
    size_t base_n,
    const T* cand,
    size_t cand_n,
    int case_idx,
    double rtol,
    double atol,
    size_t topk,
    EquivalenceReport& rep
) {
    if (base_n != cand_n) {
        std::ostringstream oss;
        oss << "output: length mismatch " << base_n << " vs " << cand_n;
        rep.violations.push_back({case_idx, "CONTRACT_MISMATCH", oss.str()});
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < base_n; ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            const double fa = static_cast<double>(base[i]);
            const double fb = static_cast<double>(cand[i]);
            if (std::isnan(fa) || std::isnan(fb)) {
                if (!(std::isnan(fa) && std::isnan(fb))) {
                    std::ostringstream oss;
                    oss << "output[" << i << "]: NaN mismatch";
                    rep.violations.push_back({case_idx, "VALUE_DRIFT", oss.str()});
                    ok = false;
                    break;
                }
                continue;
            }
            if (std::isinf(fa) || std::isinf(fb)) {
                if (fa != fb) {
                    std::ostringstream oss;
                    oss << "output[" << i << "]: Inf mismatch";
                    rep.violations.push_back({case_idx, "VALUE_DRIFT", oss.str()});
                    ok = false;
                    break;
                }
                continue;
            }
            const double abs_d = std::fabs(fb - fa);
            const double denom = (std::fabs(fa) > 1e-12) ? std::fabs(fa) : 1e-12;
            const double rel_d = abs_d / denom;
            if (abs_d > rep.max_abs_diff) rep.max_abs_diff = abs_d;
            if (rel_d > rep.max_rel_diff) rep.max_rel_diff = rel_d;
            if (abs_d > atol + rtol * std::fabs(fa)) {
                std::ostringstream oss;
                oss << "output[" << i << "]: float drift |" << fb << " - " << fa << "| = " << abs_d
                    << " > atol(" << atol << ") + rtol(" << rtol << ")*|base|";
                rep.violations.push_back({case_idx, "VALUE_DRIFT", oss.str()});
                ok = false;
                break;
            }
        } else {
            if (!(base[i] == cand[i])) {
                std::ostringstream oss;
                oss << "output[" << i << "]: exact value mismatch";
                rep.violations.push_back({case_idx, "VALUE_DRIFT", oss.str()});
                ok = false;
                break;
            }
        }
    }

    if (topk > 0 && base_n >= topk && cand_n == base_n) {
        if constexpr (std::is_arithmetic_v<T>) {
            std::vector<size_t> bi(base_n), ci(cand_n);
            std::iota(bi.begin(), bi.end(), 0);
            std::iota(ci.begin(), ci.end(), 0);
            std::stable_sort(bi.begin(), bi.end(), [&](size_t a, size_t b) { return base[a] > base[b]; });
            std::stable_sort(ci.begin(), ci.end(), [&](size_t a, size_t b) { return cand[a] > cand[b]; });
            for (size_t k = 0; k < topk; ++k) {
                if (bi[k] != ci[k]) {
                    std::ostringstream oss;
                    oss << "output: top-" << topk << " index order changed at rank " << k
                        << " (" << bi[k] << " -> " << ci[k] << ")";
                    rep.violations.push_back({case_idx, "VALUE_DRIFT", oss.str()});
                    ok = false;
                    break;
                }
            }
        }
    }
    return ok;
}

} // namespace detail

template <typename T>
inline EquivalenceReport verify_buffers(
    const T* base,
    size_t base_n,
    const T* cand,
    size_t cand_n,
    double rtol = 1e-5,
    double atol = 1e-6,
    size_t topk = 0
) {
    EquivalenceReport rep;
    rep.attached = true;
    rep.cases_tested = 1;
    rep.rtol = rtol;
    rep.atol = atol;
    const bool ok = detail::compare_buffers_into(base, base_n, cand, cand_n, 0, rtol, atol, topk, rep);
    rep.cases_passed = ok ? 1 : 0;
    rep.pass = ok;
    return rep;
}

template <typename T>
inline EquivalenceReport verify_buffers(
    const std::vector<T>& base,
    const std::vector<T>& cand,
    double rtol = 1e-5,
    double atol = 1e-6,
    size_t topk = 0
) {
    return verify_buffers(base.data(), base.size(), cand.data(), cand.size(), rtol, atol, topk);
}

/**
 * Runtime Semantic Equivalence Gate for C++ SIMD / Fast-Route / Multi-thread / In-place optimizations.
 * Verifies:
 *   1. Input immutability via FNV-1a 64-bit buffer digest (INPUT_MUTATION_VIOLATION)
 *   2. Output length contract (CONTRACT_MISMATCH)
 *   3. Bit-exact integer or rtol/atol floating-point equivalence + optional top-k rank agreement (VALUE_DRIFT)
 *   4. Optional `unordered=true` canonical sorting for multi-thread completion order & `repeat_runs` race check (CONCURRENCY_FLAKE)
 */
template <typename BaseFn, typename CandFn, typename InT>
inline EquivalenceReport verify_equivalence(
    BaseFn&& baseline_fn,
    CandFn&& candidate_fn,
    const std::vector<std::vector<InT>>& test_cases,
    double rtol = 1e-5,
    double atol = 1e-6,
    bool check_input_immutability = true,
    size_t topk = 0,
    bool unordered = false,
    int repeat_runs = 1
) {
    const int repeats = (repeat_runs > 1) ? repeat_runs : 1;
    EquivalenceReport rep;
    rep.attached = true;
    rep.cases_tested = static_cast<int>(test_cases.size());
    rep.repeat_runs = repeats;
    rep.unordered = unordered;
    rep.rtol = rtol;
    rep.atol = atol;
    rep.input_immutability_checked = check_input_immutability;

    for (size_t idx = 0; idx < test_cases.size(); ++idx) {
        std::vector<InT> base_in = test_cases[idx];
        auto base_out = baseline_fn(base_in);
        if (unordered) {
            std::sort(base_out.begin(), base_out.end());
        }

        bool all_repeats_ok = true;
        for (int rep_idx = 0; rep_idx < repeats; ++rep_idx) {
            std::vector<InT> cand_in = test_cases[idx];
            const uint64_t pre_hash = check_input_immutability ? snapshot_buffer_hash(cand_in) : 0;
            auto cand_out = candidate_fn(cand_in);
            if (unordered) {
                std::sort(cand_out.begin(), cand_out.end());
            }

            bool run_ok = true;
            if (check_input_immutability) {
                const uint64_t post_hash = snapshot_buffer_hash(cand_in);
                if (post_hash != pre_hash) {
                    run_ok = false;
                    rep.input_mutation_violations++;
                    rep.violations.push_back({
                        static_cast<int>(idx),
                        "INPUT_MUTATION_VIOLATION",
                        "Candidate mutated caller input buffer in-place; unsafe unless caller explicitly transfers ownership."
                    });
                }
            }

            const size_t before_v = rep.violations.size();
            if (!detail::compare_buffers_into(
                    base_out.data(), base_out.size(),
                    cand_out.data(), cand_out.size(),
                    static_cast<int>(idx), rtol, atol, topk, rep)) {
                run_ok = false;
                if (rep_idx > 0 && rep.violations.size() > before_v) {
                    rep.violations.back().code = "CONCURRENCY_FLAKE";
                    rep.violations.back().detail = "[repeat#" + std::to_string(rep_idx) + "] " + rep.violations.back().detail;
                }
            }

            if (!run_ok) {
                all_repeats_ok = false;
                break;
            }
        }

        if (all_repeats_ok) rep.cases_passed++;
    }

    rep.pass = (rep.cases_tested > 0) && rep.violations.empty();
    return rep;
}

struct RunSnapshot {
    std::string id;
    std::string topology;
    int warmup_iters = 0;
    int measure_iters = 1;
    int work_items = 0;
    int thread_crossings = 0;
    bool pass = true;
    double wall_us_per_iter = 0.0;
    double cuda_flush_us_total = 0.0;
    std::vector<std::string> channels;
    std::vector<StageMeter> stages;
    EquivalenceReport equivalence;
};

class Session {
public:
    static Session& instance() {
        static Session s;
        return s;
    }

    void add(RunSnapshot snap) {
        runs_.push_back(std::move(snap));
    }

    static std::string escape_json(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out += c;
        }
        return out;
    }

    void emit_json(FILE* out = stdout) const {
        std::fprintf(out, "===MOUSETRAP_METRICS_BEGIN===\n{\n  \"runs\": [\n");
        for (size_t ri = 0; ri < runs_.size(); ++ri) {
            const auto& r = runs_[ri];
            const double inv = r.measure_iters > 0 ? (1.0 / static_cast<double>(r.measure_iters)) : 1.0;
            std::fprintf(out, "    {\n");
            std::fprintf(out, "      \"id\": \"%s\",\n", escape_json(r.id).c_str());
            if (!r.topology.empty()) {
                std::fprintf(out, "      \"topology\": \"%s\",\n", escape_json(r.topology).c_str());
            }
            std::fprintf(out, "      \"pass\": %s,\n", r.pass ? "true" : "false");
            std::fprintf(out, "      \"warmupIters\": %d,\n", r.warmup_iters);
            std::fprintf(out, "      \"measureIters\": %d,\n", r.measure_iters);
            std::fprintf(out, "      \"workItems\": %d,\n", r.work_items);
            std::fprintf(out, "      \"wallUs\": %.3f,\n", r.wall_us_per_iter);
            if (r.cuda_flush_us_total > 0.0) {
                std::fprintf(out, "      \"cudaFlushUs\": %.3f,\n", r.cuda_flush_us_total);
            }
            std::fprintf(out, "      \"threadCrossings\": %d,\n", r.thread_crossings);
            std::fprintf(out, "      \"channels\": [");
            for (size_t ci = 0; ci < r.channels.size(); ++ci) {
                std::fprintf(out, "%s\"%s\"", ci ? ", " : "", escape_json(r.channels[ci]).c_str());
            }
            std::fprintf(out, "],\n");
            std::fprintf(out, "      \"stages\": [\n");
            for (size_t si = 0; si < r.stages.size(); ++si) {
                const auto& st = r.stages[si];
                const double c_us = st.compute_us * inv;
                const double w_us = st.wait_us * inv;
                const double b_per_iter = static_cast<double>(st.bytes_total) * inv;
                const double bar_per_iter = static_cast<double>(st.bar_bytes_total) * inv;
                std::fprintf(out,
                    "        { \"id\": \"%s\", \"role\": \"%s\", \"thread\": \"%s\", \"us\": %.3f",
                    escape_json(st.fn).c_str(),
                    escape_json(st.role).c_str(),
                    escape_json(st.thread).c_str(),
                    c_us);
                if (st.has_wait) std::fprintf(out, ", \"waitUs\": %.3f", w_us);
                if (st.has_gpu_timing) {
                    std::fprintf(out, ", \"hostLaunchUs\": %.3f, \"gpuKernelUs\": %.3f, \"syncWaitUs\": %.3f",
                        st.host_launch_us * inv, st.gpu_kernel_us * inv, st.sync_wait_us * inv);
                }
                if (st.cuda_flush_us > 0.0 || st.cuda_error_count > 0 || st.cuda_dropped_events > 0 || st.cuda_pool_growths > 0) {
                    std::fprintf(out,
                        ", \"cudaProbe\": { \"flushUs\": %.3f, \"errors\": %llu, \"droppedEvents\": %llu, \"poolGrowths\": %llu, \"lastError\": %d }",
                        st.cuda_flush_us,
                        static_cast<unsigned long long>(st.cuda_error_count),
                        static_cast<unsigned long long>(st.cuda_dropped_events),
                        static_cast<unsigned long long>(st.cuda_pool_growths),
                        st.cuda_last_error);
                }
                if (st.has_transfer_timing) {
                    std::fprintf(out, ", \"transferUs\": %.3f, \"exposedTransferUs\": %.3f",
                        st.transfer_us * inv, st.exposed_transfer_us * inv);
                }
                if (st.bytes_total > 0) std::fprintf(out, ", \"bytesPerIter\": %.0f", b_per_iter);
                if (st.flops_total > 0) std::fprintf(out, ", \"flopsPerIter\": %.0f", static_cast<double>(st.flops_total) * inv);
                if (st.uses_tensor_core) std::fprintf(out, ", \"usesTensorCore\": true");
                if (st.bar_bytes_total > 0) std::fprintf(out, ", \"barBytesPerIter\": %.0f", bar_per_iter);
                if (st.memoryDomain != "host-dram") {
                    std::fprintf(out, ", \"memoryDomain\": \"%s\"", escape_json(st.memoryDomain).c_str());
                }
                if (st.numaNode >= 0) {
                    std::fprintf(out, ", \"numaNode\": %d, \"dataNumaNode\": %d", st.numaNode, st.dataNumaNode);
                }
                if (!st.channelOut.empty()) {
                    std::fprintf(out, ", \"channelOut\": \"%s\"", escape_json(st.channelOut).c_str());
                }
                if (!st.depends_on_stages.empty()) {
                    std::fprintf(out, ", \"dependsOn\": [");
                    for (size_t di = 0; di < st.depends_on_stages.size(); ++di) {
                        std::fprintf(out, "%s\"%s\"", di ? ", " : "", escape_json(st.depends_on_stages[di]).c_str());
                    }
                    std::fprintf(out, "]");
                }
                std::fprintf(out, " }%s\n", (si + 1 < r.stages.size()) ? "," : "");
            }
            if (r.equivalence.attached) {
                const auto& eq = r.equivalence;
                std::fprintf(out, "      ],\n");
                std::fprintf(out, "      \"equivalence\": {\n");
                std::fprintf(out, "        \"pass\": %s,\n", eq.pass ? "true" : "false");
                std::fprintf(out, "        \"casesTested\": %d,\n", eq.cases_tested);
                std::fprintf(out, "        \"casesPassed\": %d,\n", eq.cases_passed);
                std::fprintf(out, "        \"repeatRuns\": %d,\n", eq.repeat_runs);
                std::fprintf(out, "        \"unordered\": %s,\n", eq.unordered ? "true" : "false");
                std::fprintf(out, "        \"rtol\": %.6g,\n", eq.rtol);
                std::fprintf(out, "        \"atol\": %.6g,\n", eq.atol);
                std::fprintf(out, "        \"inputImmutabilityChecked\": %s,\n", eq.input_immutability_checked ? "true" : "false");
                std::fprintf(out, "        \"inputMutationViolations\": %d,\n", eq.input_mutation_violations);
                std::fprintf(out, "        \"maxAbsDiff\": %.3e,\n", std::isfinite(eq.max_abs_diff) ? eq.max_abs_diff : 0.0);
                std::fprintf(out, "        \"maxRelDiff\": %.3e,\n", std::isfinite(eq.max_rel_diff) ? eq.max_rel_diff : 0.0);
                std::fprintf(out, "        \"violations\": [");
                for (size_t vi = 0; vi < eq.violations.size(); ++vi) {
                    const auto& v = eq.violations[vi];
                    std::fprintf(out, "%s{\"caseIndex\": %d, \"code\": \"%s\", \"detail\": \"%s\"}",
                        vi ? ", " : "",
                        v.case_index,
                        escape_json(v.code).c_str(),
                        escape_json(v.detail).c_str());
                }
                std::fprintf(out, "]\n      }\n    }%s\n", (ri + 1 < runs_.size()) ? "," : "");
            } else {
                std::fprintf(out, "      ]\n    }%s\n", (ri + 1 < runs_.size()) ? "," : "");
            }
        }
        std::fprintf(out, "  ]\n}\n===MOUSETRAP_METRICS_END===\n");
        std::fflush(out);
    }

private:
    std::vector<RunSnapshot> runs_;
};

class Run {
public:
    Run(std::string id, int warmup_iters, int measure_iters, int work_items = 0)
        : id_(std::move(id)), warmup_(warmup_iters), measure_(measure_iters), work_items_(work_items) {
        start_ = Clock::now();
    }

    Run& set_topology(std::string topology) {
        topology_ = std::move(topology);
        return *this;
    }

    StageMeter& stage(std::string role, std::string fn, std::string thread = "T1", std::string channelOut = "") {
        meters_.push_back(StageMeter{std::move(role), std::move(fn), std::move(thread), std::move(channelOut)});
        return meters_.back();
    }

    void mark_measure_start() {
        start_ = Clock::now();
    }

    Run& attach_equivalence(const EquivalenceReport& eq) {
        equivalence_ = eq;
        equivalence_.attached = true;
        return *this;
    }

    void finish(bool pass = true) {
        if (finished_) return;
        finished_ = true;
        double flush_total = 0.0;
#ifdef MOUSETRAP_ENABLE_CUDA
        for (auto& m : meters_) {
            m.flush_cuda_events();
            flush_total += m.cuda_flush_us;
        }
#endif
        const double total_wall = us_since(start_, Clock::now());
        RunSnapshot snap;
        snap.id = id_;
        snap.topology = topology_;
        snap.warmup_iters = warmup_;
        snap.measure_iters = measure_;
        snap.work_items = work_items_;
        snap.pass = pass && (!equivalence_.attached || equivalence_.pass);
        snap.equivalence = equivalence_;
        snap.wall_us_per_iter = measure_ > 0 ? (total_wall / static_cast<double>(measure_)) : total_wall;
        snap.cuda_flush_us_total = flush_total;
        int crossings = 0;
        for (auto& m : meters_) {
            m.finalize_atomic_totals();
            if (!m.channelOut.empty()) {
                snap.channels.push_back(m.channelOut);
                crossings++;
            }
            snap.stages.push_back(m);
#ifdef MOUSETRAP_ENABLE_CUDA
            // Never retain cudaEvent_t handles inside static Session snapshots past Run lifetime.
            snap.stages.back().cuda_pool_.reset();
#endif
        }
        snap.thread_crossings = crossings;
        Session::instance().add(std::move(snap));
    }

private:
    std::string id_;
    std::string topology_;
    int warmup_;
    int measure_;
    int work_items_;
    bool finished_ = false;
    Clock::time_point start_{};
    std::deque<StageMeter> meters_;
    EquivalenceReport equivalence_;
};

inline void emit_json(FILE* out = stdout) {
    Session::instance().emit_json(out);
}

} // namespace mousetrap
