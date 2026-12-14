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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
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

struct StageMeter {
    std::string role;
    std::string fn;
    std::string thread;
    std::string channelOut;
    std::string memoryDomain = "host-dram";
    int numaNode = -1;
    int dataNumaNode = -1;
    double compute_us = 0.0;
    double wait_us = 0.0;
    double host_launch_us = 0.0;
    double gpu_kernel_us = 0.0;
    double sync_wait_us = 0.0;
    double transfer_us = 0.0;
    double exposed_transfer_us = 0.0;
    uint64_t bytes_total = 0;
    uint64_t bar_bytes_total = 0;
    uint64_t flops_total = 0;
    uint64_t work_calls = 0;
    uint64_t wait_calls = 0;
    bool has_wait = false;
    bool has_gpu_timing = false;
    bool has_transfer_timing = false;
    bool uses_tensor_core = false;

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
                m->compute_us += us_since(t0, Clock::now());
                m->bytes_total += bytes;
                m->bar_bytes_total += bar_bytes;
                m->work_calls += 1;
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
                m->wait_us += us_since(t0, Clock::now());
                m->wait_calls += 1;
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
    struct CudaEventPair {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        double launch_us = 0.0;
        uint64_t bytes = 0;
        uint64_t flops = 0;
        bool tensor_core = false;
    };

    struct CudaEventPool {
        std::vector<CudaEventPair> pairs;
        size_t active_count = 0;

        void reserve(size_t n) {
            if (n <= pairs.size()) return;
            pairs.reserve(n);
            while (pairs.size() < n) {
                CudaEventPair p{};
                cudaEventCreate(&p.start);
                cudaEventCreate(&p.stop);
                pairs.push_back(p);
            }
        }

        size_t acquire_index() {
            if (active_count >= pairs.size()) {
                CudaEventPair p{};
                cudaEventCreate(&p.start);
                cudaEventCreate(&p.stop);
                pairs.push_back(p);
            }
            return active_count++;
        }

        ~CudaEventPool() {
            for (auto& p : pairs) {
                if (p.start) cudaEventDestroy(p.start);
                if (p.stop) cudaEventDestroy(p.stop);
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
    void flush_cuda_events() {
        if (!cuda_pool_ || cuda_pool_->active_count == 0) return;
        const size_t n = cuda_pool_->active_count;
        for (size_t i = 0; i < n; ++i) {
            cudaEventSynchronize(cuda_pool_->pairs[i].stop);
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& p = cuda_pool_->pairs[i];
            float gpu_ms = 0.0f;
            cudaEventElapsedTime(&gpu_ms, p.start, p.stop);
            const double gpu_us = static_cast<double>(gpu_ms) * 1000.0;
            record_gpu_launch(p.launch_us, gpu_us, 0.0, p.bytes, p.flops, p.tensor_core);
        }
        cuda_pool_->active_count = 0;
    }

    // Synchronous per-kernel scope (convenient for isolated single-kernel microbenchmarks; serializes streams).
    struct CudaEventScope {
        StageMeter* m;
        cudaStream_t stream;
        bool active;
        uint64_t bytes;
        uint64_t flops;
        bool tensor_core;
        Clock::time_point host_t0;
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        CudaEventScope(StageMeter* meter, cudaStream_t s, bool enabled = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false)
            : m(meter), stream(s), active(enabled), bytes(logical_bytes), flops(op_flops), tensor_core(tc),
              host_t0{} {
            if (active) {
                cudaEventCreate(&ev_start);
                cudaEventCreate(&ev_stop);
                cudaEventRecord(ev_start, stream);
                // Start host launch timer AFTER event creation/record so hostLaunchUs excludes probe overhead.
                host_t0 = Clock::now();
            }
        }
        ~CudaEventScope() {
            if (active) {
                double launch_us = us_since(host_t0, Clock::now());
                cudaEventRecord(ev_stop, stream);
                auto sync_t0 = Clock::now();
                cudaEventSynchronize(ev_stop);
                double wall_sync_us = us_since(sync_t0, Clock::now());
                float gpu_ms = 0.0f;
                cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop);
                cudaEventDestroy(ev_start);
                cudaEventDestroy(ev_stop);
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
        size_t pair_idx = 0;
        Clock::time_point host_t0{};
        CudaAsyncEventScope(StageMeter* meter, cudaStream_t s, bool enabled = true, uint64_t logical_bytes = 0, uint64_t op_flops = 0, bool tc = false)
            : m(meter), stream(s), active(enabled) {
            if (active) {
                if (!m->cuda_pool_) m->cuda_pool_ = std::make_shared<CudaEventPool>();
                pair_idx = m->cuda_pool_->acquire_index();
                auto& p = m->cuda_pool_->pairs[pair_idx];
                p.bytes = logical_bytes;
                p.flops = op_flops;
                p.tensor_core = tc;
                cudaEventRecord(p.start, stream);
                host_t0 = Clock::now();
            }
        }
        ~CudaAsyncEventScope() {
            if (active && m && m->cuda_pool_ && pair_idx < m->cuda_pool_->pairs.size()) {
                auto& p = m->cuda_pool_->pairs[pair_idx];
                p.launch_us = us_since(host_t0, Clock::now());
                cudaEventRecord(p.stop, stream);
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

struct RunSnapshot {
    std::string id;
    int warmup_iters = 0;
    int measure_iters = 1;
    int work_items = 0;
    int thread_crossings = 0;
    bool pass = true;
    double wall_us_per_iter = 0.0;
    std::vector<std::string> channels;
    std::vector<StageMeter> stages;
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
            std::fprintf(out, "      \"pass\": %s,\n", r.pass ? "true" : "false");
            std::fprintf(out, "      \"warmupIters\": %d,\n", r.warmup_iters);
            std::fprintf(out, "      \"measureIters\": %d,\n", r.measure_iters);
            std::fprintf(out, "      \"workItems\": %d,\n", r.work_items);
            std::fprintf(out, "      \"wallUs\": %.3f,\n", r.wall_us_per_iter);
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
                std::fprintf(out, " }%s\n", (si + 1 < r.stages.size()) ? "," : "");
            }
            std::fprintf(out, "      ]\n    }%s\n", (ri + 1 < runs_.size()) ? "," : "");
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

    StageMeter& stage(std::string role, std::string fn, std::string thread = "T1", std::string channelOut = "") {
        meters_.push_back(StageMeter{std::move(role), std::move(fn), std::move(thread), std::move(channelOut)});
        return meters_.back();
    }

    void mark_measure_start() {
        start_ = Clock::now();
    }

    void finish(bool pass = true) {
        if (finished_) return;
        finished_ = true;
#ifdef MOUSETRAP_ENABLE_CUDA
        for (auto& m : meters_) {
            m.flush_cuda_events();
        }
#endif
        const double total_wall = us_since(start_, Clock::now());
        RunSnapshot snap;
        snap.id = id_;
        snap.warmup_iters = warmup_;
        snap.measure_iters = measure_;
        snap.work_items = work_items_;
        snap.pass = pass;
        snap.wall_us_per_iter = measure_ > 0 ? (total_wall / static_cast<double>(measure_)) : total_wall;
        int crossings = 0;
        for (const auto& m : meters_) {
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
    int warmup_;
    int measure_;
    int work_items_;
    bool finished_ = false;
    Clock::time_point start_{};
    std::deque<StageMeter> meters_;
};

inline void emit_json(FILE* out = stdout) {
    Session::instance().emit_json(out);
}

} // namespace mousetrap
