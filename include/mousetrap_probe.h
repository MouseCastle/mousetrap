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
    uint64_t bytes_total = 0;
    uint64_t bar_bytes_total = 0;
    uint64_t work_calls = 0;
    uint64_t wait_calls = 0;
    bool has_wait = false;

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
                if (st.bytes_total > 0) std::fprintf(out, ", \"bytesPerIter\": %.0f", b_per_iter);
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
