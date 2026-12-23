#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::ops::detail {

// Coarse per-op GPU timing. Enabled only when NINFER_OP_PROF is set to a non-empty value; disabled
// costs one branch per scope. Each scope records a start/end cudaEvent on the calling stream; the
// aggregate is printed to stderr when the process exits (and when the pending list grows large).
class OpProfiler {
public:
    struct Stats {
        double total_ms = 0.0;
        double min_ms   = 0.0;
        double max_ms   = 0.0;
        long long count = 0;
    };

    static OpProfiler& instance() {
        static OpProfiler* profiler = new OpProfiler(); // never destroyed: atexit may use it
        return *profiler;
    }

    bool enabled() const { return enabled_; }

    cudaEvent_t begin(cudaStream_t stream) {
        cudaEvent_t start = acquire();
        if (cudaEventRecord(start, stream) != cudaSuccess) { throw_slot(start); return nullptr; }
        return start;
    }

    void end(const char* name, cudaStream_t stream, cudaEvent_t start) {
        if (start == nullptr) { return; }
        cudaEvent_t stop = acquire();
        if (cudaEventRecord(stop, stream) != cudaSuccess) {
            throw_slot(start);
            throw_slot(stop);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.push_back(Pending{name, start, stop});
        if (pending_.size() >= 262144) { flush_locked(); }
    }

    void flush() {
        std::lock_guard<std::mutex> lock(mutex_);
        flush_locked();
    }

private:
    struct Pending {
        std::string name;
        cudaEvent_t start;
        cudaEvent_t stop;
    };

    OpProfiler() {
        const char* value = std::getenv("NINFER_OP_PROF");
        enabled_          = value != nullptr && value[0] != '\0';
        if (enabled_) { std::atexit([] { OpProfiler::instance().flush(); }); }
    }

    cudaEvent_t acquire() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!free_.empty()) {
                cudaEvent_t event = free_.back();
                free_.pop_back();
                return event;
            }
        }
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDefault) != cudaSuccess) { return nullptr; }
        return event;
    }

    void throw_slot(cudaEvent_t event) {
        if (event == nullptr) { return; }
        std::lock_guard<std::mutex> lock(mutex_);
        free_.push_back(event);
    }

    void flush_locked() {
        if (pending_.empty()) { return; }
        cudaDeviceSynchronize();
        std::unordered_map<std::string, Stats> stats;
        double grand = 0.0;
        for (const Pending& p : pending_) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, p.start, p.stop) != cudaSuccess) { ms = 0.0f; }
            Stats& s = stats[p.name];
            s.total_ms += ms;
            if (s.count == 0 || ms < s.min_ms) { s.min_ms = ms; }
            if (s.count == 0 || ms > s.max_ms) { s.max_ms = ms; }
            s.count += 1;
            grand += ms;
            free_.push_back(p.start);
            free_.push_back(p.stop);
        }
        pending_.clear();
        std::vector<std::pair<std::string, Stats>> rows(stats.begin(), stats.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            return a.second.total_ms > b.second.total_ms;
        });
        std::fprintf(stderr, "\n[op-prof] total %.2f ms across %zu ops\n", grand, rows.size());
        for (const auto& [name, s] : rows) {
            std::fprintf(stderr, "[op-prof] %-24s count=%6lld total=%9.2f ms avg=%7.3f ms  %5.1f%%\n",
                         name.c_str(), s.count, s.total_ms, s.total_ms / double(s.count),
                         100.0 * s.total_ms / (grand > 0.0 ? grand : 1.0));
        }
        std::fflush(stderr);
    }

    bool enabled_ = false;
    std::mutex mutex_;
    std::vector<cudaEvent_t> free_;
    std::vector<Pending> pending_;
};

class OpProfScope {
public:
    OpProfScope(const char* name, cudaStream_t stream, long long key = -1,
                long long k = -1, long long n = -1, long long d = -1)
        : stream_(stream) {
        if (k >= 0 && n >= 0 && d >= 0) {
            std::snprintf(name_buf_, sizeof(name_buf_), "%s@%lld[%lld>%lld:%lld]", name, key, k, n,
                          d);
            name_ = name_buf_;
        } else if (k >= 0 && n >= 0) {
            std::snprintf(name_buf_, sizeof(name_buf_), "%s@%lld[%lld>%lld]", name, key, k, n);
            name_ = name_buf_;
        } else if (key >= 0) {
            std::snprintf(name_buf_, sizeof(name_buf_), "%s@%lld", name, key);
            name_ = name_buf_;
        } else {
            name_ = name;
        }
        OpProfiler& profiler = OpProfiler::instance();
        if (profiler.enabled()) { start_ = profiler.begin(stream_); }
    }
    ~OpProfScope() {
        if (start_ != nullptr) { OpProfiler::instance().end(name_, stream_, start_); }
    }
    OpProfScope(const OpProfScope&)            = delete;
    OpProfScope& operator=(const OpProfScope&) = delete;

private:
    const char* name_ = nullptr;
    char name_buf_[96] = {};
    cudaStream_t stream_;
    cudaEvent_t start_ = nullptr;
};

} // namespace ninfer::ops::detail

#define NINFER_OP_PROF_PASTE_(a, b) a##b
#define NINFER_OP_PROF_PASTE(a, b) NINFER_OP_PROF_PASTE_(a, b)
#define NINFER_OP_PROF(name, stream)                                                          \
    ::ninfer::ops::detail::OpProfScope NINFER_OP_PROF_PASTE(ninfer_op_prof_, __LINE__)(       \
        name, stream)
#define NINFER_OP_PROF_T(name, stream, key)                                                   \
    ::ninfer::ops::detail::OpProfScope NINFER_OP_PROF_PASTE(ninfer_op_prof_, __LINE__)(       \
        name, stream, static_cast<long long>(key))
#define NINFER_OP_PROF_T3(name, stream, key, k, n)                                            \
    ::ninfer::ops::detail::OpProfScope NINFER_OP_PROF_PASTE(ninfer_op_prof_, __LINE__)(       \
        name, stream, static_cast<long long>(key), static_cast<long long>(k),                 \
        static_cast<long long>(n))
#define NINFER_OP_PROF_T4(name, stream, key, k, n, d)                                         \
    ::ninfer::ops::detail::OpProfScope NINFER_OP_PROF_PASTE(ninfer_op_prof_, __LINE__)(       \
        name, stream, static_cast<long long>(key), static_cast<long long>(k),                 \
        static_cast<long long>(n), static_cast<long long>(d))

namespace ninfer::ops::detail {

// Environment-gated isolated single-op timing probe (NINFER_SYNC_PROBE). It synchronises the
// stream at the end of the scope so the next probe starts from an idle device: the reported value
// is the kernel's own execution time plus the host dispatch latency (a few microseconds), with no
// queueing or multi-op gap. Temporary measurement aid; inert unless the variable is set.
class OpSyncProbe {
public:
    OpSyncProbe(const char* name, cudaStream_t stream, long long key = -1) : name_(name) {
        static const bool enabled = std::getenv("NINFER_SYNC_PROBE") != nullptr;
        if (!enabled) { return; }
        if (key >= 0) {
            std::snprintf(label_, sizeof(label_), "%s@%lld", name, key);
            name_ = label_;
        }
        if (cudaEventCreate(&start_) != cudaSuccess ||
            cudaEventCreate(&stop_) != cudaSuccess) {
            start_ = nullptr;
            stop_  = nullptr;
            return;
        }
        stream_ = stream;
        cudaEventRecord(start_, stream_);
    }
    ~OpSyncProbe() {
        if (start_ == nullptr) { return; }
        cudaEventRecord(stop_, stream_);
        cudaEventSynchronize(stop_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_, stop_);
        std::fprintf(stderr, "[sync] %-32s %.4f ms\n", name_, ms);
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    OpSyncProbe(const OpSyncProbe&)            = delete;
    OpSyncProbe& operator=(const OpSyncProbe&) = delete;

private:
    const char* name_ = nullptr;
    char label_[96]    = {};
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_  = nullptr;
};

} // namespace ninfer::ops::detail

#define NINFER_SYNC_PROBE(name, stream)                                                       \
    ::ninfer::ops::detail::OpSyncProbe NINFER_OP_PROF_PASTE(ninfer_probe_, __LINE__)(name, stream)
