#include "verify-timing.cuh"

namespace {
ImmediateVerifyStats stats;
}

ImmediateVerifyTimer::ImmediateVerifyTimer()
    : start_(std::chrono::steady_clock::now()) {}

void ImmediateVerifyTimer::stop(std::uint64_t checks) {
    if (stopped_) return;
    const auto end = std::chrono::steady_clock::now();
    stats.seconds += std::chrono::duration<double>(end - start_).count();
    stats.checks += checks;
    stopped_ = true;
}

void reset_immediate_verify_stats() { stats = ImmediateVerifyStats{}; }

ImmediateVerifyStats immediate_verify_stats() { return stats; }
