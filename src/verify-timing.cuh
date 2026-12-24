#ifndef VERIFY_TIMING_CUH
#define VERIFY_TIMING_CUH

#include <chrono>
#include <cstdint>

struct ImmediateVerifyStats {
    double seconds = 0;
    std::uint64_t checks = 0;
};

class ImmediateVerifyTimer {
public:
    ImmediateVerifyTimer();
    void stop(std::uint64_t checks = 1);

private:
    std::chrono::steady_clock::time_point start_;
    bool stopped_ = false;
};

void reset_immediate_verify_stats();
ImmediateVerifyStats immediate_verify_stats();

#endif
