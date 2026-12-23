// tests/models/qwen4exp/load/stream_all_min_test.cpp - the chunk size one card streams every expert from, read off the
// probed link (load/helpers' stream_all_min_for_gbps): the tier's floor is a lower bound, so a fast link leaves the
// CPU expert pool's floor (and the pool's share of the chunks under it) alone and a slow link only moves the
// crossover up, in 1024-token steps, to the cap (host only, no device).
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/load/helpers.hpp"

#include <cstdio>

using namespace basalt;
using basalt::models::qwen4exp::generate::stream_all_min_for_gbps;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr int64_t kPool = prefill::Prefill::kStreamAllMinCpuPool;   // a one-card rig that lends the CPU expert pool
constexpr int64_t kGrid = prefill::Prefill::kStreamAllMinDefault;   // ...and one that does not: the chunk grid's step
constexpr int64_t kCap = prefill::Prefill::kStreamAllMinCap;

int main() {
    // a fast link keeps the tier's own floor: a pool rig stays at the pool's floor, so chunks below it still stage
    // the routed experts and the pool still computes its share of them
    check(stream_all_min_for_gbps(58.0, kPool, kCap) == kPool, "a fast link keeps the cpu expert pool's floor");
    check(stream_all_min_for_gbps(50.0, kPool, kCap) == kPool, "50 GB/s, the crossover's own rate, keeps it");
    check(stream_all_min_for_gbps(128.0, kPool, kCap) == kPool, "a faster link does not take the pool's share away");
    // the floor is a lower bound for every link the probe can report, and the cap an upper one
    bool bounded = true;
    bool stepped = true;
    bool faster_never_raises = true;
    double prev_gbps = -1.0;
    int64_t prev = kCap + 1;
    for (double gbps = 0.5; gbps <= 200.0; gbps += 0.25) {
        const int64_t sam = stream_all_min_for_gbps(gbps, kPool, kCap);
        if (sam < kPool || sam > kCap) bounded = false;
        if (sam != kPool && sam % 1024 != 0) stepped = false;
        if (gbps > prev_gbps && sam > prev) faster_never_raises = false;
        prev_gbps = gbps;
        prev = sam;
    }
    check(bounded, "the crossover stays between the pool's floor and the cap on every link");
    check(stepped, "a raised crossover is a whole number of 1024-token steps");
    check(faster_never_raises, "a faster link never raises the crossover");
    // the crossover's shape: base * 50 / gbps rounded up to the step
    check(stream_all_min_for_gbps(25.0, kPool, kCap) == 4096, "25 GB/s reads 4096-token chunks");
    check(stream_all_min_for_gbps(12.0, kPool, kCap) == 9216, "12 GB/s reads 9216-token chunks");
    check(stream_all_min_for_gbps(6.9, kPool, kCap) == 15360, "a 6.9 GB/s link reads 15360-token chunks");
    check(stream_all_min_for_gbps(1.0, kPool, kCap) == kCap, "a link under the cap's rate is capped");
    // no probe: the tier's floor stands
    check(stream_all_min_for_gbps(0.0, kPool, kCap) == kPool, "an unprobed link keeps the pool's floor");
    check(stream_all_min_for_gbps(-1.0, kGrid, kCap) == kGrid, "an unprobed link keeps the grid floor");
    // a rig with no CPU expert pool keeps the chunk grid's granularity as its floor, and is raised the same way
    check(stream_all_min_for_gbps(58.0, kGrid, kCap) == kGrid, "a fast link keeps the grid floor without the pool");
    check(stream_all_min_for_gbps(6.9, kGrid, kCap) == 2048, "a slow link raises the grid floor to 2048");

    std::printf("%s: stream_all_min: %d failure(s)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
