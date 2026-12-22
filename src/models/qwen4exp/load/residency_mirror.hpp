// src/models/qwen4exp/load/residency_mirror.hpp - the residency table's device copies, sent only where they changed.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace basalt::models::qwen4exp::engine_local {

// One host residency table as it is mirrored onto the device tables that read it (CUDA0's and each stage's). A
// put() compares the host table with what it last sent to that device and copies only the span between the first
// and the last entry that moved: a round that swapped nothing copies nothing, and a round that swapped a few sends
// a few lines instead of the whole table.
//
// The tables are read by kernels on non-blocking streams, which do not order against the legacy stream a plain
// pageable copy runs on, and such a copy can return before its data lands. So every upload goes on a stream of its
// own - never one carrying the adaptive rounds' expert copies, which an upload must not wait behind - takes its
// bytes from pinned staging when there is any, and the call waits for its own copy: the device table is current
// when put() returns, as it was with the synchronous pageable copy this replaces. The serving thread alone
// publishes residency, so the mirror needs no lock.
class ResidencyMirror {
public:
    ResidencyMirror() = default;
    ResidencyMirror(const ResidencyMirror&) = delete;
    ResidencyMirror& operator=(const ResidencyMirror&) = delete;
    ~ResidencyMirror() {
        if (pin_ != nullptr) cudaFreeHost(pin_);
        for (const auto& [dev, s] : streams_) (void) cudaStreamDestroy(s);
        (void) cudaGetLastError();
    }

    /// Sends `host`'s `n` entries through `dst`, taking the place of the synchronous pageable copy of the table.
    cudaError_t put(int32_t* dst, const int32_t* host, size_t n) {
        if (n != entries_) reset(n);
        std::vector<int32_t>& shadow = shadows_.try_emplace(dst, std::vector<int32_t>(n, kUnknown)).first->second;
        size_t a = 0, b = 0;   // the span of entries that differ from what `dst` holds
        if (std::memcmp(host, shadow.data(), n * sizeof(int32_t)) != 0)
            for (size_t i = 0; i < n; ++i)
                if (host[i] != shadow[i]) {
                    if (a == b) a = i;
                    b = i + 1;
                }
        if (a == b) return cudaSuccess;
        const int32_t* src = host + a;
        if (pin_ != nullptr) {   // pinned: the copy runs from here, so the call itself need not wait on the bus
            std::memcpy(pin_ + a, src, (b - a) * sizeof(int32_t));
            src = pin_ + a;
        }
        const cudaStream_t s = upload_stream();
        cudaError_t e = cudaMemcpyAsync(dst + a, src, (b - a) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) {
            std::fill(shadow.begin(), shadow.end(), kUnknown);   // the next put re-sends the whole table
            return e;
        }
        std::memcpy(shadow.data() + a, host + a, (b - a) * sizeof(int32_t));
        return cudaSuccess;
    }

private:
    static constexpr int32_t kUnknown = INT32_MIN;   // never a slot number or kNotResident: forces a full first put
    size_t entries_ = 0;
    int32_t* pin_ = nullptr;
    std::unordered_map<int32_t*, std::vector<int32_t>> shadows_;
    std::unordered_map<int, cudaStream_t> streams_;

    void reset(size_t n) {
        if (pin_ != nullptr) {
            cudaFreeHost(pin_);
            pin_ = nullptr;
        }
        if (cudaHostAlloc((void**) &pin_, n * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();   // without staging the copy reads the host table directly, as before
            pin_ = nullptr;
        }
        shadows_.clear();   // every device table is due a full re-send
        entries_ = n;
    }

    // The current device's upload stream: nothing else is ever queued on it, so waiting on it waits for this copy
    // alone. The legacy stream stands in on the (creation-failed) fallback, which is what the copy used before.
    cudaStream_t upload_stream() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return cudaStreamLegacy;
        }
        const auto it = streams_.find(dev);
        if (it != streams_.end()) return it->second;
        cudaStream_t s = cudaStreamLegacy;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            s = cudaStreamLegacy;
        }
        streams_.emplace(dev, s);
        return s;
    }
};

}  // namespace basalt::models::qwen4exp::engine_local
