// src/program/serve/vram_own.hpp - the engine's own VRAM as an INFO line: what the VRAM budget's baseline diff reads
// now, the budget beside it and the budgeted card's PCI address, the figures the console shows beside a card's VRAM
// bar (the card's own readings there cannot separate the engine's VRAM from other processes').
#pragma once

#include "basalt/core/vram_budget.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::program::serve {

/// The step of the reported figure, in MiB. The engine's own VRAM moves by a few MiB on every decode round (a KV page
/// mapped, a workspace reused) and the stats line runs each round, so an exact figure would put a line in the log
/// every round; the budget is read at the tenth of a GiB. The figure is floored to the step, never rounded up.
inline constexpr uint64_t kVramOwnStepMiB = 64;

/// The line of figures already read: own and budget in MiB, `bus` the budgeted card's address, left out when empty.
/// Split from the reading below so the wording and the step are testable without a card.
inline std::string vram_own_line_mib(uint64_t own_mib, uint64_t budget_mib, const char* bus) {
    char line[128];
    (void) std::snprintf(line, sizeof line, "INFO vram_own=%llu vram_budget=%llu%s%s",
                         (unsigned long long) (own_mib / kVramOwnStepMiB * kVramOwnStepMiB),
                         (unsigned long long) budget_mib,
                         bus && *bus ? " vram_bus=" : "", bus && *bus ? bus : "");
    return line;
}

/// The line of what the budget reads now: `INFO vram_own=<MiB> vram_budget=<MiB> vram_bus=<address>`, empty while the
/// budget is off, its baseline is not captured, or its reading fails: then the engine's own VRAM is not measured and
/// nothing is claimed.
inline std::string vram_own_line() {
    if (!basalt::core::vram_budget_on()) return {};
    bool known = false;
    const uint64_t own = basalt::core::own_vram(&known);
    if (!known) return {};
    char bus[32] = {};
    const bool have_bus = cudaDeviceGetPCIBusId(bus, sizeof bus, basalt::core::vram_budget_device()) == cudaSuccess;
    return vram_own_line_mib(own >> 20, basalt::core::vram_budget_bytes() >> 20, have_bus ? bus : "");
}

}  // namespace basalt::program::serve
