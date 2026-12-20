// src/program/serve/vram_own.hpp - the engine's own VRAM as an INFO line: what the VRAM budget's baseline diff reads
// now, the budget beside it and the budgeted card's PCI address, the figures the console shows beside a card's VRAM
// bar (the card's own readings there cannot separate the engine's VRAM from other processes').
#pragma once

#include "basalt/core/vram_budget.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <string>

namespace basalt::program::serve {

/// `INFO vram_own=<MiB> vram_budget=<MiB> vram_bus=<pci address>` while the budget is on and its reading is readable;
/// empty otherwise: with the budget off no baseline exists and the engine's own VRAM is not measured.
inline std::string vram_own_line() {
    if (!basalt::core::vram_budget_on()) return {};
    bool known = false;
    const uint64_t own = basalt::core::own_vram(&known);
    if (!known) return {};
    char bus[32] = {};
    const bool have_bus = cudaDeviceGetPCIBusId(bus, sizeof bus, basalt::core::vram_budget_device()) == cudaSuccess;
    char line[128];
    (void) std::snprintf(line, sizeof line, "INFO vram_own=%llu vram_budget=%llu%s%s",
                         (unsigned long long) (own >> 20),
                         (unsigned long long) (basalt::core::vram_budget_bytes() >> 20),
                         have_bus ? " vram_bus=" : "", have_bus ? bus : "");
    return line;
}

}  // namespace basalt::program::serve
