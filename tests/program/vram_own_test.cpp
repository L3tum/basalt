// The engine's own VRAM line (vram_own.hpp, CPU only): the figures as the console reads them, the own figure floored to
// its step so a decode round's few MiB do not add a line to the log, and the card's address left out when it is unknown.
#include "vram_own.hpp"

#include <cstdio>
#include <string>

namespace {
int fails = 0;
void eq(const std::string& got, const std::string& want, const char* what) {
    if (got != want) {
        std::printf("FAIL %s: got `%s`, want `%s`\n", what, got.c_str(), want.c_str());
        ++fails;
    }
}
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    using basalt::program::serve::kVramOwnStepMiB;
    using basalt::program::serve::vram_own_line_mib;

    eq(vram_own_line_mib(69650, 72000, "0000:01:00.0"), "INFO vram_own=69632 vram_budget=72000 vram_bus=0000:01:00.0",
       "the line, own floored to the step");
    check(69632 % kVramOwnStepMiB == 0, "the reported figure sits on the step");
    // a round's few MiB stay inside the step and change nothing, the next step itself does
    eq(vram_own_line_mib(69632 + kVramOwnStepMiB - 1, 72000, ""), vram_own_line_mib(69632, 72000, ""),
       "a move under the step sends the same line");
    check(vram_own_line_mib(69632 + kVramOwnStepMiB, 72000, "") != vram_own_line_mib(69632, 72000, ""),
          "a move of one step sends a new line");
    // no address when the card cannot say it: the fact stays parseable without the word
    eq(vram_own_line_mib(69632, 72000, ""), "INFO vram_own=69632 vram_budget=72000", "no address, no word");
    eq(vram_own_line_mib(69632, 72000, nullptr), "INFO vram_own=69632 vram_budget=72000", "an absent address too");

    std::printf(fails ? "FAILED: %d\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
