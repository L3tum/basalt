// tests/core/expert_dispatch_test.cpp - the verify window dispatch's exit hygiene: the expert -> job map comes
// back empty after every window, an early return included, and the device-planned branch tolerates a missing
// residency table.  And the read-ahead advice: a cold pair's first touch advises at once, a recently-advised
// pair does not advise again, and a window advises at most its cap of new pairs.  CPU only: a none-layout, a
// source whose blobs are missing, and both windows fail before the pool is reached.
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {
int fail(const char* what) {
    std::fprintf(stderr, "FAIL %s\n", what);
    return 1;
}

// Every blob is missing except (0, 3): the first window builds one job before its out-of-range id fails it,
// the second fails at the first job.  Neither window reaches the pool.
struct MissingSource : basalt::core::ExpertSource {
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        static const uint8_t held[16] = {};
        return (layer == 0 && expert == 3) ? held : nullptr;
    }
};

// Every blob missing, and every read-ahead request recorded: the cooldown's effect is the call count.
struct AdvisingSource : basalt::core::ExpertSource {
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    void advise_cpu(int64_t, const int32_t* ids, int64_t n) const override {
        ++calls;
        last.assign(ids, ids + n);
    }
    mutable int calls = 0;
    mutable std::vector<int32_t> last;
};

bool job_of_clean(const basalt::core::ExpertDispatch& d) {
    return d.job_of.size() == (size_t) d.n_expert &&
           std::all_of(d.job_of.begin(), d.job_of.end(), [](int16_t j) { return j == -1; });
}
}  // namespace

int main() {
    using basalt::core::ExpertDispatch;
    constexpr int64_t kNE = 8, kLayers = 2;
    basalt::kernels::cpu::expert_layout_none(kLayers);
    std::vector<float> x(8, 0.5f), out(8, 0.0f);
    MissingSource src;

    // window 1: a valid id whose job is built, then an out-of-range one - the window fails mid-build.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        const int32_t ids[2] = {3, 99};
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 2, 1, out.data());
        if (!d.failed || d.fail_layer != 0 || d.fail_expert != 99) return fail("the out-of-range id");
        if (!job_of_clean(d)) return fail("job_of after the early return");
    }

    // window 2, same object with the failure cleared: a device plan and no residency table.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 1;
        d.src = &src;
        std::vector<int32_t> counts(4), start(3), dst(2), tok(2), start2(2);
        std::vector<unsigned long long> ptr(2), ptr2(2);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 0;
        sink.cap = 2;
        d.plan = &sink;
        const int32_t ids[1] = {5};
        d.usage.resize(kLayers * kNE);
        if (d.usage_weight != 1.0f) return fail("ordinary routing weight");
        d.usage_weight = 0.5f;
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 1, out.data());
        if (d.usage[kNE + 5] != 0.5f) return fail("one weighted route at its layer and expert");
        if (!d.failed || d.fail_layer != 1 || d.fail_expert != 5) return fail("the missing blob under a plan");
        if (!job_of_clean(d)) return fail("job_of after the second early return");
    }

    // window 3: the widest window the verifier holds (every row of it, 10 routed experts a row) is inside the dispatch's tables:
    // it gets as far as the first missing blob, and one row more is refused for the tables.
    {
        constexpr int64_t kRows = basalt::kernels::kVerifyMaxT, kK = 10;
        const int64_t H = std::max<int64_t>(1, (int64_t) basalt::kernels::cpu::expert_layout().fmt[0].n_embd);
        std::vector<float> xw((size_t) ((kRows + 1) * H), 0.5f);
        std::vector<float> ow((size_t) ((kRows + 1) * kK * H), 0.0f);
        std::vector<int32_t> ids((size_t) ((kRows + 1) * kK), 5);
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        basalt::core::expert_pool_dispatch_multi(d, xw.data(), ids.data(), kRows, kK, ow.data());
        if (!d.failed || d.fail_expert != 5) return fail("the widest window reaches the dispatch");
        if (!job_of_clean(d)) return fail("job_of after the widest window");
        ExpertDispatch d2;
        d2.n_expert = kNE;
        d2.layers = 0;
        d2.src = &src;
        basalt::core::expert_pool_dispatch_multi(d2, xw.data(), ids.data(), kRows + 1, kK, ow.data());
        if (!d2.failed || d2.fail_expert == 5) return fail("one row past the tables is refused");
    }

    // window 4: every routed expert is resident. The plan holds all entries, the pool is offered no job at all
    // (the doorbell's activation publish has no row to send - the same gate decides both sides), and the host
    // writes no out row.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        std::vector<int32_t> counts(4), start(3), dst(2), tok(2), start2(2);
        std::vector<unsigned long long> ptr(2), ptr2(2);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 0;
        sink.cap = 2;
        d.plan = &sink;
        std::vector<int32_t> res(2 * kNE, 3);   // the tables' two layers: everything resident
        d.host_res = res.data();
        const int32_t ids[2] = {3, 5};
        std::vector<float> parts(2, 7.0f);   // one row an entry each; the host must leave both as they are
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 2, parts.data());
        if (d.failed) return fail("an all-resident window fails");
        if (counts[0] != 2 || counts[1] != 2 || counts[2] != 0) return fail("the all-resident plan's counts");
        if (dst[0] != 0 || dst[1] != 1 || tok[0] != 0 || tok[1] != 0) return fail("the all-resident plan's entries");
        if (d.cache_hits != 2 || d.cache_refused != 0 || d.multi_entries != 0)
            return fail("the all-resident window's counters");
        if (parts[0] != 7.0f || parts[1] != 7.0f) return fail("the all-resident window wrote an out row");
        if (!job_of_clean(d)) return fail("job_of after the all-resident window");
    }

    // window 5: exactly one CPU entry beside a resident one. The miss is the only work the pool is offered - and
    // for this fixture's source it has no blob, so the failure names exactly that expert: one row's activation,
    // one expert, not the window.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        std::vector<int32_t> res(2 * kNE, 3);
        res[7] = -1;   // layer 0's one non-resident expert
        d.host_res = res.data();
        const int32_t ids[2] = {3, 7};   // one resident, one not
        std::vector<float> parts(2, 0.0f);
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 2, parts.data());
        if (!d.failed || d.fail_expert != 7) return fail("the one-CPU-entry window's miss");
        if (d.cache_hits != 1 || d.cache_refused != 1) return fail("the one-CPU-entry window's counters");
        if (!job_of_clean(d)) return fail("job_of after the one-CPU-entry window");
    }

    // window 6: the read-ahead advice cooldown on one (layer, expert) pair.  A cold expert's first touch is
    // advised at once; the windows inside the cooldown advise nothing; the window that lapses the cooldown
    // advises again; the same expert on another layer is another pair and advises at once.
    {
        AdvisingSource adv;
        ExpertDispatch d;
        d.n_expert = kNE;
        d.src = &adv;
        const int32_t ids[1] = {5};
        const auto run = [&](int64_t layer) {
            d.failed = false;
            d.fail = nullptr;
            d.fail_layer = -1;
            d.fail_expert = -1;
            d.layers = layer;
            basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 1, out.data());
            if (!d.failed || d.fail_expert != 5) return fail("the advice window's missing blob");
            return 0;
        };
        if (run(0) != 0) return 1;
        if (adv.calls != 1 || adv.last.size() != 1 || adv.last[0] != 5) return fail("a cold pair's first touch");
        for (int w = 0; w < 3; ++w)
            if (run(0) != 0) return 1;   // the cooldown's other windows
        if (adv.calls != 1) return fail("a recently-advised pair was re-advised");
        if (run(0) != 0) return 1;       // the cooldown has lapsed
        if (adv.calls != 2) return fail("a cooled pair was not re-advised");
        if (run(1) != 0) return 1;
        if (adv.calls != 3 || adv.last.size() != 1 || adv.last[0] != 5) return fail("another layer's same expert");
    }

    // window 7: the per-window cap on new advice, and the rotation the cooldown makes of it.  Forty distinct
    // cold pairs in one layer's window: the first window advises the cap's first picks, the next advises the
    // pairs the cap left over (the first picks are cooling), and a third window has nothing new to advise.
    {
        AdvisingSource adv;
        ExpertDispatch d;
        d.n_expert = 64;
        d.src = &adv;
        int32_t ids[40];
        for (int32_t i = 0; i < 40; ++i) ids[i] = i + 1;
        const auto run = [&] {
            d.failed = false;
            d.fail = nullptr;
            d.fail_layer = -1;
            d.fail_expert = -1;
            d.layers = 0;
            basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 40, 1, out.data());
            if (!d.failed) return fail("the cap window's missing blob");
            return 0;
        };
        if (run() != 0) return 1;
        if (adv.calls != 1 || adv.last.size() != 32 || adv.last.front() != 1 || adv.last.back() != 32)
            return fail("the first window's advise count");
        if (run() != 0) return 1;
        if (adv.calls != 2 || adv.last.size() != 8 || adv.last.front() != 33)
            return fail("the cap's leftovers were not advised next window");
        if (run() != 0) return 1;
        if (adv.calls != 2) return fail("a window with nothing new to advise enqueued one");
    }

    std::puts("expert dispatch: job_of is empty after every exit, a plan without a residency table is a miss, the "
              "tables hold the widest window, an all-resident window reaches the pool with no job, one CPU "
              "entry is the only work a mixed window offers, and read-ahead advice goes out once per cooldown, "
              "capped per window");
    return 0;
}
