#include "strata/core/startup_vram.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::core;
int main() {
    constexpr uint64_t M = 1ull<<20;
    const StartupVramReading r{24560*M, 8000*M, 18500*M, 23748*M, 6000*M};
    assert(startup_vram_room(r,1536*M)==15024*M);
    assert(startup_cache_room(r,1536*M,306*M)==14718*M);
    const StartupVramReading limited{24560*M, 8000*M, 18500*M, 10000*M, 6000*M};
    assert(startup_cache_room(limited,1536*M,306*M)==3694*M);
    assert(startup_cache_room(limited,1536*M,5000*M)==0);
    assert(!startup_vram_satisfied({24560*M,24000*M,1000*M,23748*M,22000*M},1536*M));
    assert(!startup_vram_satisfied({24560*M,21000*M,1000*M,20000*M,21000*M},1536*M));
    assert(startup_vram_satisfied({24560*M,23024*M,1000*M,23748*M,22000*M},1536*M));
    assert(startup_cache_room({1,2,3,4,5},1,1)==0);
    // These are the exact helpers used by writeback and both final admission samples.
    const StartupVramReading touched{24560*M, 22746*M, 1490*M, 23748*M, 22258*M};
    assert(startup_vram_deficit(touched,1536*M,306*M)==28*M);
    assert(startup_vram_release(startup_vram_deficit(touched,1536*M,306*M))==92*M);
    // A zero raw HIP reading has a known pending deficit; don't apply legacy 1 GiB/quarter-cache fallback.
    const StartupVramReading zero_hip{24560*M,22000*M,0,23748*M,21000*M};
    assert(startup_vram_deficit(zero_hip,512*M,306*M)==306*M);
    assert(startup_vram_release(startup_vram_deficit(zero_hip,512*M,306*M))==370*M);
    const StartupVramReading over_budget{24560*M,22000*M,2000*M,21000*M,21001*M};
    assert(startup_vram_deficit(over_budget,512*M)==M);
    assert(!startup_vram_satisfied(over_budget,512*M));
    assert(!startup_vram_valid({24560*M,24561*M,0,23748*M,23000*M}));
    assert(!startup_vram_valid({24560*M,1000*M,1000*M,0,0}));
    assert(startup_vram_valid(touched));
    assert(startup_vram_retry_cap(8823,1703936,37*M)==8760);
    assert(startup_vram_retry_cap(10,1703936,37*M)==0);
    assert(startup_vram_retry_cap(8823,1703936,0)==8823);
    assert(startup_vram_satisfied({24560*M,24048*M,0,23748*M,22000*M},512*M));
    assert(!startup_vram_satisfied({24560*M,24048*M+1,0,23748*M,22000*M},512*M));
    assert(startup_vram_slot_allowed(9178,9179));
    assert(!startup_vram_slot_allowed(9179,9179));
    assert(startup_vram_slot_allowed(10240,0));
    // Variable-sized GSQ tail: 100 MiB release needs 100 actual 1 MiB slots.
    std::vector<int64_t> strides(9260, (int64_t)M);
    assert(startup_vram_sized_retry_cap(strides,36*M)==9160);
    assert(startup_vram_sized_retry_cap(strides,0)==9260);
    strides.back()=2*M;
    assert(startup_vram_sized_retry_cap(strides,36*M)==9161);
    assert(startup_vram_sized_retry_cap(std::vector<int64_t>{(int64_t)M},36*M)==0);
    std::puts("startup_vram budget: 29 checks passed");
}
