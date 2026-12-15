#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {
struct StartupVramReading {
    uint64_t total = 0;
    uint64_t dedicated_used = 0;
    uint64_t hip_free = 0;
    uint64_t budget = 0;
    uint64_t process_usage = 0;
};
inline uint64_t vram_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
// Desktop target and WDDM budget are independent constraints, not additive reserves.
inline uint64_t startup_vram_room(const StartupVramReading& r, uint64_t target) {
    return std::min({vram_sub(vram_sub(r.total, r.dedicated_used), target),
                     vram_sub(r.budget, r.process_usage), r.hip_free});
}
inline uint64_t startup_cache_room(const StartupVramReading& r, uint64_t target, uint64_t pending) {
    return vram_sub(startup_vram_room(r, target), pending);
}
inline bool startup_vram_valid(const StartupVramReading& r) {
    return r.total > 0 && r.budget > 0 && r.dedicated_used <= r.total;
}
// Positive deficit means bytes must be released; each constraint is independent.
inline int64_t startup_vram_deficit(const StartupVramReading& r, uint64_t target, uint64_t pending = 0) {
    return std::max({(int64_t)target + (int64_t)pending - (int64_t)vram_sub(r.total,r.dedicated_used),
                     (int64_t)pending + (int64_t)r.process_usage - (int64_t)r.budget,
                     (int64_t)pending - (int64_t)r.hip_free});
}
inline bool startup_vram_satisfied(const StartupVramReading& r, uint64_t target) {
    return startup_vram_valid(r) && startup_vram_deficit(r,target) <= 0;
}
inline int64_t startup_vram_release(int64_t deficit) {
    return deficit > 0 ? deficit + (64ll << 20) : 0;
}
inline int64_t startup_vram_retry_cap(int64_t slots, int64_t blob, int64_t deficit) {
    if (slots <= 0 || blob <= 0) return 0;
    if (deficit <= 0) return slots;
    const int64_t release = startup_vram_release(deficit);
    return std::max<int64_t>(0, slots - std::max<int64_t>(1, (release + blob - 1) / blob));
}
// The retry limit is a count of physical slots, not a largest-blob budget.
inline bool startup_vram_slot_allowed(int64_t count, int64_t hard_cap) {
    return hard_cap <= 0 || count < hard_cap;
}
// Sized native slots have different strides. Remove the actual tail bytes,
// not a count estimated from the largest blob.
inline int64_t startup_vram_sized_retry_cap(const std::vector<int64_t>& strides, int64_t deficit) {
    int64_t keep = (int64_t)strides.size();
    if (deficit <= 0) return keep;
    int64_t remaining = startup_vram_release(deficit);
    while (keep > 0 && remaining > 0) {
        const int64_t bytes = strides[(size_t)--keep];
        if (bytes <= 0) return 0;
        remaining -= bytes;
    }
    return keep;
}
#if defined(_WIN32) && defined(STRATA_USE_HIP)
// Read current HIP device's adapter-wide Dedicated Usage (PDH), independently of DXGI process budget.
bool read_startup_vram(StartupVramReading& r);
#endif
} // namespace strata::core
