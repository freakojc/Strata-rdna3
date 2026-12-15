# Startup-only Windows VRAM reserve (experimental)

Base: recovered production source c526cd1. Enable only in a candidate configuration with STRATA_STARTUP_VRAM_BUDGET=1, Windows HIP, discrete single adapter, explicit reserve, Auto expert cache, single-request serve mode, no planner and no bounded elastic KV. The existing fixed-slot 512K configuration is intentionally not changed.

Budget: cache_room = max(0, min(physical_free - target, DXGI_budget - DXGI_process_usage, raw_HIP_free) - pending), with saturating unsigned subtraction. PDH samples the current HIP LUID's phys_0 adapter-wide Dedicated Usage; no per-process sum. The physical capacity uses HIP's reported device capacity. Windows linked/multi-node adapters are outside the tested scope. Missing counters fail closed in this opt-in mode.

Pending: MTP bind, owned prefill buffers (not borrowed buffers), pipeline buffers and a provisional 128 MiB verifier/late allocation allowance. This allowance is not a precise geometry-dependent verifier estimate. Initial sizing and touched-cache checks share the pending budget. No 64 MiB under-target acceptance; a 64 MiB release margin is used for a retry.

Startup: validate after initialization, then the Python server exercises a bounded synthetic prompt below the conversation parking threshold and 128 output tokens maximum. A one-shot native check synchronizes GPU work and samples twice, 200 ms apart. A failing check returns a lower auto-cache cap; the wrapper closes the old process and starts a new one, with bounded retries. No live cache relocation. GEMM prewarming retains its existing behavior. Other first-use long-context graph shapes can allocate later; the target is startup-only, not a guarantee of constant runtime free memory.

Local 256K/1536 MiB proof: v1 8823 slots, ready 1560.32 MiB, after 6144-token warmup 1473.57 MiB. V2 first 8823-slot warmup 1499 MiB, automatic retry at 8760 slots, post-warmup 1601 MiB in both native readings and 1601.38 MiB independently. Four subsequent requests completed, no file expert reads; final measured 1477.06 MiB free. Do not infer controlled performance parity from these different generated sequences.

Evidence: vram-fix-report.json, vram-fix-smoke-1536[-v2]/, build-vram-fix[-v2].log, startup_vram_test.cpp. Do not deploy before the target sweep, model/vision and context regression. Preserve the recovered baseline candidate-bin and production engine.

## Review remediation of 4220e0e

- Native process liveness is distinct from public readiness; internal startup warmup may generate, but health and public generation do not report/accept a loaded engine until the final gate passes. Synthetic warmup explicitly disables conversation checkpoint parking.
- Both pre-READY and post-warmup replan paths restore the original spawn tuple in finally, even on nested failure. Restart tolerates a process already closed by the startup failure; sampling timeout becomes EngineDied.
- Independent physical-budget path no longer uses the legacy adjusted-free zero-reading 1 GiB/quarter-cache heuristic or its misleading free-memory log. The explicit measured deficit plus 64 MiB margin, bounded retry count, minimum cache size and allocation-failure handling remain the safeguards.
- Shared production helpers implement validity, signed deficit, satisfaction, release size and retry cap. Budget tests cover these same functions, including the low-HIP-free case, WDDM overage, invalid readings and minimum-boundary conditions.
- serve.test_startup_vram uses real lightweight subprocess pipes to exercise pre/post warmup success, replan, exhausted retries, next independent start, sampling failure, process exit and public readiness. 9 new tests; 36/36 combined Server tests and 22/22 C++ budget assertions passed. Native build completed. No model/GPU workload was started for the review revision.

Selected future reserve tiers: 512 MiB high performance, 1024 MiB balanced/default, 1536 MiB desktop priority. Context capacity and reserve tier are to be decoupled after validation. 256 MiB is excluded. The opt-in mechanism currently excludes bounded elastic KV, so 512K adaptation and the three-tier hardware validation are outstanding; no launcher or production config has been changed.
