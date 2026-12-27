# GSQ-RCO K-quant (Q2_K / Q3_K) on the RDNA3 fork — notes, configs and results

This branch, `Strata-rdna3-gsq`, is the V8 worktree merged with upstream
`nicejunjie/Strata-rdna3` plus the K-quant work described here. The engine is
`strata 0.1.49.1`, built for **Windows 11 + RX 7900 XTX 24 GB (gfx1100) + ROCm 10.2**.
Everything below was measured on one machine: Ryzen 7 9700X, 32 GB RAM, 24 GB VRAM.

The goal of the branch: run ISTA-DASLab's `GSQ-RCO-Q3_K` build (experts are
`Q3_K` + `Q2_K` + `Q2_0`) on the same engine that runs the GSQ `IQ3_XXS` build,
without falling back to the generic (slow) expert path.

## 1. Commits

| commit | what |
|---|---|
| `3dc4a86` | V8 (`77764f1`) + upstream `nicejunjie/Strata-rdna3` `b69cf81` merged; Windows dflash2 fix |
| `cd016ab` | `iq_kernels.cu`: Q2_K / Q3_K expert formats (dot products, `Fmt`, `Split`, format lists, row bytes) |
| `dd2fea0` | `moe_fused_iq.cu`: Q2_K / Q3_K on the gfx11 **FP16 pair** prefill kernels, opt-in `STRATA_PF_Q3K_PAIR=1` |
| *(this commit)* | removes the unused Q3_K **int8** dispatch (it never ran on HIP) + this document |

`cd016ab` is what makes the model load at all; `dd2fea0` is what makes its prefill fast.

## 2. Code changes

### 2.1 Expert formats (`src/kernels/cuda/iq_kernels.cu`)

Ported from upstream Strata v0.2.32 (`engine/src/kernels/cuda/iq_kernels.cu`):

- `vec_dot_q2_K_q8_1`, `q3_k_scale_at`, `vec_dot_q3_K_q8_1`
- `Fmt<10>`, `Fmt<11>` (qk 256, 8 calls of 32 values)
- `Split<10>`, `Split<11>`
- `X(10) X(11)` in `STRATA_GU_FMTS`, `STRATA_D_FMTS`, `STRATA_MMVQ_FMTS`
- `is_iq(10)`, `iq_row_bytes` cases 10 / 11

`native_expert_supported()` then accepts the pack; no other loader change is needed.

### 2.2 Fused prefill (`src/prefill/moe_fused_iq.cu`)

The gfx11 fast path for GSQ/IQ3_XXS experts is the **FP16 pair kernel**
(`native_h11p_kernel`, `STRATA_PF_F16=2` + `STRATA_PF_F16_PAIRS=3`), not the int8
`native_w11_kernel`. The K-quant work is added there:

- `load_unit<Q2_K>` — whole 84 B block (`scales[16]`, `qs[64]`, `d`, `dmin`), sub-block in `w[21]`
- `load_unit<Q3_K>` — whole 110 B block (`hmask[32]`, `qs[64]`, `scales[12]`, `d`), sub-block in `w[27]>>24`
- `convert<Q2_K>` — 4-bit scale / min per 16 values, `w = d·sc·q − dmin·min`
- `convert<Q3_K>` — 6-bit signed scale (centered at 32), hmask bits subtract 4, four codes packed per 32-bit word
- `kq_sb`, `has_min`, `per16`, `block_bytes`, `raw_words` extended
- `q3k_on()` (`STRATA_PF_Q3K_PAIR=1`, default off) and `q3k_pair_shape()`:
  allows `d ∈ {Q3_K, Q2_K}` with `gu ∈ {Q3_K, Q2_K, Q2_0}` (37 of 40 layers of the pack)
- `experts_native_f16()` gate/up and down dispatch cases

The earlier int8 attempt added a `native_w11_kernel` launch. That path is never selected on
HIP, so its launch dispatch (`case T_Q3_K` in `experts_native`, the down branch) was removed.
The capability declarations (`gu_covered` / `d_covered`, `kq_pair_shape`) stay: the prefill
planner uses them to choose the fused path, and the launch that runs is the FP16 pair
(`q3k_pair_shape`). Removing those too made the planner fall back to the generic path
(prefill 4.3k instead of 5.8k), so they are not dead code.

## 3. Build

Requirements: Git, Python 3.12, VS 2022 C++ Build Tools, ROCm 10.2 SDK (`rocm[devel]`),
gfx1100. Dependencies (llama.cpp `3cf03257`, rocWMMA `1ab208f4`) are fetched by
`gsq-v8/fetch-deps.ps1`, or point `STRATA_DEPS` at a local `local-deps` tree.

```powershell
$env:HIP_PATH = '<rocm-sdk-devel>'        # e.g. D:/rocm/.../_rocm_sdk_devel
$env:VST = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
$env:STRATA_DEPS = '<repo>\local-deps'    # optional if fetch-deps.ps1 was run
cd <repo>
.\gsq-v8\build.cmd
# build-win\strata.exe, build-vision\bin\strata-vision.exe
```

Result: `strata 0.1.49.1`, exe ≈ 63 MB. A vision reader that opens the Qwen4 GGUF is
needed for images; the official 0.1.76 `strata-vision.exe` works (the V8 mtmd reader
rejects `tokenizer.ggml.pre = qwen4`).

## 4. Model files

- `trunk40.gguf` — split from the ISTA GGUF with the upstream Qwen4 splitter
  (40 layers, `blk.40` MTP and PLE left out)
- `pack/` — `python tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16`
- PLE / n-gram table — from the UD-Q4_K_XL shard 2 (`--ple-gguf`)
- MTP — `qwen4-rt-20261208` runtime plus `draft-vocab-cjk.bin` (106298 ids)

The Q3_K build has only `Q3_K` experts in the original GGUF; the packer keeps
`gu_type` / `d_type` per layer exactly as the file stores them.

## 5. Runtime settings

Tiers (from `gsq-v8/launch.py`), all with `--vram-reserve-mib 1024`,
`--prefill 6144`, `--kv int8`, `--spec 6 --spec-min-p 0.5 --suffix-draft 5`,
`--mtp-q4 proj`, conversation cache 4 checkpoints / 2 slots:

| context | pool-workers | short-read | conversation-cache-mib |
|---|--:|--:|--:|
| 128K (131072) | 5 | 64 | 4096 |
| 256K (262144) | 5 | 96 | 7168 |
| 512K (524288) | 3 | 64 | 8192 |

On this 32 GB machine use `--expert-cache 0 --mmap-experts` (all experts GPU-resident,
weights mmap'ed). `--resident-experts` was measured **slower** here (page-cache
pressure) and is not used. Do **not** enable `--kv-grow`: it crashes at load in this
merged build (`0xC0000005` in `amdhip64_7.dll`); fixed K/V is used instead.

Full environment (30 keys, from `gsq-v8/config.template.json`):

```json
"env": {
 "STRATA_RESIDENT_HEADROOM_GIB": "4", "STRATA_HC_Q8": "0", "STRATA_PF_FUSED": "1",
 "STRATA_PF_F16": "2", "STRATA_PF_F16_PAIRS": "3", "STRATA_PF_F16_QUAD": "0",
 "STRATA_PF_FUSED_NATIVE": "1", "STRATA_PF_Q4K_DOWN": "0", "STRATA_KV_GROW": "0",
 "STRATA_MTP_FULL_HEAD": "0", "STRATA_HIPBLASLT_TUNING": "<repo>/gsq-v8/gfx1100-hipblaslt-100500.txt",
 "STRATA_QSA_PREFILTER": "1", "STRATA_QSA_QUAD": "0", "STRATA_SH_STREAM": "0",
 "STRATA_SIDE_MIXER": "0", "STRATA_INTERNAL_CONTINUATION_CACHE": "1",
 "STRATA_BOUNDED_HOT_MOVE": "0", "STRATA_SPEC_COST": "0", "STRATA_TOPK_SPLIT_MIN": "65536",
 "STRATA_MTP_QFUSE": "0", "STRATA_MTP_MULTICOPY": "0", "STRATA_MTP_DRAFT_ALL": "0",
 "STRATA_STARTUP_VRAM_BUDGET": "1", "STRATA_GSQ_BF16_KV_Q8": "1",
 "STRATA_PF_GSQ_IQ3S_PAIR": "1", "STRATA_EXP_MODE": "12", "STRATA_OWNED_PRICE": "exact",
 "STRATA_PF_GSQ_IQ3S_MIXED": "1", "STRATA_PF_GSQ_IQ3S_ALL": "1",
 "STRATA_PF_GSQ_EXTRA_PAIRS": "29/16,16/17,22/22,22/18,17/22,17/18,21/22,18/18"
}
```

For Q3_K add `"STRATA_PF_Q3K_PAIR": "1"`. Without it the model runs, but prefill falls
back to the generic path (≈3.8k tok/s instead of ≈5.5k).

## 6. Measured results

40,542-token Chinese prompt, `--greedy`, 128K / 256K tiers, one card:

| model | tier | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| GSQ-RCO-Q3_K | 128K | 5,797 | 84–157 (noisy) |
| GSQ-RCO-Q3_K | 256K | ~4,000 | 133–157 |
| GSQ-RCO-IQ3_XXS | 128K | 6,362 | 237.6 |
| GSQ-RCO-IQ3_XXS | 256K | 6,230 | 157.5 |

Short code prompt (no long context), 128K tier:

| model | decode tok/s |
|---|---:|
| GSQ-RCO-IQ3_XXS | **356.5** (363.5 claimed by the V8 author) |
| GSQ-RCO-Q3_K | ~85–150 (generic decode kernels) |

512K tier: short-code decode drops to ≈70 tok/s (expert-cache hit 84%); it is kept only
for long-context work, not as the default.

Before the K-quant work: Q3_K prefill 3,809; with the FP16 pair path: 5,797 (+52%).
Text output with the pair path on/off is byte-identical at temperature 0 (smoke test,
not a full parity run).

## 7. Known limits

- Q2_0-down (`11/42`) and `13/10` layers still use the generic path; Q3_K sits ≈11%
  behind IQ3_XXS on prefill and much further behind on decode (no K-quant decode kernel
  yet).
- `--kv-grow` crashes (merged build); `--resident-experts` is slower on 32 GB.
- Only 512K rows beyond 256K were spot-checked; no `native_expert_parity` tensor-level
  comparison was run — the evidence is identical text and the measured speed.
- The 512K tier is not recommended for short prompts.

## 8. Reproduce

```powershell
# 40K prefill, Q3_K
python tools/bench-longctx.py configs/<q3k-128k>.json --pad-chars 66000 --max-tokens 32 --port 1180
# short code decode (3 requests: 8 / 192 / 192 tokens)
python tools/shortbench.py configs/<q3k-128k>.json 1181
```

`configs/<...>.json` is a normal server config: `exe`, `args`, `env`, `tokenizer`,
`lib_dirs` (the engine's `rocm/bin`). The benchmark only needs the OpenAI endpoint
`/v1/chat/completions`; `timings.prompt_per_second` and `timings.predicted_per_second`
are the numbers above.

## 9. File map

| path | role |
|---|---|
| `src/kernels/cuda/iq_kernels.cu` | Q2_K / Q3_K format instances |
| `src/prefill/moe_fused_iq.cu` | FP16 pair prefill for Q2_K / Q3_K |
| `gsq-v8/config.template.json` | reference settings |
| `gsq-v8/launch.py` | tier table |
| `docs/README-GSQ-V8-KQUANT.md` | this file |

## 10. Update 2026-12-23: upstream 73d9031 merged (op + decode optimizations) and Agentic387-UD-Q5_K_XL

- Merged `nicejunjie/Strata-rdna3` main `73d9031` (90 commits after `b69cf81`) into `Strata-rdna3-gsq`: merge `37b778c`. It brings the Q8-layout MMQ rolled dots, fused FP16 pair kernels for UD-IQ3_XXS / UD-IQ4_XS pairs, Q4_K downs on the q4f path, RDNA MMVQ 8-column unroll, MTP draft-step trims, hardware-queue fixes and the single-file PLE shape tolerance.
- Windows build fixes: `7ca19b0` (no `hsa/amd_hsa_queue.h` on Windows -> stream probe readout guarded, portable 100 us sleep; `pool.cpp` min/max macro-safe; `q8_gpu_order.cpp` Win32 file mapping port; `generate.cpp` `_putenv_s` / `GetModuleFileNameA` / LOCALAPPDATA path; `qwen4_split_gguf.py` squeezes trailing 1s of 4-D source shapes) and `06cb56e` (`ngram.cpp` accepts a PLE table stored 4-D `[128, N, 1, 1]`).
- Engine: `engines\gsq-v8-kq-73d9031\strata.exe` (Windows, ROCm 10.2, gfx1100, `strata 0.1.49.1`). Built with `gsq-v8\build.cmd` as in section 3, 0 errors.
- New model **Qwen4-35B-A3B-Agentic387-UD-Q5_K_XL**: single 41.8 GB GGUF; experts Q5_K/Q6_K (supported natively by upstream, no new kernel needed). Prepared files:
  - `trunk40.gguf` (40 layers, shapes squeezed) by `tools/qwen4_split_gguf.py`
  - pack `F:\Strata-data\packs\pack-UD-Q5_K_XL-Agentic387` by `tools/iq_pack.py --compat-bf16`
  - PLE table read straight from the original GGUF (`--ple-gguf`), thanks to the `06cb56e` shape fix
  - own MTP draft layer (blk.40, Q6_K) converted to Q8_0 runtime `F:\Strata-data\mtp\qwen4-rt-agentic387` by `_tools\qwen4_mtp_rt_kq.py` (dequantize + Q8_0 for non-Q8 source; layout identical to `mtp_qwen4_rt.py`: dense.bin 1,148,401,664 B / 28 tensors, experts.bin 855,638,016 B)
- Configs (128K and 256K tiers, V8 30-key env, `--expert-cache 0 --mmap-experts`, spec 6, MTP, no `--kv-grow`): `configs\strata-gsq-kq73-{agentic387,iq3xxs,ud-q4-k-xl}-{128k,256k}.json`; launchers `run\gsq-v8-kq-73d9031\run-GSQ-KQ73-*.bat`.
- Smoke tests on the new engine (all three READY and answering): Agentic387 33 tokens valid Python; GSQ-RCO-IQ3_XXS 22 tokens at 310.1 tok/s decode (43-token prompt, drafts 19/20); UD-Q4_K_XL 69 tokens valid Python. Cold first-request numbers include warm-up.

## 11. 2026-12-27 update: upstream 029cfa4 merged (304 commits) and the Windows build

- Upstream range `73d9031..029cfa4` (304 commits) merged as `4022f01`; Windows adaptation is commit `39dd31f`.
- Two conflicts only: `serve/server.py` (kept the V8 startup-VRAM retry next to the upstream `_selftest`, `py_compile` passes) and `src/kernels/cuda/iq_kernels.cu` (`Fmt<42>` takes the upstream `auto dot`; our `Fmt<10>/Fmt<11>` follow). Upstream's `STRATA_GU/D_FMTS` still lack 10/11, so Q2_K/Q3_K remain this branch's only.
- Windows fixes (`39dd31f`): `std::memcpy` in a `__device__` function in `kq_wmma.cuh` -> `__builtin_memcpy`; own-dispatch guards in `verify.cpp` gain `!defined(_WIN32)` (Windows calls `own_dispatch_marks(false)`), and an enum member colliding with `winnt.h`'s `OUT` macro is renamed `kOut`; `generate.cpp`'s new `setenv` uses our `strata_setenv`; two `peer_wire_ready` calls in `vmm.cpp` are `#if !defined(_WIN32)` (no `launch_list.cpp` there); `CMakeLists.txt` builds `mtp_batch.cpp/cu` on every platform (own-dispatch uses trimmed inside), keeps `launch_list.cpp`/`--wrap` Linux-only, and splits the HSA own-dispatch probe/mark from the pure-HIP `gdn_lazy.cuh` guards in `verify_kernels.cu`.
- Still Linux-only upstream (not ported, and why): `own_dispatch.hpp`/`launch_list.hpp`/`own_dispatch_mark.hpp` dispatch AQL packets through ROCr (HSA), a Linux interface; the TP-pair verifier is inline by default on Windows since `ab2a808` (issue #25) - `STRATA_VERIFY_ASYNC_LAUNCH=1` forces the thread; issue #44 (`sys/mman.h` in `q8_gpu_order.cpp`) does not apply here, this branch has used a Win32 file mapping for a while.
- New engine directory `engines\gsq-v8-kq-029cfa4` (`strata.exe` 65.00 MB, `strata 0.1.49.1`); configs `configs\strata-gsq-kq029-{iq3xxs,q3k,agentic387,ud-q4-k-xl}-{128k,256k}.json` (128K and 256K, the 30 V8 env keys, `--expert-cache 0 --mmap-experts`, spec 6 + MTP 1207, no `--kv-grow`); launchers `run\gsq-v8-kq-029cfa4\run-GSQ-KQ029-*.bat`. The `gsq-v8-kq-73d9031` engine and its configs stay for rollback.
- A/B on one RX 7900 XTX, same config and env, temperature 0, old `gsq-v8-kq-73d9031` vs new `gsq-v8-kq-029cfa4`:
  - GSQ-RCO-IQ3_XXS, 128K, short code: decode 418.4 / 354.3 / 288.2 -> **428.7 / 365.5 / 339.0** tok/s;
  - IQ3_XXS, 42,106-token Chinese prompt: prefill 6243.4 (TTFT 6.7 s) -> **6250.1**;
  - Q3_K, 42K prompt: prefill 5704.5 -> **5729.0**; short decode trades wins (113/200/169 vs 113/179/196);
  - `GPU_MAX_HW_QUEUES=8` on one card: 428.7 / 377.1 / 337.8, the same as the default -> not written into the configs.
- Conclusion: no regression; the new engine is slightly ahead. The Windows slowdown issue #37 did not reproduce in this old-vs-new comparison (this branch also carries the Win32 `mmap` replacement and the `pin_budget`/`arena_shm` equivalents).
- Smoke: Q3_K 128K ready in 16 s, correct `mul` code (38 tokens, 100.3 tok/s, drafts 30/34); Agentic387-UD-Q5_K_XL 128K ready in 18 s, correct `mul` code (43 tokens, 18 tok/s cold - its experts are 22.9 GB, only part resident).
- The Q3_K fused prefill still works on the new engine: on the same 42,106-token prompt `STRATA_PF_Q3K_PAIR=1` reads at **5417.3 tok/s** against **4437.5** with `=0` (+22%), and the log shows `strata: GSQ Q3_K FP16 pair active (11/11)`; with the switch off that line is absent and the generic path runs.

## 12. 2026-12-27: upstream f76a0980 (v2.0.0) on Windows

- Upstream `029cfa4..f76a0980`: 28 first-parent commits (the 5033 commits of the range are the PR #9 history); real code delta is 9 source files, +842 lines. Merged as `4aeee6f0`.
- Two conflicts: `src/kernels/cpu/q8_gpu_order.cpp` keeps this branch's Win32 `MapViewOfFile` table mapping (upstream's #44 fix is a "not on Windows" stub); `src/program/generate.cpp` takes upstream's new default `STRATA_GR_HALF=1` for one user too, through our `strata_setenv` wrapper.
- What came in, and what it means here:
  - `46246a13` + `028afa29` (IQ3-Iter 3/4): persistent single-launch `q4f_iq_kernel` for IQ3/IQ2/IQ1_M/IQ4_XS-down experts, adaptive RG (2 for T 1..7, 4 for T 8), `STRATA_Q4F_IQ3=1` by default. Windows path compiles unchanged.
  - `c4a587a2`: the IQ3/IQ2 expert kernel gives the same sums at every column count; one user reads the mixer as two half grids by default (`STRATA_GR_HALF`).
  - `52c851e1` (#44): the Q8 CPU rows no longer need POSIX headers; our Win32 mapping supersedes it.
  - `e2edf815` pipelined HIP expert-profile load, `4858d5c5` peer access before model allocations, `bbdaae16`/`6bbdd5e6` (engine gone in 20 s after a card hang, SDMA give-up after 5 s), `d07e6c92`/`8763d237` one-card `--batch` slot fixes, `c34fed1b` batched profile fill, `6d473f91` web page.
  - Still Linux-only: `own_dispatch*`/`launch_list` (ROCr AQL), `kfdq` queue parking (KFD ioctls), mlock2/NUMA guards.
- Engine: `engines\gsq-v8-kq-f76a0980` (`strata.exe` 68,672,000 B, `strata 0.1.49.1`, build 0 errors). Configs `configs\strata-gsq-kq-f76-{iq3xxs,q3k,agentic387,ud-q4-k-xl}-{128k,256k}.json`; launchers `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-*.bat`.
- A/B, one RX 7900 XTX, same config/env, temperature 0, two rounds each, old `gsq-v8-kq-029cfa4` vs new `gsq-v8-kq-f76a0980`:
  - IQ3_XXS 128K short code, three requests (192 tokens each): new 474.0 / 323.4 / 402.8 and 470.2 / 320.2 / 400.1 against old 441.1 / 392.1 / 349.0 and 445.2 / 388.8 / 348.3 -> aggregate 400.1 / 396.8 vs 394.1 / 394.1 (+1 %);
  - IQ3_XXS 42,106-token prompt: prefill 6379.5 vs 6404.2 (level), TTFT 6.6 s;
  - Q3_K: short code 275.3 / 269.7 vs 264.7 / 274.1, 42K prefill 6379/6404 (level); `GSQ Q3_K FP16 pair active (11/11)` still logs;
  - ablation on the new engine, `STRATA_Q4F_IQ3=0`: 449.4 / 401.6 / 353.7 (aggregate 401.6) against the default 400.1 -> the new single-launch kernel changes nothing measurable on this pack.
- Honest reading: per-prompt decode moves +-20 % with draft acceptance, so only the aggregate is meaningful; the new engine is level with 029cfa4, not faster. No regression; issue #37's Windows slowdown still does not reproduce.
- Also measured: nothing else. `--kv-grow` stays off (crashes at load in this merged build).

## 13. 2026-12-27: long-context fill sweep (100K / 200K prompts, 256K / 512K tiers)

Engine `gsq-v8-kq-f76a0980` (upstream f76a0980). Temperature 0; the prompt reads **103,061** tokens (100K) and **206,043** (200K); each row generates 128 tokens. Prefill is the full-read pass; the Python row is that request, the text row reuses the prefix (a 3K-11K tail is re-read, the decode itself is clean). 512K rows were run after two discarded warm passes (the first sweep had a cold cache: hit rates 62-86 %).

| model | tier | fill | prefill | decode Python | decode text | cache hit py/text |
|---|---|---:|---:|---:|---:|---|
| IQ3_XXS | 256K | 100K | 6453.6 | 206.6 | 175.7 | 99.1 / 98.2 % |
| IQ3_XXS | 256K | 200K | 6285.0 | 220.1 | 156.8 | 99.7 / 99.5 % |
| IQ3_XXS | 512K | 100K | 5827.3 | 71.4 | 65.4 | 87.5 / 89.0 % |
| IQ3_XXS | 512K | 200K | 5689.1 | 130.1 | 123.1 | 95.1 / 96.0 % |
| Q3_K | 256K | 100K | 5863.5 | 111.0 | 153.0 | 94.8 / 96.9 % |
| Q3_K | 256K | 200K | 5692.4 | 143.9 | 129.4 | 98.2 / 98.2 % |
| Q3_K | 512K | 100K | 5065.5 | 60.3 | 67.8 | 85.9 / 81.2 % |
| Q3_K | 512K | 200K | 4941.0 | 100.7 | 90.7 | 88.9 / 95.3 % |
| UD-Q4_K_XL | 256K | 100K | 4322.6 | 36.4 | 41.0 | 74.3 / 82.2 % |
| UD-Q4_K_XL | 256K | 200K | 4271.6 | 81.8 | 79.2 | 88.2 / 90.3 % |
| UD-Q4_K_XL | 512K | 100K | 3443.7 | 26.6 | 26.9 | 61.6 / 70.1 % |
| UD-Q4_K_XL | 512K | 200K | 3431.8 | 48.7 | 41.2 | 75.9 / 77.8 % |
| Agentic387-UD-Q5_K_XL | 256K | 100K | 4004.5 | 34.1 | 42.4 | 74.7 / 77.1 % |
| Agentic387-UD-Q5_K_XL | 256K | 200K | 4008.3 | 75.4 | 67.5 | 87.5 / 87.3 % |
| Agentic387-UD-Q5_K_XL | 512K | 100K | 3233.3 | 25.9 | 32.4 | 67.3 / 67.0 % |
| Agentic387-UD-Q5_K_XL | 512K | 200K | 3215.7 | 40.6 | 37.2 | 76.2 / 70.4 % |

- **Prefill depends on the tier, not on the fill**: 100K -> 200K stays within +-3 % in every tier; 256K -> 512K costs 9.7 % (IQ3_XXS), 13.6 % (Q3_K), 20.3 % (UD-Q4_K_XL), 19.2 % (Agentic387).
- **Decode follows the expert-cache hit rate, not the context length**: at the 256K tier the 200K rows are often faster than the 100K ones (UD-Q4_K_XL 36 -> 82, Agentic387 34 -> 75) because the hit rate rises from 74 % to 88 %.
- **The 512K tier halves decode for the small packs**: IQ3_XXS 207 -> 71 (100K) and 220 -> 130 (200K); Q3_K 111 -> 60 and 144 -> 101. The fixed K/V reserved for 512K squeezes the expert slots (hit 99 % -> 86-88 %); `--kv-grow` still crashes in this merged build.
- **Python code decodes faster than prose on IQ3_XXS** (206 vs 176), the drafts accept better; Q3_K and the big packs are level within their +-20 % acceptance noise.
- **Use the 256K tier for conversations up to 200K**; take 512K only when the context must exceed 256K.

Raw output: `logs\_fill_sweep2.txt`, `logs\_fill_sweep_512k_warm.txt`. The 512K tier configs and launchers (`configs\strata-gsq-kq-f76-*-512k.json`, `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-*-512K.bat`) were added with this sweep (V8 512K params: workers 3, short-read 64, conversation cache 8192 MiB).

## 14. UD-Q4_K_M: MTP vs DFlash2 at spec 2/4, against the v2.0.0 numbers (2026-12-27)

Model files made on this machine: `trunk40.gguf` split from shard 1 with `tools/qwen4_split_gguf.py`; pack `F:\Strata-data\packs\pack-UD-Q4_K_M` with `tools/iq_pack.py --compat-bf16` (experts 20.15 GB: Q4_K/Q5_K x24, Q5_K/Q6_K x8, IQ3_XXS/Q5_K x8). The PLE table is the shared 8-bit one (`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`, `--ple-gguf`); MTP runtime `qwen4-rt-20261208`; profile `expert-profile-40x256.bin`.

DFlash2 drafter: `_tools/dflash2_gguf_pack.py` turns `F:\AI\LLM\Qwen4-35B-A3B-UD-Q4_K_XL\dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (llama.cpp `dflash` layout) into a DF2P v1 pack (`F:\Strata-data\dflash2\qwen4-q4km-gguf\qwen4-35b-a3b-dflash2-q4km.pack`, 514 MB; matrices dequantized and re-encoded Q8_0, codebooks BF16, taps 19,23,27,31,35). The existing radixark q8_0 pack gives the same acceptance, so the conversion is sound.

How the server picks DFlash2: `app/strata_control/drafting.py` only lets Flash-Next-family models use DFlash2, and a hand-written `--draft dflash2` is rewritten back to MTP. A run config must say `"drafting": "dflash2"`, `"draft_model": "<pack>"` (or `"dflash2": {"pack","family":"qwen4","tap":"block-input"}`), `"draft_vocab": "...\draft_vocab_full.bin"` and `"user_args": ["--spec","N","--draft-conf","0.35"]`; the engine log then shows `strata dflash2: 106299-token draft head (220.6 MiB), drafter 762 MiB of VRAM`.

Protocol: upstream context-sweep inputs (frozen Qwen4-v2 `code` / `english`, 4096 and 16384 tokens, r0/r1/r2, median), `/v1/chat/completions` streamed, greedy, seed 42, thinking off, `--prompt-cache 0 --conversation-cache-mib 0`, 256 output tokens, engine f76a0980, 32K fixed window (no `--kv-grow`). Script `logs\_q4km_bench.py`, configs `configs\bench-q4km-*.json`, raw JSON `logs\_q4km_*.json`.

| variant | expert slots | 4K prefill | 4K decode code/english | 16K prefill | 16K decode code/english | draft accept |
|---|---:|---:|---:|---:|---:|---:|
| MTP spec 2 | 7,093 | 5,456 | 130.4 / 137.2 | 6,296 | 144.7 / 144.0 | 87/80 % |
| MTP spec 4 | 7,081 | 5,239 | 166.8 / 152.2 | 6,389 | 182.1 / 161.7 | 79/66 % |
| MTP spec 4, prefill 8192 | 6,609 | 4,795 | 153.1 / 143.7 | **6,792** | 168.8 / 155.5 | 76/63 % |
| MTP spec 4, max residency (prefill 4096, reserve 1024, WDDM budget off) | 7,027 | 5,197 | 168.5 / 142.5 | 5,226 | **183.6** / 165.1 | 76/63 % |
| DFlash2 spec 2 | 7,255 | 4,916 | 79.9 / 76.6 | 6,484 | 85.3 / 89.9 | 14/16 % |
| DFlash2 spec 4 | 7,253 | 5,565 | 76.6 / 85.1 | 6,494 | 86.3 / 88.3 | 8/14 % |
| DFlash2 spec 8 | 7,253 | 5,639 | 78.1 / 81.8 | 6,468 | 85.3 / 89.2 | 31/9 % |
| DFlash2 spec 8, max residency | 7,926 | 6,534 | 83.7 / 86.4 | 6,500 | 90.4 / 91.1 | 9/8 % |
| DFlash2 spec 8, `--expert-cache 10240` forced | 10,240 | 879 | 51.8 / 51.9 | 872 | 52.2 / 51.7 | 8/12 % |

Upstream v2.0.0, 1 GPU UD-Q4_K_M (DFlash2 spec 8, conf 0.35, `--prefill 8192 --max-context 1048576 --kv-grow`): prefill 16K **7,149**; decode code 4K **349**, English 4K **243**.

- **Prefill is reproduced**: 6,792 tok/s at 16K = 95 % of 7,149 (prefill 8192 chunk). A 4096-token chunk is slower (4.6-4.8k) and a 1024-token chunk collapses to 1.8k.
- **Decode reaches about half**: best is MTP spec 4, code 182-184 / English 162-165 (52 % / 67 % of upstream). Under Windows WDDM the 24 GB card holds only about 7,000-7,900 of 10,240 experts (hit rate 97 %, about 10 CPU misses per token); forcing all 10,240 slots fits but leaves no room for the prompt path (prefill 875, decode 52). Upstream keeps all experts resident at short prompts on Linux with `--kv-grow`.
- **DFlash2 is slower than MTP on this build**: acceptance 8-31 % against 66-87 % for MTP; decode 77-91. The radixark q8_0 pack behaves the same.
- Practical choice for UD-Q4_K_M on Windows: **MTP spec 4**, prefill 6144 (balanced) or 8192 (faster prefill). Configs `configs\strata-gsq-kq-f76-ud-q4-k-m-{128k,256k}.json`, launchers `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-UD-Q4_K_M-{128K,256K}.bat`.

## 15. `--kv-grow` on Windows: why it cannot run (guard added 2026-12-27)

Short answer: the Windows HIP runtime has no usable virtual memory management. The elastic K/V needs
`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess`; `amdhip64_7.dll` raises `0xC0000005`
(access violation) on the first call, with no error code, so the engine cannot fall back.

Three layers, in the order they were found:

1. `STRATA_KV_GROW=0` sits in the V8 env block, and an env value wins over the command line: `--kv-grow` was
   silently ignored (the engine printed nothing).
2. Our configs pass `--expert-cache 0` (all experts resident, no VMM expert cache), and kv-grow's condition list
   requires `expert_cache != 0`.
3. With both lifted, the load crashes: `0xC0000005`, stack inside `amdhip64_7.dll` (the HIP VMM path), 11 log lines.

Confirmed by A/B: the same config with `STRATA_HIP_VMM=0` starts and prints `--kv-grow is off (...)`, so the crash
is the VMM path, not the flag combination.

Root cause in code: `src/core/vmm.cpp` `api()` decides availability from
`hipDeviceAttributeVirtualMemoryManagementSupported` alone. ROCm 10.2 on Windows reports that attribute as
supported, so the engine proceeds into the VMM calls and faults; the Linux (KFD) path is fine.

Upstream and V8: `docs/DETAILS.md` only says "--kv-grow requires virtual memory management, `STRATA_HIP_VMM=0`
turns it off" - nothing Windows-specific. The upstream kv-grow issues (#35, #36 SIGSEGV parking; #48
`hipMemCreate` out of memory) are all Linux gfx1100. The V8 repo only carries `"STRATA_KV_GROW": "0"` in
`config.template.json`; it has no Windows workaround.

Fix in this branch: `src/core/vmm.cpp` refuses VMM on `_WIN32` unless `STRATA_HIP_VMM=1` forces an attempt, and
`src/program/generate.cpp` names the Windows reason in the "off" line. Rebuilt and verified: `--kv-grow` with
`--expert-cache auto` and no `STRATA_KV_GROW` env prints
`--kv-grow is off (...; Windows: the HIP runtime has no usable virtual memory, the K/V is fixed - set the window
with --max-context)` and starts normally (exit 0). The previous exe is kept as
`engines\gsq-v8-kq-f76a0980\strata.exe.pre-kvgrow.bak`.

What to do on Windows: keep the fixed-window tiers (128K / 256K / 512K configs) and `--expert-cache 0` for short
contexts; if a future ROCm for Windows supports VMM, set `STRATA_HIP_VMM=1` and try `--kv-grow` again.

## 16. UD-Q4_K_M DFlash2 re-measured (2026-12-27, fixed engine)

**The DFlash2 rows of the previous section were invalid**: the server's `strata_control/drafting.py` rewrites `--draft dflash2` back to MTP for
any model that is not Flash-Next, so those rows were MTP at spec 2/4/8 (hence the 8-31 % acceptance). A config that really starts DFlash2 needs:

```json
"drafting": "dflash2",
"draft_model": "<pack>",
"dflash2": {"pack": "<pack>", "family": "qwen4", "tap": "block-input"},
"user_args": ["--spec", "8", "--draft-conf", "0.35", "--draft-tap", "block-input"]
```
plus `--mtp-draft-vocab F:\Strata-data\dflash2\draft_vocab_full.bin` in `args` - without it the server takes the CJK subset (106,298 ids)
and the draft head holds only 106,299 tokens (131,072 with the full file, the engine's cap). The log must show
`strata serve: DFlash2 drafter on (...)` and `strata dflash2: ... drafter ... MiB of VRAM`.

**Results** (frozen Qwen4-v2 prompts, 256 tokens, greedy, median of 3; pack = `qwen4-radixark\qwen4-35b-a3b-dflash2-q8_0.pack`):

| variant | 4K decode code / English | 16K decode code / English | draft acceptance |
|---|---:|---:|---:|
| DFlash2 spec 2 | 128 / 139 | 143 / 149 | 74 / 77 % |
| DFlash2 spec 4 | 169 / 180 | 188 / 201 | 75 / 76 % |
| DFlash2 spec 6 | 178 / 198 | 192 / 208 | 72 / 70 % |
| **DFlash2 spec 8** | 170 / 196 | **212 / 236** | 66 / 69 % |
| MTP spec 4 (same session) | 148 / 162 | 164 / 170 | 75 / 70 % |

- DFlash2 at spec 6/8 beats MTP spec 4 by 15-38 %, most at 16K; the shipped configs now use DFlash2 spec 8.
- Upstream v2.0.0 claims 4K decode 349 code / 243 English: this machine reaches **49 % / 81 %** at spec 8, and close at 16K (212 / 236).

**The Q4-spec dflash pack is not usable**: packing `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` with `_tools\dflash2_gguf_pack.py` gives a pack whose
index is identical to the q8_0 one (81 tensors, same shapes and dtypes) yet acceptance is only **20-39 %** and decode about 90. The loss is in
the drafter's own Q4_K/Q6_K weights, not the layout; use the q8_0 pack, or re-pack from the official safetensors with `tools/dflash2_pack.py`.

**Prefill**: 2.8-3.3k tok/s at 16K in this session with both exes (the 12-27 morning run measured 6.4-6.8k), because the expert cache held
more slots then (7,094 vs 6,186-6,481). On this 24 GB card 16K prefill is very sensitive to the resident slot count - quote the slot count with it.

## 17. Q4 dflash pack fix, fixed 348K/512K windows, kv-grow verdict (2026-12-27)

**Converter bug**: `_tools/dflash2_gguf_pack.py` wrote `taps` as a Python list (`[19,_23,_27,_31,_35]`); the engine parses the
value as comma-separated layer numbers, the drafter read the wrong taps and acceptance fell from 74 % to 20-39 %. With the list
fixed (`19,23,27,31,35`), a pack rebuilt from `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (539 MB) matches the radixark q8_0 pack within
7 % per tensor (normal Q4_K loss) and acceptance is back to **72-79 %**.

**Q4-pack spec sweep** (frozen Qwen4-v2 prompts, 256 tokens, greedy, 3 trials):

| spec | 4K decode code / English | 16K decode code / English | acceptance |
|---|---:|---:|---:|
| 2 | 121-135 / 118-143 | 132-143 / 143-147 | 73-77 % |
| **7** | **179-191 / 176-209** | **192-209 / 221-231** | 72-79 % |
| 8 | 166-197 / 171-203 | 200-204 / 214-241 | 66-77 % |

Spec 7 is the pick and is what the shipped configs use.

**kv-grow stays unusable on Windows**: `--expert-cache auto --kv-grow --vram-reserve-mib 800 --yarn-orig-ctx 1048576` with
`STRATA_HIP_VMM=1` still ends in `0xC0000005` inside `amdhip64_7.dll` within 5 s at a 512K window (ROCm 10.2 for Windows has no
`hipMemCreate/hipMemMap`). Nothing in either repository offers a Windows path around it; the guard stays on.

**300K fill on fixed windows** (DFlash2 spec 7, `--expert-cache auto --mmap-experts`, prefill 6144, 256 output tokens):

| window | expert slots | prompt | prefill | TTFT | decode code | decode Chinese |
|---|---:|---|---:|---:|---:|---:|
| 348K (356,352) | 5,929 | code 294,556 tok | 4,861.9 | 60.6 s | 57.4 (144/225) | — |
| 348K | 5,929 | Chinese 300,790 tok | 4,830.9 | 62.3 s | — | 90.8 (159/245) |
| 512K (524,288) | 4,862 | code 294,556 tok | 4,048.3 | 72.8 s | 46.6 (129/218) | — |
| 512K | 4,862 | Chinese 300,790 tok | 4,117.2 | 73.1 s | — | 65.4 (151/253) |

- The 512K window gives up 1,067 expert slots to the larger K/V: prefill -17 %, decode -18 % against 348K.
- At 300K fill Chinese decodes faster than code (higher draft acceptance), the reverse of short contexts.
- Configs `configs\strata-gsq-kq-f76-ud-q4-k-m-{348k,512k}.json`, launchers `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-UD-Q4_K_M-{348K,512K}.bat`.
- The old 0.1.76 backups of 300K/512K used `--kv-grow`; on this machine that path needs a VMM the ROCm 10.2 runtime lacks, so fixed windows are the only option.
