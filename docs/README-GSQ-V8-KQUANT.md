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
