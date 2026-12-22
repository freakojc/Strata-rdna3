# GSQ-RCO K-quant(Q2_K / Q3_K)在 RDNA3 分支上的实现、配置与实测

分支 `Strata-rdna3-gsq` 是 V8 工作树与上游 `nicejunjie/Strata-rdna3` 合并后,再加上本文
描述的 K-quant 改动的结果。引擎 `strata 0.1.49.1`,验证环境为 **Windows 11 + RX 7900 XTX
24GB(gfx1100)+ ROCm 10.2**,CPU 9700X、32 GB 内存。

目标:让 ISTA-DASLab 的 `GSQ-RCO-Q3_K`(专家为 `Q3_K` + `Q2_K` + `Q2_0`)和 GSQ
`IQ3_XXS` 跑在同一个引擎上,而且预填充走融合内核,不退回通用(慢)路径。

## 1. 提交

| 提交 | 内容 |
|---|---|
| `3dc4a86` | V8(`77764f1`)+ 上游 `nicejunjie/Strata-rdna3` `b69cf81` 合并;修 Windows dflash2 编译 |
| `cd016ab` | `iq_kernels.cu`:Q2_K / Q3_K 专家格式(点积、`Fmt`、`Split`、格式表、行字节) |
| `dd2fea0` | `moe_fused_iq.cu`:Q2_K / Q3_K 接入 gfx11 **FP16 pair** 预填充内核,开关 `STRATA_PF_Q3K_PAIR=1` |
| *(本提交)* | 删除不生效的 Q3_K **int8** 分派(HIP 上从没进过该路径)+ 本文档 |

`cd016ab` 解决“能不能加载”,`dd2fea0` 解决“预填充快不快”。

## 2. 代码改动

### 2.1 专家格式(`src/kernels/cuda/iq_kernels.cu`)

从上游 Strata v0.2.32(`engine/src/kernels/cuda/iq_kernels.cu`)移植:

- `vec_dot_q2_K_q8_1`、`q3_k_scale_at`、`vec_dot_q3_K_q8_1`;
- `Fmt<10>`、`Fmt<11>`(qk 256,8 次 32 值调用);
- `Split<10>`、`Split<11>`;
- `STRATA_GU_FMTS`、`STRATA_D_FMTS`、`STRATA_MMVQ_FMTS` 加 `X(10) X(11)`;
- `is_iq(10)`、`iq_row_bytes` 的 case 10 / 11。

`native_expert_supported()` 随之放行,加载器无需其它改动。

### 2.2 融合预填充(`src/prefill/moe_fused_iq.cu`)

gfx11 上 GSQ/IQ3_XXS 真正快的是 **FP16 pair 内核**(`native_h11p_kernel`,
`STRATA_PF_F16=2` + `STRATA_PF_F16_PAIRS=3`),不是 int8 的 `native_w11_kernel`。
K-quant 就加在这条路径上:

- `load_unit<Q2_K>`:整块 84 B(`scales[16]`、`qs[64]`、`d`、`dmin`),子块号放 `w[21]`;
- `load_unit<Q3_K>`:整块 110 B(`hmask[32]`、`qs[64]`、`scales[12]`、`d`),子块号放 `w[27]>>24`;
- `convert<Q2_K>`:每 16 值一组 4-bit scale/min,`w = d·sc·q − dmin·min`;
- `convert<Q3_K>`:6-bit 有符号 scale(中心 32)、hmask 位为 0 时 −4,4 个 code 打包进 32 位;
- `kq_sb`、`has_min`、`per16`、`block_bytes`、`raw_words` 扩展;
- `q3k_on()`(`STRATA_PF_Q3K_PAIR=1`,默认关)与 `q3k_pair_shape()`:
  放行 `d ∈ {Q3_K, Q2_K}`、`gu ∈ {Q3_K, Q2_K, Q2_0}`(覆盖包里 40 层中的 37 层);
- `experts_native_f16()` 的 gate/up、down 分派。

上一版加在 `native_w11_kernel` 的 int8 分派(HIP 上 `fused::available()` 不会选那条路)
已删除 `experts_native` 里的 launch 分支(`case T_Q3_K` 和 down 分支)。
但 `gu_covered` / `d_covered`、`kq_pair_shape` 里的能力声明**保留**:预填充规划器靠它们
决定走融合路径,真正执行的是 FP16 pair(`q3k_pair_shape`)。实测把这三处也删掉后,规划器
会退回通用路径(预填充 4.3k,而不是 5.8k),所以它们不是死代码。

## 3. 构建

依赖:Git、Python 3.12、VS 2022 C++ Build Tools、ROCm 10.2 SDK(`rocm[devel]`)、gfx1100;
llama.cpp `3cf03257`、rocWMMA `1ab208f4` 由 `gsq-v8/fetch-deps.ps1` 拉取,或把
`STRATA_DEPS` 指向本地 `local-deps`。

```powershell
$env:HIP_PATH = '<rocm-sdk-devel>'        # 例如 D:/rocm/.../_rocm_sdk_devel
$env:VST = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
$env:STRATA_DEPS = '<repo>\local-deps'    # 跑过 fetch-deps.ps1 可省略
cd <repo>
.\gsq-v8\build.cmd
# build-win\strata.exe, build-vision\bin\strata-vision.exe
```

产物:`strata 0.1.49.1`,exe ≈ 63 MB。图片需要能打开 Qwen4 GGUF 的 vision reader;
官方 0.1.76 的 `strata-vision.exe` 可用(V8 自带的 mtmd reader 不认
`tokenizer.ggml.pre = qwen4`)。

## 4. 模型文件

- `trunk40.gguf`:用上游 Qwen4 splitter 从 ISTA GGUF 切出(40 层,去掉 `blk.40` MTP 和 PLE);
- `pack/`:`python tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16`;
- PLE / n-gram 表:用 UD-Q4_K_XL 第二分片(`--ple-gguf`);
- MTP:`qwen4-rt-20261208` 运行时 + `draft-vocab-cjk.bin`(106298 个 id)。

Q3_K 包保留每层原始的 `gu_type` / `d_type`,打包器不改变类型。

## 5. 运行参数

三档(来自 `gsq-v8/launch.py`),公共项:`--vram-reserve-mib 1024`、`--prefill 6144`、
`--kv int8`、`--spec 6 --spec-min-p 0.5 --suffix-draft 5`、`--mtp-q4 proj`、
会话缓存 4 检查点 / 2 槽:

| 窗口 | pool-workers | short-read | conversation-cache-mib |
|---|--:|--:|--:|
| 128K(131072) | 5 | 64 | 4096 |
| 256K(262144) | 5 | 96 | 7168 |
| 512K(524288) | 3 | 64 | 8192 |

32 GB 机器用 `--expert-cache 0 --mmap-experts`(专家全驻显存,权重 mmap)。
本机 `--resident-experts` **更慢**(页面缓存压力),不采用。**不要开 `--kv-grow`**:
合并版加载时会崩(`0xC0000005`,栈在 `amdhip64_7.dll`),用固定 K/V。

完整 30 项 env(来自 `gsq-v8/config.template.json`):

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

Q3_K 再加 `"STRATA_PF_Q3K_PAIR": "1"`。不加也能跑,但预填充退回通用路径
(≈3.8k,而不是 ≈5.5k tok/s)。

## 6. 实测结果

40,542 token 中文提示词、`--greedy`、单卡:

| 模型 | 窗口 | 预填充 tok/s | 解码 tok/s |
|---|---|---:|---:|
| GSQ-RCO-Q3_K | 128K | 5,797 | 84–157(离散大) |
| GSQ-RCO-Q3_K | 256K | ≈4,000 | 133–157 |
| GSQ-RCO-IQ3_XXS | 128K | 6,362 | 237.6 |
| GSQ-RCO-IQ3_XXS | 256K | 6,230 | 157.5 |

短代码(无长上下文)、128K 档:

| 模型 | 解码 tok/s |
|---|---:|
| GSQ-RCO-IQ3_XXS | **356.5**(V8 作者标称 363.5) |
| GSQ-RCO-Q3_K | ≈85–150(通用解码内核) |

512K 档短代码掉到 ≈70 tok/s(专家命中 84%),只保留给长上下文,不建议做默认。

K-quant 改动前 Q3_K 预填充 3,809,FP16 pair 路径生效后 5,797(+52%)。
开关开/关在 `temperature 0` 下输出逐字相同(冒烟,不是完整数值验收)。

## 7. 已知限制

- `11/42`(Q2_0 down)和 `13/10` 层仍走通用路径;Q3_K 预填充比 IQ3_XXS 慢约 11%,
  解码差距更大(还没有 K-quant 解码内核);
- `--kv-grow` 会崩;32 GB 上 `--resident-experts` 更慢;
- 只抽查了 256K 以上窗口,没有跑 `native_expert_parity` 的逐张量对比,
  证据是“同文本 + 实测速度”;
- 512K 档不适合短提示。

## 8. 复现

```powershell
# 40K prefill,Q3_K
python tools/bench-longctx.py configs/<q3k-128k>.json --pad-chars 66000 --max-tokens 32 --port 1180
# 短代码解码(3 次请求:8 / 192 / 192 token)
python tools/shortbench.py configs/<q3k-128k>.json 1181
```

配置就是普通 server JSON:`exe`、`args`、`env`、`tokenizer`、`lib_dirs`(引擎的
`rocm/bin`)。测试只需要 `/v1/chat/completions`,`timings.prompt_per_second` 和
`timings.predicted_per_second` 即上表数字。

## 9. 文件对照

| 路径 | 作用 |
|---|---|
| `src/kernels/cuda/iq_kernels.cu` | Q2_K / Q3_K 格式实例 |
| `src/prefill/moe_fused_iq.cu` | Q2_K / Q3_K 的 FP16 pair 预填充 |
| `gsq-v8/config.template.json` | 参考参数 |
| `gsq-v8/launch.py` | 三档参数表 |
| `docs/README-GSQ-V8-KQUANT.md` | 英文版 |
| `docs/README-GSQ-V8-KQUANT.zh-CN.md` | 本文件 |

## 10. 2026-12-23 更新：合并上游 73d9031（算子 + 解码优化）并支持 Agentic387-UD-Q5_K_XL

- 将 `nicejunjie/Strata-rdna3` main `73d9031`（`b69cf81` 之后 90 个提交）合入 `Strata-rdna3-gsq`：合并提交 `37b778c`。带来 Q8-layout MMQ 回滚展开点积、UD-IQ3_XXS / UD-IQ4_XS 的 FP16 融合专家对、q4f 路径的 Q4_K down、RDNA MMVQ 8 列展开、MTP 草稿步裁剪、硬件队列修复以及单文件 PLE 形状容错。
- Windows 编译修复：`7ca19b0`（Windows 无 `hsa/amd_hsa_queue.h`：流探测打印加平台保护、可移植 100 µs 睡眠；`pool.cpp` 避开 min/max 宏；`q8_gpu_order.cpp` Win32 文件映射移植；`generate.cpp` 用 `_putenv_s` / `GetModuleFileNameA` / LOCALAPPDATA；`qwen4_split_gguf.py` 对 4 维源张量挤掉尾部 1）与 `06cb56e`（`ngram.cpp` 接受 `[128, N, 1, 1]` 形式的 PLE 表）。
- 新引擎：`engines\gsq-v8-kq-73d9031\strata.exe`（Windows + ROCm 10.2 + gfx1100，`strata 0.1.49.1`），用 `gsq-v8\build.cmd` 按第 3 节构建，0 error。
- 新模型 **Qwen4-35B-A3B-Agentic387-UD-Q5_K_XL**：单个 41.8 GB GGUF，专家为 Q5_K/Q6_K（上游内核原生支持，无需新内核）。已准备：
  - `trunk40.gguf`（40 层，形状已挤压）由 `tools/qwen4_split_gguf.py` 生成；
  - pack `F:\Strata-data\packs\pack-UD-Q5_K_XL-Agentic387` 由 `tools/iq_pack.py --compat-bf16` 生成；
  - PLE 表直接从原始 GGUF 读取（`--ple-gguf`），依赖 `06cb56e` 的形状修复；
  - 自带 MTP 草稿层（blk.40，Q6_K）转成 Q8_0 运行时 `F:\Strata-data\mtp\qwen4-rt-agentic387`，工具 `_tools\qwen4_mtp_rt_kq.py`（非 Q8 源反量化后重新量化为 Q8_0，布局与 `mtp_qwen4_rt.py` 完全相同：dense.bin 1,148,401,664 B / 28 张量，experts.bin 855,638,016 B）。
- 新配置（128K、256K 两档，V8 30 项 env、`--expert-cache 0 --mmap-experts`、spec 6、MTP、不含 `--kv-grow`）：`configs\strata-gsq-kq73-{agentic387,iq3xxs,ud-q4-k-xl}-{128k,256k}.json`；启动器 `run\gsq-v8-kq-73d9031\run-GSQ-KQ73-*.bat`。
- 新引擎冒烟（三个模型均 READY 并正常回答）：Agentic387 33 token 有效 Python；GSQ-RCO-IQ3_XXS 22 token、短提示解码 310.1 tok/s（drafts 19/20）；UD-Q4_K_XL 69 token 有效 Python。均为首次冷启动请求，含预热时间。
