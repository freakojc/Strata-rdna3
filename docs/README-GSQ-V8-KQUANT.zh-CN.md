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

## 11. 2026-12-27 更新：合并上游 029cfa4（304 个提交）与 Windows 构建

- 上游区间：`73d9031..029cfa4`（304 个提交，约 75 个文件的重构与算子/解码优化），合并提交 `4022f01`；Windows 适配提交 `39dd31f`。
- 冲突仅两处：`serve/server.py`（保留 V8 的 startup-VRAM 预热重试 + 上游 `_selftest`/方法，`py_compile` 通过）、`src/kernels/cuda/iq_kernels.cu`（`Fmt<42>` 跟上游 `auto dot`，我们新增的 `Fmt<10>/Fmt<11>` 也用 `auto`）。上游 `STRATA_GU/D_FMTS` 仍不含 10/11——Q2_K/Q3_K 只在本分支。
- Windows 构建修复（提交 `39dd31f`）：
  1. `kq_wmma.cuh` 在 `__device__` 里的 `std::memcpy` → `__builtin_memcpy`；
  2. `verify.cpp` 两处 own-dispatch 守卫补 `!defined(_WIN32)`（Windows 走 `own_dispatch_marks(false)`），并把与 `winnt.h` 的 `OUT` 宏冲突的枚举成员改名为 `kOut`；
  3. `generate.cpp` 新增的 `setenv` → 我们的 `strata_setenv`（`_putenv_s` 包装）；
  4. `vmm.cpp` 两处 `peer_wire_ready`（Windows 无 `launch_list.cpp`）包 `#if !defined(_WIN32)`；
  5. `CMakeLists.txt`：`launch_list.cpp` 与 `--wrap` 仍仅非 Windows，`mtp_batch.cpp/cu` 在所有平台编译（内部 own-dispatch 用法按平台裁剪）；`verify_kernels.cu` 把 HSA 的 own-dispatch probe/mark 与纯 HIP 的 `gdn_lazy.cuh` 拆成两个守卫。
- 上游对 Windows 仍保留的排除（不移植，原因）：`own_dispatch.hpp`/`launch_list.hpp`/`own_dispatch_mark.hpp` 依赖 ROCr AQL 直发（HSA，Linux 专属）；TP 双卡 verify 自 `ab2a808` 起在 Windows 默认 inline（issue #25），单卡保留 launcher 线程；`STRATA_VERIFY_ASYNC_LAUNCH=1` 可强制线程。issue #44（`q8_gpu_order.cpp` 的 `sys/mman.h`）在本分支早已用 Win32 文件映射实现，不受影响。
- 新引擎目录 `engines\gsq-v8-kq-029cfa4`（`strata.exe` 65.00 MB，`strata 0.1.49.1`）；配置 `configs\strata-gsq-kq029-{iq3xxs,q3k,agentic387,ud-q4-k-xl}-{128k,256k}.json`（8 份，128K/256K 两档，V8 30 项 env，`--expert-cache 0 --mmap-experts`，spec 6 + MTP 1207，不含 `--kv-grow`）；启动器 `run\gsq-v8-kq-029cfa4\run-GSQ-KQ029-*.bat`（8 个）。旧引擎 `gsq-v8-kq-73d9031` 与旧配置保留可回退。
- A/B（同一台 RX 7900 XTX，同配置同 env，temperature 0，旧=`gsq-v8-kq-73d9031`，新=`gsq-v8-kq-029cfa4`）：
  - GSQ-RCO-IQ3_XXS 128K 短代码 decode：旧 418.4 / 354.3 / 288.2 → 新 **428.7 / 365.5 / 339.0** tok/s；
  - IQ3_XXS 42,106-token 中文提示 prefill：旧 6243.4（TTFT 6.7 s）→ 新 **6250.1**；
  - Q3_K 42K prefill：旧 5704.5 → 新 **5729.0**；短代码 decode 两者互有胜负（113/200/169 vs 113/179/196）；
  - `GPU_MAX_HW_QUEUES=8`（单卡）428.7 / 377.1 / 337.8，与默认一致 → 不写进配置。
- 结论：新引擎无回退、略优于旧；issue #37 提到的 Windows decode 变慢在本机旧→新对照里没有复现（我们额外做了 issue #44 的 Win32 mmap 与 `pin_budget/arena_shm` 等价修复）。
- 冒烟：Q3_K 128K READY 16 s，正确输出 `mul` 代码（38 token、100.3 tok/s、drafts 30/34）；Agentic387-UD-Q5_K_XL 128K READY 18 s，正确输出 `mul` 代码（43 token，冷态 18 tok/s，该模型专家 22.9 GB 只有部分驻留）。
- Q3_K 融合 prefill 在新引擎上仍然生效：同一条 42,106-token 提示，`STRATA_PF_Q3K_PAIR=1` **5417.3 tok/s** vs `=0` **4437.5 tok/s**（+22%），日志出现 `strata: GSQ Q3_K FP16 pair active (11/11)`；关掉时该行不出现、走通用路径。

## 12. 2026-12-27：上游 f76a0980（v2.0.0）在 Windows 上的构建与调优

- 上游 `029cfa4..f76a0980` 共 28 个一级提交（区间内 5033 个提交来自 PR #9 的历史合并），真正的代码增量是 9 个源文件、+842 行，合并为 `4aeee6f0`。
- 两处冲突：`src/kernels/cpu/q8_gpu_order.cpp` 保留本分支的 Win32 `MapViewOfFile` 表映射（上游 #44 的修法在 Windows 上只是 “not on Windows” 占位）；`src/program/generate.cpp` 采用上游“单用户也开 `STRATA_GR_HALF=1`”的新默认，但走我们的 `strata_setenv` 包装。
- 本轮带进来的内容与对本机的意义：
  - `46246a13` + `028afa29`（IQ3-Iter 3/4）：IQ3/IQ2/IQ1_M/IQ4_XS-down 专家的持久单发射 `q4f_iq_kernel`，自适应 RG（T=1..7 用 2，T=8 用 4），默认 `STRATA_Q4F_IQ3=1`；Windows 无需改动即可编译。
  - `c4a587a2`：IQ3/IQ2 专家内核在任意列数下求和一致；单用户默认把 mixer 读成两个半网格（`STRATA_GR_HALF`）。
  - `52c851e1`（#44）：Q8 CPU 行不再需要 POSIX 头；我们的 Win32 映射比它更完整。
  - `e2edf815` 专家档案流水线加载、`4858d5c5` 分配前启用 peer access、`bbdaae16`/`6bbdd5e6`（卡挂起后 20 s 内退出、SDMA 5 s 放弃）、`d07e6c92`/`8763d237` 单卡 `--batch` 槽位修复、`c34fed1b` 批量档案填充、`6d473f91` 新版 Web 页面。
  - 仍为 Linux 专属：`own_dispatch*`/`launch_list`（ROCr AQL 直发）、`kfdq`（KFD ioctl）、mlock2/NUMA 守护。
- 新引擎：`engines\gsq-v8-kq-f76a0980`（`strata.exe` 68,672,000 B，`strata 0.1.49.1`，构建 0 error）。配置 `configs\strata-gsq-kq-f76-{iq3xxs,q3k,agentic387,ud-q4-k-xl}-{128k,256k}.json`（8 份，V8 30 项 env，`--expert-cache 0 --mmap-experts`，spec 6 + MTP 1207，不含 `--kv-grow`）；启动器 `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-*.bat`（8 个）。旧引擎 `gsq-v8-kq-029cfa4`、`73d9031` 及各自配置保留可回退。
- A/B（同一台 RX 7900 XTX，同配置同 env，temperature 0，各两轮；旧=`gsq-v8-kq-029cfa4`，新=`gsq-v8-kq-f76a0980`）：
  - IQ3_XXS 128K 短代码三条（各 192 token）：新 474.0 / 323.4 / 402.8、470.2 / 320.2 / 400.1；旧 441.1 / 392.1 / 349.0、445.2 / 388.8 / 348.3 → 聚合 400.1 / 396.8 对 394.1 / 394.1（约 +1 %）；
  - IQ3_XXS 42,106-token 提示：预填充 6379.5 对 6404.2（持平），TTFT 6.6 s；
  - Q3_K：短代码 275.3 / 269.7 对 264.7 / 274.1，42K 预填充持平；日志仍出现 `GSQ Q3_K FP16 pair active (11/11)`；
  - 新引擎消融，`STRATA_Q4F_IQ3=0`：449.4 / 401.6 / 353.7（聚合 401.6）对默认 400.1 → 新的单发射内核在本包上没有可测差异。
- 如实说明：单条请求的解码速度随草稿接受率上下浮动约 ±20 %，只有聚合值有意义；新引擎与 `029cfa4` 持平，并未更快。没有回退；issue #37 的 Windows 变慢在本机仍未复现。
- 其他：`--kv-grow` 继续禁用（该合并版本加载即崩）。

## 13. 2026-12-27：长上下文填充测试（100K / 200K 提示，256K / 512K 档）

引擎 `gsq-v8-kq-f76a0980`（上游 f76a0980）。temperature 0；实际提示为 **103,061** token（100K）和 **206,043**（200K），每条生成 128 token。prefill 取全量读入那一行；Python 行就是该请求，文本行复用前缀（尾部 3K–11K token 重读，解码本身干净）。512K 各行在两次丢弃的预热之后测量（首轮缓存偏冷，命中率 62–86%）。

| 模型 | 档位 | 填充 | prefill | 解码 Python | 解码 文本 | 命中率 py/文本 |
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

- **prefill 只跟档位有关，与填充长度无关**：同一档位 100K→200K 在 ±3% 内；256K→512K 分别下降 9.7%（IQ3_XXS）、13.6%（Q3_K）、20.3%（UD-Q4_K_XL）、19.2%（Agentic387）。
- **解码取决于专家缓存命中率，而非上下文长度**：256K 档下 200K 常比 100K 快（UD-Q4_K_XL 36→82、Agentic387 34→75），因为命中率从 74% 升到 88%。
- **512K 档让小包解码减半**：IQ3_XXS 207→71（100K）、220→130（200K）；Q3_K 111→60、144→101。固定按 512K 预留的 KV 挤压专家槽位（命中 99%→86–88%）；`--kv-grow` 在该合并版仍会崩。
- **IQ3_XXS 上 Python 代码解码快于文本**（206 对 176），草稿接受更好；Q3_K 与大模型两者在 ±20% 接受率噪声内相当。
- **200K 以内的对话用 256K 档**；只有上下文确实要超过 256K 时才用 512K 档。

原始输出：`logs\_fill_sweep2.txt`、`logs\_fill_sweep_512k_warm.txt`。512K 档配置与启动器随本次测试新增（`configs\strata-gsq-kq-f76-*-512k.json`、`run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-*-512K.bat`；V8 512K 参数：workers 3、short-read 64、conversation cache 8192 MiB）。

## 14. UD-Q4_K_M：MTP 与 DFlash2 在 spec 2/4 下对比 v2.0.0 标称（2026-12-27）

模型文件：用 `tools/qwen4_split_gguf.py` 从分片 1 拆出 `trunk40.gguf`；`tools/iq_pack.py --compat-bf16` 生成 `F:\Strata-data\packs\pack-UD-Q4_K_M`（专家 20.15 GB：Q4_K/Q5_K ×24、Q5_K/Q6_K ×8、IQ3_XXS/Q5_K ×8）。PLE 复用通用 8-bit 词表（`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`）；MTP 运行时 `qwen4-rt-20261208`；profile `expert-profile-40x256.bin`。

DFlash2 草稿：`_tools\dflash2_gguf_pack.py` 把 `F:\AI\LLM\Qwen4-35B-A3B-UD-Q4_K_XL\dflash-Qwen4-35B-A3B-Q4_K_M.gguf`（llama.cpp `dflash` 布局）转成 DF2P v1 pack（`F:\Strata-data\dflash2\qwen4-q4km-gguf\qwen4-35b-a3b-dflash2-q4km.pack`，514 MB；矩阵反量化后重编码 Q8_0、codebook 转 BF16、taps 19,23,27,31,35）。既有 radixark q8_0 pack 接受率相同，转换无误。

服务端选 DFlash2 的方式：`app\strata_control\drafting.py` 默认只让 Flash-Next 家族用 DFlash2，手写 `--draft dflash2` 会被改写回 MTP。配置必须写 `"drafting": "dflash2"`、`"draft_model": "<pack>"`（或 `"dflash2": {"pack","family":"qwen4","tap":"block-input"}`）、`"draft_vocab": "...\draft_vocab_full.bin"`、`"user_args": ["--spec","N","--draft-conf","0.35"]`，引擎日志出现 `strata dflash2: 106299-token draft head (220.6 MiB), drafter 762 MiB of VRAM` 才算生效。

协议：上游 context-sweep 冻结提示词（Qwen4-v2 `code`/`english`，4096 与 16384 token，r0/r1/r2 取中位），`/v1/chat/completions` 流式、greedy、seed 42、关闭思考、`--prompt-cache 0 --conversation-cache-mib 0`、输出 256 token；引擎 f76a0980；固定 32K 窗口（不用 `--kv-grow`）。脚本 `logs\_q4km_bench.py`，配置 `configs\bench-q4km-*.json`，原始结果 `logs\_q4km_*.json`。

| 变体 | 专家槽位 | 4K prefill | 4K 解码 code/english | 16K prefill | 16K 解码 code/english | 草稿接受 |
|---|---:|---:|---:|---:|---:|---:|
| MTP spec 2 | 7,093 | 5,456 | 130.4 / 137.2 | 6,296 | 144.7 / 144.0 | 87/80 % |
| MTP spec 4 | 7,081 | 5,239 | 166.8 / 152.2 | 6,389 | 182.1 / 161.7 | 79/66 % |
| MTP spec 4，prefill 8192 | 6,609 | 4,795 | 153.1 / 143.7 | **6,792** | 168.8 / 155.5 | 76/63 % |
| MTP spec 4，最大驻留（prefill 4096、reserve 1024、关 WDDM 预算） | 7,027 | 5,197 | 168.5 / 142.5 | 5,226 | **183.6** / 165.1 | 76/63 % |
| DFlash2 spec 2 | 7,255 | 4,916 | 79.9 / 76.6 | 6,484 | 85.3 / 89.9 | 14/16 % |
| DFlash2 spec 4 | 7,253 | 5,565 | 76.6 / 85.1 | 6,494 | 86.3 / 88.3 | 8/14 % |
| DFlash2 spec 8 | 7,253 | 5,639 | 78.1 / 81.8 | 6,468 | 85.3 / 89.2 | 31/9 % |
| DFlash2 spec 8，最大驻留 | 7,926 | 6,534 | 83.7 / 86.4 | 6,500 | 90.4 / 91.1 | 9/8 % |
| DFlash2 spec 8，`--expert-cache 10240` 强全驻留 | 10,240 | 879 | 51.8 / 51.9 | 872 | 52.2 / 51.7 | 8/12 % |

上游 v2.0.0 单卡 UD-Q4_K_M（DFlash2 spec 8、conf 0.35、`--prefill 8192 --max-context 1048576 --kv-grow`）：16K prefill **7,149**；4K 解码 code **349**、English **243**。

- **Prefill 复现到 95%**：16K 6,792 tok/s（prefill 块 8192）；4096 块只有 4.6–4.8k，1024 块崩到 1.8k。
- **Decode 只到约一半**：最好的是 MTP spec 4，code 182–184、English 162–165（上游的 52% / 67%）。原因是 Windows WDDM 下 24 GB 卡只能驻留约 7,000–7,900 / 10,240 个专家（命中率 97%，每 token 仍约 10 次 CPU miss）；强开 `--expert-cache 10240` 虽能全驻留，但没有空间留给 prompt 路径（prefill 875、decode 52）。上游在 Linux 用 `--kv-grow` 短提示时全部专家驻留。
- **DFlash2 在本引擎/Windows 上不如 MTP**：接受率 8–31%（MTP 66–87%），解码 77–91；换用原 radixark q8_0 pack 结果相同。
- Windows 上 UD-Q4_K_M 的实用选择：**MTP spec 4**，prefill 6144（均衡）或 8192（prefill 更快）。配置 `configs\strata-gsq-kq-f76-ud-q4-k-m-{128k,256k}.json`，启动器 `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-UD-Q4_K_M-{128K,256K}.bat`。

## 15. Windows 上 `--kv-grow` 为什么不能用（2026-12-27 已加护栏）

**结论**：不是参数写错，而是 Windows 的 HIP 运行时没有可用的虚拟内存管理。引擎的弹性 K/V 依赖
`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess`，`amdhip64_7.dll` 在第一次调用时直接
`0xC0000005`（访问冲突），不给返回码，引擎无法回退。

按发现顺序有三层：

1. V8 模板 env 里写着 `STRATA_KV_GROW=0`，环境变量优先于命令行，`--kv-grow` 被静默关闭（引擎不打印任何提示）。
2. 我们的配置全部是 `--expert-cache 0`（全驻留、无 VMM 专家缓存），而 kv-grow 的条件要求 `expert_cache != 0`。
3. 两项都放开后加载即崩：`0xC0000005`，栈在 `amdhip64_7.dll`（HIP VMM 路径），日志只有 11 行。

**对照验证**：同一配置加 `STRATA_HIP_VMM=0` 后正常启动并打印 `--kv-grow is off (...)`，说明崩溃来自 VMM 路径，不是参数组合。

**代码根因**：`src/core/vmm.cpp` 的 `api()` 只用 `hipDeviceAttributeVirtualMemoryManagementSupported` 判断可用性。
ROCm 10.2 在 Windows 上把该属性报成“支持”，引擎于是继续调用 VMM API 并崩溃；Linux（KFD）路径正常。

**两个仓库的现状**：上游 `docs/DETAILS.md` 只写“--kv-grow requires virtual memory management, `STRATA_HIP_VMM=0`
turns it off”，没有任何 Windows 说明；上游与 kv-grow 相关的 issue（#35、#36 SIGSEGV parking；#48 `hipMemCreate`
out of memory）全是 Linux gfx1100。V8 仓库只有 `config.template.json` 里的 `"STRATA_KV_GROW": "0"`，没有 Windows 解法。

**本分支修复**：`src/core/vmm.cpp` 在 `_WIN32` 下默认拒绝 VMM（仅 `STRATA_HIP_VMM=1` 显式强制才尝试）；
`src/program/generate.cpp` 的 "off" 提示补上 Windows 原因。重编后实测：`--kv-grow` + `--expert-cache auto` +
去掉 `STRATA_KV_GROW=0` → 打印
`--kv-grow is off (...; Windows: the HIP runtime has no usable virtual memory, the K/V is fixed - set the window with --max-context)`
并正常启动（exit 0），不再崩溃。旧 exe 备份为 `engines\gsq-v8-kq-f76a0980\strata.exe.pre-kvgrow.bak`。

**Windows 上的实际做法**：继续用固定窗口分档（128K / 256K / 512K 配置），短上下文用 `--expert-cache 0` 全驻留；
如果将来 ROCm for Windows 支持了 VMM，设 `STRATA_HIP_VMM=1` 再试 `--kv-grow`。

## 16. UD-Q4_K_M 的 DFlash2 重测（2026-12-27，修复版引擎）

**上一节的 DFlash2 行无效**：服务端 `strata_control/drafting.py` 对非 Flash-Next 模型会把 `--draft dflash2` 改回 MTP，
所以那几行其实是 MTP 在 spec 2/4/8 下的结果（接受率 8–31% 也正说明这一点）。要让 DFlash2 真正生效，必须在配置里写：

```json
"drafting": "dflash2",
"draft_model": "<pack>",
"dflash2": {"pack": "<pack>", "family": "qwen4", "tap": "block-input"},
"user_args": ["--spec", "8", "--draft-conf", "0.35", "--draft-tap", "block-input"]
```
并在 `args` 里加 `--mtp-draft-vocab F:\Strata-data\dflash2\draft_vocab_full.bin`：否则服务端默认用**中文子集**词表
（106,298 个 id），draft head 只有 106,299 个 token（给了全表是 131,072，引擎上限）。日志应出现
`strata serve: DFlash2 drafter on (...)` 与 `strata dflash2: ... drafter ... MiB of VRAM`。

**结果**（冻结 Qwen4-v2 提示词，256 token，greedy，3 次中位；pack = `qwen4-radixark\qwen4-35b-a3b-dflash2-q8_0.pack`）：

| 变体 | 4K 解码 code / 英文 | 16K 解码 code / 英文 | 草稿接受 |
|---|---:|---:|---:|
| DFlash2 spec 2 | 128 / 139 | 143 / 149 | 74 / 77 % |
| DFlash2 spec 4 | 169 / 180 | 188 / 201 | 75 / 76 % |
| DFlash2 spec 6 | 178 / 198 | 192 / 208 | 72 / 70 % |
| **DFlash2 spec 8** | 170 / 196 | **212 / 236** | 66 / 69 % |
| MTP spec 4（同会话标定） | 148 / 162 | 164 / 170 | 75 / 70 % |

- DFlash2 spec 6/8 比 MTP spec 4 快 **15–38%**，16K 时最明显；正式配置已切到 DFlash2 spec 8（`strata-gsq-kq-f76-ud-q4-k-m-{128k,256k}.json`）。
- 上游 v2.0.0 标称 4K 解码 code 349 / 英文 243：本机 spec 8 达 **49% / 81%**，16K 接近（212 / 236）。

**Q4 规格 dflash 包不行**：把 `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` 转成 pack（`_tools\dflash2_gguf_pack.py`）后，
pack 索引与 q8_0 包完全一致（81 张量、形状/dtype 相同），但接受率只有 **20–39%**、解码约 90。结论是丢在 drafter
自身的 Q4_K/Q6_K 权重上，不是布局问题；要用 DFlash2 请用 q8_0 pack（或从官方 safetensors 用 `tools/dflash2_pack.py` 重打）。

**预填充**：本次会话两个 exe 都是 2.8–3.3k tok/s（16K 提示），而 12-27 早先测得 6.4–6.8k；差异来自当时专家槽位更多
（7,094 对 6,186–6,481），不是本次改动。16K 预填充在这个 24 GB 卡上对驻留槽位数很敏感，报告时要带槽位数。

## 17. Q4 dflash 包转换修复、348K/512K 固定窗口与 kv-grow 结论（2026-12-27）

**转换 bug**：`_tools/dflash2_gguf_pack.py` 把 `taps` 当普通字符串写，得到 `[19,_23,_27,_31,_35]`；引擎按逗号解析层号，
草稿器读错层，接受率从 74 % 掉到 20–39 %。改为逗号列表（`19,23,27,31,35`）后，从
`dflash-Qwen4-35B-A3B-Q4_K_M.gguf` 重新打出的包（539 MB）与 radixark q8_0 包逐张量对照最大偏差 7 %（Q4_K 正常量化损失），
接受率回到 **72–79 %**。

**Q4 包 spec 扫描**（冻结 Qwen4-v2 提示词，256 token，greedy，3 次）：

| spec | 4K 解码 code / 英文 | 16K 解码 code / 英文 | 接受 |
|---|---:|---:|---:|
| 2 | 121–135 / 118–143 | 132–143 / 143–147 | 73–77 % |
| **7** | **179–191 / 176–209** | **192–209 / 221–231** | 72–79 % |
| 8 | 166–197 / 171–203 | 200–204 / 214–241 | 66–77 % |

spec 7 最好，正式配置用它。

**kv-grow 在 Windows 上不可用（再确认）**：`--expert-cache auto --kv-grow --vram-reserve-mib 800 --yarn-orig-ctx 1048576`
加 `STRATA_HIP_VMM=1` 强制 VMM，512K 窗口加载 5 s 内仍 `0xC0000005`，栈在 `amdhip64_7.dll`（`hipProfilerRegisterChunkCallbackExt+0x7ABC0`）。
ROCm 10.2 for Windows 的 `hipMemCreate/hipMemMap` 不可用，仓库里也没有 Windows 替代方案。默认仍关闭并打印原因。

**固定窗口 300K 填充**（DFlash2 spec 7，`--expert-cache auto --mmap-experts`，prefill 6144，128 输出 token 以上）：

| 窗口 | 专家槽位 | 提示 | prefill | TTFT | 解码 code | 解码 中文 |
|---|---:|---|---:|---:|---:|---:|
| 348K (356,352) | 5,929 | 代码 294,556 tok | 4,861.9 | 60.6 s | 57.4 (144/225) | 90.8 (159/245) |
| 348K | 5,929 | 中文 300,790 tok | 4,830.9 | 62.3 s | — | 90.8 |
| 512K (524,288) | 4,862 | 代码 294,556 tok | 4,048.3 | 72.8 s | 46.6 (129/218) | 65.4 (151/253) |
| 512K | 4,862 | 中文 300,790 tok | 4,117.2 | 73.1 s | — | 65.4 |

- 512K 窗口比 348K 少 1,067 个专家槽（KV 更大），prefill −17 %、解码 −18 %。
- 300K 填充下中文解码快于代码（草稿接受更高），与短上下文相反。
- 配置：`configs\strata-gsq-kq-f76-ud-q4-k-m-{348k,512k}.json`，启动器 `run\gsq-v8-kq-f76a0980\run-GSQ-KQF76-UD-Q4_K_M-{348K,512K}.bat`。
- 参考旧备份（0.1.76 引擎 + `--kv-grow` 的 300K/512K 配置）确认当年靠的就是 VMM；本机 ROCm 10.2 下该路径不可用，只能用固定窗口。
