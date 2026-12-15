# AMD GPU / RAM 适配开发指南

本指南以 GSQ-RCO V8 为参考实现。**仅 Windows 11 + RX 7900 XTX 24GB (gfx1100) + 32GB RAM + ROCm 10.2 的本机方案经过完整历史验收。** 其他硬件是移植目标，不代表已支持，不保证复现原速度。公开启动器为独立整理版本，需重新验收。

## 1. 先识别硬件与运行环境

记录 HIP 设备名称、实际 gfx target、独显 LUID、物理显存总量/剩余量、WDDM/DXGI budget、驱动及 SDK 版本、PCIe 链路、CPU 核数/指令集、可用物理 RAM。不要把集成显卡当独显，不要用系统共享显存代替实际 VRAM。通过 HIP 枚举确定正确 ordinal，再传给启动器 --gpu；不要固定为 0 或 1。编译时的 gfx target 必须与实际设备匹配。

| 目标 | 推荐开发路径 | 初始上下文（测试建议） |
|---|---|---|
| RX 7900 XTX 24GB / gfx1100 | 原 V8 路线 | 128K -> 256K -> 512K |
| RX 7900 XT 20GB / gfx1100 | 保留内核；重新规划专家/KV | 64K -> 128K |
| RX 7900 GRE 16GB / gfx1100 | 保留内核；重点测冷专家交换 | 32K -> 64K |
| RX 7800 XT 等 gfx1101/1102 | 核对 ROCm 支持、重编译目标、重测 WMMA | 16K -> 32K |
| RX 9070 XT 16GB / gfx1201 | RDNA4 移植 WMMA、量化内核与 Verify | 32K -> 64K |
| Radeon AI PRO R9700 32GB / gfx1201 | RDNA4 移植；再试全专家驻留 | 128K -> 256K |
| RX 6900 XT / 6950 XT 16GB / gfx1030 | RDNA2 无原生 WMMA，替代 MMQ/向量路径 | 16K -> 32K |

表中低于128K的档位需开发者扩展 launch.py 的 TIERS 和对应资源配置；当前参考启动器仅提供128/256/512K。先确认 SDK/驱动支持，不能用伪造 gfx 架构或仅改 CMake target 代替真实兼容验证。

## 2. 按层适配，不要重做 V1–V8

- 通用层：保留 Native Pack 可变 blob 字节数和 offset、全部真实量化格式分派、BF16 K/V 兼容转换、固定 INT8 KV、会话快照、MTP 主模型验证和 CPU Vision。量化变体不同则重新校验格式、shape、词表、PLE/MTP、专家排序。不要假定所有 GSQ 文件有相同的13种组合。
- RDNA3：gfx1100 之间原则上可复用 GPU 内核；gfx1101/1102 要重编译并验证 wave、LDS、寄存器和指令支持。重点文件 src/prefill/moe_fused_iq.cu、src/kernels/cuda/iq_kernels.cu、src/program/generate.cpp。hipBLASLt solution ID 只适用匹配的架构和版本；不匹配时删除 STRATA_HIPBLASLT_TUNING 并重新测量。
- RDNA4：确认 rocWMMA 与 HIP 支持对应 gfx120x，移植 WMMA operand/fragment 布局、wave 归约、访存向量化及同步。逐格式重验 Prefill，逐场景重验 Mode12 Gate/Up/SwiGLU Q8_1 + Down16，MTP Verify 独立测试；不得只靠程序能启动确认计算正确。
- RDNA2：不直接运行 FP16 WMMA Pair 内核。先恢复正确的 Native MMQ/MMVQ 或兼容向量/量化点积路径，再做性能优化；关闭不支持的融合选项。Mode12、QSA Prefilter、INT8 KV、MTP 均需重新检查指令与数值路径，不能承诺可直接复用二进制。Windows HIP 驱动/SDK 兼容是前置条件。

## 3. 先保证内存安全，再优化性能

VRAM 预算 = 实际可用物理/DXGI 双重约束下的较小可用预算，减去安全预留、固定 KV、dense/PLE相关设备占用、独立 Prefill 工作区、MTP/graph 后续分配和其他必要开销。剩余用于专家，按每个专家实际字节数规划，不硬编码槽位。保持原 startup VRAM gate、预热前后采样和有界重新规划；预算不满足不得 READY。默认 1024MiB 物理空闲目标是参考值，不是所有显卡的安全保证。桌面负载较高时增大余量。

| VRAM | 推荐策略（未验收容量为开发起点） |
|---|---|
| 12GB及以下 | 先验证最低必要 GPU 资源能否容纳；如不满足，换更小模型或开发新的 offload 路径，不强行启动 |
| 16GB | 先降固定上下文、Prefill batch（如6144→4096→2048），按命中率评估冷专家交换 |
| 20GB | 优先在64K/128K寻找吞吐与驻留平衡，再尝试256K |
| 24GB | 参考128K/256K/512K档位，不保证所有桌面环境全驻留 |
| 32GB+ | 先保守保持原配置，确认稳定后再扩上下文或提高独立工作区；不承诺512K全驻留 |

GPU专家不足时，按真实 Decode/Verify Routing Trace 的访问频率/权重字节数 (decode_per_byte) 排序，冷专家使用现有 page-locked RAM 层。GPU cache miss、CPU entries、PCIe 字节数和请求吞吐一起观察。不要通过跳过专家、改变门控、损坏数值路径来提速。全驻留时专家排序对速度影响有限。

RAM 不是显存的等价替代。统计模型加载峰值、锁页专家、映射、快照缓存、CPU视觉和操作系统/应用的实际可用内存。32GB 参考启动器要求启动前至少10000MiB可用物理RAM；运行时 cache admission 保留4096MiB。16GB/24GB RAM 不要直接降低这个安全门：先降低 Conversation Cache 和槽数、缩短上下文并重新验证加载峰值；仍无法安全加载则换小模型或重新设计 offload。64GB+ 可以试更大快照预算，但需监测物理 RAM 与换页，不会自动提高 GPU Decode。不得把 pagefile 当作高速冷专家缓存。

## 4. 逐项调参顺序

1. 保留已验证的单请求、多请求排队。最短上下文、保守 batch、MTP off、Vision off 建立正确性基线；随后启用固定 INT8 KV、兼容融合/Mode12、MTP，再开启缓存和 CPU Vision。对应开关以代码/引擎帮助为准，不假定每个参数可组合。
2. 显存安全与全量格式覆盖后，逐档测 context、prefill、reserve 和真实专家驻留；改变一项其余保持一致。记录冷启动、峰值 RAM、预热后物理余量与 WDDM 限额。
3. MTP 先尝试参考1207/Spec6/Min-P0.5/Suffix5；根据实际 verify 成本、接受率、真实输出吞吐比较 Spec2/4/6。不同 CPU/GPU/语言负载可能不同。主词表保持完整。
4. CPU Vision 独立测试线程数、FA 和视觉 token 上限，不把 CPU 编码与文本 Prefill 混为一个指标。较慢 CPU 可降低线程争用或视觉 token，但须检查视觉准确率。
5. 固定 KV 和独立 Prefill 工作区是当前生产路线。动态 KV、借用专家缓存、DFlash2、Adaptive MTP成本策略、QSA Quad、Shared Expert/Mixer并行和双路Decode不是参考生产方案。不要默认复活这些历史实验。

## 5. 移植验收清单

- 构建：明确 SDK、依赖提交、gfx、编译选项，独立 build 目录。保留原有 MIT 版权与各依赖许可。
- 数值：对实际13种格式/目标模型全部组合做 native_expert_parity、hip_prefill_fused_iq；比较未融合路径和优化路径的中间值、输出、首 token logits。测试单 token、多 token 同专家、分散路由。切勿以 Top1 相同替代数值验证。
- 生成：MTP off 匹配前缀和连续生成；MTP on 比对匹配前缀 logits 并多轮重复，允许自然非确定性但不得出现系统性退化。检查工具调用、Thinking、中文及代码、结束条件。
- 资源：长文本冷启动、追加、跨会话恢复、图像切换；至少两轮重复，验证缓存淘汰、显存 gate、RAM最低值、无崩溃和无错误截断。测试桌面负载变化；不允许物理显存不足仍宣告 READY。
- 性能：分别记录 Prefill t/s、Decode t/s、TTFT、端到端吞吐、MTP接受率、GPU专家命中率、RAM/VRAM及 PCIe 流量。公开模型能力题库及同口径 A/B，注明运行次数和硬件，不将不同测试当作严格对照。
- 输出：新硬件配置、实际支持的量化组合、失败样例、原始日志（脱敏）、数值与性能报告。通过后再称支持该 GPU/内存档位。参考历史 V8 测速不是移植验收阈值或保证。

## English summary

The validated reference targets Windows + gfx1100 RX 7900 XTX 24GB + 32GB RAM. Other cards are porting targets, not validated releases. Reuse the native mixed-quant pack, byte-weighted routing profile, bounded Windows VRAM startup gate, fixed INT8 KV, conversation cache, and CPU vision where compatible. For RDNA4, recompile and validate WMMA layouts and every expert/verify kernel. For RDNA2, implement compatible non-WMMA MMQ/vector paths instead. Start with shorter context and smaller prefill batches on smaller VRAM cards; size expert residency from the actual remaining physical and DXGI budget, and validate RAM loading/locked-memory peaks rather than relying on swap. Run per-format parity, MTP on/off, API/tool calls, long-context/cache, image accuracy and resource tests before declaring support.
