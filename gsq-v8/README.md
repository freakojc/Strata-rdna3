# GSQ-RCO V8 — Windows / RX 7900 XTX

Community optimization of [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3), based on [Strata](https://github.com/Niko1221/Strata). Reference machine: Windows 11, RX 7900 XTX 24GB (gfx1100), Ryzen 7 9800X3D, 32GB RAM, ROCm 10.2.

- [AMD GPU / RAM 移植开发指南](PORTING.zh-CN.md)
- [模型准备 / Model preparation](MODEL-PREP.md)
- [Build](build.cmd), [dependencies](fetch-deps.ps1), [launcher](launch.py), [configuration](config.template.json).

This is a source release, not a turnkey installer. The core engine is the historically validated V8 worktree. Portable public packaging scripts still require an independent clean-build and GPU deployment test. Other architectures and capacities are porting targets, not validated support.

## Build

Install Git, Python 3.12, Visual Studio 2022 C++ Build Tools (CMake and Ninja), compatible Windows AMD driver and ROCm 10.2 SDK. From repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\gsq-v8\fetch-deps.ps1
$env:HIP_PATH = 'C:\path\to\ROCm'
.\gsq-v8\build.cmd
python -m pip install -r requirements.txt
```

Set VST if Visual Studio is installed elsewhere. Builds use build-win and build-vision. Dependencies are pinned, downloaded separately. See MODEL-PREP.md for weights and conversion.

## Launch

Determine the discrete GPU's physical HIP ordinal; 0 below is only an example.

```powershell
.\gsq-v8\start.cmd --model-dir D:\Models\GSQ --shared-dir D:\Models\Shared --gpu 0 --context 256 --vision on --reserve 1024 --check
.\gsq-v8\start.cmd --model-dir D:\Models\GSQ --shared-dir D:\Models\Shared --gpu 0 --context 256 --vision on --reserve 1024
```

API: http://127.0.0.1:38081/v1 (localhost only). --show-config prints expanded settings; --check verifies paths without loading weights. --engine and --vision-exe may select existing compatible executables. The launcher requires at least 10000 MiB available RAM at startup.

| Context | Fixed KV | Prefill batch | CPU workers | Short read | Conversation cache |
|---|---|---|---|---|---|
| 128K | INT8 | 6144 | 5 | 64 | 4096 MiB |
| 256K (default) | INT8 | 6144 | 5 | 96 | 7168 MiB |
| 512K | INT8 | 6144 | 3 | 64 | 8192 MiB |

All tiers default to 1024 MiB physical VRAM reserve, four prompt checkpoints, two conversation-cache slots, normal MTP 1207 / Spec6 / Min-P0.5 / Suffix5, independent Prefill workspace and Mode12. The reference expert profile contains aggregate routing priorities, not raw conversations. Retune for changed model/workload. hipBLASLt tuning is specific to matching gfx1100 and library version.

## Historical results

73K–450K Prefill: 5,662–7,121 tokens/s; short code Decode: 363.5 tokens/s; 73K Decode: 299.0; 450K Decode: 188.9. Historical 61-turn Agent workload: 289.10 tokens/s cumulative request throughput. These are workload-specific reference results, not guaranteed performance. The final normal-MTP configuration passed smoke tests, but the complete historical speed suite was not repeated after disabling adaptive cost. Numerical and model quality tests do not establish universal bit-exact equivalence.

## License / credits

MIT; see [LICENSE](../LICENSE). Preserve upstream notices. External dependencies, model files and SDK retain their own licenses; do not redistribute them without permission. GSQ is the original authors' quantization method, not an invention of this fork. No private raw traces, model weights, SDK, local logs or experimental RC1 binaries are included.
