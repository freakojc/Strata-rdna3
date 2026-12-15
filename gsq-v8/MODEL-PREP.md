# Model preparation / 模型准备

The launcher consumes prepared model files; it does not download weights. Use the matching Qwen4-35B-A3B GSQ-RCO IQ3_XXS model from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Obtain matching PLE, BF16 mmproj and 1207 MTP sidecar from their original publishers. Do not mix incompatible model revisions.

```text
<model-dir>/
  trunk40.gguf
  pack/
    native_experts.txt
    index.txt
    dense.bin
    tokenizer/
    (other files emitted by iq_pack)
<shared-dir>/
  ple.gguf
  mmproj-BF16.gguf
  mtp-rt-1207-q4/
    dense.bin
    dense.txt
    experts.bin
    experts.txt
    draft-vocab-cjk.bin
```

1. Split the original GGUF using the upstream Qwen4 splitter to obtain the complete 40-layer trunk. Exclude the MTP block and PLE tensor; retain all native expert tensors. The upstream splitter reads the specified shard; verify the input contains all trunk tensors before use. See upstream Strata-rdna3 for the Qwen4 splitter and matching MTP conversion tools. The PLE must be available separately or through a compatible original shard arrangement, not a renamed unrelated model.
2. From repository root, set STRATA_GGUF_PY to the pinned llama.cpp gguf-py directory and use the included native packer:

```powershell
$env:STRATA_GGUF_PY = (Resolve-Path .\local-deps\llama.cpp\gguf-py).Path
python .\tools\iq_pack.py --gguf D:\Models\GSQ\trunk40.gguf --out D:\Models\GSQ\pack --compat-bf16
```

3. Use the matching upstream 1207 MTP Qwen4 runtime converter with stripped unused embeddings and Q4_0 routed experts. The main model still verifies all draft candidates. The reference MTP format is native, gu_type=2, d_type=2, n_expert=256, n_embd=2048, n_ff=512. The draft-vocab subset contains 106298 int32 token IDs; the main vocabulary remains 248320. The reference subset is included in this directory; copy it to the matching MTP runtime only after checking model vocabulary compatibility.
4. Verify all 40 layers, 10240 experts, actual tensor type pairs and all shapes/offsets, file lengths, tokenizer and chat template, and matching vision projector. Never replace existing working model files blindly.
5. Run --check then real text and vision smoke tests, and use PORTING.zh-CN.md for acceptance tests.

The original model-specific download and split/MTP conversion chain has not been independently reconstructed as a one-click public installer. The native packer is included in source; the other conversion tools and compatible source weights must be obtained separately. A successful path check is not proof of compatibility.
