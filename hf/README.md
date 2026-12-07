---
license: other
license_name: amazon-ergo-open-weight-license
license_link: LICENSE.md
base_model: Amazon-FMR/Ergo
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - en
tags:
  - nvfp4
  - moe
  - vllm
  - deepgemm
  - blackwell
---

<div align="center">
  <img src="assets/ora-logo-extended-white.svg" alt="Ora" width="520"/>
  <br/>
  <a href="https://www.oracomputing.com/en"><b>Website</b></a>
  &nbsp;·&nbsp;
  <a href="https://www.oracomputing.com/en/blog"><b>Blog</b></a>
  &nbsp;·&nbsp;
  <a href="https://www.oracomputing.com/en/contact"><b>Contact</b></a>
</div>

# Ergo-Ora-NVFP4

> [!IMPORTANT]
> **Up to 1.19× the prefill throughput and 1.10× the decode throughput** of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo)
> in Amazon's own vLLM image on 8 × NVIDIA B200. Accuracy benchmarks stay within their measurement error.
> This checkpoint runs only in Ora's serving image,
> [`ghcr.io/orallmcompress/ergo-nvfp4`](https://github.com/OraLLMCompress/ergo-nvfp4). Stock vLLM does not load it.

This is [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) with its routed experts stored as **NVFP4** instead
of MXFP4. Ora's serving image runs Ergo's MoE layers in DeepGEMM's fused NVFP4 MoE kernel (`nvfp4_mega_moe`), patched
for Ergo: NVFP4 routed experts, an MXFP8 shared expert, Ergo's `relu2` activation and the RMS norm of every expert
output. Amazon's image runs the same layers with MXFP4 routed experts and a BF16 shared expert.

The NVFP4 weights are a re-encoding of Amazon's MXFP4 weights, not a new quantization: the 4-bit codes stay, only
the scales change (see [What changed](#what-changed-against-amazons-release)). The image can also convert Amazon's
release while it loads; that gives the same weights, byte for byte.

## Speed

![Throughput of Ora's image relative to Amazon's image, for prefill and decode at 1, 16 and 256 concurrent requests](assets/speed.png)

Both images ran the server arguments of [Usage](#usage) without the parser flags, on one node with 8 × B200:
Amazon's image `vllm/vllm-openai:amazon-fmr-ergo` with `Amazon-FMR/Ergo`, and Ora's image `v0.3.1` with this
checkpoint. [AIPerf](https://github.com/ai-dynamo/aiperf) measured the throughput on synthetic prompts.

**With DSpark speculative decoding.** Ergo's drafter
[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) also runs in Ora's image. With DSpark in
both images (8 draft tokens), a pre-release build of Ora's image with the same kernels gave 1.16 to 1.17× the
prefill and 1.07 to 1.09× the decode throughput of Amazon's image. The drafter's acceptance rate was the same in
both: 29.0 % and 28.9 % of the draft tokens on synthetic prompts.

## Benchmarks

Both images served the same prompts with the same settings. Each difference is paired per item, with the standard
error of the per-item difference.

![Benchmark scores of Amazon's image and Ora's image, and their paired differences](assets/benchmarks.png)

Every difference is smaller than its standard error. Two BFCL runs of Amazon's image differ from each other by up to
0.8 points. [Evaluation setup](#evaluation-setup) lists the settings.

## What changed against Amazon's release

Changed, in each of the 63 MoE layers:

- `feed_forward.up_proj` and `feed_forward.down_proj` (the routed experts): the same `[experts, out, in / 2]` bytes
  of packed E2M1 codes. Codes change only in blocks whose scale is more than 17 powers of two below the expert's
  largest block scale. Those blocks take the smallest E4M3 scale and their values are rounded to the nearest E2M1
  value, ties to the even code. This changes 0.4 % to 2.7 % of the `up_proj` code bytes and none of `down_proj`.
- `feed_forward.up_proj_scale` and `feed_forward.down_proj_scale`: an E4M3 scale per block of 16 inputs, in place of
  the release's power-of-two (E8M0) scale per block of 32. Within 17 powers of two of the expert's largest block
  scale, each value is the release's scale divided by the expert's global scale, so the weights are exact.
- New: `feed_forward.up_proj_scale_2` and `feed_forward.down_proj_scale_2`, one FP32 global scale per expert (a power
  of two), and `feed_forward.down_proj_input_scale`, the FP32 global scale of the NVFP4 input of `down_proj`. That
  input scale is the largest `down_proj` input over 64 calibration rows, divided by 6 × 448.
- `config.json`: `quantization_config` keeps `quant_method: mxfp4` and adds `routed_experts_format: nvfp4`.

Also changed: `model.safetensors.index.json` lists the new tensors, and `README.md` is this card. Added by Ora:
`NOTICE` and `assets/ora-logo-extended-white.svg`. Not included:
Amazon's `assets/` and `.eval_results/` folders (images and evaluation records of Amazon's card).

Unchanged: every other tensor (attention, router, norms, the shared expert in BF16, embeddings and output layer),
the tensor names, the tokenizer, the chat template, the generation config, `LICENSE.md` and Amazon's
training-content summary. Ora's image quantizes the shared expert to MXFP8 while it loads.

The checkpoint is 660 GB, against 626 GB for the release: the NVFP4 scales take twice the bytes of the MXFP4 scales.

## Usage

Ora's image needs one node with 8 × NVIDIA B200 (amd64). It starts the server with this checkpoint:

```bash
docker run -d --name ergo --gpus all --privileged --ipc=host --network host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.cache/deep_gemm:/root/.deep_gemm -e DG_JIT_CACHE_DIR=/root/.deep_gemm \
  -v ~/.cache/vllm:/root/.cache/vllm \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048 \
  -e VLLM_ENABLE_GEMM_RS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ghcr.io/orallmcompress/ergo-nvfp4:v0.3.1 \
  oracomputing/Ergo-Ora-NVFP4 --trust-remote-code --max-model-len 131072 --no-enforce-eager --tensor-parallel-size 8 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe --attention-backend FLASHINFER \
  --attention-config '{"disable_flashinfer_q_quantization": true, "use_trtllm_attention": true, "flashinfer_balanced_decode": true}' \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window --enable-batch-sharded-sampling \
  --enable-prefix-caching --async-scheduling --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --reasoning-parser ergo --tool-call-parser ergo --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000
```

The server is an OpenAI-compatible API on `127.0.0.1:8000`. Ergo's reasoning parser returns the reasoning in
`reasoning_content`, and its tool-call parser returns tool calls in `tool_calls`. For sampling, follow
[Amazon's recommendations](https://huggingface.co/Amazon-FMR/Ergo#recommended-sampling-parameters).

- **Start time:** about 3.5 minutes for the first start once the weights are on disk; it compiles DeepGEMM's
  kernels and vLLM's graphs. The three mounted caches keep the downloaded weights and the compiled code, so a later start with the same
  image and arguments takes under 2 minutes. The NVFP4 checkpoint does not make the start faster than Amazon's
  release: loading the weights is a small part of the start.
- **Start checks:** the server refuses to start on GPUs without compute capability 10.0 (Ora tested B200 only),
  and with a layout other than tensor parallel 8 with expert parallel and no pipeline or data parallelism.
- **Amazon's release:** the same image also serves `Amazon-FMR/Ergo` at revision `746d7568` and converts its experts
  while they load. The [image's README](https://github.com/OraLLMCompress/ergo-nvfp4) gives that command, the
  image's variables and how to build it.

## Evaluation setup

Both images served `Amazon-FMR/Ergo` at revision `746d7568` with the server arguments above, one image after the
other on the same machine. The harness sent the requests to the server's
OpenAI-compatible API.

| Benchmark | Setup |
| --- | --- |
| MMLU-Pro | 12,032 questions, 0-shot, thinking on, 32,768 max tokens, temperature 1.0, top_p 0.95, top_k 20 |
| AIME25 | 30 problems, 8 samples each (avg@8), thinking on, 65,536 max tokens, temperature 1.0, top_p 0.95, top_k 20 |
| IFEval | 541 prompts, 0-shot, greedy, 1,280 max tokens |
| MBPP+ | 378 problems, pass@1 on MBPP+'s full tests, thinking on, 16,384 max tokens, temperature 1.0, top_p 0.95, top_k 20, one sample |
| BFCL v3 | BFCL's harness (`bfcl-eval` 2025.12.17), single-turn and multi-turn categories, thinking on (the chat template's default), the model's native tool calls parsed by vLLM. Accuracy pooled over the cases of each group: single-turn (BFCL's non-live and live categories, 3,641 cases) and multi-turn (800 cases). BFCL's own weighted scores are 82.4 / 82.9 (non-live), 75.1 / 75.4 (live) and 45.4 / 46.5 (multi-turn). Multi-turn cases longer than 131,072 tokens fail on both images |

"Thinking off" passes `enable_thinking: false` to the chat template.

## License and attribution

The model is Amazon Ergo, released by Amazon under the
[Amazon Ergo Open-Weights License](LICENSE.md), which this repository includes as `LICENSE.md`. Use of this
checkpoint is subject to that license. It includes an Acceptable Use Policy (Exhibit A) and forbids using the model
to reconstruct its training data. A licensee that runs a Model as a Service business needs a separate agreement with
Amazon before offering the model there if the licensee and its affiliates together earn more than US$20 million in
gross revenue in any 12 months.

Ora Computing converted the routed experts from MXFP4 to NVFP4 and added the scale tensors described in
[What changed](#what-changed-against-amazons-release) and updated the index of the weight files. All other
included files are Amazon's, unchanged.
[NOTICE](NOTICE) lists the changes.

The serving image, [ergo-nvfp4](https://github.com/OraLLMCompress/ergo-nvfp4), is released under the Apache License
2.0. It modifies [DeepGEMM](https://github.com/vllm-project/DeepGEMM) (MIT License) and the vLLM build in Amazon's
image (Apache License 2.0); its NOTICE lists the modified files.

Converted by **Ora Computing**. Ora Computing is not affiliated with Amazon.
