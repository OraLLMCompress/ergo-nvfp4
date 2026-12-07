# ergo-nvfp4

A serving image for Amazon's Ergo (`Amazon-FMR/Ergo`) that runs the MoE layers with NVFP4 routed experts and an MXFP8
shared expert. It derives from Ergo's vLLM image (`vllm/vllm-openai:amazon-fmr-ergo`) and uses the same weights.

- **Routed experts:** NVFP4, converted from the release's MXFP4 while the weights load. The conversion keeps the
  release's E2M1 codes. Each power-of-two block scale becomes an E4M3 scale under one power-of-two global scale per
  expert. Blocks more than 17 binades below an expert's largest block are rounded to the smallest E4M3 scale.
- **Shared expert:** MXFP8, quantized while the weights load.
- **Kernel:** DeepGEMM's fused NVFP4 MoE kernel (`nvfp4_mega_moe`), patched for Ergo's MoE layer: `relu2` for the
  routed and the shared experts, and the RMS norm of every expert output before the top-k weighted sum.

The image serves two checkpoints: Amazon's release, whose routed experts it converts to NVFP4 while they load, and
Ora's NVFP4 checkpoint `oracomputing/Ergo-Ora-NVFP4`, which stores them converted. Both give the same weights.

The image is tested on one node with 8 x NVIDIA B200 (amd64). The model card of
[`oracomputing/Ergo-Ora-NVFP4`](https://huggingface.co/oracomputing/Ergo-Ora-NVFP4) gives the measured speed and
benchmark scores.

## Run

The server needs the release `Amazon-FMR/Ergo` at revision `746d7568105afa62f08e88f7632cef007897e1be` in the Hugging
Face cache, or access to download it.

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
  ghcr.io/orallmcompress/ergo-nvfp4:<version> \
  Amazon-FMR/Ergo --trust-remote-code --max-model-len 131072 --no-enforce-eager --tensor-parallel-size 8 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe --attention-backend FLASHINFER \
  --attention-config '{"disable_flashinfer_q_quantization": true, "use_trtllm_attention": true, "flashinfer_balanced_decode": true}' \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window --enable-batch-sharded-sampling \
  --enable-prefix-caching --async-scheduling --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --revision 746d7568105afa62f08e88f7632cef007897e1be --tokenizer-revision 746d7568105afa62f08e88f7632cef007897e1be \
  --reasoning-parser ergo --tool-call-parser ergo --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000
```

For Ora's NVFP4 checkpoint, replace `Amazon-FMR/Ergo` with `oracomputing/Ergo-Ora-NVFP4` and drop `--revision` and
`--tokenizer-revision`, or set them to a revision of that repository.

The server arguments and variables come from vLLM's Ergo recipe for 8 GPUs, with `--moe-backend deep_gemm_mega_moe`. The
first start compiles DeepGEMM's kernels and vLLM's `torch.compile` graphs. The DeepGEMM cache (`~/.cache/deep_gemm`) and
vLLM's cache (`~/.cache/vllm`) keep them, so later starts skip both compilations. vLLM keys its cache by the code and
the configuration, so another image version or other server arguments compile again. The server listens on
`127.0.0.1:8000`; change `--host` to serve other machines.

## Variables

The image sets these variables. Override them with `-e` to run the release's precisions on the same image.

| Variable | Values | Set in the image |
|---|---|---|
| `VLLM_ERGO_ROUTED_FORMAT` | `mxfp4` (the release), `nvfp4` | `nvfp4` |
| `VLLM_ERGO_SHARED_DTYPE` | `bf16` (the release), `mxfp8` | `mxfp8` |
| `VLLM_ERGO_L2_SCALES` | path of a scales file in the format of `l2_activation_scales.json`; required with `nvfp4` (Ora's NVFP4 checkpoint holds its own scales) | `/opt/ergo/l2_activation_scales.json` |
| `PYTHONPATH` | `/opt/deepgemm-nvfp4` with `nvfp4`, so that vLLM imports the patched DeepGEMM | `/opt/deepgemm-nvfp4` |

With `VLLM_ERGO_ROUTED_FORMAT=mxfp4`, also set `PYTHONPATH=` (empty), so that vLLM uses the base image's DeepGEMM.

## Start checks

With NVFP4 routed experts or an MXFP8 shared expert, the server refuses to start outside the tested setup. With the
release's precisions (`mxfp4` and `bf16`), the image starts as the base image does.

- **GPU:** B200 (compute capability 10.0) only.
- **Layout:** tensor parallel 8 with expert parallel, without pipeline or data parallelism.
- **Release weights:** with Amazon's release, the shards must be the ones the scales were calibrated on (revision
  `746d7568`, SHA-256 in `l2_activation_scales.json`). The server reads each shard's SHA-256 from the Hugging Face
  cache, where a shard is a link to its blob, so it serves the release only from that cache. Ora's NVFP4 checkpoint
  holds its own scales and needs no check.

## Contents

| File | What it is |
|---|---|
| `Dockerfile` | The image: the base pinned by digest, the patched DeepGEMM in `/opt/deepgemm-nvfp4`, the vLLM patch, the scales |
| `patches/deepgemm-ergo-nvfp4.patch` | On DeepGEMM (`https://github.com/vllm-project/DeepGEMM`, commit `e9ba734`): `relu2`, MXFP8 or BF16 shared experts and the per-expert norm in `nvfp4_mega_moe` |
| `patches/vllm-ergo-nvfp4.patch` | On the base image's vLLM: `relu2` and the per-expert norm on `nvfp4_mega_moe`; in Ergo's model code the MXFP4-to-NVFP4 conversion, the loader of Ora's NVFP4 checkpoint (`routed_experts_format: nvfp4` in `quantization_config`), the variables above and the start checks |
| `tests/` | Tests of the start checks, run inside the image (see Build) |
| `hf/` | The model card of `oracomputing/Ergo-Ora-NVFP4`, with its `NOTICE` and assets |
| `LICENSE`, `NOTICE` | The license and the notices of the modified DeepGEMM and vLLM files; the image holds both in `/opt/ergo/` |
| `l2_activation_scales.json` | Per MoE layer, the global scale of the NVFP4 input of the second expert product: the largest input of `down_proj` over 64 calibration rows, divided by `6 * 448`; and the SHA-256 of each release shard they were calibrated on |

## Build

```bash
docker build -t ergo-nvfp4:local .
```

The build needs no GPU. The image's DeepGEMM history ends in one commit, the patch in `patches/`.

Test the start checks inside the image (no GPU needed):

```bash
docker run --rm -v "$PWD/tests:/tests:ro" --entrypoint python3 ergo-nvfp4:local -m pytest -p no:cacheprovider /tests
```

## License

Apache License 2.0 ([LICENSE](LICENSE)), except `patches/deepgemm-ergo-nvfp4.patch`, which keeps DeepGEMM's MIT
License. [NOTICE](NOTICE) lists the modified DeepGEMM and vLLM files. The model weights are under the
[Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
