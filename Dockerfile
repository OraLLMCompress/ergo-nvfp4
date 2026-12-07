# Ergo's serving image with NVFP4 routed experts (converted from the release's MXFP4 while they load) and an MXFP8
# shared expert, in DeepGEMM's `nvfp4_mega_moe` with the patches in `patches/`. Build from the repository root:
#   docker build -t ergo-nvfp4:local .
ARG BASE_IMAGE=vllm/vllm-openai:amazon-fmr-ergo
ARG BASE_DIGEST=sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b
FROM ${BASE_IMAGE}@${BASE_DIGEST}
ARG BASE_IMAGE
ARG BASE_DIGEST
LABEL org.opencontainers.image.base.name="docker.io/${BASE_IMAGE}" \
      org.opencontainers.image.base.digest="${BASE_DIGEST}" \
      org.opencontainers.image.source="https://github.com/OraLLMCompress/ergo-nvfp4" \
      org.opencontainers.image.title="ergo-nvfp4" \
      org.opencontainers.image.vendor="Ora Computing"

RUN apt-get update && apt-get install -y --no-install-recommends git libdw-dev libelf-dev \
    && rm -rf /var/lib/apt/lists/*

# DeepGEMM with the Ergo patch, beside the image's own build. Only a process with /opt/deepgemm-nvfp4 on PYTHONPATH
# imports it; vLLM imports an installed `deep_gemm` before its vendored copy. The patches are bind-mounted, so no
# layer holds them.
ARG DEEPGEMM_COMMIT=e9ba7349966c8fb96d89a2d3475d36d7b62feb7c
RUN --mount=type=bind,source=patches/deepgemm-ergo-nvfp4.patch,target=/tmp/deepgemm-ergo-nvfp4.patch \
    git clone --quiet https://github.com/vllm-project/DeepGEMM.git /opt/deepgemm-nvfp4 \
    && cd /opt/deepgemm-nvfp4 \
    && git checkout --quiet ${DEEPGEMM_COMMIT} \
    && git submodule update --quiet --init --recursive \
    && GIT_COMMITTER_NAME="Ora Computing" GIT_COMMITTER_EMAIL= git am --quiet /tmp/deepgemm-ergo-nvfp4.patch \
    && bash -c "$(sed 's/^python setup.py/python3 setup.py/' develop.sh)"

# relu2 and the post-expert norm on `nvfp4_mega_moe`, and the variant switches of Ergo's model code
RUN --mount=type=bind,source=patches/vllm-ergo-nvfp4.patch,target=/tmp/vllm-ergo-nvfp4.patch \
    cd /usr/local/lib/python3.14/dist-packages && patch -p1 --no-backup-if-mismatch < /tmp/vllm-ergo-nvfp4.patch

COPY l2_activation_scales.json /opt/ergo/l2_activation_scales.json
COPY LICENSE NOTICE /opt/ergo/

ENV VLLM_ERGO_ROUTED_FORMAT=nvfp4 \
    VLLM_ERGO_SHARED_DTYPE=mxfp8 \
    VLLM_ERGO_L2_SCALES=/opt/ergo/l2_activation_scales.json \
    PYTHONPATH=/opt/deepgemm-nvfp4
