# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, NVFP4 experts) on x86_64
# with an RTX PRO 6000 Blackwell (sm_120): Mistral's vLLM fork + the sm_12x
# patch + the thinking-cap fix, laid over the x86_64 vLLM wheel pinned by
# Mistral's model card. Derived from sojufx's DGX Spark (arm64/sm_121)
# recipe; see README.md and NOTICE.
ARG BASE_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266
FROM ${BASE_IMAGE}

# The vLLM wheel is pinned by Mistral's model card (x86_64 variant); the
# download is verified by SHA-256 before it is installed.
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG WHEEL_SHA256=e32f48721b549ffbdf59f3ca7c79ebff475109cbd2024fcd56942c48072e6694

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/nano \
    PATH=/opt/nano/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    UV_PYTHON_PREFERENCE=only-system

# (base image is digest-pinned; apt version pins would rot against the live index)
# python3-dev: Triton compiles its CUDA launcher (driver.c, #include <Python.h>) on the first boot.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-dev python3-venv python3-pip git ca-certificates curl \
 && rm -rf /var/lib/apt/lists/* \
 && test -f "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')/Python.h" \
 && python3 -m pip install --no-cache-dir --break-system-packages "uv==0.14.0"

# Same environment as the hand-built venv this recipe reproduces: torch cu132
# first, then the fork's CUDA requirements and the pinned x86_64 vLLM wheel,
# then ninja for the JIT builds.
COPY engine/requirements /tmp/nemochonk-requirements
RUN uv venv --python 3.12 "$VIRTUAL_ENV" \
 && uv pip install --python "$VIRTUAL_ENV/bin/python" \
      --index https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
      "torch==2.14.0+cu132" "torchvision==0.29.2" "torchaudio==2.11.1" \
 && curl -fsSL "https://wheels.vllm.ai/${WHEEL_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl" -o "/tmp/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl" \
 && printf '%s  /tmp/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl\n' "${WHEEL_SHA256}" > /tmp/vllm.whl.sha256 \
 && sha256sum -c /tmp/vllm.whl.sha256 \
 && uv pip install --python "$VIRTUAL_ENV/bin/python" \
      -r /tmp/nemochonk-requirements/cuda.txt \
      "/tmp/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl" \
 && uv pip install --python "$VIRTUAL_ENV/bin/python" "ninja==1.13.2" \
 && rm -f "/tmp/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl" /tmp/vllm.whl.sha256

# Mistral's fork (Python sources, patched by build.sh) laid over the wheel.
COPY engine/vllm /tmp/fork-vllm
RUN cp -a /tmp/fork-vllm/. "$("$VIRTUAL_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/" \
 && rm -rf /tmp/fork-vllm

# FlashInfer CUTLASS NVFP4 fused MoE for sm_120a with the clamped squared-ReLU
# activation added, plus the FP4 GEMM and sampling modules the first request
# would otherwise JIT-compile. Compilation needs nvcc, not a GPU; if a module
# still fails here, the first boot compiles it instead — mount a cache volume
# at /root/.cache so that cost is paid once (see scripts/prebuild-jit.py).
COPY scripts/patch-flashinfer.py scripts/prebuild-jit.py /tmp/
ENV TORCH_CUDA_ARCH_LIST=12.0 FLASHINFER_CUDA_ARCH_LIST=12.0a MAX_JOBS=8
RUN python /tmp/patch-flashinfer.py \
 && python /tmp/prebuild-jit.py

# Activation scales for the NVFP4 trunk (read at load time when NEMO_TRUNK=nvfp4).
COPY tuning/fp4-modules.json /tuning/fp4-modules.json

# Serve with the reference arguments as defaults (each knob overridable by
# environment); any arguments passed to the container replace them entirely.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
ENV NEMO_TRUNK=nvfp4 NEMO_FP8_HEAD=1 NEMO_CALIBRATE=0
LABEL org.opencontainers.image.source="https://github.com/djalmajr/mistral5-nano-vllm-sm120" \
      org.opencontainers.image.description="Mistral 5 Nano NVFP4 on x86_64 + RTX PRO 6000 (sm_120): vLLM with prebuilt FlashInfer JIT" \
      org.opencontainers.image.licenses="Apache-2.0"
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]