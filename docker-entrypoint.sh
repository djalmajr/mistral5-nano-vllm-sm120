#!/usr/bin/env bash
# Container entrypoint: serves Mistral 5 Nano with the reference arguments as
# defaults (every knob overridable by environment, as in the reference
# serve.sh); any arguments passed to the container replace the whole default
# command line, e.g. `docker run IMAGE serve /model --port 8000 ...`.
set -euo pipefail

if [[ $# -gt 0 ]]; then
  exec python -m vllm.entrypoints.cli.main "$@"
fi

spec=()
if [[ ${MTP:-1} != 0 ]]; then
  spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP:-1}}")
fi
extra=()
if [[ -n ${KV:-} ]]; then
  extra+=(--kv-cache-dtype "$KV")
fi
if [[ ${OFFLOAD:-0} != 0 ]]; then
  extra+=(--kv-offloading-backend native --kv-offloading-size "$OFFLOAD")
fi
if [[ ${SAMPLING:-0} == 1 ]]; then
  extra+=(--override-generation-config '{"temperature":1.0,"top_p":1.0,"min_p":0.005}')
fi

exec python -m vllm.entrypoints.cli.main serve "${MODEL_DIR:-/model}" \
  --host 0.0.0.0 --port "${PORT:-8000}" --served-model-name mistral-5-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16 --max-num-seqs "${SEQS:-8}" \
  --max-model-len "${CONTEXT:-1048576}" --gpu-memory-utilization "${MEMORY:-0.90}" \
  --mm-encoder-attn-backend TORCH_SDPA --enable-prefix-caching --enable-prompt-tokens-details \
  "${spec[@]}" "${extra[@]}"