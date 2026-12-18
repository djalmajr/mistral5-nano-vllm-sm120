#!/usr/bin/env bash
# Downloads the pinned weight revisions: Mistral's official MXFP4 checkpoint
# and the NVFP4 expert repack this recipe serves, then verifies every file
# against weights.sha256 (repo root; its paths are relative to the weights
# directory). Needs uv (uvx) on PATH.
# Usage: scripts/download.sh [weights-dir]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-${WEIGHTS_DIR:-$PWD/weights}}
OFFICIAL_REV=734979ee6f2e51b194a223139ce58b00f7a6dde2
NVFP4_REV=5d2bd225d8166ca954b4a6f949d3394c51673505
HF_TOOLS="huggingface_hub[cli,hf_xet]==2.8.0"
export HF_HUB_DISABLE_TELEMETRY=1
uvx --from "$HF_TOOLS" hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision "$OFFICIAL_REV" --local-dir "$W/official"
uvx --from "$HF_TOOLS" hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 \
  --revision "$NVFP4_REV" --local-dir "$W/nvfp4"
du -sh "$W"/*
if ! (cd "$W" && sha256sum -c "$ROOT/weights.sha256"); then
  echo "ERROR: downloaded weights do not match weights.sha256 (see the FAILED lines above);" >&2
  echo "do not serve these files; fix the weights directory and run this script again." >&2
  exit 1
fi
echo "weights verified against weights.sha256"