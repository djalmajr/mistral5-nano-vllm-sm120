#!/usr/bin/env bash
# Builds the serving image from public sources. No GPU is needed to build:
# the FlashInfer sm_120a modules are compiled with nvcc inside the image.
set -euo pipefail
cd "$(dirname "$0")"
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
TAG=${TAG:-mistral5-nano-vllm-sm120:nvfp4}
if [[ ! -d engine ]]; then
  git clone https://github.com/mistral/Mistral5-NemoChonk-Preview engine
fi
git -C engine checkout -q --detach "$FORK_COMMIT"
git -C engine reset -q --hard "$FORK_COMMIT"
git -C engine clean -qfd
git -C engine apply ../patches/nemochonk-sm12x.diff
git -C engine apply ../patches/pr64372-reasoning.diff
docker build ${BASE_IMAGE:+--build-arg BASE_IMAGE=$BASE_IMAGE} -t "$TAG" .
echo "built $TAG"