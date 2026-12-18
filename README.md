# Mistral 5 Nano NVFP4 on x86_64 + RTX PRO 6000 (sm_120): reproducible Docker engine

A Docker recipe for serving [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(NemoChonk-Nano-95B-A7B-Preview, 95B total / 7B active) from the
[NVFP4 expert repack](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4)
on x86_64 Linux with an NVIDIA RTX PRO 6000 Blackwell (sm_120), driver 595, CUDA 13.0.
Full 1,048,576-token context, vision, tool calling and reasoning; the weights are
mounted by volume and never baked into the image.

This repository is derived from [sojufx's DGX Spark recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)
for the same model on arm64/sm_121 (Apache-2.0); see [`NOTICE`](NOTICE) for what was kept and what changed.

## What changes from the original recipe

| Component | Here | Why |
| --- | --- | --- |
| Target | x86_64, sm_120 (RTX PRO 6000 Blackwell) | The original targets arm64/sm_121 (DGX Spark). The engine patch already guards on `is_device_capability_family(120)`, so it covers both. |
| Base image | `nvidia/cuda:13.0.3-devel-ubuntu24.04`, pinned by digest | CUDA 13.0 toolkit + nvcc for the FlashInfer JIT, matching the driver-595 host. |
| vLLM wheel | the x86_64 wheel pinned by Mistral's model card (commit `5443de9e`) | Same wheel the original uses, `manylinux_2_28_x86_64` instead of `aarch64`. |
| Thinking cap | `patches/pr64372-reasoning.diff` applied | Upstream vLLM encodes Mistral's `[THINK]`/`[/THINK]` control tokens as plain text, so `thinking_token_budget` was ignored (vllm-project/vllm#64309). The fix from [PR #64372](https://github.com/vllm-project/vllm/pull/64372) resolves the markers to their special-token IDs; the file it patches (`vllm/config/reasoning.py`) comes from Mistral's fork, which is laid over the wheel. |
| JIT | FlashInfer's sm_120a modules prebuilt at image build time (`scripts/prebuild-jit.py`) | The fused MoE, the FP4 GEMM and the sampling kernels would otherwise compile on the first request (~10 min). Compilation needs nvcc, not a GPU; if a module still fails at build time, mount a cache volume at `/root/.cache` and the first boot compiles it once. |
| Entrypoint | `vllm serve` with the reference arguments as overridable defaults | The container also accepts a full argument line that replaces the defaults. |
| Weights | mounted by volume, pinned revisions | The image never downloads weights by itself. |

Everything else is the original recipe: Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
at the pinned commit with the sm_12x patch (clamped squared-ReLU NVFP4 fused MoE, NVFP4 trunk
linear quantization, FP8 output head, MTP drafter), `scripts/patch-flashinfer.py` on
FlashInfer 0.7.6.post1, and the per-module activation scales in [`tuning/fp4-modules.json`](tuning/fp4-modules.json).

## Measured on this target

RTX PRO 6000 Blackwell (sm_120), driver 595, CUDA 13.0; NVFP4 trunk, FP8 head, MTP 1, 1M context.

- **One session:** 165 tok/s decode per request, TTFT 0.25–0.33 s.
- **Session ramp** (agent-style code corpus, criterion: decode p10 ≥ 30 tok/s per session, TTFT p95 ≤ 10 s, zero errors):
  - `fp8_ds_mla` KV, no offload: 32 sessions within (TTFT p95 3.07 s, decode p10 45, 995 tok/s aggregate); 40 fall over (queue 27, p10 15.7).
  - with 64 GiB native KV offload: 40 within (TTFT p95 4.38 s, p10 37.3, 1,017 tok/s) and 48 measured within the older floor (p10 30.6, 1,116 tok/s).
  - with the 30 tok/s floor: **44 sessions**. MTP 3 is worse (smaller KV cache, lower p10); MTP 1 stays.
  - KV in `fp8_ds_mla` at `--gpu-memory-utilization 0.95` holds 4.52M tokens.
- **Thinking cap:** before the fix, `thinking_token_budget` was ignored — reasoning ran past 1,200
  tokens and bounded requests timed out. After: budget 64 → ≤ 64 reasoning tokens, 256 → ≤ 256.
  `scripts/smoke.py` checks the cap against a running server.

## Build

Needs Docker and ~100 GB of free disk. No GPU is needed to build.

```bash
./build.sh                 # clones the fork at the pinned commit, applies both patches, builds mistral5-nano-vllm-sm120:nvfp4
TAG=mytag:1 ./build.sh     # tag it yourself
```

`build.sh` clones `mistral/Mistral5-NemoChonk-Preview` at `16916ca`, applies
`patches/nemochonk-sm12x.diff` and `patches/pr64372-reasoning.diff`, then builds.
The base image is pinned by digest in the `Dockerfile` (`BASE_IMAGE` build arg overrides it).

## Weights

The image serves the NVFP4 repack; download it (and the official MXFP4 checkpoint for
reference) at the pinned revisions:

```bash
scripts/download.sh ~/models/nemochonk    # writes official/ and nvfp4/ under that directory
```

## Run

```bash
docker run -d --name mistral5-nano --gpus all --ipc host --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -v ~/models/nemochonk/nvfp4:/model:ro \
  -v mistral5-nano-cache:/root/.cache \
  mistral5-nano-vllm-sm120:nvfp4
```

The first start loads the ~59 GiB of weights and captures CUDA graphs; with the cache
volume, any JIT module the build could not precompile is compiled once and kept.

Defaults (each overridable by environment, mirroring the reference `serve.sh`):

| Variable | Default | |
| --- | --- | --- |
| `MODEL_DIR` | `/model` | weights mount point |
| `PORT` | `8000` | |
| `SEQS` | `8` | `--max-num-seqs` |
| `CONTEXT` | `1048576` | `--max-model-len` |
| `MEMORY` | `0.90` | `--gpu-memory-utilization` |
| `MTP` | `1` | draft tokens per step, `0` = off |
| `KV` | unset | e.g. `fp8_ds_mla` (the plain `fp8` KV is rejected: the model's attention is sparse-MQA) |
| `OFFLOAD` | `0` | native KV offload in GiB |
| `SAMPLING` | `0` | `1` = Mistral's recommended sampling (`temperature 1.0`, `top_p 1.0`, `min_p 0.005`) as server default |
| `NEMO_TRUNK` / `NEMO_FP8_HEAD` / `NEMO_CALIBRATE` | `nvfp4` / `1` / `0` | engine knobs from the fork |

Pass your own arguments to replace the whole default command line:

```bash
docker run --gpus all -v ~/models/nemochonk/nvfp4:/model:ro mistral5-nano-vllm-sm120:nvfp4 \
  serve /model --host 0.0.0.0 --port 8000 --served-model-name mistral-5-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16
```

## Check it

```bash
python3 scripts/smoke.py http://127.0.0.1:8000
```

Runs arithmetic, code, a tool call, an image and the thinking cap (`thinking_token_budget`
64 ⇒ reasoning ≤ 64 tokens) against the server; prints `SMOKE-OK` when all pass.

## Supply chain

Verified by hash or digest at build/download time:

- the base image, by digest (pinned in the `Dockerfile`);
- the vLLM wheel, by SHA-256: the build downloads it with `curl -fsSL`, checks
  `ARG WHEEL_SHA256` with `sha256sum -c` and installs the local file, deleting
  it in the same layer;
- the weights, by SHA-256: `scripts/download.sh` runs `sha256sum -c` against
  `weights.sha256` (repo root) after the downloads and fails with a clear error
  if any file diverges;
- the GitHub Actions, pinned to full commit SHAs in
  `.github/workflows/build.yml`.

Pinned by exact version only (no hash): torch, torchvision and torchaudio from
the PyTorch index, the fork's `requirements/cuda.txt`, ninja, uv, and the
`huggingface_hub` CLI that `scripts/download.sh` runs.

Not version-pinned: the apt packages in the `Dockerfile` (`python3`,
`python3-dev`, `python3-venv`, `python3-pip`, `git`, `ca-certificates`,
`curl`), which come from the Ubuntu archive without a fixed version.

## Using the API

The API is OpenAI-compatible, served as `mistral-5-nano`. Through the Mistral tokenizer path:

- `reasoning_effort` accepts only `low`, `high` and `max`;
- `chat_template_kwargs` is rejected (HTTP 400);
- reasoning can't be switched off: `low` is the shortest, and it still returns a brief reasoning block;
- `thinking_token_budget` bounds the reasoning tokens (this is what the PR #64372 patch fixes).

## Known limits

- **It's a preview model on a day-one engine fork.** Expect the fork to move.
- **The expert activations are 4-bit (W4A4) with a fixed global scale of 1.0.** The trunk's
  NVFP4 activation scales come from short calibration prompts; both are places where quality
  could still be won back.
- **The engine patch carries two calibration hooks inherited from the original recipe:**
  `/tuning/record-to` (records prompt logits and token ids into the directory the file
  names) and `/tuning/calibrate` (records activation scales for the NVFP4 trunk). The image
  creates neither file, so a running container has no hook to trigger; only someone who
  already controls the container's filesystem can create them and turn the writes on.
- **Full-length 1M prompts haven't been sent.** The engine boots and answers at a 1M limit;
  the longest prompt tested is 60K tokens.
- **Startup logs may warn that FlashInfer's cubin and JIT-cache packages don't match
  FlashInfer 0.7.6.post1.** That's expected: kernels JIT-compile on first use when not
  prebuilt into the image.
- **The weights have a commercial condition.** Mistral 5 Nano is under the Mistral 5
  Ecosystem Open-Weight License; "Model as a Service" use and organizations above $1B
  revenue need a separate agreement with Mistral.

## Credits

- [sojufx](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) for the original
  recipe, the sm_12x patch, `patch-flashinfer.py` and the NVFP4 checkpoint.
- [Mistral AI](https://mistral.ai), with NVIDIA, for Mistral 5 Nano and the
  [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0).
- [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
  (CUTLASS NVFP4 GEMM and fused MoE), flash-linear-attention, Triton.

Code here is Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). This repo contains no weights.