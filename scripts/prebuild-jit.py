"""Prebuilds FlashInfer's sm_120a JIT modules at image build time.

These are the modules the first request would otherwise compile: the fused
MoE for sm_120a plus the FP4 GEMM and sampling kernels, so the first start
does not spend minutes in nvcc. Compilation needs nvcc, not a GPU; if a
module still fails here, the warning below says to let the first boot compile
it and to mount a cache volume at /root/.cache so the cost is paid once.
"""

import sys


def main() -> int:
    from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module
    from flashinfer.jit.gemm import gen_gemm_sm120_module_cutlass_fp4
    from flashinfer.jit.sampling import gen_sampling_module

    failed = []
    for name, generate in (
        ("fused_moe (sm_120a)", gen_cutlass_fused_moe_sm120_module),
        ("fp4_gemm_cutlass_sm120", gen_gemm_sm120_module_cutlass_fp4),
        ("sampling", gen_sampling_module),
    ):
        try:
            generate().build(verbose=False)
        except Exception as exc:  # a build failure here must not fail the image
            failed.append(f"{name}: {exc}")
            print(f"PREBUILD-FAIL {name}", flush=True)
        else:
            print(f"PREBUILD-OK {name}", flush=True)
    if failed:
        print(
            "WARNING: prebuild incomplete ("
            + "; ".join(failed)
            + "). The first boot will JIT-compile the missing modules; "
            "mount a volume at /root/.cache so the cost is paid once.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())