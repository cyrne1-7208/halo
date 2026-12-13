#!/usr/bin/env python
"""The fused RMSNorm kernels (``halo/kernels/rms_norm.py``) under Triton's interpreter in a fresh process: every mode
against Gemma 4's eager norm and adds, forward and backward, and every row count on the warm-up's binaries; off CUDA
the public functions are upstream's ``Gemma4RMSNorm`` bit for bit."""

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels.rms_norm import fused_merge_rms_norm_residual_add, fused_rms_norm, fused_rms_norm_residual_add
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import rms_norm
{setup}from tests.common.rms_norm_probe import {check}
print({marker!r} + "|".join({check}()))
"""


def _probe(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


def test_the_kernels_match_the_eager_norm_and_adds():
    assert _probe("kernel_mismatches") == []


def test_zero_rows_launch_nothing_and_leave_a_zero_weight_gradient():
    assert _probe("empty_rows_findings") == []


def test_every_row_count_runs_the_binaries_the_warm_up_compiled():
    assert _probe("launch_key_findings") == []


def test_the_launch_key_check_fails_its_negative_control():
    rebuild = "import triton\nrms_norm._backward_kernel = triton.jit(rms_norm._backward_kernel.fn)\n"
    findings = _probe("launch_key_findings", setup=rebuild)
    assert findings and all(finding.startswith("_backward_kernel") for finding in findings), findings
    assert all("n_rows" in finding for finding in findings)


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_off_cuda_the_functions_are_upstreams_norm_and_adds(with_scale, dtype):
    generator = torch.Generator().manual_seed(0)
    norm = gemma4_modeling.Gemma4RMSNorm(64, eps=1e-6, with_scale=with_scale)
    if with_scale:
        torch.nn.init.normal_(norm.weight, 1.0, 0.3, generator=generator)
    x, branch, residual = (torch.randn(4, 64, generator=generator).to(dtype) for _ in range(3))
    weight = norm.weight if with_scale else None
    assert torch.equal(fused_rms_norm(x, weight, 1e-6), norm(x))
    assert torch.equal(fused_rms_norm_residual_add(x, residual, weight, 1e-6), residual + norm(x))
    assert torch.equal(
        fused_merge_rms_norm_residual_add(x, branch, residual, weight, 1e-6), residual + norm(x + branch)
    )


def test_a_mismatched_layout_raises():
    x = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="residual"):
        fused_rms_norm_residual_add(x, torch.zeros(2, 4), None, 1e-6)
    with pytest.raises(ValueError, match="weight"):
        fused_rms_norm(x, torch.ones(4), 1e-6)
    with pytest.raises(ValueError, match="activations"):
        fused_rms_norm(x.long(), None, 1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
