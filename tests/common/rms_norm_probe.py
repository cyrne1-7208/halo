"""The fused RMSNorm kernels (``halo/kernels/rms_norm.py``) under ``TRITON_INTERPRET=1``: their outputs and gradients
against Gemma 4's eager norm and adds, and each launch's specialization against the warm-up's."""

from __future__ import annotations

import torch

from halo.kernels import rms_norm
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

EPS = 1e-6
# A Gemma 4 head width, one off every power of two and of 16, and the 26B-A4B hidden size.
WIDTHS = (256, 40, 2816)
MODES = ("norm", "residual", "merge")
WEIGHTS = ("trained", "frozen", "none")
# fp32 tight; a bf16 output may sit one rounding of its magnitude apart, as rsqrt and pow(-0.5) differ in the last bit.
_TOLERANCES = {torch.float32: {"atol": 1e-5, "rtol": 1e-5}, torch.bfloat16: {"atol": 2**-6 * 4, "rtol": 2**-7}}


def _case(dtype: torch.dtype, hidden: int, rows: int, mode: str, weight: str, seed: int):
    generator = torch.Generator().manual_seed(seed)

    def leaf(*shape, scale=1.0, shift=0.0, grad=True):
        return (torch.randn(shape, generator=generator) * scale + shift).to(dtype).requires_grad_(grad)

    x = leaf(rows, hidden)
    branch = leaf(rows, hidden) if mode == "merge" else None
    residual = leaf(rows, hidden) if mode != "norm" else None
    w = None if weight == "none" else leaf(hidden, scale=0.3, shift=1.0, grad=weight == "trained")
    return x, branch, residual, w, leaf(rows, hidden, grad=False)


def _pass(apply, x, branch, residual, weight, grad_out):
    out = apply(x, branch, residual, weight, EPS)
    leaves = [t for t in (x, branch, residual, weight) if t is not None and t.requires_grad]
    return [out, *torch.autograd.grad(out, leaves, grad_out)]


def kernel_mismatches(rows: int = 7) -> list[str]:
    """Each case whose kernel output or gradient leaves the tolerance of the eager form's, or whose frozen weight took
    a gradient."""
    findings = []
    seed = 0
    for dtype in _TOLERANCES:
        for hidden in WIDTHS:
            for mode in MODES:
                for weight in WEIGHTS:
                    seed += 1
                    case = _case(dtype, hidden, rows, mode, weight, seed)
                    expected = _pass(rms_norm._reference, *case)
                    actual = _pass(rms_norm._FusedRMSNorm.apply, *case)
                    label = f"{dtype} hidden={hidden} {mode} weight={weight}"
                    if len(actual) != len(expected):
                        findings.append(f"{label}: {len(actual) - 1} gradients, expected {len(expected) - 1}")
                        continue
                    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
                        try:
                            torch.testing.assert_close(got, want, **_TOLERANCES[dtype])
                        except AssertionError as error:
                            findings.append(f"{label} output {index}: {str(error).splitlines()[0]}")
    return findings


def empty_rows_findings() -> list[str]:
    """A zero-row input returns empty outputs and a zero weight gradient."""
    x, _, residual, weight, grad_out = _case(torch.float32, 40, 0, "residual", "trained", 0)
    out, dx, dresidual, dweight = _pass(rms_norm._FusedRMSNorm.apply, x, None, residual, weight, grad_out)
    findings = []
    if out.shape != (0, 40) or dx.shape != (0, 40) or dresidual.shape != (0, 40):
        findings.append(f"zero rows gave shapes {out.shape}, {dx.shape}, {dresidual.shape}")
    if not torch.equal(dweight, torch.zeros(40)):
        findings.append(f"zero rows gave a weight gradient {dweight}")
    return findings


def launch_key_findings(row_counts: tuple[int, ...] = (1, 3, 16, 33)) -> list[str]:
    """Each launch at a row count whose Triton specialization the warm-ups (two rows, a weight and none) did not
    compile. Kernels are read off the module, so a probe may rebind one first."""
    kernels = [rms_norm._forward_kernel, rms_norm._backward_kernel]
    findings = []
    with recorded_launch_keys(kernels) as launches:
        for weight_dtype in (torch.float32, None):
            rms_norm.warm_rms_norm_kernels(torch.device("cpu"), torch.float32, weight_dtype, 40, EPS)
        warm = [(name, names, key) for name, names, key in launches]
        for rows in row_counts:
            for mode in MODES:
                for weight in WEIGHTS:
                    launches.clear()
                    case = _case(torch.float32, 40, rows, mode, weight, rows)
                    _pass(rms_norm._FusedRMSNorm.apply, *case)
                    for name, names, key in launches:
                        candidates = [moved_arguments(names, key, k) for n, _, k in warm if n == name]
                        if all(candidates):
                            moved = sorted({arg for args in candidates for arg in args})
                            findings.append(
                                f"{name} at {rows} rows, {mode}, weight={weight}: off the warm-up on {moved}"
                            )
    return findings
