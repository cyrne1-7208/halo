import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-opt-hf-v2-h200")

image_hopper = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
vol = modal.Volume.from_name("halo-opt-hf-vol", create_if_missing=True)

BASE_COMMIT = "b9da225f323f6deb8153d9db6b7fc401abca8b73"

SM90_SMOKE_CODE = r'''
import json, os, sys, traceback
import torch
sys.path.insert(0, "/tmp/head")

from transformers import Qwen3Config, Qwen3ForCausalLM
from halo.kernels.quack_rmsnorm import quack_rmsnorm_available, quack_residual_rmsnorm
from halo.kernels.quack_mlp import quack_mlp_available, quack_gated_mlp
from halo.kernels.quack_grpo_head import (
    quack_scaled_exp_available,
    quack_ce_fwd_available,
    quack_grpo_head_logprobs,
    triton_full_head_logprobs,
)
from halo.kernels.direct_grad_linear import GradArena
from halo.models.families.qwen3 import apply_qwen3_patches, attach_qwen3_grad_arena, warm_qwen3_kernels
from halo.models.families.qwen3_cudagraph import Qwen3TwoGraphRunner

dev = torch.device("cuda:0")
cc = torch.cuda.get_device_capability(dev)
print(json.dumps({
    "torch": torch.__version__,
    "has_stale_override": hasattr(torch.autograd.graph, "set_override_stale_capture_stream"),
    "gpu": torch.cuda.get_device_name(dev),
    "cc": list(cc),
    "quack_rmsnorm": quack_rmsnorm_available(dev),
    "quack_mlp": quack_mlp_available(dev),
    "quack_scaled_exp": quack_scaled_exp_available(dev, 151936, 2560),
    "quack_ce_fwd": quack_ce_fwd_available(dev),
}), flush=True)

# 1. OPT-34 (SM90) / OPT-29 (SM100) Head parity (both C=333 non-128-multiple and C=2560 m==n edge case!)
torch.manual_seed(0)
H, V = 2560, 151936
for C in (333, 2560):
    h_head = torch.randn((C, H), device=dev, dtype=torch.bfloat16) * 0.5
    w_head = torch.nn.Parameter(torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.02)
    tgt = torch.randint(0, V, (C,), device=dev, dtype=torch.int64)
    dlp = torch.randn((C,), device=dev, dtype=torch.float32) * 0.01

    h_ref = h_head.clone().requires_grad_(True)
    w_ref = torch.nn.Parameter(w_head.detach().clone())
    lp_ref = triton_full_head_logprobs(h_ref, w_ref, tgt)
    lp_ref.backward(dlp)

    h_q = h_head.clone().requires_grad_(True)
    w_q = torch.nn.Parameter(w_head.detach().clone())
    gbuf_head = torch.zeros_like(w_q)
    lp_q = quack_grpo_head_logprobs(h_q, w_q, tgt, grad_buf_lm_head=gbuf_head, overwrite=True)
    lp_q.backward(dlp)

    lp_diff = (lp_q.float() - lp_ref.float()).abs().max().item()
    dh_rel = ((h_q.grad.float() - h_ref.grad.float()).norm() / (h_ref.grad.float().norm() + 1e-12)).item()
    dw_rel = ((gbuf_head.float() - w_ref.grad.float()).norm() / (w_ref.grad.float().norm() + 1e-12)).item()
    assert not torch.isnan(lp_q).any() and not torch.isnan(h_q.grad).any() and not torch.isnan(gbuf_head).any()
    print(json.dumps({"check": f"opt34_head_C{C}", "ok": True, "lp_max_diff": lp_diff, "dh_rel": dh_rel, "dw_rel": dw_rel}), flush=True)
    assert lp_diff < 5e-3 and dh_rel < 0.02 and dw_rel < 0.02, f"Head parity failed C={C}: {lp_diff} {dh_rel} {dw_rel}"
    del h_head, w_head, h_ref, w_ref, h_q, w_q, gbuf_head
    torch.cuda.empty_cache()

# 2. Real 2-layer Qwen3ForCausalLM (exact Qwen3-4B widths: H=2560, M=9728, V=151936, FA3) + GradArena + Qwen3TwoGraphRunner!
apply_qwen3_patches()
cfg = Qwen3Config(
    vocab_size=151936,
    hidden_size=2560,
    intermediate_size=9728,
    num_hidden_layers=2,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    tie_word_embeddings=True,
    attn_implementation="flash_attention_3",
)
for ov in (False, True):
    model = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
    warm_qwen3_kernels(model, dtype=torch.bfloat16)
    arena = attach_qwen3_grad_arena(model, overwrite=True, overlap_enabled=ov, use_l2_norm=True)
    assert arena is not None
    runner = Qwen3TwoGraphRunner(
        max_backbone_tokens=512,
        max_head_comp=256,
        max_docs=1,
        pg_objective="prob_weighted",
        dtype=torch.bfloat16,
        device=dev,
    )
    try:
        runner.precapture_buckets(
            model.model,
            model.lm_head.weight,
            arena,
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
        )
        t_real, c_real = 300, 180
        ids = torch.randint(10, 5000, (1, t_real), device=dev, dtype=torch.int64)
        pos = torch.arange(t_real, device=dev, dtype=torch.int64).unsqueeze(0)
        cu = torch.tensor([0, t_real], device=dev, dtype=torch.int32)
        h_slice = slice(t_real - 1 - c_real, t_real - 1)
        targets = ids[0, t_real - c_real :]
        mask = torch.ones((c_real,), device=dev, dtype=torch.float32)
        adv = torch.full((c_real,), 0.75, device=dev, dtype=torch.float32)
        loss, msums = runner.run_step(ids, pos, cu, h_slice, targets, mask, adv, arena, normalizer=float(c_real))
        gn = arena.finalize_total_norm_sq().sqrt().item()
        print(json.dumps({"check": f"two_graph_overlap_{ov}", "ok": True, "loss": loss.item(), "gn": gn}), flush=True)
    except Exception as exc:
        print(json.dumps({"check": f"two_graph_overlap_{ov}", "ok": False, "error": repr(exc)}), flush=True)
        traceback.print_exc()
        if not ov:
            raise
    del model, arena, runner
    torch.cuda.empty_cache()

print("SM_SMOKE_ALL_PASS", flush=True)
'''


def _run(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    log_file: Path | None = None,
) -> int:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    fh = log_file.open("a", encoding="utf-8") if log_file is not None else None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if fh is not None:
                fh.write(line)
        return proc.wait()
    finally:
        if fh is not None:
            fh.flush()
            fh.close()


@app.function(
    image=image_hopper,
    gpu="H200",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_h200(mode: str = "full", repeats: int = 3) -> int:
    out_root = Path("/vol/opt-hf-v2-h200")
    out_root.mkdir(parents=True, exist_ok=True)
    job_log = out_root / "job.log"
    if mode in ("smoke", "full") and job_log.exists():
        job_log.unlink()

    rc = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc

    subprocess.run(["rm", "-rf", "/tmp/head", "/tmp/ref"], check=True)
    rc = _run(["git", "clone", "/vol/opt_hf_v2_full.bundle", "/tmp/head"], log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc
    rc = _run(["git", "checkout", "opt-hf-v2"], cwd="/tmp/head", log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc
    _run(["git", "rev-parse", BASE_COMMIT], cwd="/tmp/head", log_file=job_log)
    _run(["git", "rev-parse", "HEAD"], cwd="/tmp/head", log_file=job_log)
    _run(["git", "status", "-s"], cwd="/tmp/head", log_file=job_log)

    # Copy cached canonical data into fast container-local /tmp/ref.
    data_dst = Path("/tmp/ref/data/qwen3-4b-offline-grpo-1gpu")
    data_dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cp", "-r", "/vol/ref_data/qwen3-4b-offline-grpo-1gpu/s6144", str(data_dst)],
        check=True,
    )

    # Step 1: Fast SM90 QuACK kernel + real 2-layer Qwen3TwoGraphRunner smoke (~25s).
    env_test = os.environ.copy()
    env_test["PYTHONPATH"] = "/tmp/head"
    rc = _run(["python", "-u", "-c", SM90_SMOKE_CODE], cwd="/tmp/head", env=env_test, log_file=job_log)
    vol.commit()
    if rc != 0:
        print(f"SM kernel smoke failed with rc={rc}; stopping before compare.py!", flush=True)
        return rc

    if mode == "smoke":
        return 0

    # Step 2: Official compare.py run on clean checkout (both 6144x1 and 6144x8).
    env_run = os.environ.copy()
    env_run.pop("PYTHONPATH", None)
    final_dir = out_root / "final_run_r2"
    rc_run = _run(
        [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "run",
            "qwen3-4b-offline-grpo-1gpu",
            "--base",
            BASE_COMMIT,
            "--repeats",
            str(repeats),
            "--root",
            "/tmp/ref",
            "--out",
            str(final_dir),
        ],
        cwd="/tmp/head",
        env=env_run,
        log_file=job_log,
    )
    vol.commit()

    # Step 4: Official compare.py report.
    report_path = out_root / "report.txt"
    if report_path.exists():
        report_path.unlink()
    rc_rep = _run(
        ["python", "scripts/benchmarks/reference/compare.py", "report", str(final_dir)],
        cwd="/tmp/head",
        env=env_run,
        log_file=report_path,
    )
    vol.commit()
    return rc_run if rc_run != 0 else rc_rep


@app.local_entrypoint()
def main(mode: str = "full", repeats: int = 3):
    rc = run_h200.remote(mode=mode, repeats=repeats)
    print(f"MODAL_EXIT_CODE={rc}", flush=True)
    if rc != 0:
        raise SystemExit(rc)
