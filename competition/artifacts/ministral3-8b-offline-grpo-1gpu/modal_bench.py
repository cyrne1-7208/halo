"""opt-mistral / other: Ministral-3-8B Offline GRPO, base vs head, 1x H200 on Modal.

modal volume put halo-opt-hf-vol /tmp/opt_mistral.bundle /opt_mistral.bundle --force
modal run /tmp/run_opt_mistral_modal.py --mode smoke      # transformers check, CPU tests, base+head 10 steps
modal run /tmp/run_opt_mistral_modal.py --mode full --repeats 3
"""

import json
import os
import statistics
import string
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("halo-opt-mistral-h200")
image_hopper = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
vol = modal.Volume.from_name("halo-opt-hf-vol", create_if_missing=True)

BASE_COMMIT = "b9da225f323f6deb8153d9db6b7fc401abca8b73"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OUT = Path("/vol/opt-mistral-h200")
DATA = Path("/tmp/ref/data")
KIT_CONFIG = "scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml"
SCRIPT = "scripts/training/grpo/offline.py"
FULL_BUDGET_S = 17 * 60
SMOKE_MIN_RATIO = 2.2

CHECK_CODE = r"""
import inspect, transformers.models.ministral3.modeling_ministral3 as m3, transformers.models.mistral4.modeling_mistral4 as m4
for mod in (m3, m4):
    lines = inspect.getsource(mod).splitlines()
    firsts = [lines[i + 1].strip() for i, ln in enumerate(lines) if ln.strip().endswith("* get_llama_4_attn_scale(")]
    print(mod.__name__, firsts)
    assert firsts and all(f == "position_ids," for f in firsts), firsts
"""


def _run(cmd, *, cwd=None, env=None, log: Path | None = None) -> int:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    fh = log.open("a") if log else None
    for line in proc.stdout:
        sys.stdout.write(line)
        if fh:
            fh.write(line)
    if fh:
        fh.close()
    return proc.wait()


def _launch(tree: str, side: str, i: int, steps: int, revision: str, log_dir: Path) -> dict:
    out = Path(f"/tmp/out/{side}_{i}")
    out.mkdir(parents=True, exist_ok=True)
    canonical = DATA / "qwen3-4b-offline-grpo-1gpu" / "s6144" / "canonical.jsonl"
    values = {"REF_SEQ": "6144", "REF_BATCH": "8", "REF_STEPS": str(steps), "REF_DATA": str(canonical),
              "REF_OUTPUT_DIR": str(out / "output")}
    cfg = Path(f"/tmp/cfg_{side}_{i}.yaml")
    cfg.write_text(string.Template(Path(tree, KIT_CONFIG).read_text()).substitute(values))
    env = os.environ | {"PYTHONPATH": tree, "HF_HOME": "/vol/hf", "HF_HUB_OFFLINE": "1",
                        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "REF_OUT": str(out / "recording.json")}
    log = log_dir / f"{side}_{i}.log"
    log.unlink(missing_ok=True)
    start = time.time()
    rc = _run(["python", "scripts/benchmarks/reference/recording.py", SCRIPT, str(cfg),
               f"--model_name_or_path={MODEL}", f"--model_revision={revision}", "--report_to=none"],
              cwd=tree, env=env, log=log)
    vol.commit()
    text = log.read_text()
    if rc != 0:
        raise RuntimeError(f"{side}_{i} exited {rc}")
    if side == "head" and "scores each training micro-batch as one packed varlen row" not in text:
        raise RuntimeError(f"{side}_{i}: packed varlen scoring was refused (no packed-scoring line in the log)")
    rec = json.loads((out / "recording.json").read_text())
    rec["seconds"] = time.time() - start
    return rec


def _parity(base: dict, head: dict) -> dict:
    def finite(r):
        return all(x is not None and x == x and abs(x) != float("inf") for x in r["losses"] + r["grad_norms"])

    close = lambda a, b, rtol: abs(a - b) <= rtol * abs(b) + 1e-4  # noqa: E731
    return {
        "finite_loss": finite(base) and finite(head),
        "step1_loss": close(head["losses"][0], base["losses"][0], 1e-2),
        "loss_mean": close(statistics.mean(head["losses"]), statistics.mean(base["losses"]), 2e-2),
        "grad_norm": close(head["grad_norms"][0], base["grad_norms"][0], 2e-2),
        "batch_digests": base["batch_digests"] == head["batch_digests"],
    }


@app.function(image=image_hopper, gpu="H200", cpu=8.0, memory=65536, timeout=1500, volumes={"/vol": vol})
def run_h200(mode: str = "full", repeats: int = 3) -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT
    job = OUT / "job.log"
    job.unlink(missing_ok=True)
    subprocess.run(["rm", "-rf", "/tmp/head", "/tmp/base", "/tmp/out"], check=True)
    for cmd, cwd in (
        (["git", "clone", "-b", "opt-mistral", "/vol/opt_mistral.bundle", "/tmp/head"], None),
        (["git", "worktree", "add", "/tmp/base", BASE_COMMIT], "/tmp/head"),
    ):
        if _run(cmd, cwd=cwd, log=job):
            return 1
    for tree in ("/tmp/head", "/tmp/base"):
        _run(["python", "-c", "import halo;print(halo.__file__)"], cwd=tree, env=os.environ | {"PYTHONPATH": tree}, log=job)
    if _run(["python", "-c", CHECK_CODE], log=job):
        return 1

    from huggingface_hub import snapshot_download

    # Halo's loader refuses an incomplete snapshot under HF_HUB_OFFLINE, so stage every file of the revision.
    revision = snapshot_download(MODEL, cache_dir="/vol/hf/hub").rstrip("/").split("/")[-1]
    print("model revision", revision, flush=True)
    vol.commit()
    DATA.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", "/vol/ref_data/qwen3-4b-offline-grpo-1gpu", str(DATA)], check=True)

    env = os.environ | {"PYTHONPATH": "/tmp/head"}
    tests_rc = 0
    if mode == "smoke":
        tests_rc |= _run(["ruff", "check", "halo", "tests"], cwd="/tmp/head", env=env, log=job)
        tests_rc |= _run(["ruff", "format", "--check", "halo", "tests"], cwd="/tmp/head", env=env, log=job)
    if mode == "smoke" and _run(["python", "-m", "pytest", "-m", "cpu", "-q", "tests/cpu/conventions",
             "tests/cpu/grpo/test_offline_grpo_packed_scoring.py", "tests/cpu/grpo/test_offline_grpo_vlm.py",
             "tests/cpu/grpo/test_offline_grpo_script_preload_gate.py",
             "tests/cpu/model_loading/test_liger_upstream_delegation.py"], cwd="/tmp/head", env=env, log=job):
        tests_rc |= 2
    print(f"TESTS_RC={tests_rc}", flush=True)
    if mode == "smoke":
        base = _launch("/tmp/base", "base", "smoke", 10, revision, log_dir)
        head = _launch("/tmp/head", "head", "smoke", 10, revision, log_dir)
        parity = _parity(base, head)
        ratio = head["samples_per_second_per_gpu"] / base["samples_per_second_per_gpu"]
        ok = all(parity.values()) and ratio >= SMOKE_MIN_RATIO and tests_rc == 0
        report = (f"SMOKE base step_times={base['step_times_s']}\nSMOKE head step_times={head['step_times_s']}\n"
                  f"SMOKE base losses={base['losses']}\nSMOKE head losses={head['losses']}\n"
                  f"SMOKE base grad_norms={base['grad_norms']}\nSMOKE head grad_norms={head['grad_norms']}\n"
                  f"SMOKE samples/s base={base['samples_per_second_per_gpu']} head={head['samples_per_second_per_gpu']}"
                  f" ratio={ratio:.3f}\nSMOKE parity={parity}\nSMOKE peak_gib base={base['peak_mem_allocated_gib']}"
                  f" head={head['peak_mem_allocated_gib']}\nSMOKE tests_rc={tests_rc}\n{'SMOKE_OK' if ok else 'SMOKE_FAIL'}\n")
        (OUT / "smoke_report.txt").write_text(report)
        print(report, flush=True)
        vol.commit()
        return 0 if ok else 4

    runs = {"base": [], "head": []}
    steps = 20
    for i in range(repeats):
        for side, tree in (("base", "/tmp/base"), ("head", "/tmp/head")):
            if time.time() - t0 > FULL_BUDGET_S - 150:
                print("time budget reached; stopping repeats", flush=True)
                break
            runs[side].append(_launch(tree, side, i, steps, revision, log_dir))
    n = min(len(runs["base"]), len(runs["head"]))
    sps = {s: [r["samples_per_second_per_gpu"] for r in runs[s]] for s in runs}
    med = {s: statistics.median(v) for s, v in sps.items() if v}
    parity = [_parity(b, h) for b, h in zip(runs["base"][:n], runs["head"][:n])]
    result = {
        "model": MODEL, "revision": revision, "base_commit": BASE_COMMIT, "samples_per_second": sps, "median": med,
        "ratio": med["head"] / med["base"] if n else None, "parity": parity,
        "peak_mem_allocated_gib": {s: [r["peak_mem_allocated_gib"] for r in runs[s]] for s in runs},
        "steps": steps,
        "limitations": "full pytest suite and GPU manifest skipped; one H200 run, repeats interleaved B,H; throughput over steps 6..N.",
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2))
    ok = bool(n) and all(all(p.values()) for p in parity)
    (OUT / "report.txt").write_text(
        f"Ministral-3-8B offline GRPO 6144x8, H200\nbase samples/s: {sps['base']}\nhead samples/s: {sps['head']}\n"
        f"median ratio head/base: {result['ratio']}\nparity: {parity}\nPARITY_OK={ok}\nelapsed_s={time.time() - t0:.0f}\n"
    )
    print((OUT / "report.txt").read_text(), flush=True)
    vol.commit()
    return 0 if ok else 3


@app.local_entrypoint()
def main(mode: str = "full", repeats: int = 3):
    rc = run_h200.remote(mode=mode, repeats=repeats)
    print(f"MODAL_EXIT_CODE={rc}", flush=True)
    if rc != 0:
        raise SystemExit(rc)
