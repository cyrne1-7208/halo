import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-opt-hf-qwen3-bench")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
vol = modal.Volume.from_name("halo-opt-hf-vol", create_if_missing=True)


def _run(cmd: list[str], *, cwd: str | None = None, env: dict[str, str] | None = None, log_file: Path | None = None) -> int:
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
    image=image,
    gpu="H200",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_opt_hf(mode: str = "full") -> int:
    out_root = Path("/vol/opt-hf-official-1gpu")
    out_root.mkdir(parents=True, exist_ok=True)
    job_log = out_root / "job.log"
    if mode == "full" and job_log.exists():
        job_log.unlink()

    base_commit = "b9da225f323f6deb8153d9db6b7fc401abca8b73"
    rc = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc

    subprocess.run(["rm", "-rf", "/tmp/head", "/tmp/ref"], check=True)
    rc = _run(["git", "clone", "/vol/opt_hf_full.bundle", "/tmp/head"], log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc
    rc = _run(["git", "checkout", "opt-hf"], cwd="/tmp/head", log_file=job_log)
    if rc != 0:
        vol.commit()
        return rc
    # Verify both base_commit and clean HEAD are present.
    _run(["git", "rev-parse", base_commit], cwd="/tmp/head", log_file=job_log)
    _run(["git", "rev-parse", "HEAD"], cwd="/tmp/head", log_file=job_log)
    _run(["git", "status", "-s"], cwd="/tmp/head", log_file=job_log)

    # Copy cached canonical data into fast container-local /tmp/ref.
    data_dst = Path("/tmp/ref/data/qwen3-4b-offline-grpo-1gpu")
    data_dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cp", "-r", "/vol/ref_data/qwen3-4b-offline-grpo-1gpu/s6144", str(data_dst)],
        check=True,
    )

    # Step 0.5: Fast ruff check/format verification on touched Python files (<1s).
    touched_proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_commit}..HEAD", "--", "*.py"],
        cwd="/tmp/head",
        capture_output=True,
        text=True,
        check=True,
    )
    touched = [line.strip() for line in touched_proc.stdout.splitlines() if line.strip()]
    if touched:
        rc = _run(["ruff", "check", *touched], cwd="/tmp/head", log_file=job_log)
        if rc != 0:
            vol.commit()
            return rc
        rc = _run(["ruff", "format", "--check", "--diff", *touched], cwd="/tmp/head", log_file=job_log)
        if rc != 0:
            vol.commit()
            return rc

    # Step 1: Run Qwen3 fused CUDA ops GPU parity test (fast ~45s check before benchmark).
    env_test = os.environ.copy()
    env_test["PYTHONPATH"] = "/tmp/head"
    gpu_test_log = out_root / "gpu_test.log"
    if gpu_test_log.exists():
        gpu_test_log.unlink()
    rc = _run(
        ["torchrun", "--nproc_per_node=1", "--master_port=29521", "tests/gpu/models/test_qwen3_patches.py"],
        cwd="/tmp/head",
        env=env_test,
        log_file=gpu_test_log,
    )
    vol.commit()
    if rc != 0:
        print(f"GPU parity test failed with exit code {rc}; stopping before official run.", flush=True)
        return rc

    if mode == "test_only":
        return 0

    # Step 2: Official 3-repeat compare.py run on clean checkout (both 6144x1 and 6144x8).
    env_run = os.environ.copy()
    env_run.pop("PYTHONPATH", None)
    final_dir = out_root / "final_run"
    rc_run = _run(
        [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "run",
            "qwen3-4b-offline-grpo-1gpu",
            "--base",
            base_commit,
            "--repeats",
            "3",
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

    # Step 3: Official compare.py report.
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
def main(mode: str = "full"):
    rc = run_opt_hf.remote(mode=mode)
    print(f"MODAL_EXIT_CODE={rc}", flush=True)
    if rc != 0:
        raise SystemExit(rc)
