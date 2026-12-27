#!/usr/bin/env python3
"""Modal L40S parallel training runner for CSE428 CUB-200-2011 experiments.

Manages persistent Modal Volume `cse428-cub200-vol` (CUB dataset, torch/HF
model cache, and run outputs), prepares & verifies the 11,788-pair dataset
once inside Modal's datacenter, fans out independent training jobs across
L40S GPUs via `.map()`, and downloads evaluation artifacts locally via
`modal volume get` (keeping bulky `last.pt` checkpoints on the Modal Volume).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

import modal


APP_NAME = "cse428-cub200-runner"
VOLUME_NAME = "cse428-cub200-vol"
L40S_RATE_PER_HR = 1.95
MODAL_BUDGET_CAP_USD = 25.0

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
SEG_URL = "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
MANIFEST_GZ = PROJECT_ROOT / "experiments" / "split_manifest.json.gz"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .pip_install("torch", "torchvision", "timm", "numpy", "pillow", "scikit-learn", "tqdm")
    .env({"TORCH_HOME": "/vol/cache/torch", "HF_HOME": "/vol/cache/hf", "PYTHONUNBUFFERED": "1"})
)
if SRC_DIR.is_dir():
    image = image.add_local_dir(
        str(SRC_DIR),
        remote_path="/root/app/src",
        ignore=["__pycache__", "*.pyc"],
    )
if MANIFEST_GZ.is_file():
    image = image.add_local_file(
        str(MANIFEST_GZ),
        remote_path="/root/app/split_manifest.json.gz",
    )


def _has_flag(args: list[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in args)


def _extract_flag_value(args: list[str], flag: str) -> str | None:
    for idx, tok in enumerate(args):
        if tok == flag and idx + 1 < len(args):
            return args[idx + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


@app.function(image=image, volumes={"/vol": vol}, cpu=4.0, timeout=900)
def prepare_data() -> dict:
    """Download/extract CUB-200-2011 onto Modal Volume once and verify integrity."""
    t0 = time.monotonic()
    vol.reload()

    data_dir = Path("/vol/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    Path("/vol/cache/torch").mkdir(parents=True, exist_ok=True)
    Path("/vol/cache/hf").mkdir(parents=True, exist_ok=True)
    Path("/vol/runs").mkdir(parents=True, exist_ok=True)

    manifest_dst = data_dir / "split_manifest.json.gz"
    shutil.copy2("/root/app/split_manifest.json.gz", manifest_dst)

    sys.path.insert(0, "/root/app/src")
    from data import load_manifest, verify_manifest_hash  # type: ignore

    manifest = load_manifest(manifest_dst)
    sha = verify_manifest_hash(manifest)
    records = manifest["records"]

    def all_files_present() -> bool:
        if not ((data_dir / "CUB_200_2011").is_dir() and (data_dir / "segmentations").is_dir()):
            return False
        for rec in records:
            if not (data_dir / rec["rel_image_path"]).is_file():
                return False
            if not (data_dir / rec["rel_mask_path"]).is_file():
                return False
        return True

    downloaded = False
    if not all_files_present():
        downloaded = True
        tmp_dir = Path("/tmp/cub_dl")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for fname, url in (("CUB_200_2011.tgz", CUB_URL), ("segmentations.tgz", SEG_URL)):
            tgz = tmp_dir / fname
            print(f"[prepare_data] Downloading {fname} ...", flush=True)
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-o", str(tgz), url],
                check=True,
            )
            print(f"[prepare_data] Extracting {fname} into {data_dir} ...", flush=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(data_dir, filter="data")
            tgz.unlink(missing_ok=True)

        if not all_files_present():
            raise RuntimeError("CUB extraction finished, but some expected image/mask files are missing!")

    vol.commit()
    elapsed = round(time.monotonic() - t0, 2)
    result = {
        "status": "ready",
        "downloaded": downloaded,
        "manifest_sha256": sha,
        "num_records": len(records),
        "elapsed_sec": elapsed,
    }
    print(f"[prepare_data] Verified {len(records)} pairs (sha={sha[:12]}...) in {elapsed}s", flush=True)
    return result


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="L40S",
    cpu=8.0,
    memory=32768,
    timeout=3600,
)
def run_job(run_spec: dict) -> dict:
    """Execute one `src/train.py` job on an L40S GPU and persist outputs to `/vol/runs`."""
    vol.reload()

    rel_out = str(run_spec["rel_out"]).strip("/")
    out_dir = Path("/vol/runs") / rel_out
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_args = run_spec.get("args", [])
    job_args = shlex.split(raw_args) if isinstance(raw_args, str) else [str(x) for x in raw_args]
    run_name = run_spec.get("run_name") or _extract_flag_value(job_args, "--run-name") or out_dir.name

    if not _has_flag(job_args, "--data-root"):
        job_args += ["--data-root", "/vol/data"]
    if not _has_flag(job_args, "--manifest"):
        job_args += ["--manifest", "/vol/data/split_manifest.json.gz"]
    if not _has_flag(job_args, "--num-workers"):
        job_args += ["--num-workers", "6"]
    if not _has_flag(job_args, "--out-dir"):
        job_args += ["--out-dir", str(out_dir)]
    if not _has_flag(job_args, "--run-name"):
        job_args += ["--run-name", run_name]

    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/app:/root/app/src"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, "-u", "/root/app/src/train.py", *job_args]
    log_path = out_dir / "train.log"

    print(f"[{rel_out}] Starting on L40S: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    rc = 1
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
            log_f.write(f"# cmd: {' '.join(cmd)}\n\n")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log_f.write(line)
                print(f"[{rel_out}] {line.rstrip()}", flush=True)
            rc = proc.wait()
    finally:
        wall_sec = round(time.monotonic() - t0, 3)
        est_usd = round((wall_sec / 3600.0) * L40S_RATE_PER_HR, 4)
        meta = {
            "rel_out": rel_out,
            "run_name": run_name,
            "gpu": "L40S",
            "rate_per_hr_usd": L40S_RATE_PER_HR,
            "wall_sec": wall_sec,
            "est_usd": est_usd,
            "returncode": rc,
            "cmd": cmd,
        }
        (out_dir / "modal_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        vol.commit()

    if rc != 0:
        raise RuntimeError(f"Job {rel_out} failed with exit code {rc} (wall={wall_sec}s, est_usd=${est_usd:.4f})")

    receipt_path = out_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    return {
        "rel_out": rel_out,
        "run_name": run_name,
        "wall_sec": wall_sec,
        "est_usd": est_usd,
        "best_epoch": receipt.get("best_epoch"),
        "peak_vram_mb": receipt.get("peak_vram_mb"),
        "best_val_metrics": receipt.get("best_val_metrics"),
        "test_metrics": receipt.get("test_metrics"),
    }


def _download_run_outputs(rel_out: str, skip_last_pt: bool = True) -> Path:
    """Download run artifacts from Modal Volume using `modal volume get`."""
    local_dir = EXPERIMENTS_DIR / rel_out.strip("/")
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_root = f"/runs/{rel_out.strip('/')}"

    modal_bin = str(Path(sys.executable).parent / "modal")
    if not Path(modal_bin).is_file():
        modal_bin = shutil.which("modal") or "modal"

    entries = vol.listdir(remote_root)
    for entry in entries:
        fname = Path(entry.path).name
        if skip_last_pt and fname == "last.pt":
            continue
        remote_file = f"/{entry.path.lstrip('/')}"
        local_file = local_dir / fname
        subprocess.run(
            [modal_bin, "volume", "get", "--force", VOLUME_NAME, remote_file, str(local_file)],
            check=True,
        )
    return local_dir


def _check_budget_cap() -> float:
    lb_path = EXPERIMENTS_DIR / "leaderboard.json"
    if not lb_path.is_file():
        return 0.0
    data = json.loads(lb_path.read_text(encoding="utf-8"))
    spent = float(data.get("modal_usd_spent") or 0.0)
    if spent >= MODAL_BUDGET_CAP_USD:
        raise RuntimeError(
            f"Modal hard safety cap reached: ${spent:.2f} >= ${MODAL_BUDGET_CAP_USD:.2f}. Refusing launch."
        )
    return spent


@app.local_entrypoint()
def main(
    spec_file: str = "",
    prepare_only: bool = False,
    skip_prepare: bool = False,
    download_only: bool = False,
) -> None:
    """Prepare dataset on Modal Volume and run parallel L40S jobs from JSON spec."""
    spent_before = _check_budget_cap()
    print(f"[modal_runner] Current Modal spend: ${spent_before:.4f} / ${MODAL_BUDGET_CAP_USD:.2f} cap")

    if not skip_prepare and not download_only:
        prep = prepare_data.remote()
        print(f"[modal_runner] Data ready: {prep}")

    if prepare_only:
        return

    if not spec_file:
        raise ValueError("Pass --spec-file <path/to/jobs.json> (or --prepare-only).")

    specs = json.loads(Path(spec_file).read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs:
        raise ValueError("--spec-file must contain a non-empty JSON list of run specs.")

    if not download_only:
        print(f"[modal_runner] Launching {len(specs)} parallel L40S jobs...")
        t_batch = time.monotonic()
        results = list(run_job.map(specs))
        batch_wall = round(time.monotonic() - t_batch, 2)
        total_est = sum(r["est_usd"] for r in results)
        print(f"[modal_runner] Batch completed in {batch_wall:.1f}s wall | batch est_usd=${total_est:.4f}")
        for r in results:
            val = r.get("best_val_metrics") or {}
            top1 = val.get("top1_acc")
            iou = val.get("fg_iou")
            top1_s = f"{top1 * 100:.2f}%" if isinstance(top1, (int, float)) else "-"
            iou_s = f"{iou * 100:.2f}%" if isinstance(iou, (int, float)) else "-"
            print(
                f"  - {r['rel_out']}: wall={r['wall_sec']:.1f}s est=${r['est_usd']:.4f} "
                f"best_ep={r.get('best_epoch')} val_top1={top1_s} val_fg_iou={iou_s} vram={r.get('peak_vram_mb')}MB"
            )

    print("[modal_runner] Downloading run artifacts (excluding last.pt)...")
    for spec in specs:
        local_dir = _download_run_outputs(spec["rel_out"], skip_last_pt=True)
        print(f"  - Downloaded to {local_dir}")

    updater = SCRIPT_DIR / "update_leaderboard.py"
    subprocess.run([sys.executable, str(updater), "--strict-budget"], check=True)
