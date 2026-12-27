#!/usr/bin/env python3
"""Colab T4 entry script for Stage 1 16-image sanity overfit."""

from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def main() -> int:
    work = Path("/content/work")
    work.mkdir(parents=True, exist_ok=True)
    bundle = Path("/content/overfit16_bundle.tar.gz")
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(work)

    out_dir = Path("/content/overfit_out")
    cmd = [
        sys.executable,
        "-u",
        str(work / "src" / "train.py"),
        "--data-root",
        str(work),
        "--manifest",
        str(work / "split_manifest.json.gz"),
        "--arch",
        "base_unet",
        "--no-pretrained",
        "--overfit-n",
        "16",
        "--epochs",
        "80",
        "--batch-size",
        "16",
        "--num-workers",
        "2",
        "--lr",
        "1e-3",
        "--label-smoothing",
        "0.0",
        "--img-size",
        "256",
        "--out-dir",
        str(out_dir),
        "--run-name",
        "stage1_colab_overfit",
    ]
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return proc.returncode

    shutil.copy2(out_dir / "receipt.json", "/content/receipt.json")
    shutil.copy2(out_dir / "best.pt", "/content/best.pt")
    print("Stage 1 Colab overfit complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
