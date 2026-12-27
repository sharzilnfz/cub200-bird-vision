#!/usr/bin/env python3
"""Colab T4 entry script for Stage 3B (Bonus 1 #3: densenet121_unet)."""

from pathlib import Path
import subprocess
import sys
import tarfile
import time


URLS = {
    "CUB_200_2011.tgz": "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "segmentations.tgz": "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1",
}


def download_file(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 10_000_000:
        print(f"Using cached {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    t0 = time.monotonic()
    cmd = ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-o", str(dst), url]
    print(f"Downloading {dst.name} ...", flush=True)
    subprocess.run(cmd, check=True)
    size_mb = dst.stat().st_size / 1e6
    print(f"Downloaded {dst.name}: {size_mb:.1f} MB in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> int:
    work = Path("/content/work")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/code_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(work)

    cub_raw = Path("/content/cub_raw")
    cub_raw.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        download_file(url, cub_raw / fname)

    out_dir = Path("/content/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        str(work / "src" / "train.py"),
        "--data-root",
        str(cub_raw),
        "--manifest",
        str(work / "split_manifest.json.gz"),
        "--arch",
        "densenet121_unet",
        "--pretrained",
        "--img-size",
        "256",
        "--epochs",
        "30",
        "--batch-size",
        "32",
        "--num-workers",
        "2",
        "--optimizer",
        "adamw",
        "--lr",
        "3e-4",
        "--encoder-lr",
        "3e-5",
        "--weight-decay",
        "1e-4",
        "--warmup-epochs",
        "1",
        "--label-smoothing",
        "0.05",
        "--aug-strength",
        "standard",
        "--seed",
        "42",
        "--select-metric",
        "top1_acc",
        "--out-dir",
        str(out_dir),
        "--run-name",
        "bonus1_densenet121",
    ]
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return proc.returncode

    bundle_out = Path("/content/stage3b_out.tar.gz")
    keep_files = ["receipt.json", "best.pt", "val_preds.npz", "confusion_matrix.npy"]
    with tarfile.open(bundle_out, "w:gz") as tf:
        for fname in keep_files:
            fp = out_dir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"Expected output file missing: {fp}")
            tf.add(fp, arcname=fname)

    print(
        f"Stage 3B complete! Packaged {bundle_out} ({bundle_out.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
