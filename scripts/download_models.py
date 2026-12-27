"""Restore the demo checkpoints, or all training snapshots with --all."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/sharzilnfz/cub200-bird-vision/releases/download/v1.0/"
DEMO = {"core_base_unet", "core_attention_unet", "stage6_finalist"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(relative, expected):
    target = ROOT / relative
    if target.is_file() and checksum(target) == expected:
        print("Verified", relative)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", relative, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        part = Path(temp) / "checkpoint"
        with urlopen(RELEASE + relative.replace("/", "--") + "?download=1", timeout=120) as response:
            with part.open("wb") as output:
                shutil.copyfileobj(response, output)
        if checksum(part) != expected:
            raise ValueError(f"Checksum mismatch for {relative}")
        part.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="All 28 files")
    group.add_argument("--evaluated", action="store_true", help="Ten evaluated models")
    args = parser.parse_args()
    roster = json.loads((ROOT / "experiments/sealed_test_eval/roster_manifest.json").read_text())
    wanted = {r["checkpoint_rel_path"].removeprefix("project/") for r in roster["checkpoints"]
              if args.evaluated or r["name"] in DEMO}
    for line in (ROOT / "experiments/CHECKPOINTS.txt").read_text().splitlines():
        digest, path = line.split()
        if args.all or path in wanted:
            restore(path, digest)
