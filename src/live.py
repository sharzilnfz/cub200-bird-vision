"""Resolve optional annotations and run saved CUB models on a file or folder."""
from pathlib import Path
import hashlib
import json
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from src.demo import DemoModelRegistry
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXP = ROOT / "experiments"
CORE = ["core_base_unet", "core_attention_unet", "stage6_finalist"]


def photos(source):
    source = Path(source).expanduser()
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    return sorted(p for p in source.iterdir() if p.is_file() and not p.name.startswith(".")
                  and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


def annotations(photo, label=None, mask=None, match=True):
    """Only a unique byte-for-byte match can supply missing annotations."""
    if match:
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        ids = json.loads((DATA / "photo_ids.json").read_text()).get(digest, [])
        if len(ids) == 1:
            manifest = json.loads((DATA / "split_manifest.json").read_text())
            record = next(r for r in manifest["records"] if r["image_id"] == ids[0])
            names = {c["label"]: c["display_name"] for c in manifest["classes"]}
            print("Exact CUB match", ids[0], record["split"])
            label = label or names[record["label"]]
            mask = mask or DATA / record["rel_mask_path"]
        else:
            print("No unique CUB match. Using supplied annotations only.")
    return dict(image_path=photo, true_class=label, true_mask_path=mask)


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt
    roster = json.loads((EXP / "sealed_test_eval/roster_manifest.json").read_text())
    paths = {r["name"]: ROOT / Path(r["checkpoint_rel_path"]).relative_to("project")
             for r in roster["checkpoints"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "Incoming")
    parser.add_argument("--models", nargs="+", choices=list(paths), default=CORE)
    parser.add_argument("--label")
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--no-match", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "Predictions")
    args = parser.parse_args()
    files = photos(args.source)
    if not files:
        parser.error("No photos found. Add a JPEG or PNG to Incoming or pass a photo path.")
    if len(files) != 1 and (args.label or args.mask):
        parser.error("Supply annotations with one image at a time.")
    registry = DemoModelRegistry(paths, device="cpu")
    failed = []
    for photo in files:
        try:
            with Image.open(photo) as image:
                image.load()
        except OSError as error:
            print(photo.name, error)
            failed.append(photo.name)
            continue
        inputs = annotations(photo, args.label, args.mask, not args.no_match)
        for key in args.models:
            output = args.out / f"{photo.name}.{key}.png"
            fig, result = registry.predict(key, save_path=output, **inputs)
            plt.close(fig)
            print(output, result["predicted_class"], "IoU", result["iou"])
    if failed:
        raise SystemExit(f"Unreadable files: {failed}")
