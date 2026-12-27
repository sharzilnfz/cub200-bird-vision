"""Generate stratified train/val/test split manifest for CUB-200-2011."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random


SEED = 42
VAL_PER_CLASS = 5


def compute_records_sha256(records: list[dict]) -> str:
    """Compute SHA-256 of canonical sorted JSON serialization of records."""
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_two_col_txt(path: Path) -> dict[int, str]:
    """Parse space-separated `id value` CUB metadata file."""
    out: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val = line.split(maxsplit=1)
            out[int(key_str)] = val
    return out


def format_display_name(raw_name: str) -> str:
    """Convert e.g. '001.Black_footed_Albatross' to 'Black Footed Albatross'."""
    name_part = raw_name.split(".", 1)[1] if "." in raw_name else raw_name
    return name_part.replace("_", " ")


def build_manifest(data_root: Path, seed: int = SEED, val_per_class: int = VAL_PER_CLASS) -> dict:
    """Build and verify CUB-200-2011 split manifest dictionary."""
    cub_dir = data_root / "CUB_200_2011"
    images_map = parse_two_col_txt(cub_dir / "images.txt")
    labels_map = parse_two_col_txt(cub_dir / "image_class_labels.txt")
    classes_map = parse_two_col_txt(cub_dir / "classes.txt")
    split_map = parse_two_col_txt(cub_dir / "train_test_split.txt")

    if not (len(images_map) == len(labels_map) == len(split_map) == 11788):
        raise ValueError(
            f"Expected 11788 records, got images={len(images_map)}, "
            f"labels={len(labels_map)}, splits={len(split_map)}"
        )
    if len(classes_map) != 200:
        raise ValueError(f"Expected 200 classes, got {len(classes_map)}")

    classes = []
    for class_id in sorted(classes_map):
        raw_name = classes_map[class_id]
        classes.append(
            {
                "class_id": class_id,
                "label": class_id - 1,
                "raw_name": raw_name,
                "display_name": format_display_name(raw_name),
            }
        )

    train_by_class: dict[int, list[int]] = defaultdict(list)
    for image_id in sorted(images_map):
        is_train = int(split_map[image_id])
        class_id = int(labels_map[image_id])
        if is_train == 1:
            train_by_class[class_id].append(image_id)

    rng = random.Random(seed)
    val_ids: set[int] = set()
    for class_id in sorted(classes_map):
        cls_train_ids = train_by_class[class_id]
        if len(cls_train_ids) < val_per_class:
            raise ValueError(
                f"Class {class_id} has only {len(cls_train_ids)} train images, need {val_per_class}"
            )
        chosen = rng.sample(cls_train_ids, val_per_class)
        val_ids.update(chosen)

    records: list[dict] = []
    counts = {"train": 0, "val": 0, "test": 0}

    for image_id in sorted(images_map):
        img_rel = images_map[image_id]
        class_id = int(labels_map[image_id])
        is_train = int(split_map[image_id])

        if is_train == 0:
            split = "test"
        elif image_id in val_ids:
            split = "val"
        else:
            split = "train"

        rel_image_path = f"CUB_200_2011/images/{img_rel}"
        mask_rel = Path(img_rel).with_suffix(".png").as_posix()
        rel_mask_path = f"segmentations/{mask_rel}"

        if not (data_root / rel_image_path).is_file():
            raise FileNotFoundError(f"Missing image file: {data_root / rel_image_path}")
        if not (data_root / rel_mask_path).is_file():
            raise FileNotFoundError(f"Missing mask file: {data_root / rel_mask_path}")

        counts[split] += 1
        records.append(
            {
                "image_id": image_id,
                "rel_image_path": rel_image_path,
                "rel_mask_path": rel_mask_path,
                "class_id": class_id,
                "label": class_id - 1,
                "split": split,
            }
        )

    expected_counts = {"train": 4994, "val": 1000, "test": 5794}
    if counts != expected_counts:
        raise ValueError(f"Unexpected split counts: {counts} != {expected_counts}")

    manifest_sha256 = compute_records_sha256(records)
    return {
        "seed": seed,
        "manifest_sha256": manifest_sha256,
        "counts": counts,
        "num_classes": len(classes),
        "classes": classes,
        "records": records,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Create stratified CUB-200-2011 split manifest.")
    parser.add_argument("--data-root", type=Path, default=project_root / "data")
    parser.add_argument("--out", type=Path, default=project_root / "data" / "split_manifest.json")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = build_manifest(args.data_root, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Wrote {args.out} | counts={manifest['counts']} | "
        f"num_classes={manifest['num_classes']} | sha256={manifest['manifest_sha256']}"
    )


if __name__ == "__main__":
    main()
