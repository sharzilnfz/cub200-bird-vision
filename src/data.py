"""Data loading, atomic archive extraction, letterbox padding, and paired augmentations for CUB-200-2011."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import random
import tarfile
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def ensure_cub_extracted(data_root: str | Path, work_tmp: str | Path = "/tmp/cub_data") -> Path:
    """Return directory containing `CUB_200_2011/` and `segmentations/`, extracting `.tgz` once if needed."""
    root = Path(data_root)
    if (root / "CUB_200_2011").is_dir() and (root / "segmentations").is_dir():
        return root

    work_dir = Path(work_tmp)
    ready_file = work_dir / ".ready"
    if ready_file.is_file() and (work_dir / "CUB_200_2011").is_dir() and (work_dir / "segmentations").is_dir():
        return work_dir

    cub_tgz = root / "CUB_200_2011.tgz"
    seg_tgz = root / "segmentations.tgz"
    if not (cub_tgz.is_file() and seg_tgz.is_file()):
        raise FileNotFoundError(
            f"Neither extracted CUB directories nor .tgz archives found under {root}"
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    lock_path = work_dir / ".extract.lock"
    with lock_path.open("w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (
                ready_file.is_file()
                and (work_dir / "CUB_200_2011").is_dir()
                and (work_dir / "segmentations").is_dir()
            ):
                return work_dir

            extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            for archive in (cub_tgz, seg_tgz):
                with tarfile.open(archive, "r:gz") as tf:
                    tf.extractall(work_dir, **extract_kwargs)

            if not ((work_dir / "CUB_200_2011").is_dir() and (work_dir / "segmentations").is_dir()):
                raise RuntimeError(f"Extraction into {work_dir} did not produce expected directories")

            tmp_ready = work_dir / ".ready.tmp"
            tmp_ready.write_text("ready\n", encoding="utf-8")
            tmp_ready.replace(ready_file)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    return work_dir


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load split manifest JSON (supports `.json` and `.json.gz`)."""
    path = Path(manifest_path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def verify_manifest_hash(manifest: dict[str, Any]) -> str:
    """Verify `manifest_sha256` against canonical sorted JSON of `records`, raising ValueError on mismatch."""
    expected = manifest.get("manifest_sha256")
    records = manifest.get("records")
    if not expected or records is None:
        raise ValueError("Manifest missing 'manifest_sha256' or 'records'")
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    if actual != expected:
        raise ValueError(f"Manifest SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def binarize_mask(mask_arr: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Convert raw segmentation mask array into float32 `{0.0, 1.0}` where `mask_arr >= threshold`."""
    arr = np.asarray(mask_arr)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return (arr >= threshold).astype(np.float32)


def letterbox_image_and_mask(
    image: Image.Image, mask: np.ndarray | None, img_size: int
) -> tuple[Image.Image, np.ndarray | None, np.ndarray, dict[str, int]]:
    """Aspect-preserving resize to `max(H, W) == img_size` + symmetric padding to `(img_size, img_size)`."""
    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    orig_w, orig_h = rgb_image.size
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image dimensions: {(orig_w, orig_h)}")

    if orig_h >= orig_w:
        new_h = int(img_size)
        new_w = max(1, int(round(orig_w * img_size / orig_h)))
    else:
        new_w = int(img_size)
        new_h = max(1, int(round(orig_h * img_size / orig_w)))

    pad_top = (img_size - new_h) // 2
    pad_bottom = img_size - new_h - pad_top
    pad_left = (img_size - new_w) // 2
    pad_right = img_size - new_w - pad_left

    resized_img = rgb_image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    padded_img = Image.new("RGB", (img_size, img_size), (0, 0, 0))
    padded_img.paste(resized_img, (pad_left, pad_top))

    valid_mask = np.zeros((img_size, img_size), dtype=np.float32)
    valid_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = 1.0

    padded_mask: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        if mask_arr.dtype == np.bool_:
            bin_mask = mask_arr.astype(np.float32)
        elif np.issubdtype(mask_arr.dtype, np.floating) and (mask_arr.size == 0 or float(mask_arr.max()) <= 1.0):
            bin_mask = (mask_arr >= 0.5).astype(np.float32)
        elif np.issubdtype(mask_arr.dtype, np.integer) and (mask_arr.size == 0 or int(mask_arr.max()) <= 1):
            bin_mask = (mask_arr > 0).astype(np.float32)
        else:
            bin_mask = binarize_mask(mask_arr, threshold=128)
        mask_u8 = (bin_mask > 0.5).astype(np.uint8)
        resized_mask = Image.fromarray(mask_u8, mode="L").resize((new_w, new_h), resample=Image.Resampling.NEAREST)
        padded_mask = np.zeros((img_size, img_size), dtype=np.float32)
        padded_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = np.asarray(
            resized_mask, dtype=np.float32
        )

    meta = {
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "new_h": int(new_h),
        "new_w": int(new_w),
        "pad_top": int(pad_top),
        "pad_bottom": int(pad_bottom),
        "pad_left": int(pad_left),
        "pad_right": int(pad_right),
        "img_size": int(img_size),
    }
    return padded_img, padded_mask, valid_mask, meta


def unpad_mask(mask_hw: np.ndarray, meta: dict[str, int], mode: str = "bilinear") -> np.ndarray:
    """Crop letterbox padding using `meta` and resize cleanly back to `(orig_h, orig_w)` as float32."""
    arr = np.asarray(mask_hw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask [H, W], got shape {arr.shape}")

    pad_top = int(meta["pad_top"])
    pad_left = int(meta["pad_left"])
    new_h = int(meta["new_h"])
    new_w = int(meta["new_w"])
    orig_h = int(meta["orig_h"])
    orig_w = int(meta["orig_w"])

    cropped = arr[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    t = torch.from_numpy(cropped).unsqueeze(0).unsqueeze(0)
    if mode == "bilinear":
        resized = F.interpolate(t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    elif mode == "nearest":
        resized = F.interpolate(t, size=(orig_h, orig_w), mode="nearest")
    else:
        raise ValueError(f"Unsupported interpolation mode: {mode!r}")
    return resized.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


class PairedTransform:
    """Paired deterministic letterbox + optional train augmentations for image, mask, and valid_mask."""

    def __init__(self, img_size: int, is_train: bool, aug_strength: str = "standard") -> None:
        if aug_strength not in {"standard", "strong"}:
            raise ValueError(f"Unsupported aug_strength: {aug_strength!r}")
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.aug_strength = aug_strength

        if aug_strength == "strong":
            self.degrees = (-25.0, 25.0)
            self.translate = (0.10, 0.10)
            self.scale_range = (0.80, 1.20)
            self.shear = (-8.0, 8.0)
            self.color_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08)
            self.random_erasing = transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)
        else:
            self.degrees = (-15.0, 15.0)
            self.translate = (0.08, 0.08)
            self.scale_range = (0.90, 1.10)
            self.shear = None
            self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
            self.random_erasing = None

    def __call__(
        self, image: Image.Image, mask: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, int]]:
        padded_img, padded_mask, valid_mask, meta = letterbox_image_and_mask(image, mask, self.img_size)

        img_t = TF.to_tensor(padded_img)
        valid_t = torch.from_numpy(valid_mask).unsqueeze(0)
        mask_t = torch.from_numpy(padded_mask).unsqueeze(0) if padded_mask is not None else None

        if self.is_train:
            if random.random() < 0.5:
                img_t = TF.hflip(img_t)
                valid_t = TF.hflip(valid_t)
                if mask_t is not None:
                    mask_t = TF.hflip(mask_t)

            angle, translations, scale, shear = transforms.RandomAffine.get_params(
                self.degrees,
                self.translate,
                self.scale_range,
                self.shear,
                [self.img_size, self.img_size],
            )
            img_t = TF.affine(
                img_t,
                angle=angle,
                translate=list(translations),
                scale=scale,
                shear=list(shear),
                interpolation=TF.InterpolationMode.BILINEAR,
                fill=0.0,
            )
            valid_t = TF.affine(
                valid_t,
                angle=angle,
                translate=list(translations),
                scale=scale,
                shear=list(shear),
                interpolation=TF.InterpolationMode.NEAREST,
                fill=0.0,
            )
            if mask_t is not None:
                mask_t = TF.affine(
                    mask_t,
                    angle=angle,
                    translate=list(translations),
                    scale=scale,
                    shear=list(shear),
                    interpolation=TF.InterpolationMode.NEAREST,
                    fill=0.0,
                )

            img_t = self.color_jitter(img_t)

        img_t = TF.normalize(img_t, IMAGENET_MEAN, IMAGENET_STD)
        if self.is_train and self.random_erasing is not None:
            img_t = self.random_erasing(img_t)

        valid_t = (valid_t > 0.5).float()
        if mask_t is not None:
            mask_t = ((mask_t > 0.5) & (valid_t > 0.5)).float()

        return img_t, mask_t, valid_t, meta


class CUBSegmentationDataset(Dataset):
    """CUB-200-2011 dataset returning paired images, binary segmentation masks, valid masks, and species labels."""

    def __init__(
        self,
        data_root: str | Path,
        manifest_path: str | Path,
        split: str,
        img_size: int = 256,
        aug_strength: str = "standard",
        subset_indices: list[int] | None = None,
        is_train: bool | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split {split!r}; expected 'train', 'val', or 'test'")

        self.data_root = ensure_cub_extracted(data_root)
        manifest = load_manifest(manifest_path)
        self.manifest_sha256 = verify_manifest_hash(manifest)
        self.classes = manifest["classes"]

        records = [r for r in manifest["records"] if r["split"] == split]
        if subset_indices is not None:
            records = [records[i] for i in subset_indices]
        self.records = records
        self.split = split

        use_train_aug = (split == "train") if is_train is None else bool(is_train)
        self.transform = PairedTransform(img_size=img_size, is_train=use_train_aug, aug_strength=aug_strength)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img_path = self.data_root / rec["rel_image_path"]
        mask_path = self.data_root / rec["rel_mask_path"]

        with Image.open(img_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as m:
            raw_mask = np.asarray(m.convert("L"))
        bin_mask = binarize_mask(raw_mask, threshold=128)

        img_t, mask_t, valid_t, meta = self.transform(image, bin_mask)
        assert mask_t is not None

        return {
            "image": img_t,
            "mask": mask_t,
            "valid_mask": valid_t,
            "label": int(rec["label"]),
            "image_id": int(rec["image_id"]),
            "meta": meta,
        }


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    data_root: str | Path,
    manifest_path: str | Path,
    img_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 2,
    aug_strength: str = "standard",
    seed: int = 42,
    overfit_n: int | None = None,
) -> dict[str, DataLoader]:
    """Build deterministic DataLoaders for CUB-200-2011 (or overfit sanity train/val loaders)."""
    resolved_root = ensure_cub_extracted(data_root)
    pin = torch.cuda.is_available()
    persistent = num_workers > 0

    if overfit_n is not None:
        subset_idx = list(range(int(overfit_n)))
        train_ds = CUBSegmentationDataset(
            data_root=resolved_root,
            manifest_path=manifest_path,
            split="train",
            img_size=img_size,
            aug_strength=aug_strength,
            subset_indices=subset_idx,
            is_train=False,
        )
        val_ds = CUBSegmentationDataset(
            data_root=resolved_root,
            manifest_path=manifest_path,
            split="train",
            img_size=img_size,
            aug_strength=aug_strength,
            subset_indices=subset_idx,
            is_train=False,
        )
        gen = torch.Generator().manual_seed(seed)
        return {
            "train": DataLoader(
                train_ds,
                batch_size=min(batch_size, len(train_ds)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin,
                persistent_workers=persistent,
                worker_init_fn=_seed_worker,
                generator=gen,
            ),
            "val": DataLoader(
                val_ds,
                batch_size=min(batch_size, len(val_ds)),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin,
                persistent_workers=persistent,
                worker_init_fn=_seed_worker,
            ),
        }

    train_ds = CUBSegmentationDataset(
        data_root=resolved_root,
        manifest_path=manifest_path,
        split="train",
        img_size=img_size,
        aug_strength=aug_strength,
        is_train=True,
    )
    val_ds = CUBSegmentationDataset(
        data_root=resolved_root,
        manifest_path=manifest_path,
        split="val",
        img_size=img_size,
        aug_strength=aug_strength,
        is_train=False,
    )
    test_ds = CUBSegmentationDataset(
        data_root=resolved_root,
        manifest_path=manifest_path,
        split="test",
        img_size=img_size,
        aug_strength=aug_strength,
        is_train=False,
    )

    gen = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persistent,
            worker_init_fn=_seed_worker,
            generator=gen,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persistent,
            worker_init_fn=_seed_worker,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persistent,
            worker_init_fn=_seed_worker,
        ),
    }
