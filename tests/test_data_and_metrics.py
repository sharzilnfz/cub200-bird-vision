"""Unit and integration tests for CUB-200-2011 split manifest, data pipeline, and metrics."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
import random
import tarfile

import numpy as np
from PIL import Image
import pytest
import torch

from src.data import (
    CUBSegmentationDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PairedTransform,
    binarize_mask,
    build_dataloaders,
    ensure_cub_extracted,
    letterbox_image_and_mask,
    load_manifest,
    unpad_mask,
    verify_manifest_hash,
)
from src.metrics import (
    MetricTracker,
    compute_image_fg_iou,
    masked_bce_dice_loss,
    paired_bootstrap_ci,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
MANIFEST_PATH = DATA_ROOT / "split_manifest.json"


def test_split_manifest_integrity_and_zero_leakage() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {MANIFEST_PATH}"
    manifest = load_manifest(MANIFEST_PATH)

    assert manifest["seed"] == 42
    assert manifest["num_classes"] == 200
    assert manifest["counts"] == {"train": 4994, "val": 1000, "test": 5794}
    assert len(manifest["classes"]) == 200
    assert len(manifest["records"]) == 11788

    digest = verify_manifest_hash(manifest)
    assert digest == manifest["manifest_sha256"]

    tampered = copy.deepcopy(manifest)
    tampered["records"][0]["split"] = "val" if tampered["records"][0]["split"] != "val" else "train"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest_hash(tampered)

    by_split: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    val_per_class: dict[int, int] = {c: 0 for c in range(200)}
    for rec in manifest["records"]:
        by_split[rec["split"]].add(rec["image_id"])
        assert 0 <= rec["label"] < 200
        assert rec["class_id"] == rec["label"] + 1
        if rec["split"] == "val":
            val_per_class[rec["label"]] += 1

    assert len(by_split["train"]) == 4994
    assert len(by_split["val"]) == 1000
    assert len(by_split["test"]) == 5794
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])
    assert all(cnt == 5 for cnt in val_per_class.values())

    official_test_ids: set[int] = set()
    with (DATA_ROOT / "CUB_200_2011" / "train_test_split.txt").open("r", encoding="utf-8") as f:
        for line in f:
            img_id_s, is_train_s = line.strip().split()
            if int(is_train_s) == 0:
                official_test_ids.add(int(img_id_s))
    assert by_split["test"] == official_test_ids


def test_load_manifest_gzip(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    gz_path = tmp_path / "split_manifest.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(manifest, f)
    loaded = load_manifest(gz_path)
    assert verify_manifest_hash(loaded) == manifest["manifest_sha256"]


def test_ensure_cub_extracted_from_tgz(tmp_path: Path) -> None:
    assert ensure_cub_extracted(DATA_ROOT) == DATA_ROOT

    src_dir = tmp_path / "src_archives"
    src_dir.mkdir()
    staging = tmp_path / "staging"
    (staging / "CUB_200_2011").mkdir(parents=True)
    (staging / "CUB_200_2011" / "dummy.txt").write_text("cub", encoding="utf-8")
    (staging / "segmentations").mkdir(parents=True)
    (staging / "segmentations" / "dummy.png").write_text("seg", encoding="utf-8")

    with tarfile.open(src_dir / "CUB_200_2011.tgz", "w:gz") as tf:
        tf.add(staging / "CUB_200_2011", arcname="CUB_200_2011")
    with tarfile.open(src_dir / "segmentations.tgz", "w:gz") as tf:
        tf.add(staging / "segmentations", arcname="segmentations")

    work_tmp = tmp_path / "work_tmp"
    extracted = ensure_cub_extracted(src_dir, work_tmp=work_tmp)
    assert extracted == work_tmp
    assert (work_tmp / ".ready").is_file()
    assert (work_tmp / "CUB_200_2011" / "dummy.txt").read_text(encoding="utf-8") == "cub"
    assert (work_tmp / "segmentations" / "dummy.png").read_text(encoding="utf-8") == "seg"

    # Second call reuses .ready even if archives are removed
    (src_dir / "CUB_200_2011.tgz").unlink()
    assert ensure_cub_extracted(src_dir, work_tmp=work_tmp) == work_tmp


def test_binarize_mask_threshold() -> None:
    arr = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    out = binarize_mask(arr, threshold=128)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32))

    rgb = np.stack([arr, arr, arr], axis=-1)
    out_rgb = binarize_mask(rgb, threshold=128)
    np.testing.assert_array_equal(out_rgb, out)


@pytest.mark.parametrize("orig_w,orig_h,img_size", [(500, 333, 256), (180, 360, 256), (256, 256, 320)])
def test_letterbox_and_unpad_roundtrip(orig_w: int, orig_h: int, img_size: int) -> None:
    img = Image.new("RGB", (orig_w, orig_h), (120, 80, 40))
    mask = np.zeros((orig_h, orig_w), dtype=np.float32)
    mask[orig_h // 4 : (3 * orig_h) // 4, orig_w // 4 : (3 * orig_w) // 4] = 1.0

    lb_img, lb_mask, valid_mask, meta = letterbox_image_and_mask(img, mask, img_size=img_size)
    assert lb_img.size == (img_size, img_size)
    assert lb_mask is not None and lb_mask.shape == (img_size, img_size)
    assert valid_mask.shape == (img_size, img_size)
    assert valid_mask.dtype == np.float32
    assert set(np.unique(valid_mask).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(lb_mask).tolist()).issubset({0.0, 1.0})

    expected_keys = {
        "orig_h",
        "orig_w",
        "new_h",
        "new_w",
        "pad_top",
        "pad_bottom",
        "pad_left",
        "pad_right",
        "img_size",
    }
    assert set(meta.keys()) == expected_keys
    assert all(isinstance(v, (int, float)) for v in meta.values())
    assert max(meta["new_h"], meta["new_w"]) == img_size
    assert meta["pad_top"] + meta["new_h"] + meta["pad_bottom"] == img_size
    assert meta["pad_left"] + meta["new_w"] + meta["pad_right"] == img_size

    # Valid mask is 1.0 inside resized region and 0.0 outside
    pt, nh, pl, nw = meta["pad_top"], meta["new_h"], meta["pad_left"], meta["new_w"]
    assert np.all(valid_mask[pt : pt + nh, pl : pl + nw] == 1.0)
    assert np.sum(valid_mask) == float(nh * nw)

    # Mask=None works cleanly for inference on unlabeled images
    lb_img2, lb_mask2, valid_mask2, meta2 = letterbox_image_and_mask(img, None, img_size=img_size)
    assert lb_mask2 is None
    assert lb_img2.size == (img_size, img_size)
    np.testing.assert_array_equal(valid_mask2, valid_mask)
    assert meta2 == meta

    # Unpad roundtrip recovers exact original dimensions and >0.95 IoU
    restored = unpad_mask(lb_mask, meta, mode="nearest")
    assert restored.shape == (orig_h, orig_w)
    assert restored.dtype == np.float32
    iou = compute_image_fg_iou(restored, mask)
    assert iou > 0.95

    restored_bilin = unpad_mask(lb_mask, meta, mode="bilinear")
    assert restored_bilin.shape == (orig_h, orig_w)
    assert restored_bilin.dtype == np.float32
    assert compute_image_fg_iou(restored_bilin, mask) > 0.95


def test_letterbox_accepts_prebinarized_uint8_bool_and_raw_masks() -> None:
    img = Image.new("RGB", (64, 48), (10, 20, 30))

    u8_bin = np.zeros((48, 64), dtype=np.uint8)
    u8_bin[12:36, 16:48] = 1
    _, lb_u8, _, _ = letterbox_image_and_mask(img, u8_bin, img_size=64)
    assert lb_u8 is not None and lb_u8.sum() > 0.0

    bool_mask = u8_bin.astype(bool)
    _, lb_bool, _, _ = letterbox_image_and_mask(img, bool_mask, img_size=64)
    assert lb_bool is not None
    np.testing.assert_array_equal(lb_u8, lb_bool)

    raw_u8 = np.zeros((48, 64), dtype=np.uint8)
    raw_u8[12:36, 16:48] = 255
    raw_u8[0:4, 0:4] = 127  # below threshold 128 -> must stay 0
    _, lb_raw, _, _ = letterbox_image_and_mask(img, raw_u8, img_size=64)
    assert lb_raw is not None
    np.testing.assert_array_equal(lb_raw, lb_u8)


def test_paired_transform_determinism_and_alignment() -> None:
    img_arr = np.zeros((160, 240, 3), dtype=np.uint8)
    img_arr[:, :120] = [200, 50, 50]
    img = Image.fromarray(img_arr, mode="RGB")
    mask = np.zeros((160, 240), dtype=np.float32)
    mask[30:130, 40:100] = 1.0

    val_tf = PairedTransform(img_size=128, is_train=False)
    out1 = val_tf(img, mask)
    out2 = val_tf(img, mask)
    assert torch.equal(out1[0], out2[0])
    assert torch.equal(out1[1], out2[1])
    assert torch.equal(out1[2], out2[2])
    assert out1[3] == out2[3]

    for strength in ("standard", "strong"):
        random.seed(123)
        torch.manual_seed(123)
        train_tf = PairedTransform(img_size=128, is_train=True, aug_strength=strength)
        img_t, mask_t, valid_t, _ = train_tf(img, mask)
        assert img_t.shape == (3, 128, 128)
        assert mask_t is not None and mask_t.shape == (1, 128, 128)
        assert valid_t.shape == (1, 128, 128)
        assert set(torch.unique(mask_t).tolist()).issubset({0.0, 1.0})
        assert set(torch.unique(valid_t).tolist()).issubset({0.0, 1.0})
        # Foreground mask must never exist outside valid_mask
        assert torch.all(mask_t <= valid_t)


def test_dataset_and_dataloaders_real_cub() -> None:
    ds_val = CUBSegmentationDataset(DATA_ROOT, MANIFEST_PATH, split="val", img_size=256)
    assert len(ds_val) == 1000
    sample = ds_val[0]
    assert set(sample.keys()) == {"image", "mask", "valid_mask", "label", "image_id", "meta"}
    assert sample["image"].shape == (3, 256, 256)
    assert sample["mask"].shape == (1, 256, 256)
    assert sample["valid_mask"].shape == (1, 256, 256)
    assert isinstance(sample["label"], int) and 0 <= sample["label"] < 200
    assert isinstance(sample["image_id"], int)
    assert isinstance(sample["meta"], dict)

    # Normalization sanity check on valid region
    assert len(IMAGENET_MEAN) == 3 and len(IMAGENET_STD) == 3

    overfit_loaders = build_dataloaders(
        DATA_ROOT,
        MANIFEST_PATH,
        img_size=128,
        batch_size=4,
        num_workers=0,
        seed=42,
        overfit_n=8,
    )
    assert set(overfit_loaders.keys()) == {"train", "val"}
    assert len(overfit_loaders["train"].dataset) == 8
    assert len(overfit_loaders["val"].dataset) == 8
    train_ids = {r["image_id"] for r in overfit_loaders["train"].dataset.records}
    val_ids = {r["image_id"] for r in overfit_loaders["val"].dataset.records}
    assert train_ids == val_ids

    batch = next(iter(overfit_loaders["val"]))
    assert batch["image"].shape == (4, 3, 128, 128)
    assert batch["mask"].shape == (4, 1, 128, 128)
    assert batch["valid_mask"].shape == (4, 1, 128, 128)
    assert batch["label"].shape == (4,)
    assert batch["image_id"].shape == (4,)

    full_loaders = build_dataloaders(DATA_ROOT, MANIFEST_PATH, img_size=256, batch_size=32, num_workers=0)
    assert len(full_loaders["train"].dataset) == 4994
    assert len(full_loaders["val"].dataset) == 1000
    assert len(full_loaders["test"].dataset) == 5794


def test_masked_bce_dice_loss_ignores_padding_and_runs_fp32() -> None:
    torch.manual_seed(0)
    logits_a = torch.randn(2, 1, 16, 16, requires_grad=True)
    targets_a = torch.randint(0, 2, (2, 1, 16, 16)).float()
    valid = torch.zeros(2, 1, 16, 16)
    valid[:, :, 3:13, 2:14] = 1.0

    logits_b = logits_a.detach().clone()
    logits_b[valid == 0] = 50.0  # extreme garbage in padding
    logits_b.requires_grad_(True)

    targets_b = targets_a.clone()
    targets_b[valid == 0] = 1.0 - targets_b[valid == 0]

    loss_a, bce_a, dice_a = masked_bce_dice_loss(logits_a, targets_a, valid)
    loss_b, bce_b, dice_b = masked_bce_dice_loss(logits_b, targets_b, valid)

    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    assert torch.allclose(bce_a, bce_b, atol=1e-6)
    assert torch.allclose(dice_a, dice_b, atol=1e-6)

    loss_a.backward()
    assert logits_a.grad is not None
    assert torch.all(logits_a.grad[valid == 0] == 0.0)
    assert torch.any(logits_a.grad[valid > 0.5] != 0.0)

    # Autocast compatibility check
    logits_c = torch.randn(2, 1, 16, 16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss_c, bce_c, dice_c = masked_bce_dice_loss(logits_c, targets_a, valid)
    assert dice_c.dtype == torch.float32
    assert torch.isfinite(loss_c) and torch.isfinite(bce_c) and torch.isfinite(dice_c)


def test_compute_image_fg_iou_and_metric_tracker() -> None:
    # Empty union -> 1.0
    empty = np.zeros((8, 8), dtype=np.float32)
    assert compute_image_fg_iou(empty, empty) == 1.0

    one_fg = empty.copy()
    one_fg[2:4, 2:4] = 1.0
    assert compute_image_fg_iou(one_fg, empty) == 0.0

    # Valid mask excludes padding mistakes
    valid = np.zeros((8, 8), dtype=np.float32)
    valid[2:6, 2:6] = 1.0
    pred = np.zeros((8, 8), dtype=np.float32)
    pred[0:2, 0:2] = 1.0  # outside valid
    pred[2:4, 2:4] = 1.0  # inside valid
    true = np.zeros((8, 8), dtype=np.float32)
    true[2:4, 2:4] = 1.0
    assert compute_image_fg_iou(pred, true, valid_mask=valid) == 1.0

    tracker = MetricTracker(num_classes=200)
    # Batch of 2 images
    mask_logits = torch.full((2, 1, 4, 4), -10.0)
    mask_targets = torch.zeros(2, 1, 4, 4)
    valid_mask = torch.zeros(2, 1, 4, 4)
    valid_mask[:, :, :2, :2] = 1.0  # 4 valid pixels per image

    # Image 0: 2 fg true, 2 fg pred exact match; garbage in padding
    mask_targets[0, 0, 0, :2] = 1.0
    mask_logits[0, 0, 0, :2] = 10.0
    mask_logits[0, 0, 3, 3] = 10.0  # padding FP must be ignored!

    # Image 1: 2 fg true, 1 TP + 1 FN (iou = 0.5)
    mask_targets[1, 0, 0, :2] = 1.0
    mask_logits[1, 0, 0, 0] = 10.0

    class_logits = torch.zeros(2, 200)
    class_logits[0, 3] = 5.0  # correct for label 3
    class_logits[1, 7] = 5.0  # wrong pred 7 for label 5; put 5 in top5
    class_logits[1, 5] = 3.0
    labels = torch.tensor([3, 5], dtype=torch.long)

    tracker.update(mask_logits, mask_targets, valid_mask, class_logits, labels, image_ids=[101, 102])
    res = tracker.compute()

    # Global fg: TP=3, FP=0, FN=1 -> 3/4 = 0.75; bg: TP=4, FP=1, FN=0 -> 4/5 = 0.80
    assert res["fg_iou"] == pytest.approx(0.75)
    assert res["bg_iou"] == pytest.approx(0.80)
    assert res["miou"] == pytest.approx(0.775)
    assert res["mean_per_image_fg_iou"] == pytest.approx(0.75)
    assert res["top1_acc"] == pytest.approx(0.5)
    assert res["top5_acc"] == pytest.approx(1.0)
    assert res["confusion_matrix"].shape == (200, 200)
    assert res["confusion_matrix"].dtype == np.int64
    assert res["confusion_matrix"][3, 3] == 1
    assert res["confusion_matrix"][5, 7] == 1
    assert res["top_confused_pairs"] == [{"true_label": 5, "pred_label": 7, "count": 1}]
    assert res["per_image"]["image_ids"].tolist() == [101, 102]
    assert res["per_image"]["y_true"].tolist() == [3, 5]
    assert res["per_image"]["y_pred"].tolist() == [3, 7]
    assert res["per_image"]["top5_preds"].shape == (2, 5)
    assert 0.0 <= res["macro_f1"] <= 1.0


def test_paired_bootstrap_ci() -> None:
    same = np.array([0.5, 0.6, 0.7, 0.8])
    res_same = paired_bootstrap_ci(same, same, n_boot=500, seed=42)
    assert res_same["mean_diff"] == 0.0
    assert res_same["ci_low"] == 0.0
    assert res_same["ci_high"] == 0.0

    rng = np.random.default_rng(7)
    a = np.linspace(0.6, 0.9, 50)
    b = a - (0.1 + rng.normal(0.0, 0.02, size=50))
    res_pos = paired_bootstrap_ci(a, b, n_boot=1000, seed=42)
    assert res_pos["mean_diff"] > 0.05
    assert res_pos["ci_low"] > 0.0
    assert res_pos["ci_high"] > res_pos["ci_low"]
    assert res_pos["p_value"] < 0.01
