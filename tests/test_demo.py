"""Unit tests for offline inference, visualization, and reporting in src/demo.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.demo import (  # noqa: E402
    DemoModelRegistry,
    benchmark_cpu_latency,
    build_comparison_table,
    get_demo_model,
    load_checkpoint,
    overlay_mask_on_image,
    plot_3x3_random_overlays,
    plot_confusion_matrix_panel,
    plot_loss_curves,
    predict_and_display,
)
from src.models import build_model  # noqa: E402


@pytest.fixture
def synthetic_cub_env(tmp_path: Path):
    """Create a tiny self-contained CUB-style dataset, manifest, and dummy checkpoint."""
    data_root = tmp_path / "data"
    img_dir = data_root / "CUB_200_2011" / "images" / "001.Test_Bird"
    seg_dir = data_root / "segmentations" / "001.Test_Bird"
    img_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)

    num_classes = 4
    classes = [
        {
            "class_id": i + 1,
            "label": i,
            "raw_name": f"{i + 1:03d}.Species_{i}",
            "display_name": f"species {i}",
        }
        for i in range(num_classes)
    ]
    class_names = [c["display_name"] for c in classes]

    records = []
    rng = np.random.default_rng(123)
    for idx in range(12):
        h, w = (90 + idx * 5, 130) if idx % 2 == 0 else (140, 95 + idx * 3)
        img_arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
        mask_arr = np.zeros((h, w), dtype=np.uint8)
        mask_arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        mask_arr[1, 1] = 100  # below 128 threshold -> must be treated as background

        img_name = f"bird_{idx:02d}.jpg"
        mask_name = f"bird_{idx:02d}.png"
        Image.fromarray(img_arr).save(img_dir / img_name)
        Image.fromarray(mask_arr).save(seg_dir / mask_name)

        split = "train" if idx < 10 else "test"
        records.append(
            {
                "image_id": idx + 1,
                "rel_image_path": f"CUB_200_2011/images/001.Test_Bird/{img_name}",
                "rel_mask_path": f"segmentations/001.Test_Bird/{mask_name}",
                "class_id": (idx % num_classes) + 1,
                "label": idx % num_classes,
                "split": split,
            }
        )

    manifest = {
        "seed": 42,
        "manifest_sha256": "dummy_sha",
        "counts": {"train": 10, "val": 0, "test": 2},
        "num_classes": num_classes,
        "classes": classes,
        "records": records,
    }
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    model = build_model("base_unet", num_classes=num_classes, pretrained=False, base_ch=8)
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch": "base_unet",
            "model_kwargs": {"base_ch": 8},
            "img_size": 64,
            "class_names": class_names,
            "manifest_sha256": "dummy_sha",
            "best_epoch": 1,
            "best_val_metrics": {"top1_acc": 0.5, "miou": 0.6},
        },
        ckpt_path,
    )
    return {
        "data_root": data_root,
        "manifest_path": manifest_path,
        "ckpt_path": ckpt_path,
        "class_names": class_names,
    }


def test_overlay_mask_on_image():
    img = np.full((10, 10, 3), 100, dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.float32)
    mask[2:5, 2:5] = 1.0

    out = overlay_mask_on_image(img, mask, color=(220, 40, 40), alpha=0.5)
    assert out.dtype == np.uint8
    assert out.shape == (10, 10, 3)
    # Background untouched
    assert np.array_equal(out[0, 0], np.array([100, 100, 100], dtype=np.uint8))
    # Foreground blended: 0.5 * 100 + 0.5 * [220, 40, 40] = [160, 70, 70]
    assert np.array_equal(out[3, 3], np.array([160, 70, 70], dtype=np.uint8))


def test_load_checkpoint_offline(synthetic_cub_env):
    model, meta = load_checkpoint(synthetic_cub_env["ckpt_path"], device="cpu")
    assert not model.training
    assert meta["arch"] == "base_unet"
    assert meta["img_size"] == 64
    assert len(meta["class_names"]) == 4


def test_plot_3x3_random_overlays(synthetic_cub_env, tmp_path: Path):
    save_file = tmp_path / "grid.png"
    fig = plot_3x3_random_overlays(
        synthetic_cub_env["data_root"],
        synthetic_cub_env["manifest_path"],
        split="train",
        seed=42,
        save_path=save_file,
    )
    assert len(fig.axes) == 9
    assert save_file.exists()
    for ax in fig.axes:
        assert ax.get_title() in synthetic_cub_env["class_names"]
    plt.close(fig)


def test_predict_and_display_dataset_index(synthetic_cub_env, tmp_path: Path):
    model, meta = load_checkpoint(synthetic_cub_env["ckpt_path"], device="cpu")
    out_img = tmp_path / "pred_index.png"
    fig, res = predict_and_display(
        model,
        meta,
        index=0,
        data_root=synthetic_cub_env["data_root"],
        manifest_path=synthetic_cub_env["manifest_path"],
        split="test",
        flip_tta=True,
        save_path=out_img,
    )
    assert out_img.exists()
    assert res["original_class"] in synthetic_cub_env["class_names"]
    assert res["predicted_class"] in synthetic_cub_env["class_names"]
    assert len(res["top5_classes"]) == 4  # num_classes=4 < 5
    assert 0.0 <= res["iou"] <= 1.0
    # Test record 0 is idx=10 -> even -> (90 + 50, 130) = (140, 130)
    assert res["orig_shape"] == (140, 130)

    assert len(fig.axes) == 3
    xlabels = [ax.get_xlabel() for ax in fig.axes]
    assert xlabels == [
        "Original image",
        "Image + True mask overlay",
        "Image + Predict mask overlay",
    ]
    suptitle = fig._suptitle.get_text()
    assert f'Original class - "{res["original_class"]}"' in suptitle
    assert f'Predicted class - "{res["predicted_class"]}"' in suptitle
    assert f'IoU - {res["iou"] * 100.0:.1f}%' in suptitle
    plt.close(fig)


def test_predict_and_display_external_portrait_unlabeled(synthetic_cub_env, tmp_path: Path):
    model, meta = load_checkpoint(synthetic_cub_env["ckpt_path"], device="cpu")
    portrait_path = tmp_path / "external_portrait.png"
    portrait_arr = np.full((180, 120, 3), 128, dtype=np.uint8)
    Image.fromarray(portrait_arr).save(portrait_path)

    fig, res = predict_and_display(
        model,
        meta,
        image_path=portrait_path,
        device="cpu",
    )
    assert res["original_class"] is None
    assert res["iou"] is None
    assert res["orig_shape"] == (180, 120)
    assert res["predicted_class"] in synthetic_cub_env["class_names"]

    assert len(fig.axes) == 3
    xlabels = [ax.get_xlabel() for ax in fig.axes]
    assert xlabels == [
        "Original image",
        "Image + True mask overlay",
        "Image + Predict mask overlay",
    ]
    mid_texts = [t.get_text() for t in fig.axes[1].texts]
    assert "True mask unavailable" in mid_texts
    suptitle = fig._suptitle.get_text()
    assert 'Original class - "Unavailable"' in suptitle
    assert "IoU - Unavailable" in suptitle
    plt.close(fig)


def test_loss_curves_cm_and_comparison_table(tmp_path: Path):
    exp_dir = tmp_path / "experiments"
    run_dir = exp_dir / "run_a"
    run_dir.mkdir(parents=True)
    receipt_path = run_dir / "receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "run_name": "run_a",
                "config": {
                    "arch": "base_unet",
                    "pretrained": True,  # CLI default for scratch arch
                    "resolved_pretrained": False,
                    "img_size": 256,
                    "epochs": 2,
                },
                "model_info": {"total_params": 1000, "trainable_params": 1000},
                "best_epoch": 2,
                "best_val_metrics": {
                    "top1_acc": 0.4,
                    "top5_acc": 0.7,
                    "macro_precision": 0.35,
                    "macro_recall": 0.36,
                    "macro_f1": 0.35,
                    "miou": 0.55,
                    "fg_iou": 0.50,
                },
                "test_metrics": {
                    "top1_acc": 0.38,
                    "top5_acc": 0.68,
                    "macro_precision": 0.33,
                    "macro_recall": 0.34,
                    "macro_f1": 0.335,
                    "miou": 0.54,
                    "fg_iou": 0.49,
                },
                "elapsed_sec": 12.5,
                "peak_vram_mb": 512.0,
                "epoch_history": [
                    {
                        "epoch": 1,
                        "train_total_loss": 2.0,
                        "val_total_loss": 1.8,
                        "train_ce_loss": 1.2,
                        "val_ce_loss": 1.1,
                        "train_seg_loss": 0.8,
                        "val_seg_loss": 0.7,
                    },
                    {
                        "epoch": 2,
                        "train_total_loss": 1.5,
                        "val_total_loss": 1.4,
                        "train_ce_loss": 0.9,
                        "val_ce_loss": 0.85,
                        "train_seg_loss": 0.6,
                        "val_seg_loss": 0.55,
                    },
                ],
            }
        )
    )

    fig_loss = plot_loss_curves({"Base U-Net": receipt_path})
    assert len(fig_loss.axes) == 3
    plt.close(fig_loss)

    cm = np.eye(50, dtype=np.int64) * 5
    cm[0, 1] = 4
    cm[2, 3] = 2
    names = [f"bird_{i}" for i in range(50)]
    fig_cm = plot_confusion_matrix_panel(cm, names, title="Test CM", top_k=5)
    # 2 main axes + 1 colorbar axis = 3 axes
    assert len(fig_cm.axes) == 3
    plt.close(fig_cm)

    table = build_comparison_table(exp_dir)
    row = table[0] if isinstance(table, list) else table.iloc[0].to_dict()
    assert len(table) == 1
    assert row["run_name"] == "run_a"
    assert row["pretrained"] is False
    assert row["val_top1_acc"] == 0.4
    assert row["test_macro_precision"] == 0.33
    assert row["test_macro_recall"] == 0.34
    assert row["test_macro_f1"] == 0.335


def test_demo_model_registry_and_cpu_latency(synthetic_cub_env, tmp_path: Path):
    num_classes = len(synthetic_cub_env["class_names"])
    attn_model = build_model("attention_unet", num_classes=num_classes, pretrained=False, base_ch=8)
    attn_ckpt = tmp_path / "attn_best.pt"
    torch.save(
        {
            "model_state_dict": attn_model.state_dict(),
            "arch": "attention_unet",
            "model_kwargs": {"base_ch": 8},
            "img_size": 96,
            "class_names": synthetic_cub_env["class_names"],
            "manifest_sha256": "dummy_sha",
            "best_epoch": 1,
            "best_val_metrics": {"top1_acc": 0.6, "miou": 0.7},
        },
        attn_ckpt,
    )

    ckpt_paths = {
        "base_unet": synthetic_cub_env["ckpt_path"],
        "attention_unet": attn_ckpt,
    }
    registry = DemoModelRegistry(ckpt_paths, device="cpu")
    assert registry.keys() == ["base_unet", "attention_unet"]

    m1, meta1 = registry.get("base_unet")
    m1_again, _ = registry.get("base_unet")
    assert m1 is m1_again
    assert meta1["img_size"] == 64

    m2, meta2 = registry.get("attention_unet")
    assert m2 is not m1
    assert meta2["img_size"] == 96

    fig, res = registry.predict(
        "attention_unet",
        index=0,
        data_root=synthetic_cub_env["data_root"],
        manifest_path=synthetic_cub_env["manifest_path"],
        split="test",
    )
    assert res["orig_shape"] == (140, 130)
    assert len(res["top5_classes"]) == num_classes
    plt.close(fig)

    g1, _ = get_demo_model("base_unet", ckpt_paths, device="cpu")
    g1_again, _ = get_demo_model("base_unet", ckpt_paths, device="cpu")
    assert g1 is g1_again

    lat_single = benchmark_cpu_latency(m1, img_size=64, warmup=1, runs=3, flip_tta=False)
    assert lat_single["runs"] == 3
    assert lat_single["img_size"] == 64
    assert lat_single["flip_tta"] is False
    assert lat_single["median_ms"] > 0.0
    assert lat_single["p95_ms"] >= lat_single["median_ms"]

    lat_tta = benchmark_cpu_latency(m1, img_size=64, warmup=1, runs=3, flip_tta=True)
    assert lat_tta["flip_tta"] is True
    assert lat_tta["median_ms"] > 0.0
