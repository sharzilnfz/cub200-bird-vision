"""Offline Mac-CPU-ready inference, visualization, and reporting utilities for CUB-200-2011."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

try:
    from src.data import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        binarize_mask,
        ensure_cub_extracted,
        letterbox_image_and_mask,
        load_manifest,
        unpad_mask,
    )
    from src.metrics import compute_image_fg_iou
    from src.models import build_model
except ImportError:  # pragma: no cover - fallback when project/src is on sys.path
    from data import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        binarize_mask,
        ensure_cub_extracted,
        letterbox_image_and_mask,
        load_manifest,
        unpad_mask,
    )
    from metrics import compute_image_fg_iou
    from models import build_model


def _save_fig(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")


def load_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved checkpoint offline (`pretrained=False`) and set eval mode."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model_kwargs = dict(ckpt.get("model_kwargs") or {})
    class_names = list(ckpt.get("class_names") or [])

    kw_num_classes = model_kwargs.pop("num_classes", None)
    model_kwargs.pop("pretrained", None)
    num_classes = int(
        ckpt.get("num_classes")
        or (len(class_names) if class_names else (kw_num_classes or 200))
    )

    model = build_model(
        arch=arch,
        num_classes=num_classes,
        pretrained=False,
        **model_kwargs,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    ckpt_meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, ckpt_meta


def overlay_mask_on_image(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    color: tuple[int, int, int] = (220, 40, 40),
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a translucent colored mask onto an RGB image where binary_mask > 0.5."""
    img = np.asarray(image_rgb)
    if np.issubdtype(img.dtype, np.floating) and img.size > 0 and img.max() <= 1.0:
        img_f = img.astype(np.float32) * 255.0
    else:
        img_f = img.astype(np.float32)

    mask_2d = np.squeeze(np.asarray(binary_mask))
    mask_bool = mask_2d > 0.5

    out = img_f.copy()
    if mask_bool.any():
        color_arr = np.asarray(color, dtype=np.float32)
        a = float(alpha)
        out[mask_bool] = (1.0 - a) * out[mask_bool] + a * color_arr
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def plot_3x3_random_overlays(
    data_root: str | Path,
    manifest_path: str | Path,
    split: str = "train",
    seed: int = 42,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot 9 random images from a split in a 3x3 grid with red binary mask overlays."""
    root = ensure_cub_extracted(data_root)
    manifest = load_manifest(manifest_path)
    records = [r for r in manifest["records"] if r["split"] == split]
    if not records:
        raise ValueError(f"No records found for split={split!r}")

    label_to_name = {
        int(c["label"]): c["display_name"] for c in manifest["classes"]
    }
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(records), size=9, replace=len(records) < 9)

    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    for ax, idx in zip(axes.flat, chosen):
        rec = records[int(idx)]
        img = np.asarray(Image.open(root / rec["rel_image_path"]).convert("RGB"))
        mask_raw = np.asarray(Image.open(root / rec["rel_mask_path"]).convert("L"))
        binary_mask = binarize_mask(mask_raw, threshold=128)
        overlaid = overlay_mask_on_image(img, binary_mask)

        ax.imshow(overlaid)
        ax.set_title(label_to_name.get(int(rec["label"]), str(rec["label"])), fontsize=11)
        ax.axis("off")

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def _load_binary_mask(mask_path: str | Path, target_hw: tuple[int, int]) -> np.ndarray:
    mask_img = Image.open(mask_path).convert("L")
    if mask_img.size != (target_hw[1], target_hw[0]):
        mask_img = mask_img.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST)
    return binarize_mask(np.asarray(mask_img), threshold=128)


def predict_and_display(
    model: nn.Module,
    ckpt_meta: dict[str, Any],
    *,
    index: int | None = None,
    data_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    split: str = "test",
    image_path: str | Path | None = None,
    true_class: str | None = None,
    true_mask_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    flip_tta: bool = False,
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Run deterministic inference on a dataset index or external image and plot 3 panels."""
    if (index is None) == (image_path is None):
        raise ValueError("Specify exactly one of `index` or `image_path`.")

    resolved_true_class = true_class
    true_mask_file: Path | None = Path(true_mask_path) if true_mask_path is not None else None

    if index is not None:
        if data_root is None or manifest_path is None:
            raise ValueError("`data_root` and `manifest_path` are required when `index` is set.")
        root = ensure_cub_extracted(data_root)
        manifest = load_manifest(manifest_path)
        records = [r for r in manifest["records"] if r["split"] == split]
        if not (0 <= int(index) < len(records)):
            raise IndexError(f"Index {index} out of range for split={split!r} (len={len(records)}).")
        rec = records[int(index)]
        pil_img = Image.open(root / rec["rel_image_path"]).convert("RGB")
        if resolved_true_class is None:
            label_to_name = {int(c["label"]): c["display_name"] for c in manifest["classes"]}
            resolved_true_class = label_to_name.get(int(rec["label"]))
        if true_mask_file is None:
            true_mask_file = root / rec["rel_mask_path"]
    else:
        pil_img = ImageOps.exif_transpose(Image.open(Path(image_path))).convert("RGB")

    orig_img_np = np.asarray(pil_img)
    orig_h, orig_w = orig_img_np.shape[:2]
    true_mask_orig = (
        _load_binary_mask(true_mask_file, (orig_h, orig_w))
        if true_mask_file is not None
        else None
    )

    img_size = int(ckpt_meta.get("img_size", 256))
    padded_img, _, _, meta = letterbox_image_and_mask(pil_img, None, img_size)

    arr = np.asarray(padded_img, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        out = model(x)
        mask_probs = torch.sigmoid(out["mask_logits"])[0, 0]
        class_probs = torch.softmax(out["class_logits"], dim=-1)[0]
        if flip_tta:
            out_flip = model(torch.flip(x, dims=[-1]))
            mask_probs_flip = torch.flip(
                torch.sigmoid(out_flip["mask_logits"])[0, 0], dims=[-1]
            )
            class_probs_flip = torch.softmax(out_flip["class_logits"], dim=-1)[0]
            mask_probs = 0.5 * (mask_probs + mask_probs_flip)
            class_probs = 0.5 * (class_probs + class_probs_flip)

    unpadded_probs = unpad_mask(mask_probs.detach().cpu().numpy(), meta, mode="bilinear")
    pred_mask_orig = (unpadded_probs >= 0.5).astype(np.float32)

    class_names = list(ckpt_meta.get("class_names") or [])
    k = min(5, int(class_probs.numel()))
    top5_probs, top5_idx = torch.topk(class_probs, k=k)
    pred_idx = int(top5_idx[0].item())
    predicted_class = (
        class_names[pred_idx] if pred_idx < len(class_names) else f"Class {pred_idx}"
    )
    top5_classes = [
        (
            class_names[int(i)] if int(i) < len(class_names) else f"Class {int(i)}",
            float(p),
        )
        for i, p in zip(top5_idx.tolist(), top5_probs.tolist())
    ]

    iou = (
        float(compute_image_fg_iou(pred_mask_orig, true_mask_orig, threshold=0.5))
        if true_mask_orig is not None
        else None
    )

    orig_display = resolved_true_class if resolved_true_class is not None else "Unavailable"
    iou_display = f"{iou * 100.0:.1f}%" if iou is not None else "Unavailable"
    header = (
        f'Original class - "{orig_display}"\n'
        f'Predicted class - "{predicted_class}"\n'
        f"IoU - {iou_display}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    axes[0].imshow(orig_img_np)
    axes[0].set_xlabel("Original image", fontsize=11, labelpad=8)

    if true_mask_orig is not None:
        axes[1].imshow(overlay_mask_on_image(orig_img_np, true_mask_orig))
    else:
        axes[1].imshow(orig_img_np)
        axes[1].text(
            0.5,
            0.5,
            "True mask unavailable",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            color="white",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.65),
        )
    axes[1].set_xlabel("Image + True mask overlay", fontsize=11, labelpad=8)

    axes[2].imshow(overlay_mask_on_image(orig_img_np, pred_mask_orig))
    axes[2].set_xlabel("Image + Predict mask overlay", fontsize=11, labelpad=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(header, fontsize=13, y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
    _save_fig(fig, save_path)

    result = {
        "original_class": resolved_true_class,
        "predicted_class": predicted_class,
        "top5_classes": top5_classes,
        "iou": iou,
        "orig_shape": (orig_h, orig_w),
    }
    return fig, result


def _extract_series(
    history: list[dict[str, Any]],
    candidate_keys: tuple[str, ...],
) -> tuple[list[int], list[float]]:
    epochs: list[int] = []
    values: list[float] = []
    for i, row in enumerate(history, start=1):
        val = None
        for key in candidate_keys:
            if key in row and row[key] is not None:
                val = float(row[key])
                break
        if val is not None:
            epochs.append(int(row.get("epoch", i)))
            values.append(val)
    return epochs, values


def plot_loss_curves(
    receipt_paths: dict[str, Path | str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot train & validation total, CE, and segmentation loss curves from receipt.json files."""
    panels = [
        (
            "Total Loss",
            ("train_total_loss", "train_loss"),
            ("val_total_loss", "val_loss"),
        ),
        (
            "Classification CE Loss",
            ("train_ce_loss", "train_ce"),
            ("val_ce_loss", "val_ce"),
        ),
        (
            "Segmentation Loss",
            ("train_seg_loss", "train_seg"),
            ("val_seg_loss", "val_seg"),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmap = matplotlib.colormaps["tab10"]

    for idx, (run_label, rpath) in enumerate(receipt_paths.items()):
        receipt = json.loads(Path(rpath).read_text())
        history = receipt.get("epoch_history", [])
        color = cmap(idx % 10)
        for ax, (_, train_keys, val_keys) in zip(axes, panels):
            ep_tr, val_tr = _extract_series(history, train_keys)
            ep_va, val_va = _extract_series(history, val_keys)
            if ep_tr:
                ax.plot(ep_tr, val_tr, color=color, linestyle="-", label=f"{run_label} (train)")
            if ep_va:
                ax.plot(ep_va, val_va, color=color, linestyle="--", label=f"{run_label} (val)")

    for ax, (panel_title, _, _) in zip(axes, panels):
        ax.set_title(panel_title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def plot_confusion_matrix_panel(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    top_k: int = 10,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot row-normalized 200x200 confusion heatmap beside top-k confused bird pairs."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    n_classes = cm_arr.shape[0]
    row_sums = cm_arr.sum(axis=1, keepdims=True).astype(np.float32)
    cm_norm = np.divide(cm_arr.astype(np.float32), np.maximum(row_sums, 1.0))

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    im = ax_hm.imshow(
        cm_norm,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized proportion")
    ticks = np.arange(0, n_classes, 25)
    ax_hm.set_xticks(ticks)
    ax_hm.set_yticks(ticks)
    ax_hm.set_xlabel("Predicted class index")
    ax_hm.set_ylabel("True class index")
    ax_hm.set_title(f"{title} (Row-normalized)")

    cm_off = cm_arr.copy()
    np.fill_diagonal(cm_off, 0)
    flat_order = np.argsort(cm_off.ravel())[::-1]
    pairs: list[tuple[str, int]] = []
    for flat_idx in flat_order:
        count = int(cm_off.ravel()[flat_idx])
        if count <= 0:
            break
        t_idx, p_idx = divmod(int(flat_idx), n_classes)
        t_name = class_names[t_idx] if t_idx < len(class_names) else f"Class {t_idx}"
        p_name = class_names[p_idx] if p_idx < len(class_names) else f"Class {p_idx}"
        pairs.append((f"{t_name} -> {p_name} ({count})", count))
        if len(pairs) >= top_k:
            break

    if pairs:
        labels = [p[0] for p in pairs]
        counts = [p[1] for p in pairs]
        y_pos = np.arange(len(pairs))
        ax_bar.barh(y_pos, counts, color="#d94e4e")
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=9)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("Misclassification count")
    else:
        ax_bar.text(
            0.5,
            0.5,
            "No off-diagonal confusions",
            ha="center",
            va="center",
            transform=ax_bar.transAxes,
        )
    ax_bar.set_title(f"Top {top_k} Confused Pairs")

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


def build_comparison_table(experiments_dir: str | Path):
    """Programmatically aggregate all receipt.json files under experiments_dir."""
    root = Path(experiments_dir)
    rows: list[dict[str, Any]] = []
    for receipt_path in sorted(root.rglob("receipt.json")):
        data = json.loads(receipt_path.read_text())
        cfg = data.get("config", {})
        model_info = data.get("model_info", {})
        val_m = (
            data.get("best_val_metrics")
            or data.get("eval_val_metrics")
            or data.get("tta_val_metrics")
            or {}
        )
        test_m = data.get("test_metrics") or {}
        resolved_kwargs = cfg.get("resolved_model_kwargs") or {}

        rows.append(
            {
                "run_name": data.get("run_name") or cfg.get("run_name") or receipt_path.parent.name,
                "arch": cfg.get("arch") or model_info.get("arch"),
                "pretrained": cfg.get("resolved_pretrained", cfg.get("pretrained")),
                "use_attention": resolved_kwargs.get("use_attention", cfg.get("use_attention")),
                "img_size": cfg.get("img_size"),
                "epochs": cfg.get("epochs"),
                "best_epoch": data.get("best_epoch"),
                "total_params": model_info.get("total_params"),
                "trainable_params": model_info.get("trainable_params"),
                "val_top1_acc": val_m.get("top1_acc"),
                "val_top5_acc": val_m.get("top5_acc"),
                "val_macro_precision": val_m.get("macro_precision"),
                "val_macro_recall": val_m.get("macro_recall"),
                "val_macro_f1": val_m.get("macro_f1"),
                "val_miou": val_m.get("miou"),
                "val_fg_iou": val_m.get("fg_iou"),
                "test_top1_acc": test_m.get("top1_acc"),
                "test_top5_acc": test_m.get("top5_acc"),
                "test_macro_precision": test_m.get("macro_precision"),
                "test_macro_recall": test_m.get("macro_recall"),
                "test_macro_f1": test_m.get("macro_f1"),
                "test_miou": test_m.get("miou"),
                "test_fg_iou": test_m.get("fg_iou"),
                "elapsed_sec": data.get("elapsed_sec") or data.get("eval_elapsed_sec"),
                "peak_vram_mb": data.get("peak_vram_mb") or data.get("eval_peak_vram_mb"),
                "receipt_path": str(receipt_path),
            }
        )

    try:
        import pandas as pd

        return pd.DataFrame(rows)
    except ImportError:
        return rows


_DEMO_MODEL_CACHE: dict[tuple[str, str, str], tuple[nn.Module, dict[str, Any]]] = {}


class DemoModelRegistry:
    """Cached multi-model selector for instant offline switching in live demos."""

    def __init__(
        self,
        ckpt_paths: dict[str, str | Path],
        device: str | torch.device = "cpu",
    ) -> None:
        self.ckpt_paths: dict[str, Path] = {k: Path(v) for k, v in ckpt_paths.items()}
        self.device = device
        self._cache: dict[str, tuple[nn.Module, dict[str, Any]]] = {}

    def keys(self) -> list[str]:
        return list(self.ckpt_paths.keys())

    def get(self, key: str) -> tuple[nn.Module, dict[str, Any]]:
        if key not in self.ckpt_paths:
            raise KeyError(f"Unknown demo model key {key!r}. Available: {self.keys()}")
        if key not in self._cache:
            self._cache[key] = load_checkpoint(self.ckpt_paths[key], device=self.device)
        return self._cache[key]

    def predict(
        self,
        key: str,
        *,
        index: int | None = None,
        data_root: str | Path | None = None,
        manifest_path: str | Path | None = None,
        split: str = "test",
        image_path: str | Path | None = None,
        true_class: str | None = None,
        true_mask_path: str | Path | None = None,
        flip_tta: bool = False,
        save_path: str | Path | None = None,
    ) -> tuple[plt.Figure, dict[str, Any]]:
        model, ckpt_meta = self.get(key)
        return predict_and_display(
            model,
            ckpt_meta,
            index=index,
            data_root=data_root,
            manifest_path=manifest_path,
            split=split,
            image_path=image_path,
            true_class=true_class,
            true_mask_path=true_mask_path,
            device=self.device,
            flip_tta=flip_tta,
            save_path=save_path,
        )


def get_demo_model(
    key: str,
    ckpt_paths: dict[str, str | Path],
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Return a cached (model, ckpt_meta) pair for `key` from `ckpt_paths`."""
    if key not in ckpt_paths:
        raise KeyError(f"Unknown demo model key {key!r}. Available: {list(ckpt_paths.keys())}")
    resolved = Path(ckpt_paths[key]).resolve()
    cache_key = (key, str(resolved), str(device))
    if cache_key not in _DEMO_MODEL_CACHE:
        _DEMO_MODEL_CACHE[cache_key] = load_checkpoint(resolved, device=device)
    return _DEMO_MODEL_CACHE[cache_key]


def benchmark_cpu_latency(
    model: nn.Module,
    img_size: int,
    warmup: int = 5,
    runs: int = 30,
    flip_tta: bool = False,
) -> dict[str, Any]:
    """Measure forward-pass inference latency (median_ms, p95_ms) separate from model load."""
    if runs <= 0:
        raise ValueError("`runs` must be positive.")
    model.eval()
    device = next(model.parameters()).device
    x = torch.randn(1, 3, int(img_size), int(img_size), device=device)

    with torch.no_grad():
        for _ in range(max(0, int(warmup))):
            _ = model(x)
            if flip_tta:
                _ = model(torch.flip(x, dims=[-1]))

        times_ms: list[float] = []
        for _ in range(int(runs)):
            t0 = time.perf_counter()
            _ = model(x)
            if flip_tta:
                _ = model(torch.flip(x, dims=[-1]))
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "img_size": int(img_size),
        "flip_tta": bool(flip_tta),
        "warmup": int(warmup),
        "runs": int(runs),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }
