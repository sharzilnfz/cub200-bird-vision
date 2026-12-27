"""Unified training & evaluation CLI for CSE428 CUB-200-2011 joint segmentation + classification.

Supports:
- Scratch architectures (`base_unet`, `attention_unet`, `bifpn_unet`, `bifpn_unet_scaled`)
- Pretrained encoders (`mobilenet_v3_large_unet`, `efficientnet_b0_unet`, `densenet121_unet`,
  `efficientnet_b2_unet`, `convnext_tiny_unet`, `convnext_small_unet`, `timm:<name>`)
- Differential encoder/head learning rates, AdamW or SGD, warmup + cosine schedule,
  AMP FP16 on CUDA (FP32 Dice loss), gradient clipping, EMA, horizontal-flip TTA
- Resumable `last.pt`, self-contained offline `best.pt`, `receipt.json`,
  `val_preds.npz` / `test_preds.npz`, and `confusion_matrix.npy`
- Sealed test split is NEVER touched unless `--eval-test` is explicitly passed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Support both package execution (`src.train`) and flat bundled execution (`python train.py`)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from src.data import (
        build_dataloaders,
        ensure_cub_extracted,
        load_manifest,
        verify_manifest_hash,
    )
    from src.metrics import MetricTracker, masked_bce_dice_loss
    from src.models import (
        build_model,
        describe_model,
        get_param_groups,
        is_scratch_arch,
    )
except ImportError:
    from data import (  # type: ignore[no-redef]
        build_dataloaders,
        ensure_cub_extracted,
        load_manifest,
        verify_manifest_hash,
    )
    from metrics import MetricTracker, masked_bce_dice_loss  # type: ignore[no-redef]
    from models import (  # type: ignore[no-redef]
        build_model,
        describe_model,
        get_param_groups,
        is_scratch_arch,
    )


SELECTION_RULES = {
    "joint": "0.5 * top1_acc + 0.5 * fg_iou",
    "top1_acc": "top1_acc",
    "fg_iou": "fg_iou",
    "miou": "miou",
}


def compute_selection_score(metrics: dict[str, Any], select_metric: str) -> float:
    """Compute scalar checkpoint-selection score from validation metrics."""
    if select_metric == "joint":
        return float(0.5 * metrics["top1_acc"] + 0.5 * metrics["fg_iou"])
    if select_metric in ("top1_acc", "fg_iou", "miou"):
        return float(metrics[select_metric])
    raise ValueError(f"Unsupported select_metric: {select_metric}")


def seed_everything(seed: int, benchmark_cuda: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically.

    On CUDA with fixed input dimensions, enables `cudnn.benchmark = True`
    (setting `cudnn.deterministic = False`) for faster fixed-size convolutions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = bool(benchmark_cuda)
        torch.backends.cudnn.deterministic = not bool(benchmark_cuda)
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    """Choose CUDA if available, otherwise MPS if available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelEMA:
    """Exponential Moving Average of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, model_p in zip(self.module.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        for ema_b, model_b in zip(self.module.buffers(), model.buffers()):
            ema_b.data.copy_(model_b.data)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "state_dict": self.module.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.module.load_state_dict(state["state_dict"])


def predict_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    flip_tta: bool = False,
    use_amp: bool = False,
) -> dict[str, torch.Tensor]:
    """Run forward pass with optional horizontal-flip TTA.

    When `flip_tta=True`, averages class softmax probabilities across original and
    horizontally flipped inputs, and averages sigmoid mask probabilities AFTER
    unflipping the flipped prediction back along the width dimension.
    Returns logits-space equivalents so downstream losses and MetricTracker work identically.
    """
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out_orig = model(images)

    if not flip_tta:
        return {
            "mask_logits": out_orig["mask_logits"].float(),
            "class_logits": out_orig["class_logits"].float(),
        }

    images_flipped = torch.flip(images, dims=[-1])
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out_flip = model(images_flipped)

    mask_prob_orig = torch.sigmoid(out_orig["mask_logits"].float())
    mask_prob_flip = torch.flip(torch.sigmoid(out_flip["mask_logits"].float()), dims=[-1])
    avg_mask_prob = 0.5 * (mask_prob_orig + mask_prob_flip)

    cls_prob_orig = torch.softmax(out_orig["class_logits"].float(), dim=1)
    cls_prob_flip = torch.softmax(out_flip["class_logits"].float(), dim=1)
    avg_cls_prob = 0.5 * (cls_prob_orig + cls_prob_flip)

    eps_mask = 1e-6
    eps_cls = 1e-7
    return {
        "mask_logits": torch.logit(avg_mask_prob.clamp(eps_mask, 1.0 - eps_mask)),
        "class_logits": torch.log(avg_cls_prob.clamp(min=eps_cls)),
    }


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1)) if total_steps > 1 else 0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return 0.1 + 0.9 * float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(current_step - warmup_steps) / float(decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _format_metrics_for_json(
    raw_metrics: dict[str, Any],
    loss_summary: dict[str, float],
    class_names: list[str],
    select_metric: str,
) -> dict[str, Any]:
    """Build a compact JSON-serializable metric dictionary (without large arrays)."""
    top_confused: list[dict[str, Any]] = []
    for pair in raw_metrics.get("top_confused_pairs", []):
        t_idx = int(pair["true_label"])
        p_idx = int(pair["pred_label"])
        top_confused.append(
            {
                "true_label": t_idx,
                "pred_label": p_idx,
                "true_name": class_names[t_idx] if 0 <= t_idx < len(class_names) else str(t_idx),
                "pred_name": class_names[p_idx] if 0 <= p_idx < len(class_names) else str(p_idx),
                "count": int(pair["count"]),
            }
        )

    out = {
        "total_loss": float(loss_summary["total_loss"]),
        "ce_loss": float(loss_summary["ce_loss"]),
        "seg_loss": float(loss_summary["seg_loss"]),
        "bce_loss": float(loss_summary["bce_loss"]),
        "dice_loss": float(loss_summary["dice_loss"]),
        "fg_iou": float(raw_metrics["fg_iou"]),
        "bg_iou": float(raw_metrics["bg_iou"]),
        "miou": float(raw_metrics["miou"]),
        "mean_per_image_fg_iou": float(raw_metrics["mean_per_image_fg_iou"]),
        "top1_acc": float(raw_metrics["top1_acc"]),
        "top5_acc": float(raw_metrics["top5_acc"]),
        "macro_precision": float(raw_metrics["macro_precision"]),
        "macro_recall": float(raw_metrics["macro_recall"]),
        "macro_f1": float(raw_metrics["macro_f1"]),
        "select_metric": select_metric,
        "select_score": compute_selection_score(raw_metrics, select_metric),
        "top_confused_pairs": top_confused,
    }
    return out


def _save_eval_artifacts(
    out_dir: Path,
    prefix: str,
    raw_metrics: dict[str, Any],
) -> None:
    """Save per-image predictions (.npz) and confusion matrix (.npy)."""
    per_image = raw_metrics["per_image"]
    cm = np.asarray(raw_metrics["confusion_matrix"], dtype=np.int64)

    npz_name = "val_preds.npz" if prefix == "val" else f"{prefix}_preds.npz"
    cm_name = "confusion_matrix.npy" if prefix == "val" else f"{prefix}_confusion_matrix.npy"

    np.savez_compressed(
        out_dir / npz_name,
        image_ids=np.asarray(per_image["image_ids"], dtype=np.int64),
        y_true=np.asarray(per_image["y_true"], dtype=np.int64),
        y_pred=np.asarray(per_image["y_pred"], dtype=np.int64),
        top5_preds=np.asarray(per_image["top5_preds"], dtype=np.int64),
        per_image_fg_iou=np.asarray(per_image["per_image_fg_iou"], dtype=np.float32),
        confusion_matrix=cm,
    )
    np.save(out_dir / cm_name, cm)


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    seg_weight: float,
    bce_weight: float,
    dice_weight: float,
    label_smoothing: float,
    grad_clip: float,
    ema: ModelEMA | None = None,
    max_steps: int | None = None,
) -> tuple[dict[str, float], list[float]]:
    """Run one training epoch and return average losses + per-step times (ms)."""
    model.train()
    totals = {"total_loss": 0.0, "ce_loss": 0.0, "seg_loss": 0.0, "bce_loss": 0.0, "dice_loss": 0.0}
    num_samples = 0
    step_times_ms: list[float] = []

    for step_idx, batch in enumerate(loader):
        if max_steps is not None and step_idx >= max_steps:
            break

        t0 = time.perf_counter()
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        valid_masks = batch["valid_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        bsz = int(images.shape[0])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            ce_loss = F.cross_entropy(
                outputs["class_logits"],
                labels,
                label_smoothing=label_smoothing,
            )
            seg_loss, bce_loss, dice_loss = masked_bce_dice_loss(
                outputs["mask_logits"],
                masks,
                valid_masks,
                bce_weight=bce_weight,
                dice_weight=dice_weight,
            )
            total_loss = ce_loss + seg_weight * seg_loss

        if use_amp:
            prev_scale = scaler.get_scale()
            scaler.scale(total_loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            step_performed = scaler.get_scale() >= prev_scale
        else:
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step_performed = True

        if step_performed:
            scheduler.step()
            if ema is not None:
                ema.update(model)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        totals["total_loss"] += float(total_loss.item()) * bsz
        totals["ce_loss"] += float(ce_loss.item()) * bsz
        totals["seg_loss"] += float(seg_loss.item()) * bsz
        totals["bce_loss"] += float(bce_loss.item()) * bsz
        totals["dice_loss"] += float(dice_loss.item()) * bsz
        num_samples += bsz

    denom = max(1, num_samples)
    avg_losses = {k: v / denom for k, v in totals.items()}
    return avg_losses, step_times_ms


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    use_amp: bool,
    num_classes: int,
    seg_weight: float,
    bce_weight: float,
    dice_weight: float,
    label_smoothing: float,
    flip_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evaluate a model on a DataLoader and return (tracker.compute(), avg_losses)."""
    model.eval()
    tracker = MetricTracker(num_classes=num_classes)
    totals = {"total_loss": 0.0, "ce_loss": 0.0, "seg_loss": 0.0, "bce_loss": 0.0, "dice_loss": 0.0}
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        valid_masks = batch["valid_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        image_ids = batch["image_id"]
        bsz = int(images.shape[0])

        outputs = predict_with_tta(model, images, flip_tta=flip_tta, use_amp=use_amp)
        ce_loss = F.cross_entropy(
            outputs["class_logits"],
            labels,
            label_smoothing=label_smoothing,
        )
        seg_loss, bce_loss, dice_loss = masked_bce_dice_loss(
            outputs["mask_logits"],
            masks,
            valid_masks,
            bce_weight=bce_weight,
            dice_weight=dice_weight,
        )
        total_loss = ce_loss + seg_weight * seg_loss

        totals["total_loss"] += float(total_loss.item()) * bsz
        totals["ce_loss"] += float(ce_loss.item()) * bsz
        totals["seg_loss"] += float(seg_loss.item()) * bsz
        totals["bce_loss"] += float(bce_loss.item()) * bsz
        totals["dice_loss"] += float(dice_loss.item()) * bsz
        num_samples += bsz

        tracker.update(
            mask_logits=outputs["mask_logits"],
            mask_targets=masks,
            valid_mask=valid_masks,
            class_logits=outputs["class_logits"],
            labels=labels,
            image_ids=image_ids,
        )

    denom = max(1, num_samples)
    avg_losses = {k: v / denom for k, v in totals.items()}
    return tracker.compute(), avg_losses


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"].to(device="cpu", dtype=torch.uint8))
    if "cuda" in states and torch.cuda.is_available():
        cuda_states = [s.to(device="cpu", dtype=torch.uint8) for s in states["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _hardware_info(device: torch.device) -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    num_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    return {
        "device": str(device),
        "gpu_name": gpu_name,
        "num_gpus": int(num_gpus),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }


def _resolve_model_kwargs(args: argparse.Namespace, num_classes: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"num_classes": num_classes}
    if args.arch in ("base_unet", "attention_unet"):
        kwargs["base_ch"] = args.base_ch
    elif args.arch == "bifpn_unet":
        kwargs["base_ch"] = args.base_ch
        kwargs["fpn_channels"] = args.fpn_channels if args.fpn_channels is not None else 64
        kwargs["num_repeats"] = args.fpn_repeats if args.fpn_repeats is not None else 3
    elif args.arch == "bifpn_unet_scaled":
        kwargs["base_ch"] = args.base_ch
        kwargs["fpn_channels"] = args.fpn_channels if args.fpn_channels is not None else 80
        kwargs["num_repeats"] = args.fpn_repeats if args.fpn_repeats is not None else 4
    else:
        kwargs["use_attention"] = bool(args.use_attention)
    return kwargs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CSE428 CUB-200-2011 Joint Training & Evaluation")
    parser.add_argument("--data-root", type=str, default="data", help="Path to CUB data dir or archives")
    parser.add_argument("--manifest", type=str, default="data/split_manifest.json", help="Path to split_manifest.json")
    parser.add_argument("--arch", type=str, default="base_unet", help="Architecture name")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ImageNet pretrained weights for pretrained backbones",
    )
    parser.add_argument("--use-attention", action="store_true", help="Enable Spatial Attention Gates on pretrained decoder")
    parser.add_argument("--base-ch", type=int, default=32, help="Base channel width for U-Net / BiFPN encoder")
    parser.add_argument("--fpn-channels", type=int, default=None, help="BiFPN channel width (default 64, scaled 80)")
    parser.add_argument("--fpn-repeats", type=int, default=None, help="BiFPN cell repeats (default 3, scaled 4)")
    parser.add_argument("--img-size", type=int, default=256, help="Square letterboxed input resolution")
    parser.add_argument("--epochs", type=int, default=25, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--optimizer", type=str, choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4, help="Head / base learning rate")
    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=None,
        help="Encoder LR (defaults to lr for scratch, lr*0.1 for pretrained)",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD")
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--seg-weight", type=float, default=1.0, help="Weight on segmentation loss")
    parser.add_argument("--bce-weight", type=float, default=0.5, help="Weight on masked BCE loss")
    parser.add_argument("--dice-weight", type=float, default=0.5, help="Weight on masked Soft Dice loss")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--aug-strength", type=str, choices=["standard", "strong"], default="standard")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema", action="store_true", help="Enable Exponential Moving Average of weights")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--flip-tta", action="store_true", help="Enable horizontal-flip TTA during eval")
    parser.add_argument(
        "--select-metric",
        type=str,
        choices=list(SELECTION_RULES.keys()),
        default="joint",
        help="Validation metric used to select best.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit-n", type=int, default=None, help="Sanity overfit mode on N train samples")
    parser.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps per epoch (benchmark/smoke)")
    parser.add_argument("--eval-test", action="store_true", help="Explicitly evaluate sealed test split")
    parser.add_argument("--eval-only-ckpt", type=str, default=None, help="Evaluate an existing best.pt without training")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from a saved last.pt")
    parser.add_argument("--out-dir", type=str, default="experiments/run")
    parser.add_argument("--run-name", type=str, default=None)
    return parser


def run_eval_only(args: argparse.Namespace) -> dict[str, Any]:
    """Load a saved checkpoint offline (`pretrained=False`) and evaluate val (+ test if requested)."""
    seed_everything(args.seed)
    device = select_device()
    use_amp = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or out_dir.name

    data_root = ensure_cub_extracted(args.data_root)
    manifest = load_manifest(args.manifest)
    manifest_sha = verify_manifest_hash(manifest)
    num_classes = int(manifest["num_classes"])
    class_names = [c["display_name"] for c in sorted(manifest["classes"], key=lambda x: x["label"])]

    ckpt_path = Path(args.eval_only_ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ckpt.get("manifest_sha256") and ckpt["manifest_sha256"] != manifest_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch: checkpoint={ckpt['manifest_sha256']} vs manifest={manifest_sha}"
        )

    arch = ckpt["arch"]
    model_kwargs = dict(ckpt.get("model_kwargs", {}))
    model_kwargs.setdefault("num_classes", num_classes)
    img_size = int(ckpt.get("img_size", args.img_size))

    model = build_model(arch, pretrained=False, **model_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loaders = build_dataloaders(
        data_root=data_root,
        manifest_path=args.manifest,
        img_size=img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        aug_strength=args.aug_strength,
        seed=args.seed,
        overfit_n=args.overfit_n,
    )

    receipt_path = out_dir / "receipt.json"
    existing: dict[str, Any] = {}
    if receipt_path.exists():
        try:
            existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    has_existing_val = bool(existing.get("best_val_metrics")) or (out_dir / "val_preds.npz").exists()

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    val_raw, val_losses = evaluate_split(
        model=model,
        loader=loaders["val"],
        device=device,
        use_amp=use_amp,
        num_classes=num_classes,
        seg_weight=args.seg_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        label_smoothing=args.label_smoothing,
        flip_tta=args.flip_tta,
    )
    val_summary = _format_metrics_for_json(val_raw, val_losses, class_names, args.select_metric)

    # Preserve existing training val artifacts/metrics instead of clobbering them in-place.
    if has_existing_val:
        val_artifact_prefix = "tta_val" if args.flip_tta else "eval_val"
    elif args.flip_tta:
        val_artifact_prefix = "tta_val"
    else:
        val_artifact_prefix = "val"
    _save_eval_artifacts(out_dir, val_artifact_prefix, val_raw)

    test_summary: dict[str, Any] | None = None
    has_existing_test = bool(existing.get("test_metrics")) or (out_dir / "test_preds.npz").exists()
    if args.eval_test:
        if "test" not in loaders:
            raise ValueError("Cannot run --eval-test when test loader is unavailable (e.g., --overfit-n).")
        test_raw, test_losses = evaluate_split(
            model=model,
            loader=loaders["test"],
            device=device,
            use_amp=use_amp,
            num_classes=num_classes,
            seg_weight=args.seg_weight,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            label_smoothing=args.label_smoothing,
            flip_tta=args.flip_tta,
        )
        test_summary = _format_metrics_for_json(test_raw, test_losses, class_names, args.select_metric)
        test_artifact_prefix = "tta_test" if (has_existing_test and args.flip_tta) else "test"
        _save_eval_artifacts(out_dir, test_artifact_prefix, test_raw)

    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )

    eval_hw = _hardware_info(device)
    receipt = {
        **existing,
        "run_name": existing.get("run_name", run_name),
        "eval_only_ckpt": str(ckpt_path),
        "eval_flip_tta": bool(args.flip_tta),
        "manifest_sha256": existing.get("manifest_sha256", manifest_sha),
        "model_info": existing.get("model_info", describe_model(model)),
        "hardware": existing.get("hardware", eval_hw),
        "eval_hardware": eval_hw,
        "eval_elapsed_sec": round(elapsed_sec, 3),
        "eval_peak_vram_mb": round(peak_vram_mb, 2),
        "best_epoch": existing.get("best_epoch", ckpt.get("best_epoch")),
    }

    if has_existing_val:
        if args.flip_tta:
            receipt["tta_val_metrics"] = val_summary
        else:
            receipt["eval_val_metrics"] = val_summary
    elif args.flip_tta:
        receipt["tta_val_metrics"] = val_summary
        receipt["best_val_metrics"] = ckpt.get("best_val_metrics") or val_summary
    else:
        receipt["best_val_metrics"] = val_summary

    if test_summary is not None:
        if has_existing_test and args.flip_tta:
            receipt["tta_test_metrics"] = test_summary
        else:
            receipt["test_metrics"] = test_summary
            receipt["test_eval_flip_tta"] = bool(args.flip_tta)
            if args.flip_tta:
                receipt["tta_test_metrics"] = test_summary

    if "config" not in receipt:
        receipt["config"] = vars(args)
    if "elapsed_sec" not in receipt:
        receipt["elapsed_sec"] = round(elapsed_sec, 3)
    if "peak_vram_mb" not in receipt:
        receipt["peak_vram_mb"] = round(peak_vram_mb, 2)
    if "step_time_ms" not in receipt:
        receipt["step_time_ms"] = None
    if "epoch_history" not in receipt:
        receipt["epoch_history"] = []

    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        f"[eval-only] {run_name} | val top1={val_summary['top1_acc']:.4f} "
        f"fg_iou={val_summary['fg_iou']:.4f}"
        + (
            f" | test top1={test_summary['top1_acc']:.4f} fg_iou={test_summary['fg_iou']:.4f}"
            if test_summary is not None
            else ""
        )
    )
    return receipt


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full training loop, checkpointing, and optional sealed test evaluation."""
    seed_everything(args.seed)
    device = select_device()
    use_amp = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or out_dir.name

    data_root = ensure_cub_extracted(args.data_root)
    manifest = load_manifest(args.manifest)
    manifest_sha = verify_manifest_hash(manifest)
    num_classes = int(manifest["num_classes"])
    class_names = [c["display_name"] for c in sorted(manifest["classes"], key=lambda x: x["label"])]

    uses_pretrained = (not is_scratch_arch(args.arch)) and bool(args.pretrained)
    resolved_encoder_lr = (
        float(args.encoder_lr)
        if args.encoder_lr is not None
        else (float(args.lr) * 0.1 if uses_pretrained else float(args.lr))
    )

    model_kwargs = _resolve_model_kwargs(args, num_classes=num_classes)
    model = build_model(args.arch, pretrained=uses_pretrained, **model_kwargs).to(device)
    model_info = describe_model(model)

    loaders = build_dataloaders(
        data_root=data_root,
        manifest_path=args.manifest,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        aug_strength=args.aug_strength,
        seed=args.seed,
        overfit_n=args.overfit_n,
    )

    param_groups = get_param_groups(
        model,
        encoder_lr=resolved_encoder_lr,
        head_lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    if args.optimizer == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.SGD(param_groups, momentum=float(args.momentum), nesterov=True)

    steps_per_epoch = len(loaders["train"])
    if args.max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, int(args.max_steps))
    total_steps = max(1, args.epochs * max(1, steps_per_epoch))
    warmup_steps = max(0, args.warmup_epochs * max(1, steps_per_epoch))
    scheduler = _build_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema else None

    start_epoch = 1
    best_score = -float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    epoch_history: list[dict[str, Any]] = []

    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if use_amp and resume_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        if ema is not None and resume_ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(resume_ckpt["ema_state_dict"])
        start_epoch = int(resume_ckpt["epoch"]) + 1
        best_score = float(resume_ckpt.get("best_score", -float("inf")))
        best_epoch = int(resume_ckpt.get("best_epoch", 0))
        best_val_metrics = dict(resume_ckpt.get("best_val_metrics", {}))
        epoch_history = list(resume_ckpt.get("epoch_history", []))
        _restore_rng_states(resume_ckpt.get("rng_states"))
        print(f"[resume] Loaded {args.resume} -> resuming at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()
    all_step_times_ms: list[float] = []

    for epoch in range(start_epoch, args.epochs + 1):
        ep_start = time.perf_counter()
        train_losses, step_times = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            seg_weight=args.seg_weight,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            label_smoothing=args.label_smoothing,
            grad_clip=args.grad_clip,
            ema=ema,
            max_steps=args.max_steps,
        )
        all_step_times_ms.extend(step_times)

        eval_model = ema.module if ema is not None else model
        val_raw, val_losses = evaluate_split(
            model=eval_model,
            loader=loaders["val"],
            device=device,
            use_amp=use_amp,
            num_classes=num_classes,
            seg_weight=args.seg_weight,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            label_smoothing=args.label_smoothing,
            flip_tta=args.flip_tta,
        )
        val_summary = _format_metrics_for_json(val_raw, val_losses, class_names, args.select_metric)
        val_score = val_summary["select_score"]
        ep_sec = time.perf_counter() - ep_start

        current_lrs = {g.get("group_name", f"g{i}"): float(g["lr"]) for i, g in enumerate(optimizer.param_groups)}
        head_lr_now = float(optimizer.param_groups[-1]["lr"])

        ep_record = {
            "epoch": epoch,
            "lr": head_lr_now,
            "lrs": current_lrs,
            "train_total_loss": train_losses["total_loss"],
            "train_ce_loss": train_losses["ce_loss"],
            "train_seg_loss": train_losses["seg_loss"],
            "train_bce_loss": train_losses["bce_loss"],
            "train_dice_loss": train_losses["dice_loss"],
            "val_total_loss": val_summary["total_loss"],
            "val_ce_loss": val_summary["ce_loss"],
            "val_seg_loss": val_summary["seg_loss"],
            "val_bce_loss": val_summary["bce_loss"],
            "val_dice_loss": val_summary["dice_loss"],
            "val_fg_iou": val_summary["fg_iou"],
            "val_bg_iou": val_summary["bg_iou"],
            "val_miou": val_summary["miou"],
            "val_mean_per_image_fg_iou": val_summary["mean_per_image_fg_iou"],
            "val_top1_acc": val_summary["top1_acc"],
            "val_top5_acc": val_summary["top5_acc"],
            "val_macro_precision": val_summary["macro_precision"],
            "val_macro_recall": val_summary["macro_recall"],
            "val_macro_f1": val_summary["macro_f1"],
            "val_select_score": val_score,
            "epoch_sec": round(ep_sec, 3),
        }
        epoch_history.append(ep_record)

        is_best = val_score > best_score
        if is_best:
            best_score = val_score
            best_epoch = epoch
            best_val_metrics = val_summary
            best_payload = {
                "model_state_dict": eval_model.state_dict(),
                "arch": args.arch,
                "model_kwargs": getattr(eval_model, "model_kwargs", model_kwargs),
                "img_size": int(args.img_size),
                "class_names": class_names,
                "manifest_sha256": manifest_sha,
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_metrics,
            }
            torch.save(best_payload, out_dir / "best.pt")
            _save_eval_artifacts(out_dir, "val", val_raw)

        last_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "epoch_history": epoch_history,
            "arch": args.arch,
            "model_kwargs": getattr(model, "model_kwargs", model_kwargs),
            "img_size": int(args.img_size),
            "class_names": class_names,
            "manifest_sha256": manifest_sha,
            "rng_states": _capture_rng_states(),
        }
        torch.save(last_payload, out_dir / "last.pt")

        star = " *" if is_best else ""
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} ({ep_sec:.1f}s) | "
            f"train loss={train_losses['total_loss']:.4f} (ce={train_losses['ce_loss']:.4f}, "
            f"bce={train_losses['bce_loss']:.4f}, dice={train_losses['dice_loss']:.4f}) | "
            f"val loss={val_summary['total_loss']:.4f} top1={val_summary['top1_acc']:.4f} "
            f"top5={val_summary['top5_acc']:.4f} fg_iou={val_summary['fg_iou']:.4f} "
            f"miou={val_summary['miou']:.4f} score={val_score:.4f}{star}",
            flush=True,
        )

    test_summary: dict[str, Any] | None = None
    if args.eval_test:
        if "test" not in loaders:
            raise ValueError("Cannot run --eval-test when test loader is unavailable (e.g., --overfit-n).")
        best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        eval_model = build_model(
            best_ckpt["arch"],
            pretrained=False,
            **best_ckpt["model_kwargs"],
        ).to(device)
        eval_model.load_state_dict(best_ckpt["model_state_dict"])
        test_raw, test_losses = evaluate_split(
            model=eval_model,
            loader=loaders["test"],
            device=device,
            use_amp=use_amp,
            num_classes=num_classes,
            seg_weight=args.seg_weight,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            label_smoothing=args.label_smoothing,
            flip_tta=args.flip_tta,
        )
        test_summary = _format_metrics_for_json(test_raw, test_losses, class_names, args.select_metric)
        _save_eval_artifacts(out_dir, "test", test_raw)
        print(
            f"[sealed-test] {run_name} (best epoch {best_epoch}) | "
            f"top1={test_summary['top1_acc']:.4f} top5={test_summary['top5_acc']:.4f} "
            f"fg_iou={test_summary['fg_iou']:.4f} miou={test_summary['miou']:.4f} "
            f"macro_f1={test_summary['macro_f1']:.4f}",
            flush=True,
        )

    elapsed_sec = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )
    mean_step_time_ms = float(np.mean(all_step_times_ms)) if all_step_times_ms else 0.0

    config_dict = {
        **vars(args),
        "resolved_pretrained": uses_pretrained,
        "resolved_encoder_lr": resolved_encoder_lr,
        "resolved_model_kwargs": getattr(model, "model_kwargs", model_kwargs),
        "selection_rule": SELECTION_RULES[args.select_metric],
    }

    receipt: dict[str, Any] = {
        "run_name": run_name,
        "config": config_dict,
        "manifest_sha256": manifest_sha,
        "model_info": model_info,
        "hardware": _hardware_info(device),
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "step_time_ms": round(mean_step_time_ms, 3),
        "epoch_history": epoch_history,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
    }
    if test_summary is not None:
        receipt["test_metrics"] = test_summary

    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.eval_only_ckpt:
        return run_eval_only(args)
    return run_training(args)


if __name__ == "__main__":
    main()
