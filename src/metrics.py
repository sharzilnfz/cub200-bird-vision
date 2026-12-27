"""Masked segmentation losses, IoU, multi-task metric tracking, and paired bootstrap CI."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import torch
import torch.nn.functional as F


def _ensure_4d(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 3:
        return t.unsqueeze(1)
    return t


def masked_bce_dice_loss(
    mask_logits: torch.Tensor,
    mask_targets: torch.Tensor,
    valid_mask: torch.Tensor,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked BCEWithLogits + FP32 Soft Dice loss strictly over `valid_mask > 0.5`."""
    logits = _ensure_4d(mask_logits)
    targets = _ensure_4d(mask_targets)
    valid = _ensure_4d(valid_mask) > 0.5

    valid_f = valid.to(dtype=logits.dtype)
    valid_count = valid_f.sum()
    if valid_count.item() == 0:
        zero = logits.sum() * 0.0
        return zero, zero, zero

    bce_map = F.binary_cross_entropy_with_logits(logits, targets.to(dtype=logits.dtype), reduction="none")
    bce_loss = (bce_map * valid_f).sum() / valid_count.clamp_min(1.0)

    device_type = logits.device.type if logits.device.type in {"cuda", "cpu"} else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        logits_fp32 = logits.float()
        targets_fp32 = targets.float()
        valid_fp32 = valid.float()

        probs_fp32 = torch.sigmoid(logits_fp32) * valid_fp32
        targets_masked = targets_fp32 * valid_fp32

        dims = (1, 2, 3)
        intersection = (probs_fp32 * targets_masked).sum(dim=dims)
        union_sum = probs_fp32.sum(dim=dims) + targets_masked.sum(dim=dims)
        dice_score = (2.0 * intersection + eps) / (union_sum + eps)
        dice_loss = (1.0 - dice_score).mean()

    seg_loss = bce_weight * bce_loss + dice_weight * dice_loss.to(dtype=bce_loss.dtype)
    return seg_loss, bce_loss, dice_loss


def compute_image_fg_iou(
    pred_mask: np.ndarray | torch.Tensor,
    true_mask: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | torch.Tensor | None = None,
    threshold: float = 0.5,
) -> float:
    """Compute single-image foreground IoU, returning 1.0 when both pred and true are empty."""
    pred_arr = pred_mask.detach().cpu().numpy() if isinstance(pred_mask, torch.Tensor) else np.asarray(pred_mask)
    true_arr = true_mask.detach().cpu().numpy() if isinstance(true_mask, torch.Tensor) else np.asarray(true_mask)

    pred_fg = np.squeeze(pred_arr) >= threshold
    true_fg = np.squeeze(true_arr) >= 0.5

    if valid_mask is not None:
        valid_arr = valid_mask.detach().cpu().numpy() if isinstance(valid_mask, torch.Tensor) else np.asarray(valid_mask)
        valid_bool = np.squeeze(valid_arr) > 0.5
        pred_fg = np.logical_and(pred_fg, valid_bool)
        true_fg = np.logical_and(true_fg, valid_bool)

    intersection = np.logical_and(pred_fg, true_fg).sum()
    union = np.logical_or(pred_fg, true_fg).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


class MetricTracker:
    """Accumulates segmentation IoUs (strictly on valid pixels) and classification metrics."""

    def __init__(self, num_classes: int = 200) -> None:
        self.num_classes = int(num_classes)
        self.reset()

    def reset(self) -> None:
        self.fg_tp = 0
        self.fg_fp = 0
        self.fg_fn = 0
        self.bg_tp = 0
        self.bg_fp = 0
        self.bg_fn = 0

        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._image_ids: list[int] = []
        self._y_true: list[int] = []
        self._y_pred: list[int] = []
        self._top5_preds: list[np.ndarray] = []
        self._per_image_fg_iou: list[float] = []
        self._next_default_id = 0

    @torch.no_grad()
    def update(
        self,
        mask_logits: torch.Tensor,
        mask_targets: torch.Tensor,
        valid_mask: torch.Tensor,
        class_logits: torch.Tensor,
        labels: torch.Tensor,
        image_ids: torch.Tensor | list[int] | np.ndarray | None = None,
    ) -> None:
        logits_np = torch.sigmoid(_ensure_4d(mask_logits).detach()).cpu().numpy()
        targets_np = _ensure_4d(mask_targets).detach().cpu().numpy()
        valid_np = _ensure_4d(valid_mask).detach().cpu().numpy() > 0.5

        pred_fg = (logits_np >= 0.5) & valid_np
        true_fg = (targets_np >= 0.5) & valid_np
        pred_bg = (logits_np < 0.5) & valid_np
        true_bg = (targets_np < 0.5) & valid_np

        self.fg_tp += int(np.logical_and(pred_fg, true_fg).sum())
        self.fg_fp += int(np.logical_and(pred_fg, ~true_fg).sum())
        self.fg_fn += int(np.logical_and(~pred_fg & valid_np, true_fg).sum())

        self.bg_tp += int(np.logical_and(pred_bg, true_bg).sum())
        self.bg_fp += int(np.logical_and(pred_bg, ~true_bg).sum())
        self.bg_fn += int(np.logical_and(~pred_bg & valid_np, true_bg).sum())

        batch_size = logits_np.shape[0]
        if image_ids is None:
            ids_list = list(range(self._next_default_id, self._next_default_id + batch_size))
        elif isinstance(image_ids, torch.Tensor):
            ids_list = [int(x) for x in image_ids.detach().cpu().tolist()]
        else:
            ids_list = [int(x) for x in image_ids]
        self._next_default_id += batch_size

        cls_logits_cpu = class_logits.detach().cpu()
        k = min(5, cls_logits_cpu.shape[1])
        top5 = torch.topk(cls_logits_cpu, k=k, dim=1).indices.numpy().astype(np.int64)
        preds = top5[:, 0]
        y_true_np = labels.detach().cpu().numpy().astype(np.int64)

        for i in range(batch_size):
            iou_i = compute_image_fg_iou(logits_np[i, 0], targets_np[i, 0], valid_np[i, 0], threshold=0.5)
            self._per_image_fg_iou.append(iou_i)
            self._image_ids.append(ids_list[i])
            yt = int(y_true_np[i])
            yp = int(preds[i])
            self._y_true.append(yt)
            self._y_pred.append(yp)
            self._top5_preds.append(top5[i])
            self.confusion_matrix[yt, yp] += 1

    def compute(self) -> dict[str, Any]:
        fg_denom = self.fg_tp + self.fg_fp + self.fg_fn
        bg_denom = self.bg_tp + self.bg_fp + self.bg_fn
        fg_iou = float(self.fg_tp / fg_denom) if fg_denom > 0 else 1.0
        bg_iou = float(self.bg_tp / bg_denom) if bg_denom > 0 else 1.0
        miou = 0.5 * (fg_iou + bg_iou)

        y_true = np.asarray(self._y_true, dtype=np.int64)
        y_pred = np.asarray(self._y_pred, dtype=np.int64)
        top5_preds = np.stack(self._top5_preds, axis=0) if self._top5_preds else np.empty((0, 0), dtype=np.int64)
        per_image_iou = np.asarray(self._per_image_fg_iou, dtype=np.float32)
        image_ids = np.asarray(self._image_ids, dtype=np.int64)

        n = len(y_true)
        if n > 0:
            top1_acc = float(np.mean(y_pred == y_true))
            top5_acc = float(np.mean([y_true[i] in top5_preds[i] for i in range(n)]))
            mean_per_image_fg_iou = float(np.mean(per_image_iou))
            macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=list(range(self.num_classes)),
                average="macro",
                zero_division=0,
            )
        else:
            top1_acc = 0.0
            top5_acc = 0.0
            mean_per_image_fg_iou = 0.0
            macro_p = 0.0
            macro_r = 0.0
            macro_f1 = 0.0

        off_diag = self.confusion_matrix.copy()
        np.fill_diagonal(off_diag, 0)
        nz_rows, nz_cols = np.nonzero(off_diag)
        pairs = [
            {
                "true_label": int(r),
                "pred_label": int(c),
                "count": int(off_diag[r, c]),
            }
            for r, c in zip(nz_rows, nz_cols)
        ]
        pairs.sort(key=lambda d: (-d["count"], d["true_label"], d["pred_label"]))
        top_confused_pairs = pairs[:10]

        return {
            "fg_iou": float(fg_iou),
            "bg_iou": float(bg_iou),
            "miou": float(miou),
            "mean_per_image_fg_iou": float(mean_per_image_fg_iou),
            "top1_acc": float(top1_acc),
            "top5_acc": float(top5_acc),
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "confusion_matrix": self.confusion_matrix.copy(),
            "top_confused_pairs": top_confused_pairs,
            "per_image": {
                "image_ids": image_ids,
                "y_true": y_true,
                "y_pred": y_pred,
                "top5_preds": top5_preds,
                "per_image_fg_iou": per_image_iou,
            },
        }


def paired_bootstrap_ci(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI and two-sided p-value for `(scores_a - scores_b)`."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape} and {b.shape}")

    diff = a - b
    n = diff.size
    mean_diff = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    centered = boot_means - mean_diff
    p_value = float(np.mean(np.abs(centered) >= abs(mean_diff)))

    return {
        "mean_diff": mean_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }
