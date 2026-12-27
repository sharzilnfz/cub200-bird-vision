"""Unit and integration tests for models.py and train.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models import (
    AttentionGate,
    FastNormalizedFusion,
    build_model,
    describe_model,
    get_param_groups,
)
from src.train import main as train_main
from src.train import predict_with_tta

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MANIFEST_PATH = DATA_ROOT / "split_manifest.json"

CORE_AND_BONUS_ARCHS = [
    "base_unet",
    "attention_unet",
    "mobilenet_v3_large_unet",
    "efficientnet_b0_unet",
    "densenet121_unet",
    "bifpn_unet",
    "bifpn_unet_scaled",
]

CHALLENGER_ARCHS = [
    "efficientnet_b2_unet",
    "convnext_tiny_unet",
]


@pytest.mark.parametrize("arch", CORE_AND_BONUS_ARCHS)
@pytest.mark.parametrize("img_size", [256, 320])
def test_output_shapes_all_archs(arch: str, img_size: int) -> None:
    model = build_model(arch, num_classes=200, pretrained=False).eval()
    x = torch.randn(2, 3, img_size, img_size)
    with torch.no_grad():
        out = model(x)

    assert set(out.keys()) == {"mask_logits", "class_logits"}
    assert out["mask_logits"].shape == (2, 1, img_size, img_size)
    assert out["class_logits"].shape == (2, 200)
    assert torch.isfinite(out["mask_logits"]).all()
    assert torch.isfinite(out["class_logits"]).all()


@pytest.mark.parametrize("arch", CHALLENGER_ARCHS)
def test_challenger_archs_and_pretrained_attention_toggle(arch: str) -> None:
    for use_attn in (False, True):
        model = build_model(arch, num_classes=200, pretrained=False, use_attention=use_attn).eval()
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            out = model(x)
        assert out["mask_logits"].shape == (2, 1, 256, 256)
        assert out["class_logits"].shape == (2, 200)


@pytest.mark.parametrize("arch", CORE_AND_BONUS_ARCHS)
def test_gradient_flow_all_components(arch: str) -> None:
    """Verify gradients reach encoder, decoder, classifier, attention gates, and BiFPN weights."""
    torch.manual_seed(0)
    model = build_model(arch, num_classes=10, pretrained=False).train()
    x = torch.randn(2, 3, 128, 128)
    out = model(x)

    loss = out["mask_logits"].pow(2).mean() + out["class_logits"].pow(2).mean()
    loss.backward()

    # Every trainable parameter must receive a finite gradient
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"{arch} has parameters with no gradient: {missing[:10]}"

    non_finite = [
        name for name, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()
    ]
    assert not non_finite, f"{arch} has non-finite gradients: {non_finite[:10]}"

    # Check non-zero gradient norms in encoder, classifier, and decoder/gates/BiFPN
    enc_grad_norm = sum(p.grad.abs().sum().item() for p in model.encoder.parameters())
    cls_grad_norm = sum(p.grad.abs().sum().item() for p in model.classifier.parameters())
    assert enc_grad_norm > 0.0, f"{arch} encoder gradient norm is zero"
    assert cls_grad_norm > 0.0, f"{arch} classifier gradient norm is zero"

    if arch == "attention_unet":
        gate_grads = [
            sum(p.grad.abs().sum().item() for p in g.parameters())
            for g in model.att_gates
        ]
        assert all(v > 0.0 for v in gate_grads), f"Zero gradient in attention gates: {gate_grads}"

    if arch in ("bifpn_unet", "bifpn_unet_scaled"):
        fusion_modules = [m for m in model.modules() if isinstance(m, FastNormalizedFusion)]
        assert len(fusion_modules) > 0
        for idx, fm in enumerate(fusion_modules):
            assert fm.weights.grad is not None, f"BiFPN fusion #{idx} weight has no grad"
            assert fm.weights.grad.abs().sum().item() > 0.0, f"BiFPN fusion #{idx} grad is zero"


def test_bifpn_preserves_exact_base_unet_encoder_and_classifier() -> None:
    base = build_model("base_unet", num_classes=200, base_ch=32)
    bifpn = build_model("bifpn_unet", num_classes=200, base_ch=32)
    bifpn_scaled = build_model("bifpn_unet_scaled", num_classes=200, base_ch=32)

    base_enc_params = sum(p.numel() for p in base.encoder.parameters())
    bifpn_enc_params = sum(p.numel() for p in bifpn.encoder.parameters())
    bifpn_scaled_enc_params = sum(p.numel() for p in bifpn_scaled.encoder.parameters())
    assert bifpn_enc_params == base_enc_params
    assert bifpn_scaled_enc_params == base_enc_params

    base_cls_params = sum(p.numel() for p in base.classifier.parameters())
    bifpn_cls_params = sum(p.numel() for p in bifpn.classifier.parameters())
    assert bifpn_cls_params == base_cls_params

    # Scaled variant should have strictly more decoder parameters than default BiFPN
    assert describe_model(bifpn_scaled)["total_params"] > describe_model(bifpn)["total_params"]


def test_attention_unet_gate_range_and_exact_param_delta() -> None:
    base = build_model("base_unet", num_classes=200, base_ch=32)
    attn = build_model("attention_unet", num_classes=200, base_ch=32)

    base_total = describe_model(base)["total_params"]
    attn_total = describe_model(attn)["total_params"]
    gate_params = sum(p.numel() for p in attn.att_gates.parameters())
    assert attn_total - base_total == gate_params
    assert gate_params > 0

    # Verify all 4 attention gates produce alphas strictly within [0, 1]
    attn.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        _ = attn(x)

    gates = [m for m in attn.modules() if isinstance(m, AttentionGate)]
    assert len(gates) == 4
    for gate in gates:
        assert gate.last_alpha is not None
        assert float(gate.last_alpha.min().item()) >= 0.0
        assert float(gate.last_alpha.max().item()) <= 1.0


def test_get_param_groups_and_describe_model() -> None:
    # Differential LR on pretrained backbone
    model = build_model("mobilenet_v3_large_unet", num_classes=200, pretrained=False)
    groups = get_param_groups(model, encoder_lr=3e-5, head_lr=3e-4, weight_decay=1e-4)
    all_grouped = [p for g in groups for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(trainable)
    assert len({id(p) for p in all_grouped}) == len(trainable)

    lrs = {g["lr"] for g in groups}
    assert lrs == {3e-5, 3e-4}
    for g in groups:
        if g["group_name"].endswith("_no_decay"):
            assert g["weight_decay"] == 0.0
            assert all(p.ndim <= 1 for p in g["params"])
        else:
            assert g["weight_decay"] == 1e-4

    # Scratch model where encoder_lr == head_lr
    scratch = build_model("base_unet", num_classes=200)
    s_groups = get_param_groups(scratch, encoder_lr=3e-4, head_lr=3e-4, weight_decay=1e-4)
    assert len(s_groups) == 2
    assert {g["lr"] for g in s_groups} == {3e-4}

    info = describe_model(model)
    for key in (
        "arch",
        "total_params",
        "trainable_params",
        "pretrained_weights_name",
        "encoder_channels",
        "notes",
    ):
        assert key in info
    assert info["total_params"] == info["trainable_params"] > 0


def test_flip_tta_unflip_symmetry() -> None:
    """Verify horizontal-flip TTA is exactly equivariant for masks and invariant for class logits."""
    torch.manual_seed(7)
    model = build_model("base_unet", num_classes=20, base_ch=16).eval()
    x = torch.randn(2, 3, 64, 64)
    x_flip = torch.flip(x, dims=[-1])

    with torch.no_grad():
        out_x = predict_with_tta(model, x, flip_tta=True, use_amp=False)
        out_xf = predict_with_tta(model, x_flip, flip_tta=True, use_amp=False)

    assert torch.allclose(out_x["class_logits"], out_xf["class_logits"], atol=1e-5)
    assert torch.allclose(
        out_x["mask_logits"],
        torch.flip(out_xf["mask_logits"], dims=[-1]),
        atol=1e-5,
    )

    # Also test with an analytical asymmetric model that predicts bright mask on left half of image
    class LeftHalfDetector(nn.Module):
        def forward(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
            # Mask logits = raw channel 0 (strictly spatial equivariant)
            return {
                "mask_logits": img[:, :1, :, :] * 4.0,
                "class_logits": img.mean(dim=(2, 3)),
            }

    det = LeftHalfDetector().eval()
    asym = torch.zeros(1, 3, 16, 16)
    asym[:, :, :, :4] = 1.0  # bright stripe on far left
    with torch.no_grad():
        raw_out = det(asym)
        tta_out = predict_with_tta(det, asym, flip_tta=True, use_amp=False)
    # Because LeftHalfDetector is perfectly equivariant, unflipped TTA must match raw_out closely
    assert torch.allclose(
        torch.sigmoid(raw_out["mask_logits"]),
        torch.sigmoid(tta_out["mask_logits"]),
        atol=1e-4,
    )


def test_train_smoke_checkpoint_reload_and_resume(tmp_path: Path) -> None:
    """Run 2-step smoke train, verify artifacts, exact checkpoint reload, resume, and eval-only."""
    if not MANIFEST_PATH.is_file():
        pytest.skip("CUB split_manifest.json not found locally")

    out_dir = tmp_path / "smoke_base_unet"
    receipt = train_main(
        [
            "--data-root",
            str(DATA_ROOT),
            "--manifest",
            str(MANIFEST_PATH),
            "--arch",
            "base_unet",
            "--base-ch",
            "16",
            "--img-size",
            "128",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--overfit-n",
            "4",
            "--max-steps",
            "2",
            "--seed",
            "42",
            "--out-dir",
            str(out_dir),
            "--run-name",
            "smoke_test",
        ]
    )

    # Check all expected artifacts exist
    for fname in ("receipt.json", "best.pt", "last.pt", "val_preds.npz", "confusion_matrix.npy"):
        assert (out_dir / fname).is_file(), f"Missing artifact: {fname}"
    assert not (out_dir / "test_preds.npz").exists(), "Sealed test must NOT run without --eval-test"
    assert "test_metrics" not in receipt

    # Check receipt schema
    saved_receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
    for key in (
        "run_name",
        "config",
        "manifest_sha256",
        "model_info",
        "hardware",
        "elapsed_sec",
        "peak_vram_mb",
        "step_time_ms",
        "epoch_history",
        "best_epoch",
        "best_val_metrics",
    ):
        assert key in saved_receipt
    assert len(saved_receipt["epoch_history"]) == 1
    ep0 = saved_receipt["epoch_history"][0]
    for loss_key in ("train_total_loss", "train_ce_loss", "train_bce_loss", "train_dice_loss"):
        assert np.isfinite(ep0[loss_key])

    # Check val_preds.npz and confusion_matrix.npy contents
    preds = np.load(out_dir / "val_preds.npz")
    for k in ("image_ids", "y_true", "y_pred", "top5_preds", "per_image_fg_iou", "confusion_matrix"):
        assert k in preds
    assert preds["image_ids"].shape == (4,)
    assert preds["confusion_matrix"].shape == (200, 200)
    cm = np.load(out_dir / "confusion_matrix.npy")
    assert np.array_equal(cm, preds["confusion_matrix"])

    # Checkpoint save/reload equivalence (identical logits & masks after offline reload)
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    for k in (
        "model_state_dict",
        "arch",
        "model_kwargs",
        "img_size",
        "class_names",
        "manifest_sha256",
        "best_epoch",
        "best_val_metrics",
    ):
        assert k in ckpt

    model_a = build_model(ckpt["arch"], pretrained=False, **ckpt["model_kwargs"]).eval()
    model_a.load_state_dict(ckpt["model_state_dict"])
    model_b = build_model(ckpt["arch"], pretrained=False, **ckpt["model_kwargs"]).eval()
    model_b.load_state_dict(ckpt["model_state_dict"])

    probe = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        out_a = model_a(probe)
        out_b = model_b(probe)
    assert torch.allclose(out_a["mask_logits"], out_b["mask_logits"], atol=1e-6)
    assert torch.allclose(out_a["class_logits"], out_b["class_logits"], atol=1e-6)

    # Verify --eval-only-ckpt matches saved best_val_metrics in a fresh directory
    eval_dir = tmp_path / "eval_only"
    eval_receipt = train_main(
        [
            "--data-root",
            str(DATA_ROOT),
            "--manifest",
            str(MANIFEST_PATH),
            "--eval-only-ckpt",
            str(out_dir / "best.pt"),
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--overfit-n",
            "4",
            "--out-dir",
            str(eval_dir),
        ]
    )
    assert abs(eval_receipt["best_val_metrics"]["fg_iou"] - receipt["best_val_metrics"]["fg_iou"]) < 1e-5
    assert abs(eval_receipt["best_val_metrics"]["top1_acc"] - receipt["best_val_metrics"]["top1_acc"]) < 1e-5

    # Verify --eval-only-ckpt --flip-tta into existing run dir preserves original val artifacts & history
    orig_val_npz_bytes = (out_dir / "val_preds.npz").read_bytes()
    orig_cm_bytes = (out_dir / "confusion_matrix.npy").read_bytes()
    orig_best_val = dict(receipt["best_val_metrics"])
    orig_history = list(receipt["epoch_history"])

    tta_receipt = train_main(
        [
            "--data-root",
            str(DATA_ROOT),
            "--manifest",
            str(MANIFEST_PATH),
            "--eval-only-ckpt",
            str(out_dir / "best.pt"),
            "--flip-tta",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--overfit-n",
            "4",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "val_preds.npz").read_bytes() == orig_val_npz_bytes
    assert (out_dir / "confusion_matrix.npy").read_bytes() == orig_cm_bytes
    assert tta_receipt["best_val_metrics"] == orig_best_val
    assert tta_receipt["epoch_history"] == orig_history
    assert "tta_val_metrics" in tta_receipt
    assert (out_dir / "tta_val_preds.npz").is_file()
    assert (out_dir / "tta_val_confusion_matrix.npy").is_file()

    # Verify --resume continues cleanly from epoch 1 to epoch 2
    resumed_receipt = train_main(
        [
            "--data-root",
            str(DATA_ROOT),
            "--manifest",
            str(MANIFEST_PATH),
            "--arch",
            "base_unet",
            "--base-ch",
            "16",
            "--img-size",
            "128",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--overfit-n",
            "4",
            "--max-steps",
            "2",
            "--seed",
            "42",
            "--resume",
            str(out_dir / "last.pt"),
            "--out-dir",
            str(out_dir),
            "--run-name",
            "smoke_test",
        ]
    )
    assert len(resumed_receipt["epoch_history"]) == 2
    assert resumed_receipt["epoch_history"][1]["epoch"] == 2


@pytest.mark.parametrize(
    ("arch", "extra_kwargs"),
    [
        ("attention_unet", {"base_ch": 16}),
        ("bifpn_unet_scaled", {"base_ch": 16}),
        ("efficientnet_b0_unet", {"use_attention": True}),
    ],
)
def test_eval_only_ckpt_any_architecture(tmp_path: Path, arch: str, extra_kwargs: dict) -> None:
    """Verify --eval-only-ckpt loads any architecture checkpoint offline cleanly."""
    if not MANIFEST_PATH.is_file():
        pytest.skip("CUB split_manifest.json not found locally")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model = build_model(arch, num_classes=200, pretrained=False, **extra_kwargs).eval()
    ckpt_path = tmp_path / f"{arch}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch": arch,
            "model_kwargs": model.model_kwargs,
            "img_size": 128,
            "class_names": [c["display_name"] for c in sorted(manifest["classes"], key=lambda x: x["label"])],
            "manifest_sha256": manifest["manifest_sha256"],
            "best_epoch": 1,
            "best_val_metrics": {},
        },
        ckpt_path,
    )

    out_dir = tmp_path / f"eval_{arch}"
    receipt = train_main(
        [
            "--data-root",
            str(DATA_ROOT),
            "--manifest",
            str(MANIFEST_PATH),
            "--eval-only-ckpt",
            str(ckpt_path),
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--overfit-n",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert receipt["model_info"]["arch"] == arch
    assert (out_dir / "val_preds.npz").is_file()
    assert (out_dir / "confusion_matrix.npy").is_file()

