"""Model architectures for joint CUB-200-2011 segmentation and classification.

Every model returns a dictionary:
    {
        "mask_logits": Tensor[B, 1, H, W],   # exact spatial match to input (H, W)
        "class_logits": Tensor[B, num_classes],
    }

Architectures:
- Core:
  * `base_unet`        : Faithful Ronneberger et al. (2015) 4-stage U-Net + bottleneck GAP classifier.
  * `attention_unet`   : Exact same U-Net with Oktay et al. (2018) Spatial Attention Gates on all 4 skips.
- Bonus 1 (Pretrained encoders + shared U-Net decoder + optional Attention Gates):
  * `mobilenet_v3_large_unet` (IMAGENET1K_V2)
  * `efficientnet_b0_unet`    (IMAGENET1K_V1)
  * `densenet121_unet`        (IMAGENET1K_V1)
  * Hill-climb challengers: `efficientnet_b2_unet`, `convnext_tiny_unet`,
    `convnext_small_unet`, and `timm:<model_name>`.
- Bonus 3 (EfficientDet BiFPN decoder on original U-Net encoder):
  * `bifpn_unet`        (fpn_channels=64, num_repeats=3, base_ch=32)
  * `bifpn_unet_scaled` (fpn_channels=80, num_repeats=4, base_ch=32)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

SCRATCH_ARCHS = frozenset(
    {
        "base_unet",
        "attention_unet",
        "bifpn_unet",
        "bifpn_unet_scaled",
    }
)


def is_scratch_arch(arch: str) -> bool:
    """Return True if architecture is trained from scratch (no pretrained backbone)."""
    return arch in SCRATCH_ARCHS


# ---------------------------------------------------------------------------
# Shared Building Blocks
# ---------------------------------------------------------------------------


class DoubleConv(nn.Module):
    """Standard U-Net block: two 3x3 Conv -> BatchNorm -> ReLU layers."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ClassifierHead(nn.Module):
    """Global Average Pooling -> Dropout(p) -> Linear classification head."""

    def __init__(self, in_ch: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(x).flatten(1)
        return self.fc(self.dropout(pooled))


class AttentionGate(nn.Module):
    """Spatial Attention Gate (Oktay et al., 2018, arXiv:1804.03999).

    Computes:
        alpha = Sigmoid(psi(ReLU(W_g(g) + W_x(x))))
        out   = x * alpha
    """

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.last_alpha: torch.Tensor | None = None

    def compute_alpha(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        attn_input = self.relu(self.W_g(g) + self.W_x(x))
        return self.psi(attn_input)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.compute_alpha(g, x)
        self.last_alpha = alpha.detach()
        return x * alpha


# ---------------------------------------------------------------------------
# Core U-Net & Attention U-Net (Ronneberger et al. 2015 / Oktay et al. 2018)
# ---------------------------------------------------------------------------


class UNetEncoder(nn.Module):
    """4-stage U-Net encoder + bottleneck shared identically by base, attention, and BiFPN U-Nets.

    Outputs feature maps at strides [1, 2, 4, 8, 16]:
        s1: [B, 1*base_ch, H,    W   ]
        s2: [B, 2*base_ch, H/2,  W/2 ]
        s3: [B, 4*base_ch, H/4,  W/4 ]
        s4: [B, 8*base_ch, H/8,  W/8 ]
        b : [B, 16*base_ch, H/16, W/16]
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.out_channels = [c1, c2, c3, c4, c5]

        self.enc1 = DoubleConv(in_ch, c1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(c4, c5)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))
        return [s1, s2, s3, s4, b]


class UNet(nn.Module):
    """Joint segmentation + classification U-Net with optional Oktay et al. Attention Gates."""

    def __init__(
        self,
        num_classes: int = 200,
        base_ch: int = 32,
        use_attention: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.arch_name = "attention_unet" if use_attention else "base_unet"
        self.pretrained_weights_name = None
        self.use_attention = use_attention
        self.base_ch = base_ch
        self.model_kwargs: dict[str, Any] = {
            "num_classes": num_classes,
            "base_ch": base_ch,
            "use_attention": use_attention,
            "dropout": dropout,
        }

        self.encoder = UNetEncoder(in_ch=3, base_ch=base_ch)
        c1, c2, c3, c4, c5 = self.encoder.out_channels
        self.encoder_channels = list(self.encoder.out_channels)
        self.model_notes = (
            f"Faithful 4-stage U-Net (base_ch={base_ch}) with bottleneck GAP classifier"
            + (" and Oktay et al. Spatial Attention Gates at all 4 skips" if use_attention else "")
        )

        self.classifier = ClassifierHead(c5, num_classes, dropout=dropout)

        # 4-stage up-convolution decoder
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        if use_attention:
            self.att_gates = nn.ModuleList(
                [
                    AttentionGate(f_g=c4, f_l=c4, f_int=max(c4 // 2, 1)),
                    AttentionGate(f_g=c3, f_l=c3, f_int=max(c3 // 2, 1)),
                    AttentionGate(f_g=c2, f_l=c2, f_int=max(c2 // 2, 1)),
                    AttentionGate(f_g=c1, f_l=c1, f_int=max(c1 // 2, 1)),
                ]
            )
        else:
            self.att_gates = None

        self.mask_head = nn.Conv2d(c1, 1, kernel_size=1)

    @staticmethod
    def _align_spatial(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != target.shape[-2:]:
            return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_hw = x.shape[-2:]
        s1, s2, s3, s4, b = self.encoder(x)
        class_logits = self.classifier(b)

        d4 = self._align_spatial(self.up4(b), s4)
        skip4 = self.att_gates[0](d4, s4) if self.att_gates is not None else s4
        d4 = self.dec4(torch.cat([d4, skip4], dim=1))

        d3 = self._align_spatial(self.up3(d4), s3)
        skip3 = self.att_gates[1](d3, s3) if self.att_gates is not None else s3
        d3 = self.dec3(torch.cat([d3, skip3], dim=1))

        d2 = self._align_spatial(self.up2(d3), s2)
        skip2 = self.att_gates[2](d2, s2) if self.att_gates is not None else s2
        d2 = self.dec2(torch.cat([d2, skip2], dim=1))

        d1 = self._align_spatial(self.up1(d2), s1)
        skip1 = self.att_gates[3](d1, s1) if self.att_gates is not None else s1
        d1 = self.dec1(torch.cat([d1, skip1], dim=1))

        mask_logits = self.mask_head(d1)
        if mask_logits.shape[-2:] != orig_hw:
            mask_logits = F.interpolate(mask_logits, size=orig_hw, mode="bilinear", align_corners=False)

        return {"mask_logits": mask_logits, "class_logits": class_logits}


# ---------------------------------------------------------------------------
# Bonus 3: EfficientDet Weighted BiFPN Decoder on Original U-Net (Tan et al. 2020)
# ---------------------------------------------------------------------------


class SeparableConvBlock(nn.Module):
    """Depthwise-separable 3x3 Conv + BatchNorm + SiLU (EfficientDet BiFPN node conv)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class FastNormalizedFusion(nn.Module):
    """Fast normalized weighted feature fusion (Tan et al., 2020, arXiv:1911.09070):

        y = sum_i( ReLU(w_i) * x_i ) / (eps + sum_i( ReLU(w_i) ))
    """

    def __init__(self, num_inputs: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.weights.float())
        w_norm = (w / (w.sum() + self.eps)).to(dtype=inputs[0].dtype)
        out = w_norm[0] * inputs[0]
        for i in range(1, len(inputs)):
            out = out + w_norm[i] * inputs[i]
        return out


class BiFPNCell(nn.Module):
    """Single 4-level Weighted BiFPN cell operating on [P2, P3, P4, P5] (strides 2, 4, 8, 16).

    - Top-down pass (coarser -> finer), omitting single-input node at P5:
        P4_td  = Conv(Fuse(P4, Up(P5)))
        P3_td  = Conv(Fuse(P3, Up(P4_td)))
        P2_out = Conv(Fuse(P2, Up(P3_td)))   # single-input bottom-up node omitted
    - Bottom-up pass (finer -> coarser), fusing original input + top-down + downsampled finer:
        P3_out = Conv(Fuse(P3, P3_td, Down(P2_out)))
        P4_out = Conv(Fuse(P4, P4_td, Down(P3_out)))
        P5_out = Conv(Fuse(P5, Down(P4_out)))
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        # Top-down fusions & separable convs
        self.fuse_p4_td = FastNormalizedFusion(2)
        self.conv_p4_td = SeparableConvBlock(channels)

        self.fuse_p3_td = FastNormalizedFusion(2)
        self.conv_p3_td = SeparableConvBlock(channels)

        self.fuse_p2_out = FastNormalizedFusion(2)
        self.conv_p2_out = SeparableConvBlock(channels)

        # Bottom-up fusions & separable convs
        self.fuse_p3_out = FastNormalizedFusion(3)
        self.conv_p3_out = SeparableConvBlock(channels)

        self.fuse_p4_out = FastNormalizedFusion(3)
        self.conv_p4_out = SeparableConvBlock(channels)

        self.fuse_p5_out = FastNormalizedFusion(2)
        self.conv_p5_out = SeparableConvBlock(channels)

        self.downsample = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    @staticmethod
    def _upsample_to(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def _downsample_to(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y = self.downsample(x)
        if y.shape[-2:] != target.shape[-2:]:
            y = F.interpolate(y, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return y

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        p2, p3, p4, p5 = features

        # Top-down pass
        p4_td = self.conv_p4_td(self.fuse_p4_td([p4, self._upsample_to(p5, p4)]))
        p3_td = self.conv_p3_td(self.fuse_p3_td([p3, self._upsample_to(p4_td, p3)]))
        p2_out = self.conv_p2_out(self.fuse_p2_out([p2, self._upsample_to(p3_td, p2)]))

        # Bottom-up pass
        p3_out = self.conv_p3_out(self.fuse_p3_out([p3, p3_td, self._downsample_to(p2_out, p3)]))
        p4_out = self.conv_p4_out(self.fuse_p4_out([p4, p4_td, self._downsample_to(p3_out, p4)]))
        p5_out = self.conv_p5_out(self.fuse_p5_out([p5, self._downsample_to(p4_out, p5)]))

        return [p2_out, p3_out, p4_out, p5_out]


class BiFPNUNet(nn.Module):
    """Original U-Net encoder + bottleneck classifier with EfficientDet BiFPN decoder.

    Preserves the EXACT `UNetEncoder` and `ClassifierHead` of `base_unet` so the
    only architectural change is replacing the plain U-Net skip-concat decoder
    with repeated Weighted BiFPN cells across strides 2, 4, 8, 16 (P2..P5).
    """

    def __init__(
        self,
        num_classes: int = 200,
        base_ch: int = 32,
        fpn_channels: int = 64,
        num_repeats: int = 3,
        dropout: float = 0.2,
        arch_name: str = "bifpn_unet",
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.pretrained_weights_name = None
        self.base_ch = base_ch
        self.fpn_channels = fpn_channels
        self.num_repeats = num_repeats
        self.model_kwargs: dict[str, Any] = {
            "num_classes": num_classes,
            "base_ch": base_ch,
            "fpn_channels": fpn_channels,
            "num_repeats": num_repeats,
            "dropout": dropout,
        }

        # Exact same encoder & bottleneck classifier as base_unet
        self.encoder = UNetEncoder(in_ch=3, base_ch=base_ch)
        _, c2, c3, c4, c5 = self.encoder.out_channels
        self.encoder_channels = list(self.encoder.out_channels)
        self.classifier = ClassifierHead(c5, num_classes, dropout=dropout)

        # Lateral 1x1 projections from strides 2, 4, 8, 16 -> fpn_channels
        self.laterals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, fpn_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(fpn_channels),
                )
                for ch in (c2, c3, c4, c5)
            ]
        )

        # Repeated independent Weighted BiFPN cells
        self.bifpn_cells = nn.ModuleList([BiFPNCell(fpn_channels) for _ in range(num_repeats)])

        # Multi-scale pyramid readout at P2 resolution so all 4 final BiFPN levels
        # (including the bottom-up pass of the last cell) contribute to segmentation.
        self.out_fusion = FastNormalizedFusion(4)
        self.refine = SeparableConvBlock(fpn_channels)
        self.mask_head = nn.Conv2d(fpn_channels, 1, kernel_size=1)

        self.model_notes = (
            f"Original UNetEncoder (base_ch={base_ch}) + bottleneck GAP classifier + "
            f"{num_repeats}x Weighted BiFPN (fpn_channels={fpn_channels}) on P2..P5"
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_hw = x.shape[-2:]
        _, s2, s3, s4, b = self.encoder(x)
        class_logits = self.classifier(b)

        feats = [lat(f) for lat, f in zip(self.laterals, (s2, s3, s4, b))]
        for cell in self.bifpn_cells:
            feats = cell(feats)

        p2, p3, p4, p5 = feats
        p2_hw = p2.shape[-2:]
        fused_p2 = self.out_fusion(
            [
                p2,
                F.interpolate(p3, size=p2_hw, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=p2_hw, mode="bilinear", align_corners=False),
                F.interpolate(p5, size=p2_hw, mode="bilinear", align_corners=False),
            ]
        )

        up_full = F.interpolate(fused_p2, size=orig_hw, mode="bilinear", align_corners=False)
        mask_logits = self.mask_head(self.refine(up_full))
        return {"mask_logits": mask_logits, "class_logits": class_logits}


# ---------------------------------------------------------------------------
# Bonus 1: Pretrained Backbones + Shared U-Net Decoder (+ Optional Attention)
# ---------------------------------------------------------------------------


class TorchvisionMultiScaleEncoder(nn.Module):
    """Wraps torchvision backbones to expose clean multi-scale feature pyramids."""

    def __init__(self, backbone_name: str, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.pretrained_weights_name: str | None = None

        if backbone_name == "mobilenet_v3_large":
            weights = tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            self.pretrained_weights_name = "MobileNet_V3_Large_Weights.IMAGENET1K_V2" if pretrained else None
            net = tv_models.mobilenet_v3_large(weights=weights)
            self.features = net.features
            # Indices ending strides [2, 4, 8, 16, 32]
            self._tap_indices = (1, 3, 6, 12, 16)
            self.out_channels = [16, 24, 40, 112, 960]

        elif backbone_name == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.pretrained_weights_name = "EfficientNet_B0_Weights.IMAGENET1K_V1" if pretrained else None
            net = tv_models.efficientnet_b0(weights=weights)
            self.features = net.features
            # Indices ending strides [2, 4, 8, 16, 32]
            self._tap_indices = (1, 2, 3, 5, 8)
            self.out_channels = [16, 24, 40, 112, 1280]

        elif backbone_name == "efficientnet_b2":
            weights = tv_models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            self.pretrained_weights_name = "EfficientNet_B2_Weights.IMAGENET1K_V1" if pretrained else None
            net = tv_models.efficientnet_b2(weights=weights)
            self.features = net.features
            self._tap_indices = (1, 2, 3, 5, 8)
            self.out_channels = [16, 24, 48, 120, 1408]

        elif backbone_name == "densenet121":
            weights = tv_models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.pretrained_weights_name = "DenseNet121_Weights.IMAGENET1K_V1" if pretrained else None
            net = tv_models.densenet121(weights=weights)
            f = net.features
            # Expose named sub-stages cleanly for strides [2, 4, 8, 16, 32]
            self.stem = nn.Sequential(f.conv0, f.norm0, f.relu0)
            self.stage1 = nn.Sequential(f.pool0, f.denseblock1)
            self.stage2 = nn.Sequential(f.transition1, f.denseblock2)
            self.stage3 = nn.Sequential(f.transition2, f.denseblock3)
            self.stage4 = nn.Sequential(f.transition3, f.denseblock4, f.norm5, nn.ReLU(inplace=True))
            self.out_channels = [64, 256, 512, 1024, 1024]

        elif backbone_name in ("convnext_tiny", "convnext_small"):
            if backbone_name == "convnext_tiny":
                weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
                self.pretrained_weights_name = "ConvNeXt_Tiny_Weights.IMAGENET1K_V1" if pretrained else None
                net = tv_models.convnext_tiny(weights=weights)
            else:
                weights = tv_models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
                self.pretrained_weights_name = "ConvNeXt_Small_Weights.IMAGENET1K_V1" if pretrained else None
                net = tv_models.convnext_small(weights=weights)
            self.features = net.features
            # Indices ending strides [4, 8, 16, 32]
            self._tap_indices = (1, 3, 5, 7)
            self.out_channels = [96, 192, 384, 768]

        else:
            raise ValueError(f"Unsupported torchvision backbone: {backbone_name}")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.backbone_name == "densenet121":
            s1 = self.stem(x)
            s2 = self.stage1(s1)
            s3 = self.stage2(s2)
            s4 = self.stage3(s3)
            s5 = self.stage4(s4)
            return [s1, s2, s3, s4, s5]

        taps: list[torch.Tensor] = []
        tap_set = set(self._tap_indices)
        h = x
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in tap_set:
                taps.append(h)
        return taps


class TimmMultiScaleEncoder(nn.Module):
    """Optional timm backbone wrapper (`arch='timm:<model_name>'`) for hill-climbing."""

    def __init__(self, timm_name: str, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("timm is required for 'timm:<model_name>' architectures") from exc

        self.timm_name = timm_name
        self.pretrained_weights_name = f"timm:{timm_name}" if pretrained else None
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            features_only=True,
        )
        all_channels = list(self.backbone.feature_info.channels())
        # Keep up to the 5 deepest scales (handles 4- or 5-stage backbones cleanly)
        self._start_idx = max(0, len(all_channels) - 5)
        self.out_channels = all_channels[self._start_idx :]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.backbone(x)
        return list(feats[self._start_idx :])


class PretrainedUNetDecoder(nn.Module):
    """Shared U-Net decoder for multi-scale pretrained encoders (4 or 5 feature levels).

    Uses 1x1 Conv+BN+ReLU channel adapters into fixed decoder widths (default 256->128->64->32),
    optional Oktay et al. Spatial Attention Gates at every skip, and bilinear upsampling to
    the exact input spatial resolution (H, W).
    """

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32),
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        num_skips = len(encoder_channels) - 1
        if num_skips < 1 or num_skips > len(decoder_channels):
            raise ValueError(
                f"Expected 2..{len(decoder_channels) + 1} encoder stages, got {len(encoder_channels)}"
            )

        self.use_attention = use_attention
        # Coarsest -> finest order for decoding
        enc_rev = list(reversed(encoder_channels))  # [C_deepest, C_skip0, ..., C_finest]
        dec_widths = list(decoder_channels[:num_skips])

        # 1x1 channel adapter on deepest feature -> dec_widths[0]
        self.bottleneck_adapter = nn.Sequential(
            nn.Conv2d(enc_rev[0], dec_widths[0], kernel_size=1, bias=False),
            nn.BatchNorm2d(dec_widths[0]),
            nn.ReLU(inplace=True),
        )

        self.skip_adapters = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.att_gates = nn.ModuleList() if use_attention else None

        in_ch = dec_widths[0]
        for stage_idx in range(num_skips):
            skip_in_ch = enc_rev[stage_idx + 1]
            out_ch = dec_widths[stage_idx]
            self.skip_adapters.append(
                nn.Sequential(
                    nn.Conv2d(skip_in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )
            )
            if use_attention and self.att_gates is not None:
                self.att_gates.append(AttentionGate(f_g=in_ch, f_l=out_ch, f_int=max(out_ch // 2, 1)))
            self.dec_blocks.append(DoubleConv(in_ch + out_ch, out_ch))
            in_ch = out_ch

        final_ch = dec_widths[-1]
        self.final_refine = nn.Sequential(
            nn.Conv2d(final_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.mask_head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, encoder_feats: list[torch.Tensor], orig_hw: tuple[int, int]) -> torch.Tensor:
        feats_rev = list(reversed(encoder_feats))
        x = self.bottleneck_adapter(feats_rev[0])

        for stage_idx, (skip_adapter, dec_block) in enumerate(zip(self.skip_adapters, self.dec_blocks)):
            skip = skip_adapter(feats_rev[stage_idx + 1])
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.att_gates is not None:
                skip = self.att_gates[stage_idx](x, skip)
            x = dec_block(torch.cat([x, skip], dim=1))

        x = F.interpolate(x, size=orig_hw, mode="bilinear", align_corners=False)
        x = self.final_refine(x)
        return self.mask_head(x)


class PretrainedEncoderUNet(nn.Module):
    """Pretrained encoder wired into the shared U-Net decoder + bottleneck classifier head."""

    def __init__(
        self,
        arch_name: str,
        encoder: nn.Module,
        num_classes: int = 200,
        use_attention: bool = False,
        dropout: float = 0.2,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.encoder = encoder
        self.encoder_channels = list(encoder.out_channels)
        self.pretrained_weights_name = getattr(encoder, "pretrained_weights_name", None)
        self.use_attention = use_attention
        self.model_kwargs: dict[str, Any] = {
            "num_classes": num_classes,
            "use_attention": use_attention,
            "dropout": dropout,
            "decoder_channels": list(decoder_channels),
        }

        self.classifier = ClassifierHead(self.encoder_channels[-1], num_classes, dropout=dropout)
        self.decoder = PretrainedUNetDecoder(
            encoder_channels=self.encoder_channels,
            decoder_channels=decoder_channels,
            use_attention=use_attention,
        )
        self.model_notes = (
            f"Pretrained backbone ({arch_name}, weights={self.pretrained_weights_name}) + "
            f"shared U-Net decoder {list(decoder_channels)}"
            + (" + Spatial Attention Gates" if use_attention else "")
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_hw = x.shape[-2:]
        feats = self.encoder(x)
        class_logits = self.classifier(feats[-1])
        mask_logits = self.decoder(feats, orig_hw=orig_hw)
        return {"mask_logits": mask_logits, "class_logits": class_logits}


# ---------------------------------------------------------------------------
# Public Factory, Parameter Groups, and Introspection API
# ---------------------------------------------------------------------------

_TORCHVISION_ARCH_MAP = {
    "mobilenet_v3_large_unet": "mobilenet_v3_large",
    "efficientnet_b0_unet": "efficientnet_b0",
    "densenet121_unet": "densenet121",
    "efficientnet_b2_unet": "efficientnet_b2",
    "convnext_tiny_unet": "convnext_tiny",
    "convnext_small_unet": "convnext_small",
}


def build_model(
    arch: str,
    num_classes: int = 200,
    pretrained: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Instantiate any supported CSE428 segmentation + classification architecture."""
    dropout = float(kwargs.get("dropout", 0.2))

    if arch == "base_unet":
        base_ch = int(kwargs.get("base_ch", 32))
        return UNet(num_classes=num_classes, base_ch=base_ch, use_attention=False, dropout=dropout)

    if arch == "attention_unet":
        base_ch = int(kwargs.get("base_ch", 32))
        return UNet(num_classes=num_classes, base_ch=base_ch, use_attention=True, dropout=dropout)

    if arch == "bifpn_unet":
        base_ch = int(kwargs.get("base_ch", 32))
        fpn_channels = int(kwargs.get("fpn_channels", 64))
        num_repeats = int(kwargs.get("num_repeats", kwargs.get("fpn_repeats", 3)))
        return BiFPNUNet(
            num_classes=num_classes,
            base_ch=base_ch,
            fpn_channels=fpn_channels,
            num_repeats=num_repeats,
            dropout=dropout,
            arch_name="bifpn_unet",
        )

    if arch == "bifpn_unet_scaled":
        base_ch = int(kwargs.get("base_ch", 32))
        fpn_channels = int(kwargs.get("fpn_channels", 80))
        num_repeats = int(kwargs.get("num_repeats", kwargs.get("fpn_repeats", 4)))
        return BiFPNUNet(
            num_classes=num_classes,
            base_ch=base_ch,
            fpn_channels=fpn_channels,
            num_repeats=num_repeats,
            dropout=dropout,
            arch_name="bifpn_unet_scaled",
        )

    use_attention = bool(kwargs.get("use_attention", False))
    decoder_channels = tuple(kwargs.get("decoder_channels", (256, 128, 64, 32)))

    if arch in _TORCHVISION_ARCH_MAP:
        encoder = TorchvisionMultiScaleEncoder(_TORCHVISION_ARCH_MAP[arch], pretrained=pretrained)
        return PretrainedEncoderUNet(
            arch_name=arch,
            encoder=encoder,
            num_classes=num_classes,
            use_attention=use_attention,
            dropout=dropout,
            decoder_channels=decoder_channels,
        )

    if arch.startswith("timm:"):
        timm_name = arch.split("timm:", 1)[1]
        encoder = TimmMultiScaleEncoder(timm_name=timm_name, pretrained=pretrained)
        return PretrainedEncoderUNet(
            arch_name=arch,
            encoder=encoder,
            num_classes=num_classes,
            use_attention=use_attention,
            dropout=dropout,
            decoder_channels=decoder_channels,
        )

    supported = sorted(list(SCRATCH_ARCHS) + list(_TORCHVISION_ARCH_MAP.keys()))
    raise ValueError(f"Unknown arch '{arch}'. Supported: {supported} or 'timm:<model_name>'.")


def get_param_groups(
    model: nn.Module,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Split trainable parameters into encoder vs decoder/classifier groups with clean weight decay.

    1D parameters (BatchNorm/LayerNorm weights, biases, BiFPN fusion weights) receive
    `weight_decay = 0.0`. When `encoder_lr == head_lr` (scratch training), parameters are
    consolidated into 2 groups (`decay` and `no_decay`).
    """
    encoder_ids: set[int] = set()
    if hasattr(model, "encoder") and isinstance(model.encoder, nn.Module):
        encoder_ids = {id(p) for p in model.encoder.parameters()}

    buckets: dict[str, list[nn.Parameter]] = {
        "encoder_decay": [],
        "encoder_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or name.endswith(".bias")
        is_encoder = id(param) in encoder_ids

        if encoder_lr == head_lr:
            key = "head_no_decay" if is_no_decay else "head_decay"
        elif is_encoder:
            key = "encoder_no_decay" if is_no_decay else "encoder_decay"
        else:
            key = "head_no_decay" if is_no_decay else "head_decay"
        buckets[key].append(param)

    groups: list[dict[str, Any]] = []
    specs = [
        ("encoder_decay", encoder_lr, weight_decay),
        ("encoder_no_decay", encoder_lr, 0.0),
        ("head_decay", head_lr, weight_decay),
        ("head_no_decay", head_lr, 0.0),
    ]
    for key, lr, wd in specs:
        if buckets[key]:
            groups.append(
                {
                    "params": buckets[key],
                    "lr": lr,
                    "weight_decay": wd,
                    "group_name": key if encoder_lr != head_lr else key.replace("head_", "all_"),
                }
            )
    return groups


def describe_model(model: nn.Module) -> dict[str, Any]:
    """Return a JSON-serializable architecture summary for receipts and comparison tables."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_params = (
        sum(p.numel() for p in model.encoder.parameters())
        if hasattr(model, "encoder") and isinstance(model.encoder, nn.Module)
        else 0
    )
    return {
        "arch": getattr(model, "arch_name", model.__class__.__name__),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "encoder_params": int(encoder_params),
        "decoder_and_head_params": int(total_params - encoder_params),
        "pretrained_weights_name": getattr(model, "pretrained_weights_name", None),
        "encoder_channels": list(getattr(model, "encoder_channels", [])),
        "notes": getattr(model, "model_notes", ""),
    }
