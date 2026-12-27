# CSE428 CUB-200-2011 Project — Viva & Code Walkthrough Cheatsheet

> Purpose: Crisp, accurate explanations of every module and design choice so any block of code can be explained live without triggering the GPT penalty rule.

---

## 1. Dataset, Splits & Mask Processing (`scripts/make_splits.py`, `src/data.py`)
- **Dataset:** CUB-200-2011 has **11,788** bird images across **200** species (`classes.txt`), each with a grayscale segmentation mask (`segmentations/*.png`).
- **Why threshold masks at 128 (`binarize_mask`)?** Raw CUB masks store `uint8` certainty values (`0..255`). Thresholding `mask >= 128` yields a crisp binary `{0.0, 1.0}` foreground/background mask as specified in the project guidelines.
- **How are train / val / test split without leakage?**
  - Official `train_test_split.txt` marks **5,794** images as test (`is_train == 0`) — kept **100% sealed** until final evaluation.
  - From the **5,994** official training images, stratified sampling (seed `42`) allocates **5 images/species (1,000 total)** to `val` and the remaining **4,994** to `train`.
  - `manifest_sha256` guarantees every script and checkpoint uses the exact same split.
- **Why letterbox + `valid_mask` instead of naive squashing?**
  - Resizing aspect-preserving (`max(H, W) == img_size`) preserves bird proportions (beaks/wings are not distorted).
  - Padding to square `(img_size, img_size)` adds black borders; `valid_mask` (`1.0` inside image, `0.0` in padding) prevents border pixels from distorting BCE/Dice loss or inflating background IoU.
  - `unpad_mask(mask, meta)` reverses the exact padding and resizes back to `(orig_h, orig_w)` for visualization and true-resolution IoU.
- **Augmentation (Train only):** Paired horizontal flip, random affine (rotation, scale, translation) applied **identically** to image (bilinear), mask (nearest), and `valid_mask` (nearest, fill=0), plus image-only `ColorJitter`. Validation/test are deterministic.

---

## 2. Loss & Evaluation Metrics (`src/metrics.py`)
- **Joint Multi-Task Loss:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{seg}} \left(0.5\,\mathcal{L}_{\text{BCE}} + 0.5\,\mathcal{L}_{\text{Dice}}\right)$$
  - **Why masked BCE + Soft Dice?** BCE gives pixel-wise gradient signal; Soft Dice directly optimizes overlap (IoU-like) and handles foreground/background class imbalance. Both are restricted to `valid_mask > 0.5`.
  - **Why FP32 for Soft Dice?** Under FP16 mixed precision, summing squared probabilities/targets can overflow or lose precision; computing Soft Dice in FP32 prevents NaNs.
- **Segmentation Metrics:**
  - `fg_iou` / `bg_iou` / `miou = 0.5 * (fg_iou + bg_iou)` accumulated over valid pixels across the dataset.
  - `mean_per_image_fg_iou` averages per-image foreground IoU (with empty-union guard: `1.0` if both empty else `0.0`).
- **Classification Metrics:** `top1_acc`, `top5_acc`, `macro_precision`, `macro_recall`, `macro_f1` (equal weight across all 200 species via `zero_division=0`), plus a `200x200` confusion matrix.

---

## 3. Architectures (`src/models.py`)
- **Base U-Net (`base_unet`, Ronneberger et al. 1505.04597):**
  - 4-stage contracting encoder (`base_ch -> 2x -> 4x -> 8x`, each double `3x3 Conv + BN + ReLU` + `2x2 MaxPool`) + bottleneck (`16x`).
  - **Joint classifier head:** `GlobalAveragePooling -> Dropout(0.2) -> Linear(16*base_ch, 200)` attached directly to the encoder bottleneck.
  - 4-stage expansive decoder using `ConvTranspose2d(stride=2)` upsampling + skip concatenation + double `3x3 Conv + BN + ReLU` + `1x1 Conv` mask head.
- **Attention U-Net (`attention_unet`, Oktay et al. 1804.03999):**
  - Identical encoder, widths, and bottleneck classifier as `base_unet`.
  - Adds **Spatial Attention Gates** at all 4 skip connections:
    $$\alpha = \sigma\left(\psi\left(\text{ReLU}(W_g(g) + W_x(x))\right)\right), \quad x_{\text{att}} = \alpha \odot x$$
    Coarse gating signal `g` suppresses background clutter in fine skip features `x` before concatenation.
  - *Implementation detail:* `AttentionGate` uses BatchNorm after `W_g`, `W_x`, and `psi` (a common PyTorch stabilization variant of Oktay Eq. 1–2; note that `bias=True` on `Conv2d` before `BatchNorm2d` is absorbed by BN's centering).
- **Bonus 1 — Pretrained Encoders (`mobilenet_v3_large_unet`, `efficientnet_b0_unet`, `densenet121_unet`):**
  - ImageNet-pretrained backbones replace the scratch encoder; multi-scale features (strides 2/4/8/16/32) pass through `1x1` adapters into the shared 4-stage U-Net decoder, with GAP + Dropout + Linear classifier on the deepest feature.
  - Differential learning rates (`encoder_lr = 0.1 * head_lr`) prevent destroying pretrained features while the decoder/head warm up.
- **Bonus 3 — EfficientDet BiFPN Decoder (`bifpn_unet`, Tan et al. 1911.09070):**
  - Keeps the **exact `base_unet` encoder & bottleneck classifier**, replacing the decoder with repeated **Weighted BiFPN** cells over projected multi-scale features (`P2..P5`, strides 2/4/8/16; full-resolution stride-1 `s1` skip is omitted). The final mask readout **fuses all 4 output pyramid levels (`P2..P5`) at `P2` resolution** before upsampling to `(H, W)`.
  - Uses **fast normalized fusion**: $y = \sum_i \frac{\text{ReLU}(w_i)}{\epsilon + \sum_j \text{ReLU}(w_j)} x_i$, depthwise-separable `3x3` conv + BN + SiLU, top-down + bottom-up bidirectional paths, and omits redundant single-input nodes.

---

## 4. Offline Demo & Visualization (`src/demo.py`)
- **`load_checkpoint(ckpt_path, device="cpu")`:** Instantiates the model with **`pretrained=False`** (zero internet dependency during live viva/demo!) and loads `model_state_dict` from `best.pt`.
- **`overlay_mask_on_image`:** Alpha-blends red `(220, 40, 40)` at `alpha=0.45` strictly over pixels where `binary_mask > 0.5`.
- **`predict_and_display`:** Works identically on a dataset index OR an unlabeled portrait-aspect path (`experiments/demo_external_portrait.jpg` — a re-encoded validation image with metadata/label/mask stripped to verify arbitrary-path unlabeled inference and unpadded `(orig_h, orig_w)` coordinates, without claiming external-domain accuracy) -> deterministic letterbox -> optional horizontal-flip TTA (`flip_tta=True`, unflipping predicted mask probabilities before averaging) -> `unpad_mask` back to original `(orig_h, orig_w)` -> renders the exact 3-line header and 3-panel layout required by the PDF guidelines.
  - *Single-image IoU vs Dataset `MetricTracker`:* `predict_and_display` unpads the predicted mask back to the **native original `(orig_h, orig_w)` resolution** and computes exact native-pixel IoU against the original binary mask, whereas `MetricTracker` evaluates at letterbox `img_size` strictly inside `valid_mask > 0.5` for batched dataset efficiency.
- **Cached Demo Selector (`DemoModelRegistry` / `get_demo_model`) & Latency Benchmarking (`benchmark_cpu_latency`):** Keeps the 4-model live demo roster (`base_unet`, `attention_unet`, `bifpn_unet`, `finalist`) warm in memory after first load, respects each checkpoint's saved `img_size`, and measures pure CPU forward-pass latency (`median_ms`, `p95_ms`) separately from one-time disk load.

---

## 5. Key Experimental & Viva Talking Points
- **ImageNet-22K/1K Pretraining & CUB/ImageNet Overlap Disclosure:**
  - All downstream fine-tuning, hyperparameter tuning, and checkpoint selection are performed **strictly on our frozen CUB-200-2011 `train` (4,994) and `val` (1,000) splits**, leaving the official 5,794-image `test` split completely sealed until final one-shot evaluation.
  - *Honest overlap disclosure:* Caltech documents **shared images** between CUB-200-2011 and ImageNet, so we cannot certify that every official CUB test photograph was unseen during upstream ImageNet-22K/1K pretraining (the exact overlap count for these specific weights is unknown; our frozen split and SHA-256 hashes guarantee strictly downstream zero-leakage alongside our from-scratch U-Net baselines).
- **Core Attention U-Net vs Base U-Net (Matched 40-epoch Scratch Pair):**
  - On `val` (`N=1,000`), Attention U-Net outperformed Base U-Net on all 5 core metrics (`Top-1`: `43.10%` vs `42.80%`, `fg-IoU`: `81.85%` vs `81.45%`, per-image `fg-IoU` `+0.55 pp, p=0.014`).
  - On the **sealed official test set (`N=5,794`)**, paired bootstrap over the 5,794 test images (`2,000` resamples, quantifying test-image variation for one trained pair) confirmed: `Top-1`: **`43.61%` vs `42.30%`** (`+1.31 pp [95% CI: +0.29, +2.31], p = 0.0090`), `Top-5`: `74.92%` vs `74.39%`, `Macro-F1`: `43.16%` vs `41.78%`, pooled `fg-IoU`: **`81.87%` vs `81.33%`**, and per-image `fg-IoU`: **`82.15%` vs `81.57%`** (`+0.58 pp [95% CI: +0.42, +0.75], 0/2,000 resamples <= 0 (p < 0.001)`).
- **Bonus 1 Pretrained Classifiers in U-Net (Sealed Test `N=5,794`):**
  - Clean monotonic scaling across all 3 backbones (`256px`, 30 epochs, matched config): `MobileNetV3-Large` (`70.07%` Top-1, `90.05%` FG-IoU) < `EfficientNet-B0` (`72.58%` Top-1, `90.67%` FG-IoU) < **`DenseNet121`** (`75.56%` Top-1, `94.15%` Top-5, `75.73%` Macro-F1, `91.14%` FG-IoU, `94.88%` mIoU).
- **Bonus 3 BiFPN 256px & Compound-Scaled 320px Trade-Off vs Base U-Net:**
  - With **37% fewer parameters** (`4.97M` vs `7.87M`), `bifpn_unet` (256px) surges on sealed test to **`85.01%` FG-IoU / `91.31%` mIoU** (`+3.67 pp` pooled vs Base `81.33%`), while `bifpn_unet_scaled` (a whole compound-scaled configuration changing `320px` resolution, `fpn_channels=80`, and `repeats=4` together; `5.08M` params) reaches **`86.57%` FG-IoU / `92.24%` mIoU**, trading Top-1 (`39.99%` / `34.60%` vs `42.30%`).
  - *Plausible explanation (without overclaiming causality):* Stronger multi-scale bidirectional feature fusion increases segmentation gradient influence on the shared scratch encoder, biasing shared features slightly toward class-agnostic foreground localization over fine-grained species discrimination.
- **Bonus 2 Horizon & LR Trade-Offs (`efficientnet_b0_unet`):**
  - At the **15-epoch** grid horizon, `adamw_1e-3` led on `val` (`71.70%` vs `sgd_1e-1` `71.50%`); on fresh **30-epoch** schedules, `sgd_1e-1` overtook (`72.90%` val Top-1, **`73.78%` sealed test Top-1**, `73.78%` Macro-F1) while `adamw_1e-3` peaked earlier at Ep 17 (`72.70%` val / `72.44%` test Top-1). Meanwhile, the original `adamw_3e-4` 30-epoch schedule retained the highest `Top-5` (`92.22%` test) and `fg-IoU` (`90.67%` test), highlighting real Top-1 vs Top-5 trade-offs across optimizers/schedules.
- **Checkpoint Selection & Receipt Provenance:**
  - Scratch architectures (`base_unet`, `attention_unet`, `bifpn_unet`, `bifpn_unet_scaled`) use `--select-metric joint` (`0.5 * top1_acc + 0.5 * fg_iou`) because both tasks start from random initialization; pretrained backbones (Bonus 1, Bonus 2, and Stage 6) use `--select-metric top1_acc` because segmentation exceeds `90%` IoU rapidly while fine-grained 200-way classification is the primary differentiator.
  - Note: `sealed_test_eval/*/receipt.json` `config` fields reflect eval-command defaults, whereas actual training hyperparameters live in each model's training `receipt.json`. Total estimated Modal GPU compute spend across the project was `$11.0943 / $25.00` (`1.3944 / 26.00` T4-hrs).

---

## 6. Final Sealed Official Test Results (`N = 5,794`) & Measured Mac CPU Latencies
- **Designated Finalist (`s6_step3b_segw_0.5`: `timm:convnext_small.fb_in22k_ft_in1k_384` + Spatial Attention Gates, `384px`, `seg_weight=0.5`):**
  - **Sealed Official Test (`N = 5,794`, `flip_tta=False`):** **`89.75%` Top-1**, **`97.93%` Top-5**, **`90.05%` Macro-P**, **`89.84%` Macro-R**, **`89.67%` Macro-F1**, **`92.73%` FG-IoU**, **`98.88%` BG-IoU**, **`95.81%` mIoU**, **`92.07%` Per-Image FG-IoU**.
  - **Why `ConvNeXt-Small` + `seg_weight=0.5` without Flip-TTA?** Tied `ConvNeXt-Base` on Wave 1 val Top-1 (`88.50%`) with 42% fewer parameters (`52.6M` vs `90.8M`); lowering `seg_weight` from `1.0` to `0.5` boosted val Top-1 to `88.80%` (Seed 43 independently confirmed reproducibility of this chosen `seg_weight=0.5` configuration at `88.40%` Top-1 / `92.80%` FG-IoU, without claiming an independent seed-43 comparison against `seg_weight=1.0`). Val Flip-TTA (`88.70%` Top-1, `97.70%` Top-5, `88.15%` Macro-F1, `92.94%` FG-IoU) dipped Top-1 by `-0.10 pp` while increasing measured Mac CPU median latency from `1760.8 ms` to `3568.6 ms`, so `flip_tta=False` stayed frozen.
- **Measured Offline Mac CPU Inference Latencies (`warmup=5, runs=30`, separate from model load):**
  - `base_unet` (`256px`, `flip_tta=False`): load `53.2 ms` | median **`174.9 ms`** (`p95 = 214.2 ms`)
  - `attention_unet` (`256px`, `flip_tta=False`): load `55.0 ms` | median **`177.9 ms`** (`p95 = 216.3 ms`)
  - `bifpn_unet` (`256px`, `flip_tta=False`): load `43.1 ms` | median **`94.3 ms`** (`p95 = 109.2 ms`)
  - `finalist` (`384px`, `flip_tta=False`): load `1127.2 ms` | median **`1760.8 ms`** (`p95 = 2047.3 ms`)
  - `finalist (tta)` (`384px`, `flip_tta=True`): load `1256.2 ms` | median **`3568.6 ms`** (`p95 = 4554.7 ms`)
