# Experiment records

Start with the [evaluation roster](sealed_test_eval/roster_manifest.json). Paths beginning with project/ refer to the repository root. Each official test directory contains a receipt, predicted classes and a confusion matrix. The [finalist receipt](sealed_test_eval/stage6_finalist/receipt.json) records the best overall test performance.

| Directory prefix | Purpose |
|---|---|
| stage1 | Small training and hardware checks |
| stage2 | Base and Attention U-Net comparison |
| stage3 | MobileNet, EfficientNet and DenseNet encoders |
| stage4 | BiFPN decoder and scaled variant |
| stage5 | Six optimizer and learning-rate trials plus two longer runs |
| stage6 | ConvNeXt selection, alternate seeds and flip averaging |
| sealed_test_eval | Ten evaluated checkpoints on the official test split |

The [release](https://github.com/sharzilnfz/cub200-bird-vision/releases/tag/v1.0) stores 26 best checkpoints and two last-step snapshots. Only ten have official test results. Each double hyphen in a release asset name represents a directory separator. Use the download script to restore the original structure automatically.
