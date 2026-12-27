# Bird segmentation and species classification

One bird photograph goes into a shared encoder. A decoder outlines the bird and a classifier predicts one of 200 species. This CSE428 project compares Base U-Net, Attention U-Net, pretrained encoders and a bidirectional feature pyramid decoder on CUB-200-2011.

[Main project notebook](notebooks/CSE428_CUB200_Project.ipynb) · [Open in Colab](https://colab.research.google.com/github/sharzilnfz/cub200-bird-vision/blob/main/notebooks/Colab.ipynb) · [Local notebook](notebooks/Local.ipynb) · [Model downloads](https://github.com/sharzilnfz/cub200-bird-vision/releases/tag/v1.0) · [Experiment guide](experiments/README.md)

## Choose a notebook

| Notebook | Use it for |
|---|---|
| [Main project report](notebooks/CSE428_CUB200_Project.ipynb) | Original ten sections, model comparisons, paired bootstrap intervals, test metrics and CPU timing |
| [Classroom](notebooks/CSE428_Classroom.ipynb) | Guided walkthrough with intermediate tensors, model choices and a training exercise |
| [Local](notebooks/Local.ipynb) | Offline inference on a dataset index or a folder of photos |
| [Colab](notebooks/Colab.ipynb) | Hosted demonstration with a photo picker and model selectors |

The main report retains the original code, charts and score tables. Run it in order after dataset setup and the evaluated checkpoint download to regenerate photo outputs. The last cell benchmarks five inference settings and can take several minutes on CPU.

For review, see the [code walkthrough](docs/Walkthrough.md), [practice questions](docs/Practice.html) and [experiment leaderboard](experiments/leaderboard.json). Open the practice HTML locally in a browser.

## Try your own photo

Use macOS, Linux or Ubuntu under WSL with [uv](https://docs.astral.sh/uv/). The first run needs internet access. The default download includes the two required U-Nets and the finalist. CPU inference works without the training dataset.

```sh
git clone https://github.com/sharzilnfz/cub200-bird-vision.git
cd cub200-bird-vision
uv sync --frozen
uv run python scripts/download_models.py
uv run python -m src.live /path/to/bird.jpg --no-match
```

Replace the last path with your photo or a folder. Open **Predictions/** for one PNG per model and input. To run just the strongest classifier, append `--models stage6_finalist`. Each figure shows the original, the reference overlay and the predicted overlay. A photo alone cannot supply ground truth or an IoU score. For a single annotated photo, add `--label "Eastern Towhee" --mask /path/to/mask.png` with the actual species and aligned mask.

## Run the full walkthrough

1. Follow [dataset setup](data/README.md) for the original images and segmentation masks.
2. Run `uv run python scripts/download_models.py --evaluated` to restore the ten evaluated models. Use `--all` for all 28 checkpoint files. The downloader verifies each file against its [SHA-256 digest](experiments/CHECKPOINTS.txt) and skips valid copies.
3. Run `uv run jupyter lab notebooks/Local.ipynb`. Execute setup once. Demo A compares test position 517 across three models. Demo B reads photos from **Incoming/**. Sections 1–9 explain the experiments. Lab runs one disposable training update. Source desk shows numbered Python code.

For **Colab**, place the two extracted dataset directories under **My Drive/CUB200/** and open the Colab link above. Run all and authorize Drive access. The first cell downloads all checkpoints into the temporary runtime. Team members with the complete 3.86 GB course archive in My Drive can use that instead. In Demo B choose **Upload** and rerun just that cell to select photos.

## Results on 5,794 official test images

| Model | Top-1 | Top-5 | Bird IoU | Mean IoU |
|---|---:|---:|---:|---:|
| Base U-Net | 42.30% | 74.39% | 81.33% | 89.16% |
| Attention U-Net | 43.61% | 74.92% | 81.87% | 89.48% |
| BiFPN decoder at 256 px | 39.99% | 71.66% | 85.01% | 91.31% |
| DenseNet121 | 75.56% | 94.15% | 91.14% | 94.88% |
| ConvNeXt Small with attention | **89.75%** | **97.93%** | **92.73%** | **95.81%** |

BiFPN improved the outline over Base U-Net while species accuracy fell. The finalist changed the pretrained encoder, input resolution and segmentation loss weight together. These results cannot isolate a single cause for its improvement.

## Repository map

| Directory | Start here |
|---|---|
| [notebooks](notebooks/) | Choose the local or Colab walkthrough |
| [src](src/) | [Data and augmentation](src/data.py), [architectures](src/models.py), [training](src/train.py), [metrics](src/metrics.py), [inference](src/demo.py) and [file inputs](src/live.py) |
| [scripts](scripts/) | Model downloads and split generation |
| [data](data/) | Frozen split and exact photo lookup |
| [experiments](experiments/) | Training settings, curves, test predictions and confusion matrices |
| [tests](tests/) | After dataset setup, run `uv run pytest -q` to check the pipeline |

To inspect the training options run `uv run python -m src.train --help`. Training and evaluation use 4,994 training images, 1,000 validation images and 5,794 test images. Only training images receive random augmentation.
