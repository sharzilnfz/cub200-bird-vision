# Dataset setup

Download the photographs and segmentation masks from [Caltech-UCSD Birds-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/). Extract both archives here. The first level under images and segmentations should be the species folders.

```text
data/
  CUB_200_2011/
    images/
    images.txt
    classes.txt
    image_class_labels.txt
    train_test_split.txt
  segmentations/
  split_manifest.json
  photo_ids.json
```

For Colab, put CUB_200_2011 and segmentations inside My Drive/CUB200. The repository provides the JSON files.

The split manifest holds relative paths and labels. The lookup file maps an exact image digest to candidate CUB IDs. Only a unique match supplies reference annotations. A changed JPEG may have a different digest. Raw mask pixels of 128 or higher count as foreground.

Dataset credit goes to Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, Caltech, 2011. Consult the dataset page for attribution and use terms.
