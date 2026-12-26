# Malaria Parasite Detection in Blood Smears

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-malaria-cells/blob/main/notebooks/train_colab.ipynb)

**Modality:** Microscopy
**Dataset:** [iarunava/cell-images-for-detecting-malaria](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria)
**Task:** classification

Parasitized vs uninfected single-cell images (about 27.5k).

## What this project tries to beat
Cells are small so low resolution suffices. Aim for top accuracy with a cheap model and calibrated probabilities.

## Method
- Backbone: `efficientnet_b0.ra_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. The split is **stratified by label** and made at image level (these datasets have no patient ids, so slices or images from one patient can fall on both sides). Training uses one split of the remaining 85%: about 70% of all images for training and 15% for validation (used for early stopping and model selection). In the published run this gave 23424 training/validation images and 4134 test images.

- **Methodology.** `efficientnet_b0.ra_in1k` (timm, pretrained), input 128 px. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, vflip, color_jitter, brightness_contrast, rotation up to 180 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | efficientnet_b0.ra_in1k | resnet50.a1_in1k |
| image size | 128 | 128 |
| max epochs (early-stop patience) | 12 (8) | 10 (8) |
| batch size | 64 | 64 |
| learning rate / weight decay | 0.0005 / 0.01 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | cross-entropy, label smoothing 0.1, class-weighted | cross-entropy |
| folds | 1 | 1 |
| mixup / EMA / TTA | 0 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Accuracy, balanced accuracy, macro-F1, Cohen's kappa, ROC AUC, plus sensitivity and specificity for binary tasks. The confusion matrix is saved in `metrics.json` and plotted. Per-class precision and recall are not reported separately; macro-F1 and the confusion matrix cover them.

- **Baseline comparison.** Same split, plain ResNet recipe: accuracy 97.1%; this recipe: 97.7%, which is **higher** (4134 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** Grad-CAM heat maps on test images (`results/05_malaria_cells/gradcam.png`) show which regions drive each prediction; they are a sanity check, not proof of correct reasoning.

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** Efficiency study (accuracy vs params and latency); Rotation-invariant augmentation; Distillation into a tiny mobile model.
<!-- /METHOD -->

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=0.9961, accuracy=0.9715, macro_f1=0.9715, balanced_accuracy=0.9715, sensitivity=0.9753, specificity=0.9676 |
| **ours** | efficientnet_b0.ra_in1k | auc=0.9980, accuracy=0.9773, macro_f1=0.9773, balanced_accuracy=0.9773, sensitivity=0.9845, specificity=0.9700 |

![confusion.png](results/05_malaria_cells/confusion.png)
![roc.png](results/05_malaria_cells/roc.png)
![curves.png](results/05_malaria_cells/curves.png)
![gradcam.png](results/05_malaria_cells/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 4,134 images, single run. EfficientNet-B0 reaches 97.73% accuracy vs 97.15% for ResNet50 while being a much smaller network (about 5M vs 25M parameters), which is the point of this project (efficiency).
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Efficiency study (accuracy vs params and latency)
- Rotation-invariant augmentation
- Distillation into a tiny mobile model

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
