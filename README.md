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
