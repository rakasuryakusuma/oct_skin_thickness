# OCT Skin Layer Segmentation & Thickness Measurement Benchmark

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Segmentation-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause%20%2B%20Academic%20Citation-orange.svg)](LICENSE)

An end-to-end deep learning training, evaluation, and thickness quantification pipeline for **Optical Coherence Tomography (OCT)** skin B-scan images (`512 × 512 px`, physically calibrated at `1 mm = 200 px` / `5.0 µm/px`). Designed to benchmark **U-Net**, **U-Net++**, and **SegFormer** on multi-class skin layer boundary segmentation and automated *Stratum Corneum* (SC) and *Epidermis* (ED) thickness measurement.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Target Classes & Calibration](#2-target-classes--calibration)
3. [Key Features](#3-key-features)
4. [Expected Dataset Structure](#4-expected-dataset-structure)
5. [Quick Start (Google Colab / Local)](#5-quick-start-google-colab--local)
6. [Evaluation Metrics & Outputs](#6-evaluation-metrics--outputs)
7. [Citation & Academic Use](#7-citation--academic-use)
8. [License](#8-license)

---

## 1. Overview

This repository provides [`OCT_Skin_Layer_Segmentation_Benchmark.ipynb`](OCT_Skin_Layer_Segmentation_Benchmark.ipynb), a clean, self-contained notebook for training and comparing semantic segmentation architectures on OCT skin cross-sections:

- **U-Net** (`ResNet-34` encoder)
- **U-Net++** (`ResNet-34` nested dense skip encoder)
- **SegFormer** (`MiT-B1` hierarchical vision transformer encoder)

Each model is trained in its own independent notebook cell with per-epoch logging, automatic best-checkpoint saving, and optional Google Drive synchronization.

---

## 2. Target Classes & Calibration

| Class ID | Boundary Name | Overlay Color | Description |
| :---: | :--- | :---: | :--- |
| **`0`** | `Background` | - | Background pixels |
| **`1`** | `Top SC` | Red (`#FF2D2D`) | Skin surface / upper boundary of the *Stratum Corneum* |
| **`2`** | `Bot SC` | Yellow (`#FFE600`) | Lower boundary of the *Stratum Corneum* (SC–Epidermis junction) |
| **`3`** | `End ED` | Green (`#00E640`) | Lower boundary of the *Epidermis* (optional per image) |

- **Image Resolution:** `512 × 512` pixels
- **Physical Calibration:** `5.0 µm/px` (`1 mm = 200 px`)
- **Layer Thickness Formulas:**
  - `SC Thickness (µm) = (y_bot_sc - y_top_sc) × 5.0`
  - `ED Thickness (µm) = (y_end_ed - y_bot_sc) × 5.0`

---

## 3. Key Features

- **Partial-Label Aware Hybrid Loss (`BoundaryHybridLoss`):** Combines class-weighted Cross-Entropy and Multiclass Dice Loss. Images without a visible `End ED` boundary (`{1, 2}` only) automatically mask out Class 3 loss so they train `Top SC` and `Bot SC` cleanly without inducing false-positive `End ED` predictions.
- **Subject-Wise Train/Validation Split & Balanced Sampling:** Groups samples by subject (`80/20` split) to prevent data leakage across adjacent slices and applies a `WeightedRandomSampler` so every subject contributes equally per epoch.
- **Depth-Invariant Augmentation:** Includes wide vertical translation (`±22%`), horizontal flip, mild scaling/rotation, brightness/contrast jitter, and Gaussian noise.
- **Sub-Pixel Curve Extraction:** Uses probability-weighted vertical expectation followed by Savitzky-Golay smoothing (`window=11, polyorder=2`) with monotonic anatomical ordering (`y_top_sc < y_bot_sc < y_end_ed`).
- **Modular Per-Model Training Cells:** Train `UNet_ResNet34`, `UNetPlusPlus_ResNet34`, and `SegFormer_MiTB1` in separate cells with epoch-by-epoch metrics and automatic checkpoint saving.

---

## 4. Expected Dataset Structure

Place your dataset inside `./data` (or provide a `.zip` archive via `CONFIG['dataset_zip']`):

```text
data/
├── point_A/
│   ├── sample_001_crop.png     # 512x512 RGB/grayscale OCT image
│   └── sample_001_mask.png     # 512x512 uint8 mask with values {0, 1, 2, 3}
└── point_B/
    ├── images/
    │   └── sample_002_crop.png
    └── masks/
        └── sample_002_mask.png
```

---

## 5. Quick Start (Google Colab / Local)

1. Open [`OCT_Skin_Layer_Segmentation_Benchmark.ipynb`](OCT_Skin_Layer_Segmentation_Benchmark.ipynb) in Google Colab (select **Runtime → T4 GPU**) or JupyterLab.
2. Adjust paths or hyperparameters in **`STEP 2` (`CONFIG`)**:
   - `dataset_dir`: `'./data'` (or set `dataset_zip` to your `.zip` path)
   - `result_dir`: `'./results'`
   - `use_google_drive`: set to `True` on Colab to automatically back up weights, logs, graphs, and predictions to Google Drive.
3. Run **`STEP 1` – `STEP 6A`** to prepare the dataset, DataLoaders, and training engine.
4. Run **`STEP 6B`**, **`STEP 6C`**, and **`STEP 6D`** to train each model individually.
5. Run **`STEP 7`** for full evaluation tables and figures, and **`STEP 8`** to export per-sample predictions and thickness CSVs.

---

## 6. Evaluation Metrics & Outputs

All outputs are saved under `./results/`:

- `weights/best_<Model>.pth` - Best model checkpoints (selected by lowest combined SC + ED thickness MAE)
- `training_history_<Model>.csv` - Per-epoch loss, learning rate, and validation metrics
- `evaluation_graphs/` - Quantitative CSV (`evaluation_metrics_full.csv`), learning curves, Accuracy / F1 / Precision / Recall / IoU bar charts, per-class F1 breakdown, and normalized `4×4` confusion matrices
- `predictions/` - Predicted masks (`{0, 1, 2, 3}`), visual overlays, per-model prediction summaries, and side-by-side comparison grids
- `curves_csv/` & `all_samples_thickness_summary.csv` - Sub-pixel boundary coordinates and thickness profiles in `px` and `µm`

---

## 7. Citation & Academic Use

If you use this codebase or workflow in your research, thesis, or publication, please cite:

```bibtex
@software{kusuma_oct_segmentation_benchmark_2026,
  author       = {Kusuma, Raka Surya},
  title        = {{OCT Skin Layer Segmentation and Thickness Measurement Benchmark}},
  year         = {2026},
  url          = {https://github.com/rakasuryakusuma}
}
```

---

## 8. License

This project is licensed under the **BSD 3-Clause License with an Academic Citation Requirement** - see the [`LICENSE`](LICENSE) file for details.
