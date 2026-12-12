# Meniscus MRI Segmentation & Radiomics Classification Pipeline

A two-stage deep learning and radiomics pipeline for **coronal knee MRI meniscus horn localization and pathology classification** (`Degeneration`, `Tear`, `Tear_with_Degeneration`).

1. **Stage 1 — U-Net v3.1 Segmentation & ROI Extraction** (`src/01_unet_segmentation_roi.py`):
   Generates ground-truth masks from red hand-drawn clinical overlays, inpaints the overlays out of the MRI slices, trains a lightweight 2D U-Net (`256x256`), and extracts meniscus horn ROIs using morphological dilation, convex hull merging, adaptive padding, and horizontal extension (`H_PAD = 40`).
2. **Stage 2 — Mahotas Radiomics & Tuned XGBoost Classification** (`src/02_radiomics_xgboost_train.py`):
   Extracts 12 radiomic features (histogram intensity statistics, Mahotas Haralick texture features, and binary-mask shape descriptors) from each ROI and tunes an XGBoost classifier using 5-fold `StratifiedKFold` `GridSearchCV`.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Raw / Pre-split MRI PNGs\n(with red annotations)"] --> B["00_prepare_dataset.py\n(Optional UI Crop & 70/15/15 Split)"]
    B --> C["01_unet_segmentation_roi.py\nHSV Inpainting + 2D U-Net v3.1"]
    C --> D["ROI Post-Processing\nDilation -> Convex Hull -> H_PAD=40"]
    D --> E["02_radiomics_xgboost_train.py\n12 Radiomic Features (Mahotas + Shape)"]
    E --> F["5-Fold GridSearchCV XGBoost\nVal & Test Classification Reports"]
```

---

## Project Structure

```text
meniscus-mri-pipeline/
├── src/
│   ├── 00_prepare_dataset.py         # Optional UI bar cropping & stratified 70/15/15 split
│   ├── 01_unet_segmentation_roi.py   # Latest U-Net v3.1 segmentation & extended ROI extraction
│   └── 02_radiomics_xgboost_train.py # Latest Mahotas Haralick + tuned XGBoost classification
├── docs/
│   ├── ARCHITECTURE.md               # Technical details of U-Net, ROI rules, and radiomics
│   └── PIPELINE_EVOLUTION.md         # Chronological map from legacy scripts to latest version
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 0. (Optional) Prepare Raw Dataset
If starting from an unsplit dataset with scanner UI bars at the top/bottom:
```bash
python src/00_prepare_dataset.py \
  --input-dir /path/to/raw_dataset \
  --output-dir data/split_dataset \
  --crop-top 100 \
  --crop-bottom 120
```

### 1. Train U-Net v3.1 & Extract ROIs
Expects `--data-dir` to contain `train/`, `val/`, and `test/` subdirectories, each organized by class folder:
```bash
python src/01_unet_segmentation_roi.py \
  --data-dir /path/to/split_dataset \
  --output-dir outputs/segmentation \
  --epochs 20 \
  --batch-size 8 \
  --h-pad 40
```
Outputs:
- Trained Keras model (`meniscus_unet_model_v3p1_<timestamp>.keras`)
- Per-image ROI coverage CSV (`unet_roi_coverage_v3p1_<timestamp>.csv`)
- Extracted ROI images (`outputs/segmentation/rois_v3p1_<timestamp>/`)
- Prediction montage (`sample_montage.png`)

### 2. Extract Radiomics & Train Tuned XGBoost
Pass the ROI folder produced in Stage 1:
```bash
python src/02_radiomics_xgboost_train.py \
  --roi-dir outputs/segmentation/rois_v3p1_<timestamp> \
  --output-dir outputs/radiomics \
  --cv-folds 5
```
Outputs:
- Best tuned XGBoost model (`xgb_radiomics_best_model_<timestamp>.joblib`) and `LabelEncoder`
- GridSearchCV results (`cv_results_<timestamp>.csv`)
- Validation and Test classification reports (`reports_<timestamp>/report_val.csv`, `report_test.csv`)
- Per-ROI predictions (`radiomics_classification_results_<timestamp>.csv`)

---

## Benchmark Results (Coronal Meniscus Dataset, n = 1,256)

Evaluated on the pre-split coronal meniscus dataset (`train`: 878, `val`: 188, `test`: 190):

| Stage | Metric | Result |
| :--- | :--- | :--- |
| **Stage 1 (U-Net v3.1)** | Full (100%) ROI Coverage | **90.7%** overall (Val mean: 95.0%, Test mean: 91.5%) |
| **Stage 2 (Tuned XGBoost)** | Validation Accuracy (`n=188`) | **75.00%** |
| **Stage 2 (Tuned XGBoost)** | Test Accuracy (`n=190`) | **74.21%** |

---

## Documentation

- [Architecture & Methodology](docs/ARCHITECTURE.md)
- [Pipeline Evolution & Script Mapping](docs/PIPELINE_EVOLUTION.md)
