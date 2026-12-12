# Pipeline Evolution & Script Mapping

The original workspace contained 39 experimental Python scripts developed between May 1 and May 15, 2025. This document maps that progression to the clean production scripts in `src/`.

## Chronological Progression

1. **May 1, 2025 — Heuristic & Decision Tree Baselines**
   - `Auto_cluster.py`, `Auto_cluster copy.py`, `ML_with_auto_ROI.py`: Heuristic meniscus horn detection + white-spot/edge features + Decision Tree (`GridSearchCV`).
2. **May 1, 2025 — Early U-Net & ResUNet Experiments**
   - `Existing_mask.py`, `Unet_auto_mask_IMP.py`, `Unet_mask_and_classification.py`: Initial 2D U-Net segmentation + Decision Tree classification.
   - `Res_U_net.py`: 5-fold cross-validated Residual U-Net experiment with Hausdorff distance evaluation.
   - `new_mask_final.py`: Combined ROI coverage experiments.
3. **May 9–13, 2025 — U-Net v3.1 (Dilation + Convex Hull + Horizontal Padding)**
   - `Unet_min_area.py`: 1st-percentile dynamic area thresholding.
   - `Unet_auto_mask_IMP_new_infernce copy 2.py` (May 13, 00:22): Added stratified `70/15/15` splitting, scanner UI cropping (`CROP_TOP=100`, `CROP_BOTTOM=120`), and `H_PAD=40`.
   - `Unew_new_split_data_hoz_pad.py` & `Unew_new_split_data_hoz_pad copy.py` (May 13, 22:48): **Latest Stage 1 script** — adapted for pre-split/pre-cropped datasets (`11may2025final_dataset_croppedlabelled_resized_640x640_cropped_meniscus_split`), achieving 90.7% full ROI coverage.
   - `Unew_new_split_data_hoz_with_classification.py` (May 13, 23:12): End-to-end U-Net v3.1 + Decision Tree baseline.
4. **May 15, 2025 — Radiomics + Tuned XGBoost**
   - `Unew_new_split_data_hoz_with_classification copy.py` (22:57): Initial GLCM radiomics using `skimage.feature.texture.greycomatrix`.
   - `Unew_new_split_data_hoz_with_classification copy 2.py` (23:15): Switched to `mahotas.features.haralick` + `LabelEncoder` + XGBoost.
   - `Unew_new_split_data_hoz_with_classification copy 3.py` (23:19): **Latest Stage 2 script** — added 5-fold `StratifiedKFold` `GridSearchCV` hyperparameter tuning, achieving 75.00% val / 74.21% test accuracy.

## Mapping to Clean `src/` Scripts

| Clean Script | Source Script(s) | Role |
| :--- | :--- | :--- |
| `src/00_prepare_dataset.py` | `Unet_auto_mask_IMP_new_infernce copy 2.py` (`split_dataset_stratified`, `crop_ui`) | Optional raw dataset UI cropping & 70/15/15 split |
| `src/01_unet_segmentation_roi.py` | `Unew_new_split_data_hoz_pad copy.py` | Latest U-Net v3.1 segmentation & ROI extraction |
| `src/02_radiomics_xgboost_train.py` | `Unew_new_split_data_hoz_with_classification copy 3.py` (+ `report_{split}.csv` from `copy 2.py`) | Latest Mahotas radiomics + tuned XGBoost |
