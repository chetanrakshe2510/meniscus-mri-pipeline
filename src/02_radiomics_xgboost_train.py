#!/usr/bin/env python3
"""
02_radiomics_xgboost_train.py

Stage 2: Radiomics Feature Extraction & Tuned XGBoost Classification.
Based on the latest classification script (Unew_new_split_data_hoz_with_classification copy 3.py).

Pipeline:
  1. Loads grayscale ROI images from train/val/test folders generated in Stage 1.
  2. Extracts 12 radiomic features per image:
       - 4 histogram stats: mean, std, skewness, kurtosis
       - 4 Haralick texture features (via Mahotas): ASM, contrast, correlation, homogeneity
       - 4 shape descriptors (from non-zero mask): area, perimeter, eccentricity, solidity
  3. Encodes class labels with LabelEncoder.
  4. Tunes an XGBoost classifier with 5-fold StratifiedKFold GridSearchCV on TRAIN.
  5. Evaluates best estimator on VAL and TEST, saving classification reports,
     per-sample predictions CSV, CV results CSV, and serialized model/encoder.
"""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import mahotas
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import kurtosis, skew
from skimage.measure import label, regionprops
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}


def extract_radiomics_features(img: np.ndarray) -> dict:
    img = img.astype(np.uint8)
    features = {}

    # 1. Histogram-based intensity statistics
    arr = img.flatten().astype(np.float32)
    features["mean_intensity"] = float(np.mean(arr))
    features["std_intensity"] = float(np.std(arr))
    features["skew_intensity"] = float(skew(arr))
    features["kurtosis_intensity"] = float(kurtosis(arr))

    # 2. Haralick texture features via Mahotas (averaged across 4 directions)
    har = mahotas.features.haralick(img, ignore_zeros=False)
    har_mean = har.mean(axis=0)
    features["haralick_ASM"] = float(har_mean[0])
    features["haralick_contrast"] = float(har_mean[1])
    features["haralick_correlation"] = float(har_mean[2])
    features["haralick_homogeneity"] = float(har_mean[4])

    # 3. Shape descriptors from non-zero pixel mask
    mask = img > 0
    lbl = label(mask)
    props = regionprops(lbl)
    if props:
        p = max(props, key=lambda x: x.area)
        features["area"] = float(p.area)
        features["perimeter"] = float(p.perimeter)
        features["eccentricity"] = float(p.eccentricity)
        features["solidity"] = float(p.solidity)
    else:
        features["area"] = 0.0
        features["perimeter"] = 0.0
        features["eccentricity"] = 0.0
        features["solidity"] = 0.0

    return features


def load_radiomics(roi_folder: Path, split: str):
    X_list, y_list, ids = [], [], []
    folder = roi_folder / split
    if not folder.exists():
        raise RuntimeError(f"ROI folder not found: {folder}")
    for p in sorted(folder.rglob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARNING] Could not load: {p}")
            continue
        X_list.append(extract_radiomics_features(img))
        y_list.append(p.parent.name)
        ids.append(p.stem)
    return pd.DataFrame(X_list), pd.Series(y_list), ids


def main(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_folder = args.output_dir / f"reports_{timestamp}"
    report_folder.mkdir(parents=True, exist_ok=True)

    csv_results = args.output_dir / f"radiomics_classification_results_{timestamp}.csv"
    cv_results = args.output_dir / f"cv_results_{timestamp}.csv"
    model_path = args.output_dir / f"xgb_radiomics_best_model_{timestamp}.joblib"
    encoder_path = args.output_dir / f"label_encoder_{timestamp}.joblib"

    # 1. Load radiomics features
    X_train, y_train, _ = load_radiomics(args.roi_dir, "train")
    X_val, y_val, ids_val = load_radiomics(args.roi_dir, "val")
    X_test, y_test, ids_test = load_radiomics(args.roi_dir, "test")

    print(f"Train samples: {len(X_train)}, features: {X_train.shape[1]}")
    if X_train.empty:
        raise RuntimeError("No training features found. Check --roi-dir.")

    # 2. Encode labels
    le = LabelEncoder()
    le.fit(y_train)
    y_train_enc = le.transform(y_train)
    joblib.dump(le, encoder_path)

    # 3. Hyperparameter tuning with StratifiedKFold GridSearchCV
    kfold = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
    xgb_clf = xgb.XGBClassifier(eval_metric="mlogloss", random_state=42)
    grid = GridSearchCV(
        estimator=xgb_clf,
        param_grid=PARAM_GRID,
        cv=kfold,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train_enc)
    print(f"Best params: {grid.best_params_}, Best CV accuracy: {grid.best_score_:.4f}")
    pd.DataFrame(grid.cv_results_).to_csv(cv_results, index=False)

    best_model = grid.best_estimator_
    joblib.dump(best_model, model_path)

    # 4. Evaluate on val and test
    results = []
    for split, X, y_orig, ids in [
        ("val", X_val, y_val, ids_val),
        ("test", X_test, y_test, ids_test),
    ]:
        if X.empty:
            continue
        preds_enc = best_model.predict(X)
        preds = le.inverse_transform(preds_enc)

        report_dict = classification_report(y_orig, preds, output_dict=True)
        pd.DataFrame(report_dict).transpose().to_csv(report_folder / f"report_{split}.csv")

        print(f"=== {split.upper()} Classification Report ===")
        print(classification_report(y_orig, preds))
        print(confusion_matrix(y_orig, preds))

        for idx, (true_cls, pred_cls) in enumerate(zip(y_orig, preds)):
            results.append(
                {
                    "split": split,
                    "roi_id": ids[idx] if ids else idx,
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                }
            )

    pd.DataFrame(results).to_csv(csv_results, index=False)
    print(f"Results saved to {csv_results}")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract radiomics features and train tuned XGBoost.")
    parser.add_argument("--roi-dir", type=Path, required=True, help="ROI root folder containing train/val/test.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/radiomics"), help="Output directory for models and reports.")
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
