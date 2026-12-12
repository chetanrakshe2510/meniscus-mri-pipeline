#!/usr/bin/env python3
"""
01_unet_segmentation_roi.py

Stage 1: Meniscus U-Net Segmentation & Extended ROI Extraction (Pipeline v3.1).
Based on the latest segmentation script (Unew_new_split_data_hoz_pad copy.py).

Pipeline:
  1. Loads pre-split dataset (train/val/test with class subfolders).
  2. Extracts binary ground-truth masks from red hand-drawn HSV overlays and
     inpaints the red overlay out of input images using Telea inpainting.
  3. Trains a lightweight 2D U-Net (256x256) with EarlyStopping on TRAIN/VAL.
  4. Evaluates IoU and Dice on VAL and TEST splits.
  5. Applies morphological dilation, convex hull merging, adaptive padding,
     minimum bounding box enforcement, and fixed horizontal padding (H_PAD)
     to extract meniscus horn ROIs.
  6. Saves trained Keras model, ROI coverage CSV, debug ROI images, and a
     sample prediction montage.
"""

import argparse
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

IMG_SIZE = (256, 256)
THRESHOLD_DYNAMIC_PERCENTILE = 1
SPURIOUS_AREA_RATIO = 0.8
MONTAGE_SAMPLES = 8

# ROI extraction defaults (v3.1)
DILATION_RADIUS = 5
PADDING_RATIO = 0.10
MIN_BOX_SIZE = 64
H_PAD = 40


def _red_overlay_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    return cv2.bitwise_or(m1, m2)


def remove_red_overlay(img: np.ndarray) -> np.ndarray:
    mask = _red_overlay_mask(img)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def generate_mask_from_overlay(img: np.ndarray) -> np.ndarray:
    mask = _red_overlay_mask(img)
    img_area = mask.shape[0] * mask.shape[1]
    if mask.sum() // 255 > SPURIOUS_AREA_RATIO * img_area:
        print(f"[WARNING] Spurious mask covers {(mask.sum() // 255) / img_area:.1%}")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return (mask > 0).astype(np.uint8)


def load_dataset(split_folder: Path, split: str):
    imgs_res, masks_res, masks_orig = [], [], []
    for p in sorted((split_folder / split).rglob("*.png")):
        raw = cv2.imread(str(p))
        if raw is None:
            print(f"[WARNING] Could not read {p}")
            continue
        mo = generate_mask_from_overlay(raw)
        mr = cv2.resize(mo, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
        cl = remove_red_overlay(raw)
        imgs_res.append(cv2.resize(cl, IMG_SIZE).astype(np.float32) / 255.0)
        masks_res.append(mr[..., None])
        masks_orig.append(mo)
    return np.array(imgs_res), np.array(masks_res), masks_orig


def unet_model(input_size=(256, 256, 3)):
    inp = layers.Input(input_size)
    # Encoder
    c1 = layers.Conv2D(16, 3, activation="relu", padding="same")(inp)
    c1 = layers.Conv2D(16, 3, activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(32, 3, activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(32, 3, activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D()(c2)

    c3 = layers.Conv2D(64, 3, activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(64, 3, activation="relu", padding="same")(c3)

    # Decoder
    u4 = layers.UpSampling2D()(c3)
    u4 = layers.concatenate([u4, c2])
    c4 = layers.Conv2D(32, 3, activation="relu", padding="same")(u4)
    c4 = layers.Conv2D(32, 3, activation="relu", padding="same")(c4)

    u5 = layers.UpSampling2D()(c4)
    u5 = layers.concatenate([u5, c1])
    c5 = layers.Conv2D(16, 3, activation="relu", padding="same")(u5)
    c5 = layers.Conv2D(16, 3, activation="relu", padding="same")(c5)

    out = layers.Conv2D(1, 1, activation="sigmoid")(c5)
    model = models.Model(inp, out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def predict_mask(model, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = cv2.resize(img, IMG_SIZE).astype(np.float32) / 255.0
    pred = model.predict(x[None], verbose=0)[0, ..., 0]
    return cv2.resize((pred > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def compute_iou_and_dice(true_mask: np.ndarray, pred_mask: np.ndarray):
    t = true_mask.flatten().astype(bool)
    p = pred_mask.flatten().astype(bool)
    inter = np.logical_and(t, p).sum()
    union = np.logical_or(t, p).sum()
    iou = inter / union if union else 1.0
    dice = 2 * inter / (t.sum() + p.sum()) if (t.sum() + p.sum()) else 1.0
    return iou, dice


def extract_roi_from_prediction(
    mask_pred: np.ndarray,
    dilation_radius: int = DILATION_RADIUS,
    padding_ratio: float = PADDING_RATIO,
    min_box_size: int = MIN_BOX_SIZE,
    h_pad: int = H_PAD,
):
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * dilation_radius + 1, 2 * dilation_radius + 1),
    )
    mask_dil = cv2.dilate(mask_pred, k, iterations=1)
    cnts, _ = cv2.findContours(
        (mask_dil * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not cnts:
        return []
    pts = np.vstack(cnts)
    hull = cv2.convexHull(pts)
    x, y, w, h = cv2.boundingRect(hull)

    # Adaptive padding
    px = int(padding_ratio * w)
    py = int(padding_ratio * h)
    x1 = max(x - px, 0)
    y1 = max(y - py, 0)
    x2 = min(x + w + px, mask_pred.shape[1] - 1)
    y2 = min(y + h + py, mask_pred.shape[0] - 1)

    # Enforce minimum box size
    bw, bh = x2 - x1, y2 - y1
    if bw < min_box_size:
        extra = min_box_size - bw
        x1 = max(x1 - extra // 2, 0)
        x2 = min(x2 + extra - extra // 2, mask_pred.shape[1] - 1)
    if bh < min_box_size:
        extra = min_box_size - bh
        y1 = max(y1 - extra // 2, 0)
        y2 = min(y2 + extra - extra // 2, mask_pred.shape[0] - 1)

    # Fixed horizontal extension
    x1 = max(x1 - h_pad, 0)
    x2 = min(x2 + h_pad, mask_pred.shape[1] - 1)
    return [(x1, y1, x2, y2)]


def create_montage(image_paths, model, out_path: Path, cols: int = 4):
    if not image_paths:
        return
    samples = random.sample(image_paths, min(len(image_paths), MONTAGE_SAMPLES))
    panels = []
    for f in samples:
        raw = cv2.imread(str(f))
        clean = remove_red_overlay(raw)
        overlay = clean.copy()
        mask_p = predict_mask(model, clean)
        overlay[mask_p > 0] = (0, 255, 0)
        panels.append(
            np.hstack([cv2.resize(clean, IMG_SIZE), cv2.resize(overlay, IMG_SIZE)])
        )
    rows = (len(panels) + cols - 1) // cols
    row_imgs = []
    for r in range(rows):
        chunk = panels[r * cols : (r + 1) * cols]
        while len(chunk) < cols:
            chunk.append(np.zeros_like(panels[0]))
        row_imgs.append(np.hstack(chunk))
    cv2.imwrite(str(out_path), np.vstack(row_imgs))


def main(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    roi_out_dir = args.output_dir / f"rois_v3p1_{timestamp}"
    roi_out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"unet_roi_coverage_v3p1_{timestamp}.csv"
    montage_path = roi_out_dir / "sample_montage.png"
    model_path = args.output_dir / f"meniscus_unet_model_v3p1_{timestamp}.keras"

    # 1. Load datasets
    Xtr, Ytr_res, _ = load_dataset(args.data_dir, "train")
    Xv, Yv_res, _ = load_dataset(args.data_dir, "val")

    # 2. Train U-Net
    model = unet_model()
    es = EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(
        Xtr,
        Ytr_res,
        validation_data=(Xv, Yv_res),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=[es],
    )
    model.save(str(model_path))
    print(f"[INFO] Saved U-Net model to {model_path}")

    # 3. Evaluate IoU / Dice
    for split in ["val", "test"]:
        ious, dices = [], []
        for f in sorted((args.data_dir / split).rglob("*.png")):
            raw = cv2.imread(str(f))
            clean = remove_red_overlay(raw)
            true_m = generate_mask_from_overlay(raw)
            pred_m = predict_mask(model, clean)
            i, d = compute_iou_and_dice(true_m, pred_m)
            ious.append(i)
            dices.append(d)
        print(f"{split.capitalize()} IoU={np.mean(ious):.4f}, Dice={np.mean(dices):.4f}")

    # 4. ROI extraction & coverage
    records = []
    for split in ["train", "val", "test"]:
        for f in sorted((args.data_dir / split).rglob("*.png")):
            raw = cv2.imread(str(f))
            clean = remove_red_overlay(raw)
            mask_gt = generate_mask_from_overlay(raw)
            total_gt = mask_gt.sum() or 1
            mask_p = predict_mask(model, clean)
            bboxes = extract_roi_from_prediction(
                mask_p,
                dilation_radius=args.dilation_radius,
                padding_ratio=args.padding_ratio,
                min_box_size=args.min_box_size,
                h_pad=args.h_pad,
            )

            cover = np.zeros_like(mask_gt, dtype=np.uint8)
            for x1, y1, x2, y2 in bboxes:
                cover[y1:y2, x1:x2] = 1
            coverage = np.logical_and(cover, mask_gt.astype(bool)).sum() / total_gt

            out_cls_dir = roi_out_dir / split / f.parent.name
            out_cls_dir.mkdir(parents=True, exist_ok=True)
            if args.save_crops and bboxes:
                x1, y1, x2, y2 = bboxes[0]
                out_img = clean[y1:y2, x1:x2]
            else:
                out_img = clean.copy()
                for x1, y1, x2, y2 in bboxes:
                    cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imwrite(str(out_cls_dir / f.name), out_img)

            x1, y1, x2, y2 = bboxes[0] if bboxes else (0, 0, 0, 0)
            records.append(
                {
                    "split": split,
                    "class": f.parent.name,
                    "filename": f.name,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "coverage": coverage,
                }
            )

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    ok = (df.coverage >= 1.0).mean() * 100
    print(f"[INFO] Saved ROI coverage to {csv_path}")
    print(f"[INFO] Coverage >= 100% on {ok:.1f}% of images")

    # 5. Montage
    create_montage(list((args.data_dir / "test").rglob("*.png")), model, montage_path)
    print(f"[INFO] Montage saved to {montage_path}")
    print(f"[INFO] ROI output folder: {roi_out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net v3.1 and extract meniscus ROIs.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root split folder containing train/val/test.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/segmentation"), help="Directory for models, CSVs, and ROIs.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dilation-radius", type=int, default=DILATION_RADIUS)
    parser.add_argument("--padding-ratio", type=float, default=PADDING_RATIO)
    parser.add_argument("--min-box-size", type=int, default=MIN_BOX_SIZE)
    parser.add_argument("--h-pad", type=int, default=H_PAD)
    parser.add_argument("--save-crops", action="store_true", help="Save cropped ROI patches instead of full images with drawn boxes.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
