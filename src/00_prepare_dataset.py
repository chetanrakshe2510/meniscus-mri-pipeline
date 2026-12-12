#!/usr/bin/env python3
"""
00_prepare_dataset.py

Optional dataset preparation utility for raw unsplit knee MRI images with red
hand-drawn meniscus annotations:
  1. Crops top/bottom scanner UI bars (optional).
  2. Performs a stratified train/val/test split (default 70/15/15) by class folder.
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2


def crop_ui(img, crop_top: int, crop_bottom: int):
    if crop_top == 0 and crop_bottom == 0:
        return img
    h = img.shape[0]
    end_y = h - crop_bottom if crop_bottom > 0 else h
    return img[crop_top:end_y, :]


def split_dataset_stratified(
    raw_folder: Path,
    out_folder: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    crop_top: int = 0,
    crop_bottom: int = 0,
    seed: int = 42,
):
    random.seed(seed)
    if not raw_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {raw_folder}")

    for class_dir in sorted(raw_folder.iterdir()):
        if not class_dir.is_dir():
            continue
        imgs = sorted(class_dir.rglob("*.png"))
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        splits = {
            "train": imgs[:n_train],
            "val": imgs[n_train : n_train + n_val],
            "test": imgs[n_train + n_val :],
        }
        for split_name, files in splits.items():
            dest_dir = out_folder / split_name / class_dir.name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                if crop_top > 0 or crop_bottom > 0:
                    img = cv2.imread(str(f))
                    if img is None:
                        continue
                    cv2.imwrite(str(dest_dir / f.name), crop_ui(img, crop_top, crop_bottom))
                else:
                    shutil.copy(f, dest_dir / f.name)
        print(
            f"[{class_dir.name}] total={n} -> train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Stratified split & optional UI crop for meniscus MRI dataset.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root folder with class subfolders.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for train/val/test splits.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--crop-top", type=int, default=0, help="Pixels to crop from top (e.g. 100 for UI bar).")
    parser.add_argument("--crop-bottom", type=int, default=0, help="Pixels to crop from bottom (e.g. 120 for UI bar).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset_stratified(
        raw_folder=args.input_dir,
        out_folder=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        seed=args.seed,
    )
