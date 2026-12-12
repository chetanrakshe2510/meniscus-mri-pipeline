# Architecture & Methodology

## 1. Ground-Truth Mask Extraction & Overlay Inpainting

Clinical annotations are provided as red hand-drawn overlays on coronal knee MRI PNGs.
Both `remove_red_overlay` and `generate_mask_from_overlay` detect red pixels in HSV color space using two hue ranges:
- Lower red: `[0, 100, 100]` to `[10, 255, 255]`
- Upper red: `[160, 100, 100]` to `[180, 255, 255]`

1. **Inpainting (Model Input)**: `cv2.inpaint(..., 3, cv2.INPAINT_TELEA)` removes the red annotation so the U-Net learns from anatomical MRI texture rather than the annotation color.
2. **Mask Generation (Ground Truth)**: Morphological opening, closing, and 2x dilation with a `5x5` elliptical structuring element produce clean binary meniscus horn masks.

---

## 2. Lightweight 2D U-Net (v3.1)

- **Input**: `256 x 256 x 3` normalized RGB (`[0, 1]`)
- **Encoder**: 3 blocks of `Conv2D(3x3, ReLU, same)` x 2 with `MaxPooling2D` (`16 -> 32 -> 64` filters)
- **Decoder**: `UpSampling2D` + skip `concatenate` + `Conv2D(3x3, ReLU, same)` x 2 (`32 -> 16` filters)
- **Output**: `Conv2D(1, 1, sigmoid)`
- **Training**: `adam` optimizer, `binary_crossentropy` loss, `batch_size=8`, `epochs=20`, `EarlyStopping(patience=3, restore_best_weights=True)`.

---

## 3. ROI Post-Processing (`extract_roi_from_prediction`)

To ensure both medial and lateral meniscus horns are reliably enclosed without clipping:
1. **Dilation**: Predicted binary mask is dilated using an elliptical kernel of radius `DILATION_RADIUS = 5` (`11x11`).
2. **Convex Hull**: All external contours are merged via `cv2.convexHull` into a single bounding rectangle `(x, y, w, h)`.
3. **Adaptive Padding**: Expands box by `PADDING_RATIO = 0.10` (10% of `w` and `h`).
4. **Minimum Size Enforcement**: Guarantees at least `MIN_BOX_SIZE = 64` pixels in both width and height.
5. **Horizontal Extension**: Applies `H_PAD = 40` pixels on both left and right edges to capture peripheral horn boundaries.

---

## 4. Radiomics Feature Set (12 Features)

Extracted from grayscale ROI images in `02_radiomics_xgboost_train.py`:

| Group | Features | Implementation |
| :--- | :--- | :--- |
| **Histogram (4)** | `mean_intensity`, `std_intensity`, `skew_intensity`, `kurtosis_intensity` | `numpy`, `scipy.stats` |
| **Haralick Texture (4)** | `haralick_ASM`, `haralick_contrast`, `haralick_correlation`, `haralick_homogeneity` | `mahotas.features.haralick(..., ignore_zeros=False)` averaged over 4 directions |
| **Shape (4)** | `area`, `perimeter`, `eccentricity`, `solidity` | `skimage.measure.regionprops` on largest connected component of `img > 0` |

---

## 5. Hyperparameter Tuning (XGBoost)

`GridSearchCV` with 5-fold `StratifiedKFold(shuffle=True, random_state=42)` optimizes `accuracy` over:
- `n_estimators`: `[100, 200]`
- `max_depth`: `[3, 5, 7]`
- `learning_rate`: `[0.01, 0.1, 0.2]`
- `subsample`: `[0.8, 1.0]`
- `colsample_bytree`: `[0.8, 1.0]`
