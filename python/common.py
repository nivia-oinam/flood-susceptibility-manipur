"""
Flood susceptibility - common settings and functions
(used by model_RF.py, model_XGBoost.py, model_KNN.py, model_NB.py)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# saves figures to files instead of opening a window
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import reproject, Resampling
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.inspection import permutation_importance


# =============================================================================
# SETTINGS
# =============================================================================
TRAIN_CSV = Path("D:/Folder/Training.csv")
TEST_CSV = Path("D:/Folder/Testing.csv")
OUT_DIR = Path("D:/Folder/outputs")

TRAIN_LABEL = "Training"
# label column in Training.csv: 1 = flood, 0 = non-flood
TEST_LABEL = "Testing"
# label column in Testing.csv: 1 = flood, 0 = non-flood

RASTERS = {
    "ASPECT":    {"path": Path("D:/Folder/ASPECT.tif"),    "categorical": True},
    "CURVATURE": {"path": Path("D:/Folder/CURVATURE.tif"), "categorical": False},
    "RIVER":     {"path": Path("D:/Folder/RIVER.tif"),     "categorical": True},
    "LANDCOVER": {"path": Path("D:/Folder/LANDCOVER.tif"), "categorical": True},
    "ELEVATION": {"path": Path("D:/Folder/ELEVATION.tif"), "categorical": False},
    "LITHOLOGY": {"path": Path("D:/Folder/LITHOLOGY.tif"), "categorical": True},
    "CI":        {"path": Path("D:/Folder/CI.tif"),        "categorical": False},
    "NDVI":      {"path": Path("D:/Folder/NDVI.tif"),      "categorical": False},
    "RAINFALL":  {"path": Path("D:/Folder/RAINFALL.tif"),  "categorical": False},
    "SLOPE":     {"path": Path("D:/Folder/SLOPE.tif"),     "categorical": False},
    "SPI":       {"path": Path("D:/Folder/SPI.tif"),       "categorical": False},
    "TPI":       {"path": Path("D:/Folder/TPI.tif"),       "categorical": False},
    "TWI":       {"path": Path("D:/Folder/TWI.tif"),       "categorical": False},
    "ROAD":      {"path": Path("D:/Folder/ROAD.tif"),      "categorical": True},
}
# the name on the left must be exactly the same as the column name in the CSV files
# categorical = True -> class values (nearest-neighbour resampling, values are not averaged)
# categorical = False -> continuous values (bilinear resampling)

REFERENCE_RASTER = "LANDCOVER"
# every raster is resampled to the grid (cell size, extent, projection) of this raster

SEED = 849
# fixed random seed so results are the same every run
CHUNK = 500_000
# number of pixels predicted at a time; make it smaller if the computer runs out of memory
ASPECT_LABELS = list("abcdefgh")
# 8 aspect classes of 45 degrees: a = 0-45, b = 45-90, ... h = 315-360


# =============================================================================
# DATA PREPARATION
# =============================================================================
def encode_features(df, landcover_classes):
    df = df.copy()
    aspect_class = pd.cut(df.pop("ASPECT"), bins=np.arange(0, 361, 45),
                          right=False, labels=ASPECT_LABELS, include_lowest=True)
    # converts aspect in degrees into 8 direction classes
    aspect_dummies = pd.get_dummies(aspect_class, prefix="ASP").astype("float32")
    # one column per aspect class: 1 if the point is in that class, otherwise 0

    lc = pd.Categorical(df.pop("LANDCOVER").round().astype("Int64"),
                        categories=landcover_classes)
    # fixed list of land cover classes so every dataset gets the same columns
    lc_dummies = pd.get_dummies(lc, prefix="LC").astype("float32")
    lc_dummies.index = df.index

    return pd.concat([df.astype("float32"), aspect_dummies, lc_dummies], axis=1)


def _load_points(csv_path, label_col):
    df = pd.read_csv(csv_path).dropna()
    y = df.pop(label_col).astype(int).to_numpy()
    missing = set(RASTERS) - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} has no column(s) {sorted(missing)}. "
                         "CSV column names must match the RASTERS names in common.py.")
    return df[list(RASTERS)], y


def load_data():
    X_train_raw, y_train = _load_points(TRAIN_CSV, TRAIN_LABEL)
    X_test_raw, y_test = _load_points(TEST_CSV, TEST_LABEL)
    print(f"Training: {len(y_train)} points ({y_train.sum()} flood) | "
          f"Testing: {len(y_test)} points ({y_test.sum()} flood)")

    landcover_classes = sorted(X_train_raw["LANDCOVER"].round().astype(int).unique())
    X_train = encode_features(X_train_raw, landcover_classes)
    X_test = encode_features(X_test_raw, landcover_classes)[X_train.columns]
    # [X_train.columns] puts the testing columns in the same order as training

    scaler = MinMaxScaler().fit(X_train)
    # min-max scaling (0 to 1) learned from TRAINING data only,
    # then applied to testing points and raster pixels so all use the same scale
    return {
        "Xtr": scaler.transform(X_train), "ytr": y_train,
        "Xte": scaler.transform(X_test), "yte": y_test,
        "features": list(X_train.columns),
        "scaler": scaler, "landcover_classes": landcover_classes,
    }


def cv_splitter(n_splits=10, n_repeats=3):
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    # repeated k-fold cross-validation: data split into 10 parts, each part used once
    # for validation, repeated 3 times; "stratified" keeps the flood/non-flood ratio in every part


# =============================================================================
# EVALUATION ON TESTING DATA
# =============================================================================
def evaluate(model, data, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = model.predict_proba(data["Xte"])[:, 1]
    # [:, 1] = probability of the flood class
    y_pred = (p >= 0.5).astype(int)
    # probability of 0.5 or more is classed as flood
    y = data["yte"]
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    # tn = true negative, fp = false positive, fn = false negative, tp = true positive
    auc = roc_auc_score(y, p)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "kappa": cohen_kappa_score(y, y_pred),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "AUC": auc,
    }
    print(f"\n--- {name}: testing data performance ---")
    print(f"Confusion matrix  [TN FP / FN TP]:\n  {tn:5d} {fp:5d}\n  {fn:5d} {tp:5d}")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:<12} {v:.4f}")
    pd.DataFrame([metrics]).round(4).to_csv(OUT_DIR / f"{name}_performance.csv", index=False)

    fpr, tpr, _ = roc_curve(y, p)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, color="red", label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (sensitivity)")
    plt.title(f"{name} ROC - testing data")
    plt.legend(loc="lower right")
    plt.savefig(OUT_DIR / f"{name}_ROC.png", dpi=200, bbox_inches="tight")
    plt.close()

    imp = permutation_importance(model, data["Xte"], y, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED, n_jobs=-1)
    # variable importance: each factor is shuffled 10 times and the drop in AUC is measured;
    # a bigger drop means the factor is more important
    imp = pd.Series(imp.importances_mean, index=data["features"]).sort_values()
    imp.to_csv(OUT_DIR / f"{name}_variable_importance.csv", header=["AUC_drop"])
    plt.figure(figsize=(6, 7))
    imp.plot.barh(color="steelblue")
    plt.xlabel("Decrease in AUC when shuffled")
    plt.title(f"{name} variable importance")
    plt.savefig(OUT_DIR / f"{name}_variable_importance.png", dpi=200, bbox_inches="tight")
    plt.close()
    return metrics


# =============================================================================
# FLOOD PROBABILITY MAP
# =============================================================================
def load_aligned_stack():
    with rasterio.open(RASTERS[REFERENCE_RASTER]["path"]) as ref:
        profile = ref.profile.copy()
        shape, transform, crs = (ref.height, ref.width), ref.transform, ref.crs
        # profile = projection, cell size and extent, reused when saving the output map

    layers = []
    for name, info in RASTERS.items():
        with rasterio.open(info["path"]) as src:
            dest = np.full(shape, np.nan, dtype="float32")
            reproject(source=rasterio.band(src, 1), destination=dest,
                      src_nodata=src.nodata, dst_nodata=np.nan,
                      dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.nearest if info["categorical"] else Resampling.bilinear)
            # resamples the raster onto the reference grid; NoData cells become NaN
        layers.append(dest)
        print(f"  loaded {name}")
    return np.stack(layers), list(RASTERS), profile
    # np.stack puts all rasters into one 3D array: (number of rasters, rows, columns)


def make_probability_map(model, data, name):
    print("\nLoading and aligning rasters...")
    stack, names, profile = load_aligned_stack()
    n_layers, rows, cols = stack.shape
    pixels = stack.reshape(n_layers, -1).T
    # converts the rasters into a table: one row per pixel, one column per factor
    valid = np.where(~np.isnan(pixels).any(axis=1))[0]
    # keeps only pixels that have a value in every raster
    prob = np.full(rows * cols, np.nan, dtype="float32")

    print("Predicting flood probability...")
    for start in range(0, len(valid), CHUNK):
        idx = valid[start:start + CHUNK]
        chunk = pd.DataFrame(pixels[idx], columns=names)
        X = encode_features(chunk, data["landcover_classes"])[data["features"]]
        prob[idx] = model.predict_proba(data["scaler"].transform(X))[:, 1]
        # pixels are encoded and scaled exactly like the training points, then predicted
    prob = prob.reshape(rows, cols)
    # converts the pixel table back into a map

    out_tif = OUT_DIR / f"{name}_flood_probability.tif"
    profile.update(dtype="float32", count=1, nodata=-9999, compress="lzw")
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(np.nan_to_num(prob, nan=-9999).astype("float32"), 1)
        # NoData pixels are saved as -9999

    plt.figure(figsize=(7, 6))
    plt.imshow(prob, cmap="RdYlGn_r", vmin=0, vmax=1)
    plt.colorbar(label="Flood probability")
    plt.title(f"Flood susceptibility - {name}")
    plt.axis("off")
    plt.savefig(OUT_DIR / f"{name}_flood_probability.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_tif}")


def fit_on_all_points(model, data):
    X_all = np.vstack([data["Xtr"], data["Xte"]])
    y_all = np.concatenate([data["ytr"], data["yte"]])
    # joins training and testing points so the final map uses all available data
    return model.fit(X_all, y_all)
