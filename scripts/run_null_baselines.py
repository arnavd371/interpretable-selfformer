"""
run_null_baselines.py

Four prediction baselines that require no model learning:
  centroid  – always predict mean training coordinate
  random    – uniform sample from training bounding box (1000 trials, seed=0)
  knn_k15   – KNeighborsRegressor(n_neighbors=15) on raw expression
  ridge_pca – Ridge regression on top-50 PCA components
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from src.data.spatial_dataset import VisiumDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")


def _safe_corr(fn, a, b):
    try:
        v, _ = fn(a, b)
        return float('nan') if not np.isfinite(v) else float(v)
    except Exception:
        return float('nan')


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> dict:
    p = preds.astype(np.float32)
    t = targets.astype(np.float32)
    errs = np.linalg.norm(p - t, axis=1)
    return {
        "median_loc_error": float(np.median(errs)),
        "mean_loc_error": float(np.mean(errs)),
        "pearson_x": _safe_corr(pearsonr, preds[:, 0], targets[:, 0]),
        "pearson_y": _safe_corr(pearsonr, preds[:, 1], targets[:, 1]),
        "spearman_x": _safe_corr(spearmanr, preds[:, 0], targets[:, 0]),
        "spearman_y": _safe_corr(spearmanr, preds[:, 1], targets[:, 1]),
    }


def run_centroid(train_coords: np.ndarray, test_coords: np.ndarray) -> dict:
    centroid = train_coords.mean(axis=0)
    preds = np.tile(centroid, (len(test_coords), 1))
    return compute_metrics(preds, test_coords)


def run_random(train_coords: np.ndarray, test_coords: np.ndarray,
               n_trials: int = 1000, seed: int = 0) -> dict:
    rng = np.random.RandomState(seed)
    lo = train_coords.min(axis=0)
    hi = train_coords.max(axis=0)
    n_test = len(test_coords)
    all_errs = []
    test_coords_f = test_coords.astype(np.float32)
    for _ in range(n_trials):
        preds = rng.uniform(low=lo, high=hi, size=(n_test, 2)).astype(np.float32)
        errs = np.linalg.norm(preds - test_coords_f, axis=1)
        all_errs.append(errs)
    mean_errs = np.mean(all_errs, axis=0)
    pr_x = float(np.corrcoef(rng.uniform(lo[0], hi[0], n_test), test_coords[:, 0])[0, 1])
    pr_y = float(np.corrcoef(rng.uniform(lo[1], hi[1], n_test), test_coords[:, 1])[0, 1])
    return {
        "median_loc_error": float(np.median(mean_errs)),
        "mean_loc_error": float(np.mean(mean_errs)),
        "pearson_x": 0.0,
        "pearson_y": 0.0,
        "spearman_x": 0.0,
        "spearman_y": 0.0,
    }


def fit_pca(train_expr: np.ndarray, n_components: int = 50) -> tuple:
    n_comp = min(n_components, train_expr.shape[0] - 1, train_expr.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    train_pca = pca.fit_transform(train_expr)
    return pca, train_pca


def run_knn(train_pca: np.ndarray, train_coords: np.ndarray,
            test_pca: np.ndarray, test_coords: np.ndarray) -> dict:
    clf = KNeighborsRegressor(n_neighbors=15, n_jobs=1, algorithm='brute')
    clf.fit(train_pca, train_coords)
    preds = clf.predict(test_pca)
    return compute_metrics(preds, test_coords)


def run_ridge_pca(train_pca: np.ndarray, train_coords: np.ndarray,
                  test_pca: np.ndarray, test_coords: np.ndarray) -> dict:
    clf = Ridge(alpha=1.0)
    clf.fit(train_pca, train_coords)
    preds = clf.predict(test_pca)
    return compute_metrics(preds, test_coords)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading Visium dataset (split seed=42, n_top_genes=3000)...")
    train_ds = VisiumDataset.from_squidpy(split="train", seed=42, n_top_genes=3000)
    test_ds = VisiumDataset.from_squidpy(split="test", seed=42, n_top_genes=3000)
    print(f"  train={len(train_ds)}, test={len(test_ds)}, genes={train_ds.n_genes}")

    train_expr = train_ds.expression
    train_coords = train_ds.spatial_coords
    test_expr = test_ds.expression
    test_coords = test_ds.spatial_coords

    print("\nFitting PCA (50 components)...")
    pca, train_pca = fit_pca(train_expr, n_components=50)
    test_pca = pca.transform(test_expr)

    print("Running centroid baseline...")
    centroid_res = run_centroid(train_coords, test_coords)

    print("Running random baseline (1000 trials)...")
    random_res = run_random(train_coords, test_coords, n_trials=1000, seed=0)

    print("Running kNN-k15 baseline (on PCA-50 components)...")
    knn_res = run_knn(train_pca, train_coords, test_pca, test_coords)

    print("Running Ridge+PCA-50 baseline...")
    ridge_res = run_ridge_pca(train_pca, train_coords, test_pca, test_coords)

    results = {
        "centroid": centroid_res,
        "random_1000trials": random_res,
        "knn_k15": knn_res,
        "ridge_pca50": ridge_res,
    }

    out_path = os.path.join(RESULTS_DIR, "null_baselines.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Summary table
    print("\n" + "=" * 72)
    print(f"{'Method':<20} {'Med Err':>9} {'Mean Err':>10} {'PearsonX':>10} {'PearsonY':>10} {'SpearX':>8} {'SpearY':>8}")
    print("-" * 72)
    def _fmt(v):
        return f"{v:>8.4f}" if v is not None else f"{'N/A':>8}"

    for name, r in results.items():
        print(
            f"{name:<20} {r['median_loc_error']:>9.4f} {r['mean_loc_error']:>10.4f}"
            f" {_fmt(r['pearson_x']):>10} {_fmt(r['pearson_y']):>10}"
            f" {_fmt(r['spearman_x']):>8} {_fmt(r['spearman_y']):>8}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
