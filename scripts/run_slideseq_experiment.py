"""Slide-seqV2 generalization experiment — mouse cerebellum (bead-based technology)."""
from __future__ import annotations

import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import scipy.sparse
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from scipy.stats import hypergeom, mannwhitneyu
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader

import squidpy as sq
import scanpy as sc

from src.models.self_former import InterpretableSELFFormer
from src.data.preprocessing import SpatialPreprocessor
from src.interpretability.combined import CombinedImportanceAnalyzer
from src.utils.checkpointing import CheckpointManager

SEEDS = [42, 123, 456]
RESULTS_DIR = "experiments/results"
CKPT_DIR = "experiments/checkpoints_slideseq"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# Cerebellar markers: Purkinje cells (Pcp2, Calb1, Syt2, Itpr1, Grid2, Aldoc, Car8),
# granule cells (Gabra6, Nrgn), oligodendrocytes (Mbp, Plp1, Mog)
CEREBELLAR_MARKERS = [
    "Pcp2", "Calb1", "Syt2", "Itpr1", "Grid2", "Aldoc",
    "Car8", "Gabra6", "Nrgn", "Mbp", "Plp1", "Mog",
]

D_MODEL = 128
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1
LAMBDA_SPARSITY = 0.05
LR = 0.001
WEIGHT_DECAY = 1e-5
EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 32
N_HVG = 2000


class SlideSeqDataset(Dataset):
    def __init__(self, expression: np.ndarray, spatial_coords: np.ndarray, raw_coords: np.ndarray):
        self.expression = expression
        self.spatial_coords = spatial_coords
        self.raw_coords = raw_coords

    def __len__(self) -> int:
        return len(self.expression)

    def __getitem__(self, idx: int) -> dict:
        return {
            "expression": torch.tensor(self.expression[idx], dtype=torch.float32),
            "spatial_coords": torch.tensor(self.spatial_coords[idx], dtype=torch.float32),
            "raw_coords": torch.tensor(self.raw_coords[idx], dtype=torch.float32),
        }


def load_and_preprocess(min_counts: int = 50):
    print("Step 1: Loading Slide-seqV2 dataset...")
    adata = sq.datasets.slideseqv2()
    print(f"  Raw shape: {adata.shape}")
    print(f"  obs columns: {list(adata.obs.columns)}")
    print(f"  Cluster values: {sorted(adata.obs['cluster'].unique())[:10]}...")

    print(f"\nStep 2: Preprocessing (min_counts={min_counts})...")
    sc.pp.filter_cells(adata, min_counts=min_counts)
    print(f"  After cell filtering: {adata.shape[0]} spots")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG)
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)

    print(f"  After HVG selection: {adata.shape}")
    return adata


def make_datasets(adata):
    raw_coords = adata.obsm["spatial"].copy().astype(np.float32)

    coord_max = raw_coords.max(axis=0)
    coord_min = raw_coords.min(axis=0)
    grid_x = np.floor(
        (raw_coords[:, 0] - coord_min[0]) / (coord_max[0] - coord_min[0] + 1e-8) * 3
    ).astype(int).clip(0, 2)
    grid_y = np.floor(
        (raw_coords[:, 1] - coord_min[1]) / (coord_max[1] - coord_min[1] + 1e-8) * 3
    ).astype(int).clip(0, 2)
    block_id = grid_x * 3 + grid_y

    rng = np.random.RandomState(42)
    block_ids = np.arange(9)
    rng.shuffle(block_ids)
    train_blocks = set(block_ids[:6])
    val_blocks = set(block_ids[6:7])
    test_blocks = set(block_ids[7:])

    train_mask = np.array([b in train_blocks for b in block_id])
    val_mask = np.array([b in val_blocks for b in block_id])
    test_mask = np.array([b in test_blocks for b in block_id])

    norm_coords, _, _ = SpatialPreprocessor.normalize_spatial_coords(raw_coords)

    if scipy.sparse.issparse(adata.X):
        X = adata.X.toarray().astype(np.float32)
    else:
        X = np.array(adata.X, dtype=np.float32)

    train_ds = SlideSeqDataset(X[train_mask], norm_coords[train_mask], raw_coords[train_mask])
    val_ds = SlideSeqDataset(X[val_mask], norm_coords[val_mask], raw_coords[val_mask])
    test_ds = SlideSeqDataset(X[test_mask], norm_coords[test_mask], raw_coords[test_mask])

    print(f"\nStep 3: Spatial 3x3 grid split:")
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_ds, val_ds, test_ds


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        torch.mps.manual_seed(seed)
    except AttributeError:
        pass


def train_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        x = batch["expression"].to(device)
        y = batch["spatial_coords"].to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss = loss + LAMBDA_SPARSITY * model.gene_filter.sparsity_loss()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / max(1, len(loader))


def eval_epoch(model, loader, criterion, device) -> tuple[float, float, float]:
    model.eval()
    total, preds, targets = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["expression"].to(device)
            y = batch["spatial_coords"].to(device)
            out = model(x)
            total += criterion(out, y).item()
            preds.append(out.cpu())
            targets.append(y.cpu())
    p = torch.cat(preds)
    t = torch.cat(targets)
    errs = torch.norm(p - t, dim=1).numpy()
    return total / max(1, len(loader)), float(np.median(errs)), float(np.percentile(errs, 90))


def centroid_baseline_err(train_ds: SlideSeqDataset, test_ds: SlideSeqDataset) -> float:
    train_coords = np.stack([train_ds[i]["spatial_coords"].numpy() for i in range(len(train_ds))])
    test_coords = np.stack([test_ds[i]["spatial_coords"].numpy() for i in range(len(test_ds))])
    centroid = train_coords.mean(axis=0)
    errs = np.linalg.norm(test_coords - centroid, axis=1)
    return float(np.median(errs))


def compute_morans_i(expr: np.ndarray, coords: np.ndarray) -> float:
    distances = cdist(coords, coords, metric="euclidean")
    sigma = np.median(distances[distances > 0]) if (distances > 0).any() else 1.0
    W = np.exp(-distances ** 2 / (2 * sigma ** 2))
    np.fill_diagonal(W, 0)
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W /= row_sums
    z = expr - expr.mean()
    n = len(z)
    denom = W.sum() * float(z @ z)
    if abs(denom) < 1e-12:
        return 0.0
    return float(n * float(z @ W @ z) / denom)


def morans_i_for_genes(
    gene_list: list[str],
    adata_raw,
    max_spots: int = 1500,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.RandomState(seed)
    n = adata_raw.n_obs
    idx = rng.choice(n, size=min(max_spots, n), replace=False)
    coords = np.array(adata_raw.obsm["spatial"])[idx].astype(np.float32)

    results: dict[str, float] = {}
    var_names = list(adata_raw.var_names)
    for gene in gene_list:
        if gene not in var_names:
            continue
        g_idx = var_names.index(gene)
        if scipy.sparse.issparse(adata_raw.X):
            expr = np.array(adata_raw.X[idx, g_idx].todense()).flatten().astype(np.float64)
        else:
            expr = np.array(adata_raw.X[idx, g_idx]).flatten().astype(np.float64)
        if expr.std() > 1e-8:
            results[gene] = compute_morans_i(expr, coords)
        else:
            results[gene] = 0.0
    return results


def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}\n")

    # Step 1+2: Load and preprocess
    min_counts = 50
    adata = load_and_preprocess(min_counts=min_counts)

    if adata.n_obs < 500:
        print(f"  Only {adata.n_obs} spots after min_counts={min_counts}, retrying with min_counts=10")
        min_counts = 10
        adata = load_and_preprocess(min_counts=min_counts)

    n_spots_after_filter = adata.n_obs
    n_genes = adata.n_vars
    gene_names = list(adata.var_names)
    print(f"\n  Final dataset: {n_spots_after_filter} spots, {n_genes} genes")
    print(f"  Gene names sample: {gene_names[:5]}")

    # Keep raw adata for Moran's I (before preprocessing, with raw counts)
    print("\n  Loading raw adata for Moran's I computation...")
    adata_raw = sq.datasets.slideseqv2()

    # Step 3: Dataset splits
    train_ds, val_ds, test_ds = make_datasets(adata)

    # Centroid baseline
    baseline_err = centroid_baseline_err(train_ds, test_ds)
    print(f"  Centroid baseline median error: {baseline_err:.4f}")

    # Step 4: Train with three seeds
    kw = dict(num_workers=0, pin_memory=False)
    all_test_errs: list[float] = []
    all_p90_errs: list[float] = []
    best_seed_err = float("inf")
    best_model_state = None
    best_model = None

    for seed in SEEDS:
        print(f"\nStep 4: Training seed={seed} ...")
        set_seed(seed)

        ckpt_dir_seed = os.path.join(CKPT_DIR, f"seed{seed}")
        os.makedirs(ckpt_dir_seed, exist_ok=True)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **kw)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)

        model = InterpretableSELFFormer(
            n_genes=n_genes, d_model=D_MODEL, n_heads=N_HEADS,
            n_layers=N_LAYERS, dropout=DROPOUT,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        criterion = nn.MSELoss()

        best_val_err = float("inf")
        patience_count = 0

        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, med_err, p90_err = eval_epoch(model, val_loader, criterion, device)
            scheduler.step()
            sparsity = model.gene_filter.get_sparsity()
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"  ep {epoch+1:3d}/{EPOCHS} | train={train_loss:.4f} "
                    f"val={val_loss:.4f} med={med_err:.4f} sparse={sparsity:.3f}"
                )
            if med_err < best_val_err:
                best_val_err = med_err
                patience_count = 0
                CheckpointManager.save(
                    model, optimizer, scheduler, epoch + 1,
                    {"median_err": med_err},
                    os.path.join(ckpt_dir_seed, "best.pt"),
                )
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        best_path = os.path.join(ckpt_dir_seed, "best.pt")
        if os.path.exists(best_path):
            CheckpointManager.load(best_path, model, optimizer, scheduler)

        _, test_err, test_p90 = eval_epoch(model, test_loader, criterion, device)
        print(f"  TEST: median_err={test_err:.4f}  p90={test_p90:.4f}")
        all_test_errs.append(test_err)
        all_p90_errs.append(test_p90)

        if test_err < best_seed_err:
            best_seed_err = test_err
            best_model_state = copy.deepcopy(model.state_dict())
            best_model = model

        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    median_err_mean = float(np.mean(all_test_errs))
    median_err_std = float(np.std(all_test_errs))
    print(f"\nAll seeds test median errors: {all_test_errs}")
    print(f"Mean ± Std: {median_err_mean:.4f} ± {median_err_std:.4f}")

    # Reload best model weights
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    # Step 5: Combined importance (filter + IG)
    print("\nStep 5: Running combined importance analysis (filter + IG)...")
    n_samples = min(200, len(test_ds))
    x_tensor = torch.stack([test_ds[i]["expression"] for i in range(n_samples)]).to(device)

    analyzer = CombinedImportanceAnalyzer()
    importance_results = analyzer.compute_all(
        best_model, x_tensor, gene_names, n_ig_samples=50, n_attn_samples=200
    )
    combined_df = analyzer.compute_combined_original(
        importance_results["filter_df"],
        importance_results["attn_df"],
        importance_results["ig_df"],
    )

    top10_genes = combined_df.head(10)["gene"].tolist()
    print(f"  Top 10 genes: {top10_genes}")

    # AUROC against cerebellar markers
    markers_lower = {m.lower() for m in CEREBELLAR_MARKERS}
    present_markers = [m for m in CEREBELLAR_MARKERS if m.lower() in {g.lower() for g in gene_names}]
    print(f"  Cerebellar markers present in HVG set ({len(present_markers)}/{len(CEREBELLAR_MARKERS)}): {present_markers}")

    labels = combined_df["gene"].apply(lambda g: 1 if g.lower() in markers_lower else 0).values
    scores = combined_df["combined_score"].values
    if labels.sum() > 0 and labels.sum() < len(labels):
        auroc = float(roc_auc_score(labels, scores))
    else:
        auroc = float("nan")
    print(f"  AUROC (cerebellar markers): {auroc:.4f}")

    # Hypergeometric tests at k=10, 20, 50
    n_total = n_genes
    n_markers_in_hvg = len(present_markers)
    k_results: dict[str, dict] = {}
    for k in [10, 20, 50]:
        top_k_genes = combined_df.head(k)["gene"].tolist()
        overlap_set = {g.lower() for g in top_k_genes} & markers_lower
        overlap_count = len(overlap_set)
        overlap_score = overlap_count / max(1, len(CEREBELLAR_MARKERS))
        if overlap_count == 0 or n_markers_in_hvg == 0:
            pval = 1.0
        else:
            pval = float(hypergeom.sf(overlap_count - 1, n_total, n_markers_in_hvg, k))
        k_results[f"k{k}"] = {
            "overlap": float(overlap_score),
            "pvalue": float(pval),
            "n_hits": overlap_count,
        }
        print(f"  k={k}: overlap={overlap_score:.4f}  hits={overlap_count}  p={pval:.4e}")

    # Moran's I: top 20 vs 200 background genes
    print("\n  Computing Moran's I (subsampling 1500 spots for efficiency)...")
    top20_genes = combined_df.head(20)["gene"].tolist()
    top20_mi = morans_i_for_genes(top20_genes, adata_raw, max_spots=1500)
    top20_values = [top20_mi[g] for g in top20_genes if g in top20_mi]
    top20_mean = float(np.mean(top20_values)) if top20_values else 0.0
    print(f"  Top 20 genes mean Moran's I: {top20_mean:.4f}")
    print(f"  Top 20 per-gene: { {g: round(top20_mi.get(g,0),4) for g in top20_genes[:5]} }...")

    bg_candidates = [g for g in gene_names if g not in set(top20_genes)]
    rng = np.random.RandomState(42)
    bg_genes = list(rng.choice(bg_candidates, size=min(200, len(bg_candidates)), replace=False))
    bg_mi = morans_i_for_genes(bg_genes, adata_raw, max_spots=1500)
    bg_values = [bg_mi[g] for g in bg_genes if g in bg_mi]
    bg_mean = float(np.mean(bg_values)) if bg_values else 0.0
    print(f"  Background (n=200) mean Moran's I: {bg_mean:.4f}")

    if top20_values and bg_values:
        _, mw_pval = mannwhitneyu(top20_values, bg_values, alternative="greater")
        mw_pval = float(mw_pval)
    else:
        mw_pval = 1.0
    print(f"  Mann-Whitney p-value: {mw_pval:.4e}")

    # Step 6: Save results
    results = {
        "dataset": "squidpy slideseqv2 mouse cerebellum",
        "n_spots": int(n_spots_after_filter),
        "n_genes": int(n_genes),
        "split": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
        "reconstruction": {
            "baseline_median_err": float(baseline_err),
            "combined_median_err": float(median_err_mean),
            "median_err_mean": float(median_err_mean),
            "median_err_std": float(median_err_std),
        },
        "biological_validation": {
            "auroc": None if (isinstance(auroc, float) and np.isnan(auroc)) else float(auroc),
            "k10": k_results["k10"],
            "k20": k_results["k20"],
            "k50": k_results["k50"],
        },
        "morans_i": {
            "top20_mean": float(top20_mean),
            "background_mean": float(bg_mean),
            "mannwhitney_pvalue": float(mw_pval),
        },
        "top10_genes": top10_genes,
    }

    out_path = os.path.join(RESULTS_DIR, "slideseq_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
    print("\nComplete results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
