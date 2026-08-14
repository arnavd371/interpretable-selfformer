"""
run_svg_comparison.py

Compares the combined importance ranking against spatially-variable gene (SVG)
ranking based on Moran's I, and evaluates both against a known-marker ground truth.

Metrics computed:
  - Spearman rank correlation between Moran's I and combined_score rankings
  - Jaccard@k for k in [10, 20, 50, 100]
  - AUROC and AUPRC for both rankings against known mouse-brain markers
  - Bootstrap 95% CI over 1000 resamples for AUROC and AUPRC
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.marker_database import SpatialMarkerDatabase
from src.data.preprocessing import SpatialPreprocessor
from src.data.spatial_dataset import VisiumDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")


def load_combined_importance(gene_names: list[str]) -> pd.DataFrame:
    """Load combined_score from CSV, or re-extract from best checkpoint."""
    csv_path = os.path.join(RESULTS_DIR, "combined_importance.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "combined_score" not in df.columns and "filter_score" in df.columns and "ig_score" in df.columns:
            mn_f, mx_f = df["filter_score"].min(), df["filter_score"].max()
            mn_i, mx_i = df["ig_score"].min(), df["ig_score"].max()
            f_norm = (df["filter_score"] - mn_f) / (mx_f - mn_f + 1e-8)
            i_norm = (df["ig_score"] - mn_i) / (mx_i - mn_i + 1e-8)
            df["combined_score"] = 0.5 * f_norm + 0.5 * i_norm
        if "gene" in df.columns and "combined_score" in df.columns:
            print(f"  Loaded combined importance from {csv_path}")
            return df[["gene", "combined_score"]].sort_values("combined_score", ascending=False).reset_index(drop=True)

    # Re-extract from checkpoint
    print("  Re-extracting combined importance from checkpoint...")
    import torch
    from src.models.self_former import InterpretableSELFFormer
    from src.utils.checkpointing import CheckpointManager

    ckpt_path = os.path.join(BASE_DIR, "experiments", "checkpoints", "ours_combined_seed42", "best.pt")
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    test_ds = VisiumDataset.from_squidpy(split="test", seed=42, n_top_genes=3000)
    model = InterpretableSELFFormer(n_genes=test_ds.n_genes, d_model=128, n_heads=4, n_layers=3, dropout=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    CheckpointManager.load(ckpt_path, model, optimizer)
    model.eval()

    n = min(200, len(test_ds))
    x = torch.stack([test_ds[i]["expression"] for i in range(n)]).to(device)

    from src.interpretability.combined import CombinedImportanceAnalyzer
    ana = CombinedImportanceAnalyzer()
    res = ana.compute_all(model, x, gene_names, n_ig_samples=100, n_attn_samples=n)
    df = ana.compute_combined_original(res["filter_df"], res["attn_df"], res["ig_df"])
    return df[["gene", "combined_score"]].sort_values("combined_score", ascending=False).reset_index(drop=True)


def compute_morans_i_squidpy(adata, gene_names: list[str]) -> pd.Series:
    """Compute Moran's I for all genes using squidpy."""
    import squidpy as sq

    print("  Computing spatial neighbors graph...")
    sq.gr.spatial_neighbors(adata, coord_type="generic")

    print(f"  Computing Moran's I for {len(gene_names)} genes...")
    sq.gr.spatial_autocorr(adata, mode="moran", genes=gene_names)
    moran_df = adata.uns["moranI"]
    return moran_df["I"]  # Series indexed by gene name


def jaccard_at_k(list_a: list[str], list_b: list[str], k: int) -> float:
    set_a = set(list_a[:k])
    set_b = set(list_b[:k])
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def bootstrap_auroc_auprc(labels: np.ndarray, scores: np.ndarray,
                          n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.RandomState(seed)
    n = len(labels)
    boot_auroc, boot_auprc = [], []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        lb, sc = labels[idx], scores[idx]
        if lb.sum() == 0 or lb.sum() == n:
            continue
        boot_auroc.append(roc_auc_score(lb, sc))
        boot_auprc.append(average_precision_score(lb, sc))
    auroc_ci = np.percentile(boot_auroc, [2.5, 97.5]).tolist()
    auprc_ci = np.percentile(boot_auprc, [2.5, 97.5]).tolist()
    return {
        "auroc": float(np.mean(boot_auroc)),
        "auroc_ci": auroc_ci,
        "auprc": float(np.mean(boot_auprc)),
        "auprc_ci": auprc_ci,
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading and preprocessing Visium dataset...")
    import squidpy as sq
    adata = sq.datasets.visium_hne_adata()
    preprocessor = SpatialPreprocessor()
    adata = preprocessor.preprocess(adata, n_top_genes=3000)
    gene_names = list(adata.var_names)
    print(f"  {adata.n_obs} cells, {len(gene_names)} HVGs")

    print("\nComputing Moran's I...")
    moran_i = compute_morans_i_squidpy(adata, gene_names)
    # Align to gene_names order
    moran_scores = np.array([moran_i.get(g, 0.0) for g in gene_names], dtype=float)

    print("\nLoading combined importance scores...")
    train_ds = VisiumDataset.from_squidpy(split="train", seed=42, n_top_genes=3000)
    importance_df = load_combined_importance(list(train_ds.gene_names))
    # Align combined_score to same gene_names order
    imp_map = dict(zip(importance_df["gene"], importance_df["combined_score"]))
    combined_scores = np.array([imp_map.get(g, 0.0) for g in gene_names], dtype=float)

    # Rankings
    moran_ranked = [gene_names[i] for i in np.argsort(-moran_scores)]
    combined_ranked = [gene_names[i] for i in np.argsort(-combined_scores)]

    # Spearman rank correlation
    spear_r, spear_p = spearmanr(moran_scores, combined_scores)
    print(f"\nSpearman rank corr (Moran's I vs combined_score): r={spear_r:.4f}, p={spear_p:.4f}")

    # Jaccard@k
    k_vals = [10, 20, 50, 100]
    jaccards = {k: jaccard_at_k(moran_ranked, combined_ranked, k) for k in k_vals}
    print(f"Jaccard@k: {jaccards}")

    # Ground truth: known mouse-brain markers
    db = SpatialMarkerDatabase()
    all_markers = set(m.lower() for m in db.get_all_markers("mouse_brain"))
    ground_truth = np.array([1 if g.lower() in all_markers else 0 for g in gene_names], dtype=int)
    n_pos = ground_truth.sum()
    print(f"\nGround truth: {n_pos}/{len(gene_names)} genes are known markers")

    # AUROC/AUPRC for Moran's I ranking
    print("Computing AUROC/AUPRC with bootstrap CI (1000 resamples)...")
    moran_stats = bootstrap_auroc_auprc(ground_truth, moran_scores, n_boot=1000, seed=0)
    combined_stats = bootstrap_auroc_auprc(ground_truth, combined_scores, n_boot=1000, seed=0)

    results = {
        "n_genes": len(gene_names),
        "n_known_markers": int(n_pos),
        "spearman_rank_corr": float(spear_r),
        "spearman_pvalue": float(spear_p),
        "jaccard_at_k": {str(k): float(v) for k, v in jaccards.items()},
        "moran_i": {
            "auroc": moran_stats["auroc"],
            "auroc_ci_95": moran_stats["auroc_ci"],
            "auprc": moran_stats["auprc"],
            "auprc_ci_95": moran_stats["auprc_ci"],
        },
        "combined_score": {
            "auroc": combined_stats["auroc"],
            "auroc_ci_95": combined_stats["auroc_ci"],
            "auprc": combined_stats["auprc"],
            "auprc_ci_95": combined_stats["auprc_ci"],
        },
        "n_bootstrap": 1000,
    }

    out_path = os.path.join(RESULTS_DIR, "svg_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    print("\n" + "=" * 70)
    print("SVG COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Spearman rank corr (Moran's I vs combined_score): {spear_r:.4f} (p={spear_p:.3e})")
    print(f"Jaccard@10={jaccards[10]:.3f}  @20={jaccards[20]:.3f}  @50={jaccards[50]:.3f}  @100={jaccards[100]:.3f}")
    print()
    print(f"{'Method':<20} {'AUROC':>7} {'CI-95':>20} {'AUPRC':>7} {'CI-95':>20}")
    print("-" * 70)
    moran_label = "Moran's I"
    print(
        f"{moran_label:<20} {moran_stats['auroc']:>7.4f}"
        f" {str(moran_stats['auroc_ci']):>20}"
        f" {moran_stats['auprc']:>7.4f}"
        f" {str(moran_stats['auprc_ci']):>20}"
    )
    print(
        f"{'combined_score':<20} {combined_stats['auroc']:>7.4f}"
        f" {str(combined_stats['auroc_ci']):>20}"
        f" {combined_stats['auprc']:>7.4f}"
        f" {str(combined_stats['auprc_ci']):>20}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
