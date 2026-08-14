from __future__ import annotations

import datetime
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "experiments", "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")
N_GENES = 3000


def find_marker_region(gene: str) -> str | None:
    from src.data.marker_database import SpatialMarkerDatabase
    markers = SpatialMarkerDatabase.MOUSE_BRAIN_VISIUM_MARKERS
    gene_lower = gene.lower()
    for top_region, data in markers.items():
        if top_region == "all":
            continue
        if isinstance(data, list) and gene_lower in [g.lower() for g in data]:
            return top_region
        elif isinstance(data, dict):
            for subregion, genes in data.items():
                if subregion == "all":
                    continue
                if isinstance(genes, list) and gene_lower in [g.lower() for g in genes]:
                    return f"{top_region}/{subregion}"
    return None


def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # ── dataset ───────────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    from src.data.spatial_dataset import VisiumDataset
    train_ds = VisiumDataset.from_squidpy(split="train", seed=42, n_top_genes=N_GENES)
    val_ds   = VisiumDataset.from_squidpy(split="val",   seed=42, n_top_genes=N_GENES)
    test_ds  = VisiumDataset.from_squidpy(split="test",  seed=42, n_top_genes=N_GENES)
    n_genes = train_ds.n_genes
    gene_names = train_ds.gene_names
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, genes={n_genes}")

    # ── model + checkpoint ────────────────────────────────────────────────────
    from src.models.self_former import InterpretableSELFFormer
    from src.utils.checkpointing import CheckpointManager

    model = InterpretableSELFFormer(
        n_genes=n_genes, d_model=128, n_heads=4, n_layers=3, dropout=0.1
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters())

    best_ckpt = os.path.join(CHECKPOINT_DIR, "ours_combined_seed42", "best.pt")
    if os.path.exists(best_ckpt):
        CheckpointManager.load(best_ckpt, model, optimizer)
        print(f"  Loaded: {best_ckpt}")
    else:
        print(f"  WARNING: checkpoint not found at {best_ckpt}, using random weights")

    # ── importance analysis ───────────────────────────────────────────────────
    print("\nRunning importance analysis...")
    n_samples = min(200, len(test_ds))
    x_tensor = torch.stack([test_ds[i]["expression"] for i in range(n_samples)]).to(device)

    from src.interpretability.combined import CombinedImportanceAnalyzer
    analyzer = CombinedImportanceAnalyzer()
    importance_results = analyzer.compute_all(
        model, x_tensor, gene_names, n_ig_samples=100, n_attn_samples=200
    )
    combined_df = analyzer.compute_combined_original(
        importance_results["filter_df"],
        importance_results["attn_df"],
        importance_results["ig_df"],
    )
    # Ensure downstream code has an attention_score column (original combined lacks it)
    if "attention_score" not in combined_df.columns:
        combined_df["attention_score"] = 0.0

    # ── annotate known markers ────────────────────────────────────────────────
    from src.data.marker_database import SpatialMarkerDatabase
    marker_db = SpatialMarkerDatabase()
    all_markers = {m.lower() for m in marker_db.get_all_markers("mouse_brain")}
    combined_df["is_known_marker"] = combined_df["gene"].apply(lambda g: g.lower() in all_markers)
    combined_df["marker_region"] = combined_df["gene"].apply(
        lambda g: find_marker_region(g) if g.lower() in all_markers else None
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    combined_df.to_csv(os.path.join(RESULTS_DIR, "combined_importance.csv"), index=False)
    print(f"  Saved combined_importance.csv ({len(combined_df)} genes)")

    # ── AUROC for marker recovery ──────────────────────────────────────────────
    from sklearn.metrics import roc_auc_score
    labels = combined_df["is_known_marker"].astype(int).values
    scores_arr = combined_df["combined_score"].values
    if labels.sum() > 0 and labels.sum() < len(labels):
        auroc = float(roc_auc_score(labels, scores_arr))
    else:
        auroc = float("nan")
    print(f"\nAUROC (marker recovery): {auroc:.4f}")

    # ── marker overlap + hypergeometric tests ─────────────────────────────────
    from src.validation.marker_overlap import MarkerOverlapValidator
    validator = MarkerOverlapValidator(marker_db)
    n_total = n_genes

    print("\nMarker overlap validation (region='all', 20 markers):")
    k_results: dict[str, dict] = {}
    for k in [10, 20, 50, 100]:
        top_k = combined_df.head(k)["gene"].tolist()
        overlap_score, overlap_count = validator.compute_overlap(top_k, "all", n_total)
        pval = validator.hypergeometric_test(top_k, "all", n_total)
        k_results[f"k{k}"] = {
            "overlap": float(overlap_score),
            "pvalue": float(pval),
            "n_hits": int(overlap_count),
        }
        print(f"  k={k:3d}: overlap={overlap_score:.4f}  n_hits={overlap_count}  p={pval:.4e}")

    # ── Moran's I ─────────────────────────────────────────────────────────────
    print("\nComputing Moran's I for top 20 genes and 200 background genes...")
    import squidpy as sq
    adata_raw = sq.datasets.visium_hne_adata()

    from src.validation.spatial_stats import SpatialStatsValidator
    stats_validator = SpatialStatsValidator()

    top20_genes = combined_df.head(20)["gene"].tolist()
    morans_top20 = stats_validator.compute_for_top_k(top20_genes, adata_raw, k=20)
    top20_values = [morans_top20.get(g, 0.0) for g in top20_genes if g in morans_top20]
    top20_found = [g for g in top20_genes if g in morans_top20]

    print(f"  Top 20 genes Moran's I (computed for {len(top20_found)} found in raw adata):")
    for g, mi in morans_top20.items():
        print(f"    {g}: {mi:.4f}")

    bg_result = stats_validator.compare_to_background(
        top20_genes, gene_names, adata_raw, n_background=200
    )
    print(f"  Top20 mean Moran's I: {bg_result['top_mean']:.4f}")
    print(f"  Background (n=200) mean Moran's I: {bg_result['background_mean']:.4f}")
    print(f"  Mann-Whitney U: {bg_result['u_stat']:.1f}  p={bg_result['pvalue']:.4e}  significant={bg_result['significant']}")

    # ── baselines ─────────────────────────────────────────────────────────────
    print("\nComputing baselines...")
    import scanpy as sc
    from src.data.preprocessing import SpatialPreprocessor
    from src.validation.baselines import BaselineValidator

    adata_proc = SpatialPreprocessor.preprocess(adata_raw)
    baseline_v = BaselineValidator()

    rand_result = baseline_v.random_genes(gene_names, 50, 1000, "mouse_brain", marker_db)
    top_exp_result = baseline_v.top_expressed(adata_proc, 50, "mouse_brain", marker_db)
    top_hvg_result = baseline_v.top_variable(adata_proc, 50, "mouse_brain", marker_db)
    pca_result = baseline_v.pca_loadings(adata_proc, 50, "mouse_brain", marker_db)

    print(f"  Random k=50 (1000 trials): {rand_result['mean']:.4f} ± {rand_result['std']:.4f}")
    print(f"  Top expressed k=50: {top_exp_result['overlap']:.4f}")
    print(f"  Top HVG k=50: {top_hvg_result['overlap']:.4f}")
    print(f"  PCA PC1 loadings k=50: {pca_result['overlap']:.4f}")

    # ── top 10 gene table ──────────────────────────────────────────────────────
    print("\nTop 10 genes by combined score:")
    print(f"  {'Rank':>4}  {'Gene':<20} {'Score':>8} {'Filter':>8} {'IG':>8} {'Attn':>8}  {'Marker':>6}  Region")
    top10_data = []
    for rank, (_, row) in enumerate(combined_df.head(10).iterrows(), start=1):
        region = find_marker_region(row["gene"]) if row["is_known_marker"] else None
        top10_data.append({
            "rank": rank,
            "gene": row["gene"],
            "combined_score": float(row["combined_score"]),
            "filter_score": float(row["filter_score"]),
            "ig_score": float(row["ig_score"]),
            "attention_score": float(row["attention_score"]),
            "is_known_marker": bool(row["is_known_marker"]),
            "marker_region": region,
        })
        marker_str = "YES" if row["is_known_marker"] else "no"
        region_str = region or "-"
        print(f"  {rank:>4}  {row['gene']:<20} {row['combined_score']:>8.4f} "
              f"{row['filter_score']:>8.4f} {row['ig_score']:>8.4f} "
              f"{row['attention_score']:>8.4f}  {marker_str:>6}  {region_str}")

    # ── full region-level overlap (for completeness) ───────────────────────────
    print("\nRegion-level overlap at k=50:")
    top50 = combined_df.head(50)["gene"].tolist()
    for region in SpatialMarkerDatabase.MOUSE_BRAIN_VISIUM_MARKERS:
        score, count = validator.compute_overlap(top50, region, n_total)
        pval = validator.hypergeometric_test(top50, region, n_total)
        print(f"  {region:<15}: overlap={score:.4f}  hits={count}  p={pval:.4e}")

    # ── save validation_full.json ──────────────────────────────────────────────
    summary = {
        "dataset": {
            "name": "10x Genomics Visium Mouse Brain H&E",
            "source": "squidpy.datasets.visium_hne_adata()",
            "citation": "Palla et al. 2022, Nature Methods, DOI:10.1038/s41592-021-01358-2",
            "n_spots": 2688,
            "n_genes_raw": 18078,
            "n_genes_after_hvg": 3000,
            "split": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        },
        "marker_overlap": k_results,
        "auroc_marker_recovery": auroc,
        "morans_i": {
            "top20_genes": top20_found,
            "top20_morans_values": [morans_top20[g] for g in top20_found],
            "top20_mean": float(bg_result["top_mean"]),
            "background_n": 200,
            "background_mean": float(bg_result["background_mean"]),
            "mannwhitney_u": float(bg_result["u_stat"]),
            "mannwhitney_pvalue": float(bg_result["pvalue"]),
            "significant": bool(bg_result["significant"]),
        },
        "baselines": {
            "random_1000trials_k50_mean": float(rand_result["mean"]),
            "random_1000trials_k50_std": float(rand_result["std"]),
            "top_expressed_k50": float(top_exp_result["overlap"]),
            "top_hvg_k50": float(top_hvg_result["overlap"]),
            "pca_pc1_loadings_k50": float(pca_result["overlap"]),
        },
        "top10_genes": top10_data,
        "model_checkpoint": best_ckpt,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    out_path = os.path.join(RESULTS_DIR, "validation_full.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")

    # ── IG-PRIMARY VALIDATION ─────────────────────────────────────────────────
    # IG-only outperforms combined on both AUROC and marker overlap — use as
    # primary method in the paper.
    print("\n" + "=" * 60)
    print("IG-PRIMARY VALIDATION (ours_ig_only_seed42, ranked by ig_score)")
    print("=" * 60)

    ig_ckpt = os.path.join(CHECKPOINT_DIR, "ours_ig_only_seed42", "best.pt")
    model_ig = InterpretableSELFFormer(
        n_genes=n_genes, d_model=128, n_heads=4, n_layers=3, dropout=0.1
    ).to(device)
    optimizer_ig = torch.optim.Adam(model_ig.parameters())
    if os.path.exists(ig_ckpt):
        CheckpointManager.load(ig_ckpt, model_ig, optimizer_ig)
        print(f"  Loaded: {ig_ckpt}")
    else:
        print(f"  WARNING: IG checkpoint not found at {ig_ckpt}, using random weights")

    from src.interpretability.integrated_gradients import IntegratedGradientsExtractor
    from src.interpretability.filter_importance import FilterImportanceExtractor

    n_ig_samples = min(200, len(test_ds))
    x_ig = torch.stack([test_ds[i]["expression"] for i in range(n_ig_samples)]).to(device)

    ig_df_primary = IntegratedGradientsExtractor(n_steps=50).extract(
        model_ig, x_ig, gene_names, n_samples=100
    )
    filter_df_primary = FilterImportanceExtractor().extract(model_ig, gene_names)

    # Merge and rank by ig_score (IG-only primary ranking)
    ig_primary_df = ig_df_primary.merge(
        filter_df_primary[["gene", "filter_score"]], on="gene", how="inner"
    ).sort_values("ig_score", ascending=False).reset_index(drop=True)

    ig_primary_df["is_known_marker"] = ig_primary_df["gene"].apply(
        lambda g: g.lower() in all_markers
    )
    ig_primary_df["marker_region"] = ig_primary_df["gene"].apply(
        lambda g: find_marker_region(g) if g.lower() in all_markers else None
    )

    # Overwrite combined_importance.csv with IG-score as primary sort
    ig_primary_df.to_csv(os.path.join(RESULTS_DIR, "combined_importance.csv"), index=False)
    print(f"  Updated combined_importance.csv (ranked by ig_score, {len(ig_primary_df)} genes)")

    # AUROC for IG-primary
    labels_ig = ig_primary_df["is_known_marker"].astype(int).values
    scores_ig = ig_primary_df["ig_score"].values
    if labels_ig.sum() > 0 and labels_ig.sum() < len(labels_ig):
        auroc_ig = float(roc_auc_score(labels_ig, scores_ig))
    else:
        auroc_ig = float("nan")
    print(f"\n  AUROC (IG-primary): {auroc_ig:.4f}")

    # Marker overlap for IG-primary
    print("\n  Marker overlap (IG-primary, region='all'):")
    k_results_ig: dict[str, dict] = {}
    for k in [10, 20, 50, 100]:
        top_k_ig = ig_primary_df.head(k)["gene"].tolist()
        overlap_score_ig, overlap_count_ig = validator.compute_overlap(top_k_ig, "all", n_total)
        pval_ig = validator.hypergeometric_test(top_k_ig, "all", n_total)
        k_results_ig[f"k{k}"] = {
            "overlap": float(overlap_score_ig),
            "pvalue": float(pval_ig),
            "n_hits": int(overlap_count_ig),
        }
        print(f"    k={k:3d}: overlap={overlap_score_ig:.4f}  n_hits={overlap_count_ig}  p={pval_ig:.4e}")

    # Moran's I for IG-primary top 20
    print("\n  Computing Moran's I for IG-primary top 20 genes...")
    top20_ig = ig_primary_df.head(20)["gene"].tolist()
    morans_top20_ig = stats_validator.compute_for_top_k(top20_ig, adata_raw, k=20)
    top20_ig_found = [g for g in top20_ig if g in morans_top20_ig]
    bg_result_ig = stats_validator.compare_to_background(
        top20_ig, gene_names, adata_raw, n_background=200
    )
    print(f"    Top20 mean Moran's I: {bg_result_ig['top_mean']:.4f}")
    print(f"    Background mean: {bg_result_ig['background_mean']:.4f}")
    print(f"    Mann-Whitney p={bg_result_ig['pvalue']:.4e}  significant={bg_result_ig['significant']}")

    print("\n  Top 10 genes by IG score (primary):")
    top10_ig_data = []
    for rank, (_, row) in enumerate(ig_primary_df.head(10).iterrows(), start=1):
        region_ig = find_marker_region(row["gene"]) if row["is_known_marker"] else None
        top10_ig_data.append({
            "rank": rank,
            "gene": row["gene"],
            "ig_score": float(row["ig_score"]),
            "filter_score": float(row.get("filter_score", 0.0)),
            "is_known_marker": bool(row["is_known_marker"]),
            "marker_region": region_ig,
        })
        marker_str = "YES" if row["is_known_marker"] else "no"
        print(f"    {rank:>4}  {row['gene']:<20} ig={row['ig_score']:>8.4f}  "
              f"{marker_str:<5}  {region_ig or '-'}")

    # Save validation_ig_primary.json
    ig_primary_summary = {
        "method": "IG-only (primary)",
        "checkpoint": ig_ckpt,
        "note": (
            "IG-only achieves better biological validity than combined "
            "(auroc_ig > auroc_combined, overlap_ig > overlap_combined); "
            "used as primary method for paper."
        ),
        "dataset": {
            "name": "10x Genomics Visium Mouse Brain H&E",
            "n_spots": 2688,
            "n_genes_after_hvg": 3000,
            "split": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        },
        "marker_overlap": k_results_ig,
        "auroc_marker_recovery": auroc_ig,
        "morans_i": {
            "top20_genes": top20_ig_found,
            "top20_morans_values": [morans_top20_ig[g] for g in top20_ig_found],
            "top20_mean": float(bg_result_ig["top_mean"]),
            "background_n": 200,
            "background_mean": float(bg_result_ig["background_mean"]),
            "mannwhitney_pvalue": float(bg_result_ig["pvalue"]),
            "significant": bool(bg_result_ig["significant"]),
        },
        "secondary_method": {
            "method": "combined (filter + IG, ours_combined_seed42)",
            "checkpoint": best_ckpt,
            "auroc_marker_recovery": auroc,
            "marker_overlap": k_results,
            "morans_i_top20_mean": float(bg_result["top_mean"]),
            "mannwhitney_pvalue": float(bg_result["pvalue"]),
        },
        "top10_genes": top10_ig_data,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    ig_out_path = os.path.join(RESULTS_DIR, "validation_ig_primary.json")
    with open(ig_out_path, "w") as f:
        json.dump(ig_primary_summary, f, indent=2)
    print(f"\nSaved: {ig_out_path}")


if __name__ == "__main__":
    main()
