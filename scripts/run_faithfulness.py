"""
run_faithfulness.py

Faithfulness / deletion-curve evaluation for the combined importance ranking.
- Loads best checkpoint from experiments/checkpoints/ours_combined_seed42/best.pt
- Loads or re-extracts combined importance scores
- Deletion curve: for k in [0, 5, 10, 20, 50, 100, 200, 500] zeros out top-k genes
  by combined_score and records median localization error
- Random-k baseline: average over 10 trials seed 0
- AUC gap computed via numpy.trapz normalized by k range
- Saves JSON + figures/faithfulness_curve.png
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.spatial_dataset import VisiumDataset
from src.models.self_former import InterpretableSELFFormer
from src.utils.checkpointing import CheckpointManager

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_PATH = os.path.join(BASE_DIR, "experiments", "checkpoints", "ours_combined_seed42", "best.pt")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

D_MODEL = 128
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1
N_TOP_GENES = 3000
BATCH_SIZE = 64

K_VALUES = [0, 5, 10, 20, 50, 100, 200, 500]
N_RANDOM_TRIALS = 10
RANDOM_SEED = 0


def load_model_and_data():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    print("Loading test dataset...")
    test_ds = VisiumDataset.from_squidpy(split="test", seed=42, n_top_genes=N_TOP_GENES)
    print(f"  test={len(test_ds)}, genes={test_ds.n_genes}")

    model = InterpretableSELFFormer(
        n_genes=test_ds.n_genes,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"Loading checkpoint from {CKPT_PATH}...")
    CheckpointManager.load(CKPT_PATH, model, optimizer)
    model.eval()

    return model, test_ds, device


def get_combined_scores(model, test_ds, gene_names, device):
    """Load combined importance scores from CSV or re-extract from model."""
    csv_path = os.path.join(RESULTS_DIR, "combined_importance.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "gene" in df.columns:
            # Compute combined_score from filter_score + ig_score if not present
            if "combined_score" not in df.columns:
                from src.interpretability.combined import CombinedImportanceAnalyzer
                mn_f, mx_f = df["filter_score"].min(), df["filter_score"].max()
                mn_i, mx_i = df["ig_score"].min(), df["ig_score"].max()
                f_norm = (df["filter_score"] - mn_f) / (mx_f - mn_f + 1e-8)
                i_norm = (df["ig_score"] - mn_i) / (mx_i - mn_i + 1e-8)
                df["combined_score"] = 0.5 * f_norm + 0.5 * i_norm
            if set(gene_names).intersection(set(df["gene"])):
                print(f"  Loaded importance scores from {csv_path}")
                return df.sort_values("combined_score", ascending=False).reset_index(drop=True)

    print("  Re-extracting combined importance from model...")
    n = min(200, len(test_ds))
    x = torch.stack([test_ds[i]["expression"] for i in range(n)]).to(device)

    from src.interpretability.combined import CombinedImportanceAnalyzer
    ana = CombinedImportanceAnalyzer()
    res = ana.compute_all(model, x, gene_names, n_ig_samples=100, n_attn_samples=n)
    df = ana.compute_combined_original(res["filter_df"], res["attn_df"], res["ig_df"])
    return df


def run_deletion(model, test_expr: torch.Tensor, test_coords: torch.Tensor,
                 zero_indices: list[int], device, batch_size=64) -> float:
    """Zero out given gene indices, run model, return median localization error."""
    expr_copy = test_expr.clone()
    if zero_indices:
        expr_copy[:, zero_indices] = 0.0

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for start in range(0, len(expr_copy), batch_size):
            xb = expr_copy[start:start + batch_size].to(device)
            pred = model(xb).cpu()
            all_preds.append(pred)
            all_targets.append(test_coords[start:start + batch_size])

    p = torch.cat(all_preds)
    t = torch.cat(all_targets)
    errs = torch.norm(p - t, dim=1).numpy()
    return float(np.median(errs))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    model, test_ds, device = load_model_and_data()
    gene_names = list(VisiumDataset.from_squidpy(split="train", seed=42, n_top_genes=N_TOP_GENES).gene_names)

    importance_df = get_combined_scores(model, test_ds, gene_names, device)
    ranked_genes = importance_df["gene"].tolist()

    # Build gene → index map
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # Preload test tensors
    test_expr = torch.tensor(test_ds.expression, dtype=torch.float32)
    test_coords = torch.tensor(test_ds.spatial_coords, dtype=torch.float32)

    print("\nRunning deletion curve (top-k genes zeroed)...")
    top_errors = []
    for k in K_VALUES:
        top_k_genes = ranked_genes[:k]
        indices = [gene_to_idx[g] for g in top_k_genes if g in gene_to_idx]
        err = run_deletion(model, test_expr, test_coords, indices, device)
        top_errors.append(err)
        print(f"  k={k:4d}: median_err={err:.4f}")

    print("\nRunning random deletion baseline (10 trials)...")
    rng = np.random.RandomState(RANDOM_SEED)
    n_genes = len(gene_names)
    random_errors = []
    for k in K_VALUES:
        if k == 0:
            random_errors.append(top_errors[0])
            continue
        trial_errs = []
        for _ in range(N_RANDOM_TRIALS):
            rand_idx = rng.choice(n_genes, size=k, replace=False).tolist()
            err = run_deletion(model, test_expr, test_coords, rand_idx, device)
            trial_errs.append(err)
        random_errors.append(float(np.mean(trial_errs)))
        print(f"  k={k:4d}: random_err={random_errors[-1]:.4f}")

    k_arr = np.array(K_VALUES, dtype=float)
    top_arr = np.array(top_errors)
    rand_arr = np.array(random_errors)

    k_range = k_arr[-1] - k_arr[0] + 1e-8
    auc_top = float(np.trapezoid(top_arr, k_arr) / k_range)
    auc_rand = float(np.trapezoid(rand_arr, k_arr) / k_range)
    auc_gap = auc_top - auc_rand

    print(f"\nAUC top-deletion: {auc_top:.4f}")
    print(f"AUC random deletion: {auc_rand:.4f}")
    print(f"AUC gap: {auc_gap:.4f}")

    results = {
        "k_values": K_VALUES,
        "top_deletion_errors": [float(e) for e in top_errors],
        "random_deletion_errors": [float(e) for e in random_errors],
        "auc_top": auc_top,
        "auc_random": auc_rand,
        "auc_gap": auc_gap,
        "n_random_trials": N_RANDOM_TRIALS,
        "random_seed": RANDOM_SEED,
    }

    out_path = os.path.join(RESULTS_DIR, "faithfulness.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(K_VALUES, top_errors, "b-o", linewidth=2, label="Top-k deletion")
    ax.plot(K_VALUES, random_errors, "r--s", linewidth=2, label="Random-k deletion (avg 10 trials)")
    ax.fill_between(K_VALUES, top_errors, random_errors, alpha=0.15, color="blue")
    ax.set_xlabel("Number of genes zeroed (k)")
    ax.set_ylabel("Median localization error")
    ax.set_title(f"Faithfulness Curve  (AUC gap = {auc_gap:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "faithfulness_curve.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
