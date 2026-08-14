"""
run_experiments.py

Trains each ablation experiment from scratch (no Hydra), saves checkpoints
per run to experiments/checkpoints/{exp_name}_seed{seed}/, runs biological
validation, and writes master_results.csv.

Experiment definitions:
  baseline_no_interp   – BlackBoxSELFFormer,         lambda=0.0
  ours_filter_only     – InterpretableSELFFormer,     lambda=0.1
  ours_attention_only  – InterpretableSELFFormer,     lambda=0.01
  ours_ig_only         – InterpretableSELFFormer,     lambda=0.01
  ours_combined        – InterpretableSELFFormer,     lambda=0.05
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb

from src.data.spatial_dataset import VisiumDataset
from src.data.marker_database import SpatialMarkerDatabase
from src.models.self_former import InterpretableSELFFormer, BlackBoxSELFFormer, GeneTokenSELFFormer
from src.validation.marker_overlap import MarkerOverlapValidator
from src.utils.checkpointing import CheckpointManager
from src.utils.latex_export import LaTeXExporter

# ── fixed paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_ROOT = os.path.join(BASE_DIR, "experiments", "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")
WANDB_PROJECT = "interpretable-selfformer"
WANDB_ENTITY = "arnavd371-research-independent"

# ── shared hyper-parameters ────────────────────────────────────────────────
EPOCHS = 100
LR = 0.001
WEIGHT_DECAY = 1e-5
PATIENCE = 10
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1
BATCH_SIZE = 32
N_TOP_GENES = 3000
DATA_SPLIT_SEED = 42   # fixed for all runs so splits are identical
SEEDS = [42, 123, 456]

# ── per-experiment configs ─────────────────────────────────────────────────
# ours_attention_only and ours_ig_only intentionally share lambda=0.0 —
# the attribution method is applied only at inference, not during training.
# This is an honest ablation of attribution methods, not training objectives.
# ours_filter_only uses lambda=0.2 to force genuine gene selection.
EXPERIMENT_CONFIGS: list[dict] = [
    {
        "name": "baseline_no_interp",
        "model_type": "blackbox",
        "lambda_sparsity": 0.0,
        "importance_method": None,
    },
    {
        "name": "ours_filter_only",
        "model_type": "interpretable",
        "lambda_sparsity": 0.2,
        "importance_method": "filter",
    },
    {
        "name": "ours_attention_only",
        "model_type": "interpretable",
        "lambda_sparsity": 0.0,
        "importance_method": "attention",
    },
    {
        "name": "ours_ig_only",
        "model_type": "interpretable",
        "lambda_sparsity": 0.0,
        "importance_method": "ig",
    },
    {
        "name": "ours_combined",
        "model_type": "interpretable",
        "lambda_sparsity": 0.05,
        "importance_method": "combined",
    },
]

# ── score column for each method ───────────────────────────────────────────
SCORE_COL = {
    "filter": "filter_score",
    "attention": "attention_score",
    "ig": "ig_score",
    "combined": "combined_score",
}


# ── helpers ────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        torch.mps.manual_seed(seed)
    except AttributeError:
        pass


def build_model(model_type: str, n_genes: int, device: torch.device) -> nn.Module:
    if model_type == "blackbox":
        return BlackBoxSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(device)
    return InterpretableSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(device)


def make_loaders(train_ds, val_ds, test_ds):
    from torch.utils.data import DataLoader
    kw = dict(num_workers=0, pin_memory=False)
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **kw),
        DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, **kw),
        DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, **kw),
    )


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparsity: float,
    interpretable: bool,
) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        x = batch["expression"].to(device)
        y = batch["spatial_coords"].to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if interpretable and hasattr(model, "gene_filter"):
            loss = loss + lambda_sparsity * model.gene_filter.sparsity_loss()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / max(1, len(loader))


def val_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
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


def extract_importance(
    model: nn.Module,
    test_ds: VisiumDataset,
    gene_names: list[str],
    importance_method: str | None,
    device: torch.device,
    n_samples: int = 200,
):
    """Return a DataFrame of gene importance scores, or None for blackbox."""
    if importance_method is None:
        return None

    model.eval()
    n = min(n_samples, len(test_ds))
    x = torch.stack([test_ds[i]["expression"] for i in range(n)]).to(device)

    if importance_method == "filter":
        from src.interpretability.filter_importance import FilterImportanceExtractor
        return FilterImportanceExtractor().extract(model, gene_names)

    if importance_method == "attention":
        from src.interpretability.attention_rollout import AttentionRolloutExtractor
        return AttentionRolloutExtractor().extract_batch(model, x, gene_names, n_samples=n)

    if importance_method == "ig":
        from src.interpretability.integrated_gradients import IntegratedGradientsExtractor
        return IntegratedGradientsExtractor(n_steps=50).extract(model, x, gene_names, n_samples=min(100, n))

    if importance_method == "combined":
        from src.interpretability.combined import CombinedImportanceAnalyzer
        ana = CombinedImportanceAnalyzer()
        res = ana.compute_all(model, x, gene_names, n_ig_samples=100, n_attn_samples=n)
        return ana.compute_combined_original(res["filter_df"], res["attn_df"], res["ig_df"])

    raise ValueError(f"Unknown importance_method: {importance_method!r}")


def best_marker_overlap_at_50(
    importance_df,
    importance_method: str | None,
    gene_names: list[str],
    validator: MarkerOverlapValidator,
) -> float:
    """Return best-region marker overlap@50; NaN for blackbox."""
    if importance_df is None or importance_method is None:
        return float("nan")

    col = SCORE_COL.get(importance_method)
    if col not in importance_df.columns:
        # fallback: first numeric column that isn't 'rank'
        for c in importance_df.columns:
            if c not in ("gene", "rank"):
                col = c
                break

    top50 = importance_df.sort_values(col, ascending=False).head(50)["gene"].tolist()
    n_total = len(gene_names)

    regions = list(SpatialMarkerDatabase.MOUSE_BRAIN_VISIUM_MARKERS.keys())
    best = 0.0
    for region in regions:
        score, _ = validator.compute_overlap(top50, region, n_total)
        best = max(best, score)
    return best


def mps_clear():
    if hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


# ── single training run ────────────────────────────────────────────────────

def train_one_run(
    exp_name: str,
    cfg: dict,
    seed: int,
    train_ds: VisiumDataset,
    val_ds: VisiumDataset,
    test_ds: VisiumDataset,
    gene_names: list[str],
    device: torch.device,
    validator: MarkerOverlapValidator,
) -> dict:
    ckpt_dir = os.path.join(CKPT_ROOT, f"{exp_name}_seed{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)

    set_seed(seed)
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds)

    interpretable = cfg["model_type"] == "interpretable"
    lambda_sparsity = cfg["lambda_sparsity"]
    model = build_model(cfg["model_type"], train_ds.n_genes, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    total_params, _ = model.get_n_parameters()
    print(f"  model params: {total_params:,}")

    wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f"{exp_name}_seed{seed}",
        config={
            "experiment": exp_name, "seed": seed,
            "model_type": cfg["model_type"],
            "lambda_sparsity": lambda_sparsity,
            "importance_method": cfg["importance_method"],
        },
        reinit=True,
    )

    best_err = float("inf")
    patience_count = 0

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                 device, lambda_sparsity, interpretable)
        val_loss, med_err, p90_err = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        sparsity = 0.0
        if interpretable and hasattr(model, "gene_filter"):
            sparsity = model.gene_filter.get_sparsity()
            # Auto-increase lambda if filter_only fails to activate by epoch 20
            if cfg["importance_method"] == "filter" and epoch == 19 and sparsity < 0.1:
                lambda_sparsity = 0.3
                print(f"  WARNING: sparsity still {sparsity:.4f} at epoch 20 — increasing lambda to 0.3")

        print(
            f"  ep {epoch+1:3d}/{EPOCHS} | "
            f"train={train_loss:.4f} val={val_loss:.4f} "
            f"med_err={med_err:.4f} sparse={sparsity:.3f}"
        )
        wandb.log({
            "epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
            "median_loc_error": med_err, "p90_loc_error": p90_err, "sparsity": sparsity,
        })

        if med_err < best_err:
            best_err = med_err
            patience_count = 0
            CheckpointManager.save(
                model, optimizer, scheduler, epoch + 1,
                {"median_err": med_err},
                os.path.join(ckpt_dir, "best.pt"),
            )
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        mps_clear()

    # ── test evaluation ────────────────────────────────────────────────────
    best_path = os.path.join(ckpt_dir, "best.pt")
    if os.path.exists(best_path):
        CheckpointManager.load(best_path, model, optimizer, scheduler)

    _, test_err, test_p90 = val_epoch(model, test_loader, criterion, device)
    print(f"  TEST median_err={test_err:.4f}  p90={test_p90:.4f}")

    # ── biological validation ──────────────────────────────────────────────
    importance_df = extract_importance(
        model, test_ds, gene_names, cfg["importance_method"], device, n_samples=200
    )
    overlap_50 = best_marker_overlap_at_50(
        importance_df, cfg["importance_method"], gene_names, validator
    )
    print(f"  marker_overlap@50={overlap_50:.4f}")

    wandb.log({"test_median_err": test_err, "test_p90_err": test_p90,
               "marker_overlap_50": overlap_50})
    wandb.finish()

    run_result = {
        "experiment": exp_name,
        "seed": seed,
        "test_median_err": test_err,
        "test_p90_err": test_p90,
        "best_val_err": best_err,
        "marker_overlap_50": overlap_50,
    }
    with open(os.path.join(ckpt_dir, "results.json"), "w") as f:
        json.dump(run_result, f, indent=2)

    mps_clear()
    return run_result


# ── main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(CKPT_ROOT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # Load dataset once — splits are fixed by DATA_SPLIT_SEED for fair comparison
    print(f"\nLoading squidpy dataset (split seed={DATA_SPLIT_SEED})...")
    train_ds = VisiumDataset.from_squidpy(split="train", seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    val_ds   = VisiumDataset.from_squidpy(split="val",   seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    test_ds  = VisiumDataset.from_squidpy(split="test",  seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    gene_names = train_ds.gene_names
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, genes={len(gene_names)}")

    validator = MarkerOverlapValidator(SpatialMarkerDatabase())

    all_runs: list[dict] = []

    for cfg in EXPERIMENT_CONFIGS:
        exp_name = cfg["name"]
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: {exp_name}")
        print(f"  model={cfg['model_type']}  lambda_sparsity={cfg['lambda_sparsity']}  method={cfg['importance_method']}")
        print(f"{'='*70}")

        for seed in SEEDS:
            print(f"\n--- seed={seed} ---")
            t0 = time.time()
            result = train_one_run(
                exp_name, cfg, seed,
                train_ds, val_ds, test_ds,
                gene_names, device, validator,
            )
            print(f"  completed in {(time.time()-t0)/60:.1f} min")
            all_runs.append(result)

    # ── aggregate across seeds ─────────────────────────────────────────────
    df_all = pd.DataFrame(all_runs)
    df_all.to_csv(os.path.join(RESULTS_DIR, "all_runs.csv"), index=False)

    agg = (
        df_all.groupby("experiment", sort=False)
        .agg(
            median_err_mean=("test_median_err", "mean"),
            median_err_std=("test_median_err", "std"),
            p90_err_mean=("test_p90_err", "mean"),
            p90_err_std=("test_p90_err", "std"),
            marker_overlap_50_mean=("marker_overlap_50", "mean"),
            marker_overlap_50_std=("marker_overlap_50", "std"),
        )
        .reset_index()
    )

    # Re-sort to match EXPERIMENT_CONFIGS insertion order
    exp_order = {cfg["name"]: i for i, cfg in enumerate(EXPERIMENT_CONFIGS)}
    agg["_order"] = agg["experiment"].map(exp_order)
    agg = agg.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    agg.to_csv(os.path.join(RESULTS_DIR, "master_results.csv"), index=False)

    print("\n" + "="*70)
    print("MASTER RESULTS")
    print("="*70)
    print(agg.to_string(index=False))

    # ── LaTeX table ────────────────────────────────────────────────────────
    table_dict = {
        row["experiment"]: {
            "Med Err": row["median_err_mean"],
            "±": row["median_err_std"],
            "Overlap@50": row["marker_overlap_50_mean"],
            "±.1": row["marker_overlap_50_std"],
        }
        for _, row in agg.iterrows()
    }
    latex = LaTeXExporter.results_to_table(
        table_dict,
        "Ablation study: interpretability methods for spatial reconstruction",
        "tab:t3_ablation",
    )
    LaTeXExporter.save_table(latex, os.path.join(RESULTS_DIR, "master_results_table.tex"))

    print(f"\nSaved: {RESULTS_DIR}/master_results.csv")
    print(f"Saved: {RESULTS_DIR}/master_results_table.tex")
    print(f"Saved: {RESULTS_DIR}/all_runs.csv  (one row per seed)")


if __name__ == "__main__":
    main()
