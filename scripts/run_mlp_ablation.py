"""
run_mlp_ablation.py

Ablation: plain MLP vs BlackBoxSELFFormer vs InterpretableSELFFormer (combined).
Goal: determine whether transformer attention blocks add anything over a plain MLP
with a comparable parameter budget.

The MLP is sized to match InterpretableSELFFormer (~992k params) for n_genes=3000.
Architecture: Linear(n_genes,256)→LN→GELU→Linear(256,512)→LN→GELU→
              Linear(512,128)→LN→GELU→Linear(128,64)→GELU→Linear(64,32)→GELU→Linear(32,2)
This yields ~978k params, within 2% of InterpretableSELFFormer's ~992k.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.spatial_dataset import VisiumDataset
from src.models.self_former import BlackBoxSELFFormer, InterpretableSELFFormer
from src.utils.checkpointing import CheckpointManager

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_ROOT = os.path.join(BASE_DIR, "experiments", "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")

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
DATA_SPLIT_SEED = 42
SEEDS = [42, 123, 456]


class PlainMLP(nn.Module):
    """Plain MLP sized to match InterpretableSELFFormer parameter budget (~992k)."""

    def __init__(self, n_genes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_genes, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_n_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        torch.mps.manual_seed(seed)
    except AttributeError:
        pass


def train_epoch(model, loader, optimizer, criterion, device,
                lambda_sparsity=0.0, interpretable=False) -> float:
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


def val_epoch(model, loader, criterion, device) -> tuple[float, float]:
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
    return total / max(1, len(loader)), float(np.median(errs))


def train_one(model_name: str, model: nn.Module, seed: int,
              train_ds, val_ds, test_ds, device) -> dict:
    ckpt_dir = os.path.join(CKPT_ROOT, f"mlp_ablation_{model_name}_seed{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)

    kw = dict(num_workers=0, pin_memory=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)

    interpretable = isinstance(model, InterpretableSELFFormer)
    lambda_sparsity = 0.0
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    best_err = float("inf")
    patience_count = 0

    for epoch in range(EPOCHS):
        train_epoch(model, train_loader, optimizer, criterion, device,
                    lambda_sparsity, interpretable)
        val_loss, med_err = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        if med_err < best_err:
            best_err = med_err
            patience_count = 0
            CheckpointManager.save(model, optimizer, scheduler, epoch + 1,
                                   {"median_err": med_err},
                                   os.path.join(ckpt_dir, "best.pt"))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"    early stop at epoch {epoch+1}")
                break

        if (epoch + 1) % 10 == 0:
            print(f"    ep {epoch+1:3d}: val_loss={val_loss:.4f} med_err={med_err:.4f}")

    # Test evaluation
    best_path = os.path.join(ckpt_dir, "best.pt")
    if os.path.exists(best_path):
        CheckpointManager.load(best_path, model, optimizer, scheduler)
    _, test_err = val_epoch(model, test_loader, criterion, device)
    print(f"    TEST median_err={test_err:.4f}")

    return {"model": model_name, "seed": seed, "test_median_err": float(test_err), "best_val_err": float(best_err)}


def main():
    os.makedirs(CKPT_ROOT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    print(f"\nLoading dataset (split seed={DATA_SPLIT_SEED})...")
    train_ds = VisiumDataset.from_squidpy(split="train", seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    val_ds = VisiumDataset.from_squidpy(split="val", seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    test_ds = VisiumDataset.from_squidpy(split="test", seed=DATA_SPLIT_SEED, n_top_genes=N_TOP_GENES)
    n_genes = train_ds.n_genes
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, genes={n_genes}")

    # Verify parameter counts
    ref_model = InterpretableSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT)
    mlp_ref = PlainMLP(n_genes)
    bb_ref = BlackBoxSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT)

    interp_params, _ = ref_model.get_n_parameters()
    mlp_params, _ = mlp_ref.get_n_parameters()
    bb_params, _ = bb_ref.get_n_parameters()

    print(f"\nParameter counts:")
    print(f"  InterpretableSELFFormer : {interp_params:>10,}")
    print(f"  BlackBoxSELFFormer      : {bb_params:>10,}")
    print(f"  PlainMLP                : {mlp_params:>10,}")
    pct_diff = abs(mlp_params - interp_params) / interp_params * 100
    print(f"  MLP vs Interp diff: {pct_diff:.1f}%  ({'within' if pct_diff <= 10 else 'OUTSIDE'} 10% budget)")

    del ref_model, mlp_ref, bb_ref

    all_runs: list[dict] = []

    for model_name in ["plain_mlp", "blackbox", "interpretable"]:
        print(f"\n{'='*60}\nModel: {model_name}\n{'='*60}")
        for seed in SEEDS:
            print(f"\n--- seed={seed} ---")
            set_seed(seed)
            if model_name == "plain_mlp":
                model = PlainMLP(n_genes, DROPOUT).to(device)
            elif model_name == "blackbox":
                model = BlackBoxSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(device)
            else:
                model = InterpretableSELFFormer(n_genes, D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(device)

            t0 = time.time()
            result = train_one(model_name, model, seed, train_ds, val_ds, test_ds, device)
            print(f"  done in {(time.time()-t0)/60:.1f} min")
            all_runs.append(result)

            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

    # Aggregate
    import pandas as pd
    df = pd.DataFrame(all_runs)
    agg = (
        df.groupby("model")
        .agg(
            median_err_mean=("test_median_err", "mean"),
            median_err_std=("test_median_err", "std"),
        )
        .reset_index()
    )

    output = {
        "param_counts": {
            "InterpretableSELFFormer": interp_params,
            "BlackBoxSELFFormer": bb_params,
            "PlainMLP": mlp_params,
            "mlp_vs_interp_pct_diff": float(pct_diff),
        },
        "individual_runs": all_runs,
        "aggregated": agg.to_dict(orient="records"),
    }

    out_path = os.path.join(RESULTS_DIR, "mlp_ablation.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")

    print("\n" + "=" * 60)
    print("MLP ABLATION RESULTS (mean ± std over seeds 42/123/456)")
    print("=" * 60)
    order = {"plain_mlp": 0, "blackbox": 1, "interpretable": 2}
    agg["_order"] = agg["model"].map(order)
    agg = agg.sort_values("_order").drop(columns="_order")
    label_map = {"plain_mlp": "PlainMLP", "blackbox": "BlackBoxSELFFormer", "interpretable": "InterpretableSELFFormer"}
    print(f"{'Model':<26} {'Med Err Mean':>14} {'± Std':>8}")
    print("-" * 50)
    for _, row in agg.iterrows():
        label = label_map.get(row["model"], row["model"])
        print(f"{label:<26} {row['median_err_mean']:>14.4f} {row['median_err_std']:>8.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
