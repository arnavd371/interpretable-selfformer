"""
run_generalization.py

Generalization experiment: train InterpretableSELFFormer on mouse-cerebellum
Slide-seqV2 data (squidpy.datasets.slideseqv2) and evaluate marker recovery.

The 3x3 spatial grid split is copied directly from VisiumDataset in
src/data/spatial_dataset.py.  CombinedImportanceAnalyzer and MarkerOverlapValidator
are used exactly as in run_experiments.py.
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
from torch.utils.data import Dataset, DataLoader

import scipy.sparse

from src.data.marker_database import SpatialMarkerDatabase
from src.data.preprocessing import SpatialPreprocessor
from src.models.self_former import InterpretableSELFFormer
from src.utils.checkpointing import CheckpointManager
from src.validation.marker_overlap import MarkerOverlapValidator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_ROOT = os.path.join(BASE_DIR, "experiments", "checkpoints_slideseq")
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
N_TOP_GENES = 2000
LAMBDA_SPARSITY = 0.05
DATA_SPLIT_SEED = 42
SEEDS = [42, 123, 456]


class SlideseqDataset(Dataset):
    """Slide-seqV2 dataset using the same 3x3 spatial grid split as VisiumDataset."""

    def __init__(self, adata, split: str = "train", seed: int = 42):
        self._gene_names = list(adata.var_names)
        self._n_genes = len(self._gene_names)

        raw_coords = adata.obsm["spatial"].copy().astype(np.float32)
        norm_coords, _, _ = SpatialPreprocessor.normalize_spatial_coords(raw_coords)

        if scipy.sparse.issparse(adata.X):
            X = adata.X.toarray().astype(np.float32)
        else:
            X = np.array(adata.X, dtype=np.float32)

        # 3x3 grid split — exact copy of VisiumDataset logic
        coord_max_val = raw_coords.max(axis=0)
        coord_min_val = raw_coords.min(axis=0)
        grid_x = np.floor(
            (raw_coords[:, 0] - coord_min_val[0]) / (coord_max_val[0] - coord_min_val[0] + 1e-8) * 3
        ).astype(int).clip(0, 2)
        grid_y = np.floor(
            (raw_coords[:, 1] - coord_min_val[1]) / (coord_max_val[1] - coord_min_val[1] + 1e-8) * 3
        ).astype(int).clip(0, 2)
        block_id = grid_x * 3 + grid_y

        rng = np.random.RandomState(seed)
        block_ids = np.arange(9)
        rng.shuffle(block_ids)
        train_blocks = set(block_ids[:6])
        val_blocks = set(block_ids[6:7])
        test_blocks = set(block_ids[7:])

        split_map = {"train": train_blocks, "val": val_blocks, "test": test_blocks}
        mask = np.array([b in split_map[split] for b in block_id])

        self.expression = X[mask]
        self.spatial_coords = norm_coords[mask]
        self.raw_coords = raw_coords[mask]
        self.cell_ids = list(adata.obs_names[mask])

    def __len__(self) -> int:
        return len(self.expression)

    def __getitem__(self, idx: int) -> dict:
        return {
            "expression": torch.tensor(self.expression[idx], dtype=torch.float32),
            "spatial_coords": torch.tensor(self.spatial_coords[idx], dtype=torch.float32),
            "raw_coords": torch.tensor(self.raw_coords[idx], dtype=torch.float32),
            "cell_id": self.cell_ids[idx],
        }

    @property
    def gene_names(self) -> list[str]:
        return self._gene_names

    @property
    def n_genes(self) -> int:
        return self._n_genes


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        torch.mps.manual_seed(seed)
    except AttributeError:
        pass


def train_epoch(model, loader, optimizer, criterion, device, lambda_sparsity) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        x = batch["expression"].to(device)
        y = batch["spatial_coords"].to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if hasattr(model, "gene_filter"):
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


def extract_importance(model, test_ds, gene_names, device, n_samples=200):
    model.eval()
    n = min(n_samples, len(test_ds))
    x = torch.stack([test_ds[i]["expression"] for i in range(n)]).to(device)

    from src.interpretability.combined import CombinedImportanceAnalyzer
    ana = CombinedImportanceAnalyzer()
    res = ana.compute_all(model, x, gene_names, n_ig_samples=100, n_attn_samples=n)
    return ana.compute_combined_original(res["filter_df"], res["attn_df"], res["ig_df"])


def main():
    os.makedirs(CKPT_ROOT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    print("\nLoading Slide-seqV2 dataset...")
    import squidpy as sq
    adata_raw = sq.datasets.slideseqv2()
    print(f"  Raw shape: {adata_raw.shape}")

    preprocessor = SpatialPreprocessor()
    adata = preprocessor.preprocess(
        adata_raw,
        min_counts=50,
        min_cells=3,
        n_top_genes=N_TOP_GENES,
    )
    n_genes = adata.n_vars
    print(f"  After preprocessing: {adata.n_obs} cells, {n_genes} HVGs")

    print(f"\nBuilding train/val/test splits (3x3 grid, seed={DATA_SPLIT_SEED})...")
    train_ds = SlideseqDataset(adata, split="train", seed=DATA_SPLIT_SEED)
    val_ds = SlideseqDataset(adata, split="val", seed=DATA_SPLIT_SEED)
    test_ds = SlideseqDataset(adata, split="test", seed=DATA_SPLIT_SEED)
    gene_names = train_ds.gene_names
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    marker_db = SpatialMarkerDatabase()
    validator = MarkerOverlapValidator(marker_db, tissue_type="mouse_brain")

    kw = dict(num_workers=0, pin_memory=False)

    all_runs: list[dict] = []

    for seed in SEEDS:
        print(f"\n{'='*60}\nSlide-seqV2 seed={seed}\n{'='*60}")
        set_seed(seed)

        ckpt_dir = os.path.join(CKPT_ROOT, f"seed{seed}")
        os.makedirs(ckpt_dir, exist_ok=True)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **kw)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **kw)

        model = InterpretableSELFFormer(
            n_genes=n_genes,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            n_layers=N_LAYERS,
            dropout=DROPOUT,
        ).to(device)

        total_params, _ = model.get_n_parameters()
        print(f"  model params: {total_params:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        criterion = nn.MSELoss()

        best_err = float("inf")
        patience_count = 0
        t0 = time.time()

        for epoch in range(EPOCHS):
            train_epoch(model, train_loader, optimizer, criterion, device, LAMBDA_SPARSITY)
            _, med_err = val_epoch(model, val_loader, criterion, device)
            scheduler.step()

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
                    print(f"  early stop at epoch {epoch+1}")
                    break

            if (epoch + 1) % 10 == 0:
                print(f"  ep {epoch+1:3d}: med_err={med_err:.4f}")

            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

        # Test evaluation
        best_path = os.path.join(ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            CheckpointManager.load(best_path, model, optimizer, scheduler)

        _, test_err = val_epoch(model, test_loader, criterion, device)
        print(f"  TEST median_err={test_err:.4f}  ({(time.time()-t0)/60:.1f} min)")

        # Importance extraction + marker overlap (cerebellum region)
        importance_df = extract_importance(model, test_ds, gene_names, device)
        top50 = importance_df.head(50)["gene"].tolist()
        n_total = len(gene_names)
        overlap_cerebellum, overlap_count = validator.compute_overlap(top50, "cerebellum", n_total)
        print(f"  cerebellum marker_overlap@50={overlap_cerebellum:.4f} ({overlap_count} genes)")

        run_result = {
            "experiment": "generalization_slideseq",
            "seed": seed,
            "test_median_err": float(test_err),
            "best_val_err": float(best_err),
            "marker_overlap_50_cerebellum": float(overlap_cerebellum),
            "n_genes": n_genes,
            "n_train": len(train_ds),
            "n_test": len(test_ds),
        }
        all_runs.append(run_result)

        with open(os.path.join(ckpt_dir, "results.json"), "w") as f:
            json.dump(run_result, f, indent=2)

        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    # Aggregate
    test_errs = [r["test_median_err"] for r in all_runs]
    overlaps = [r["marker_overlap_50_cerebellum"] for r in all_runs]

    summary = {
        "dataset": "slideseqv2",
        "n_genes": n_genes,
        "seeds": SEEDS,
        "seed_results": all_runs,
        "test_median_err_mean": float(np.mean(test_errs)),
        "test_median_err_std": float(np.std(test_errs)),
        "cerebellum_overlap_50_mean": float(np.mean(overlaps)),
        "cerebellum_overlap_50_std": float(np.std(overlaps)),
    }

    out_path = os.path.join(RESULTS_DIR, "generalization_slideseq.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_path}")

    print("\n" + "=" * 60)
    print("GENERALIZATION RESULTS (Slide-seqV2, mouse cerebellum)")
    print("=" * 60)
    print(f"Test med loc error: {np.mean(test_errs):.4f} ± {np.std(test_errs):.4f}")
    print(f"Cerebellum overlap@50: {np.mean(overlaps):.4f} ± {np.std(overlaps):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
