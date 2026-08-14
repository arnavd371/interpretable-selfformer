from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "experiments", "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")


def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    print("Loading dataset...")
    from src.data.spatial_dataset import VisiumDataset
    from torch.utils.data import DataLoader
    test_ds = VisiumDataset.from_squidpy(split="test", n_top_genes=3000)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

    from src.models.self_former import InterpretableSELFFormer
    model = InterpretableSELFFormer(n_genes=test_ds.n_genes, d_model=128, n_heads=4, n_layers=3).to(device)
    optimizer = torch.optim.Adam(model.parameters())

    from src.utils.checkpointing import CheckpointManager
    best_ckpt = os.path.join(CHECKPOINT_DIR, "best.pt")
    if os.path.exists(best_ckpt):
        CheckpointManager.load(best_ckpt, model, optimizer)

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            x = batch["expression"].to(device)
            y = batch["spatial_coords"]
            pred = model(x).cpu()
            all_preds.append(pred)
            all_targets.append(y)

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    errors = torch.norm(preds - targets, dim=1).numpy()
    median_err = float(np.median(errors))
    p90_err = float(np.percentile(errors, 90))
    print(f"Test median localization error: {median_err:.4f}")
    print(f"Test p90 localization error: {p90_err:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {"median_loc_error": median_err, "p90_loc_error": p90_err}
    with open(os.path.join(RESULTS_DIR, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
