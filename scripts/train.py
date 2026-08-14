from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.spatial_dataset import SpatialDataModule
from src.models.self_former import InterpretableSELFFormer, BlackBoxSELFFormer
from src.utils.checkpointing import CheckpointManager


def loc_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    errors = torch.norm(pred - target, dim=1)
    return float(errors.median().item())


def train_epoch(model, loader, optimizer, criterion, device, lambda_sparsity=0.01, interpretable=True):
    model.train()
    total_loss = 0.0
    for batch in loader:
        x = batch["expression"].to(device)
        y = batch["spatial_coords"].to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        if interpretable and hasattr(model, "gene_filter"):
            loss = loss + lambda_sparsity * model.gene_filter.sparsity_loss()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["expression"].to(device)
            y = batch["spatial_coords"].to(device)
            pred = model(x)
            loss = criterion(pred, y)
            total_loss += loss.item()
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    median_err = loc_error(all_preds, all_targets)
    errors = torch.norm(all_preds - all_targets, dim=1).numpy()
    p90_err = float(np.percentile(errors, 90))
    return total_loss / max(1, len(loader)), median_err, p90_err


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    wandb.init(
        project=cfg.training.wandb_project,
        entity=cfg.training.wandb_entity,
        config=OmegaConf.to_container(cfg, resolve=True),
        reinit=True,
    )

    dm = SpatialDataModule.from_config(cfg)
    train_loader, val_loader, test_loader = dm.get_dataloaders()
    n_genes = dm.train_ds.n_genes
    print(f"Dataset loaded: {len(dm.train_ds)} train, {len(dm.val_ds)} val, {len(dm.test_ds)} test")
    print(f"Number of genes: {n_genes}")

    interpretable = getattr(cfg.model, "interpretable", True)
    if interpretable:
        model = InterpretableSELFFormer(
            n_genes=n_genes,
            d_model=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            n_layers=cfg.model.n_layers,
            dropout=cfg.model.dropout,
            sparsity_target=cfg.model.sparsity_target,
        ).to(device)
    else:
        model = BlackBoxSELFFormer(
            n_genes=n_genes,
            d_model=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            n_layers=cfg.model.n_layers,
            dropout=cfg.model.dropout,
        ).to(device)

    total, trainable = model.get_n_parameters()
    print(f"Parameters: total={total:,}, trainable={trainable:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
    criterion = torch.nn.MSELoss()

    os.makedirs(cfg.training.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.training.results_dir, exist_ok=True)
    os.makedirs(cfg.training.figures_dir, exist_ok=True)

    start_epoch = CheckpointManager.auto_resume(cfg.training.checkpoint_dir, model, optimizer, scheduler)

    best_err = float("inf")
    patience_count = 0
    train_losses, val_losses, val_errors = [], [], []

    for epoch in range(start_epoch, cfg.training.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                  cfg.training.lambda_sparsity, interpretable)
        val_loss, median_err, p90_err = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_errors.append(median_err)

        sparsity = 0.0
        if interpretable and hasattr(model, "gene_filter"):
            sparsity = float((model.gene_filter.get_importance() < 0.1).float().mean().item())

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1}/{cfg.training.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | median_err={median_err:.4f} | p90_err={p90_err:.4f} | sparsity={sparsity:.3f}")
        wandb.log({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                   "median_loc_error": median_err, "p90_loc_error": p90_err, "sparsity": sparsity, "lr": lr})

        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(cfg.training.checkpoint_dir, f"epoch_{epoch+1:03d}.pt")
            CheckpointManager.save(model, optimizer, scheduler, epoch + 1, {"median_err": median_err}, ckpt_path)

        if median_err < best_err:
            best_err = median_err
            patience_count = 0
            CheckpointManager.save(model, optimizer, scheduler, epoch + 1, {"median_err": median_err},
                                   os.path.join(cfg.training.checkpoint_dir, "best.pt"))
        else:
            patience_count += 1
            if patience_count >= cfg.training.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    best_path = os.path.join(cfg.training.checkpoint_dir, "best.pt")
    if os.path.exists(best_path):
        CheckpointManager.load(best_path, model, optimizer, scheduler)
    test_loss, test_err, test_p90 = validate_epoch(model, test_loader, criterion, device)
    print(f"\nTest median_loc_error: {test_err:.4f}, p90: {test_p90:.4f}")

    results = {"test_median_err": test_err, "test_p90_err": test_p90, "best_val_err": best_err,
               "train_losses": train_losses, "val_losses": val_losses, "val_errors": val_errors}
    with open(os.path.join(cfg.training.results_dir, "train_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    wandb.finish()


if __name__ == "__main__":
    main()
