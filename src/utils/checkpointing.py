from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Optional

import torch


class CheckpointManager:
    @staticmethod
    def save(model, optimizer, scheduler, epoch: int, metrics: dict, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "metrics": metrics,
            },
            path,
        )

    @staticmethod
    def load(path: str, model, optimizer, scheduler=None) -> tuple[int, dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        return ckpt["epoch"], ckpt.get("metrics", {})

    @staticmethod
    def get_latest(checkpoint_dir: str) -> Optional[str]:
        pattern = os.path.join(checkpoint_dir, "epoch_*.pt")
        files = glob.glob(pattern)
        if not files:
            return None
        return max(files, key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0]))

    @staticmethod
    def auto_resume(checkpoint_dir: str, model, optimizer, scheduler=None) -> int:
        latest = CheckpointManager.get_latest(checkpoint_dir)
        if latest is None:
            print("Starting fresh training.")
            return 0
        epoch, _ = CheckpointManager.load(latest, model, optimizer, scheduler)
        print(f"Resuming from epoch {epoch}")
        return epoch
