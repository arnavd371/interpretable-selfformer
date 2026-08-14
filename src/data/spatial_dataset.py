from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.data.preprocessing import SpatialPreprocessor


class VisiumDataset(Dataset):
    def __init__(self, adata, split: str = "train", seed: int = 42):
        self._gene_names = list(adata.var_names)
        self._n_genes = len(self._gene_names)

        raw_coords = adata.obsm["spatial"].copy().astype(np.float32)
        norm_coords, coord_min, coord_max = SpatialPreprocessor.normalize_spatial_coords(raw_coords)

        # Extract expression matrix
        import scipy.sparse
        if scipy.sparse.issparse(adata.X):
            X = adata.X.toarray().astype(np.float32)
        else:
            X = np.array(adata.X, dtype=np.float32)

        # Spatial train/val/test split using 3x3 grid
        coord_max_val = raw_coords.max(axis=0)
        coord_min_val = raw_coords.min(axis=0)
        grid_x = np.floor((raw_coords[:, 0] - coord_min_val[0]) / (coord_max_val[0] - coord_min_val[0] + 1e-8) * 3).astype(int).clip(0, 2)
        grid_y = np.floor((raw_coords[:, 1] - coord_min_val[1]) / (coord_max_val[1] - coord_min_val[1] + 1e-8) * 3).astype(int).clip(0, 2)
        block_id = grid_x * 3 + grid_y  # 0-8, 9 blocks

        rng = np.random.RandomState(seed)
        block_ids = np.arange(9)
        rng.shuffle(block_ids)
        train_blocks = set(block_ids[:6])
        val_blocks = set(block_ids[6:7])
        test_blocks = set(block_ids[7:])

        split_map = {"train": train_blocks, "val": val_blocks, "test": test_blocks}
        chosen_blocks = split_map[split]
        mask = np.array([b in chosen_blocks for b in block_id])

        self.expression = X[mask]
        self.spatial_coords = norm_coords[mask]
        self.raw_coords = raw_coords[mask]
        self.cell_ids = list(adata.obs_names[mask])

    @classmethod
    def from_squidpy(cls, split: str = "train", seed: int = 42, n_top_genes: int = 3000) -> "VisiumDataset":
        import squidpy as sq
        adata = sq.datasets.visium_hne_adata()
        preprocessor = SpatialPreprocessor()
        adata = preprocessor.preprocess(adata, n_top_genes=n_top_genes)
        return cls(adata, split=split, seed=seed)

    @classmethod
    def from_file(cls, h5ad_path: str, split: str = "train", seed: int = 42, n_top_genes: int = 3000) -> "VisiumDataset":
        import anndata as ad
        adata = ad.read_h5ad(h5ad_path)
        preprocessor = SpatialPreprocessor()
        adata = preprocessor.preprocess(adata, n_top_genes=n_top_genes)
        return cls(adata, split=split, seed=seed)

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

    @classmethod
    def from_config(cls, cfg, split: str = "train") -> "VisiumDataset":
        if cfg.data.name == "squidpy_builtin":
            return cls.from_squidpy(split=split, seed=cfg.training.seed, n_top_genes=cfg.data.n_top_genes)
        else:
            return cls.from_file(cfg.data.h5ad_path, split=split, seed=cfg.training.seed, n_top_genes=cfg.data.n_top_genes)


class SpatialDataModule:
    def __init__(self, train_ds: VisiumDataset, val_ds: VisiumDataset, test_ds: VisiumDataset, batch_size: int = 32):
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.batch_size = batch_size

    def get_dataloaders(self) -> tuple[DataLoader, DataLoader, DataLoader]:
        kwargs = dict(num_workers=0, pin_memory=False)
        train_loader = DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, **kwargs)
        val_loader = DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, **kwargs)
        test_loader = DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, **kwargs)
        return train_loader, val_loader, test_loader

    @classmethod
    def from_config(cls, cfg) -> "SpatialDataModule":
        print("Loading squidpy dataset (may download ~150MB on first run)...")
        train_ds = VisiumDataset.from_config(cfg, split="train")
        val_ds = VisiumDataset.from_config(cfg, split="val")
        test_ds = VisiumDataset.from_config(cfg, split="test")
        return cls(train_ds, val_ds, test_ds, batch_size=cfg.data.batch_size)
