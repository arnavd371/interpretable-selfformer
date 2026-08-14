from __future__ import annotations

import numpy as np


class SpatialPreprocessor:
    @staticmethod
    def preprocess(adata, min_counts: int = 100, min_cells: int = 3, n_top_genes: int = 3000):
        import scanpy as sc
        sc.pp.filter_cells(adata, min_counts=min_counts)
        sc.pp.filter_genes(adata, min_cells=min_cells)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
        adata = adata[:, adata.var["highly_variable"]].copy()
        sc.pp.scale(adata, max_value=10)
        return adata

    @staticmethod
    def normalize_spatial_coords(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        min_vals = coords.min(axis=0)
        max_vals = coords.max(axis=0)
        span = max_vals - min_vals
        span[span == 0] = 1.0
        normalized = (coords - min_vals) / span
        return normalized, min_vals, max_vals
