from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu


class SpatialStatsValidator:
    def compute_morans_i(self, gene_expr: np.ndarray, spatial_coords: np.ndarray) -> float:
        distances = cdist(spatial_coords, spatial_coords, metric="euclidean")
        sigma = np.median(distances[distances > 0]) if (distances > 0).any() else 1.0
        W = np.exp(-distances ** 2 / (2 * sigma ** 2))
        np.fill_diagonal(W, 0)
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        W = W / row_sums
        x = gene_expr - gene_expr.mean()
        n = len(x)
        denom = W.sum() * (x @ x)
        if abs(denom) < 1e-12:
            return 0.0
        I = n * (x @ W @ x) / denom
        return float(I)

    def compute_for_top_k(
        self, top_genes: list[str], spatial_adata, k: int = 20
    ) -> dict[str, float]:
        import scipy.sparse
        results = {}
        coords = np.array(spatial_adata.obsm["spatial"])
        for gene in top_genes[:k]:
            if gene not in spatial_adata.var_names:
                continue
            idx = list(spatial_adata.var_names).index(gene)
            if scipy.sparse.issparse(spatial_adata.X):
                expr = np.array(spatial_adata.X[:, idx].todense()).flatten()
            else:
                expr = np.array(spatial_adata.X[:, idx]).flatten()
            if expr.std() < 1e-8:
                results[gene] = 0.0
            else:
                results[gene] = self.compute_morans_i(expr, coords)
        return results

    def compare_to_background(
        self,
        top_genes: list[str],
        all_genes: list[str],
        spatial_adata,
        n_background: int = 100,
    ) -> dict:
        import scipy.sparse
        coords = np.array(spatial_adata.obsm["spatial"])
        top_mi = []
        for gene in top_genes[:20]:
            if gene not in spatial_adata.var_names:
                continue
            idx = list(spatial_adata.var_names).index(gene)
            if scipy.sparse.issparse(spatial_adata.X):
                expr = np.array(spatial_adata.X[:, idx].todense()).flatten()
            else:
                expr = np.array(spatial_adata.X[:, idx]).flatten()
            if expr.std() > 1e-8:
                top_mi.append(self.compute_morans_i(expr, coords))

        rng = np.random.RandomState(42)
        bg_genes = rng.choice([g for g in all_genes if g in spatial_adata.var_names],
                               size=min(n_background, len(all_genes)), replace=False)
        bg_mi = []
        for gene in bg_genes:
            idx = list(spatial_adata.var_names).index(gene)
            if scipy.sparse.issparse(spatial_adata.X):
                expr = np.array(spatial_adata.X[:, idx].todense()).flatten()
            else:
                expr = np.array(spatial_adata.X[:, idx]).flatten()
            if expr.std() > 1e-8:
                bg_mi.append(self.compute_morans_i(expr, coords))

        if top_mi and bg_mi:
            stat, pval = mannwhitneyu(top_mi, bg_mi, alternative="greater")
            u_stat = float(stat)
        else:
            pval = 1.0
            u_stat = 0.0

        return {
            "top_mean": float(np.mean(top_mi)) if top_mi else 0.0,
            "background_mean": float(np.mean(bg_mi)) if bg_mi else 0.0,
            "u_stat": u_stat,
            "pvalue": float(pval),
            "significant": pval < 0.05,
        }

    def plot_spatial_expression(self, spatial_adata, gene: str, save_path: str | None = None):
        import scipy.sparse
        coords = np.array(spatial_adata.obsm["spatial"])
        if gene not in spatial_adata.var_names:
            return
        idx = list(spatial_adata.var_names).index(gene)
        if scipy.sparse.issparse(spatial_adata.X):
            expr = np.array(spatial_adata.X[:, idx].todense()).flatten()
        else:
            expr = np.array(spatial_adata.X[:, idx]).flatten()
        mi = self.compute_morans_i(expr, coords)

        fig, ax = plt.subplots(figsize=(5, 4))
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=expr, cmap="viridis", s=10)
        plt.colorbar(sc, ax=ax, label="Expression")
        ax.set_title(f"{gene} (Moran's I = {mi:.3f})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
