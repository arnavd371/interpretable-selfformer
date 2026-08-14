from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data.marker_database import SpatialMarkerDatabase


class BaselineValidator:
    def random_genes(
        self,
        gene_names: list[str],
        k: int,
        n_trials: int,
        tissue_type: str,
        marker_db: SpatialMarkerDatabase,
    ) -> dict:
        markers = set(marker_db.get_all_markers(tissue_type))
        rng = np.random.RandomState(42)
        overlaps = []
        for _ in range(n_trials):
            selected = set(rng.choice(gene_names, size=min(k, len(gene_names)), replace=False))
            overlaps.append(len(selected & markers) / max(1, len(markers)))
        return {"mean": float(np.mean(overlaps)), "std": float(np.std(overlaps))}

    def top_expressed(
        self, adata, k: int, tissue_type: str, marker_db: SpatialMarkerDatabase
    ) -> dict:
        import scipy.sparse
        if scipy.sparse.issparse(adata.X):
            X = adata.X.toarray()
        else:
            X = np.array(adata.X)
        mean_expr = X.mean(axis=0)
        top_idx = np.argsort(mean_expr)[::-1][:k]
        top_genes = [adata.var_names[i] for i in top_idx]
        markers = set(marker_db.get_all_markers(tissue_type))
        overlap = len(set(top_genes) & markers) / max(1, len(markers))
        return {"overlap": float(overlap), "top_genes": top_genes}

    def top_variable(
        self, adata, k: int, tissue_type: str, marker_db: SpatialMarkerDatabase
    ) -> dict:
        if "highly_variable" in adata.var.columns:
            hvg = adata.var[adata.var["highly_variable"]].index.tolist()
        else:
            import scipy.sparse
            if scipy.sparse.issparse(adata.X):
                X = adata.X.toarray()
            else:
                X = np.array(adata.X)
            var_expr = X.var(axis=0)
            top_idx = np.argsort(var_expr)[::-1][:k]
            hvg = [adata.var_names[i] for i in top_idx]
        top_genes = hvg[:k]
        markers = set(marker_db.get_all_markers(tissue_type))
        overlap = len(set(top_genes) & markers) / max(1, len(markers))
        return {"overlap": float(overlap), "top_genes": top_genes}

    def pca_loadings(
        self, adata, k: int, tissue_type: str, marker_db: SpatialMarkerDatabase
    ) -> dict:
        import scipy.sparse
        if scipy.sparse.issparse(adata.X):
            X = adata.X.toarray()
        else:
            X = np.array(adata.X)
        n_components = min(5, X.shape[0], X.shape[1])
        pca = PCA(n_components=n_components)
        pca.fit(X)
        loadings = np.abs(pca.components_[0])
        top_idx = np.argsort(loadings)[::-1][:k]
        top_genes = [adata.var_names[i] for i in top_idx]
        markers = set(marker_db.get_all_markers(tissue_type))
        overlap = len(set(top_genes) & markers) / max(1, len(markers))
        return {"overlap": float(overlap), "top_genes": top_genes}

    def compute_all(
        self,
        adata,
        gene_names: list[str],
        k_values: list[int],
        tissue_type: str,
        marker_db: SpatialMarkerDatabase,
    ) -> pd.DataFrame:
        rows = []
        for k in k_values:
            rand = self.random_genes(gene_names, k, 100, tissue_type, marker_db)
            top_exp = self.top_expressed(adata, k, tissue_type, marker_db)
            top_var = self.top_variable(adata, k, tissue_type, marker_db)
            pca_res = self.pca_loadings(adata, k, tissue_type, marker_db)
            rows.append({
                "k": k,
                "random_mean": rand["mean"],
                "random_std": rand["std"],
                "top_expressed": top_exp["overlap"],
                "top_variable": top_var["overlap"],
                "pca_loadings": pca_res["overlap"],
            })
        return pd.DataFrame(rows)
