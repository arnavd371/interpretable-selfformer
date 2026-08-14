from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from src.data.marker_database import SpatialMarkerDatabase


class MarkerOverlapValidator:
    def __init__(self, marker_db: SpatialMarkerDatabase, tissue_type: str = "mouse_brain"):
        self.marker_db = marker_db
        self.tissue_type = tissue_type

    def compute_overlap(
        self, top_genes: list[str], region: str, n_total: int
    ) -> tuple[float, int]:
        markers = self.marker_db.get_markers(self.tissue_type, region)
        overlap_count = len({g.lower() for g in top_genes} & {m.lower() for m in markers})
        overlap_score = overlap_count / max(1, len(markers))
        return overlap_score, overlap_count

    def hypergeometric_test(self, top_genes: list[str], region: str, n_total: int) -> float:
        markers = self.marker_db.get_markers(self.tissue_type, region)
        k = len({g.lower() for g in top_genes} & {m.lower() for m in markers})
        M = n_total
        n = len(markers)
        N = len(top_genes)
        if k == 0:
            return 1.0
        pval = hypergeom.sf(k - 1, M, n, N)
        return float(pval)

    def full_validation(
        self, importance_df: pd.DataFrame, k_values: list[int] | None = None
    ) -> dict:
        if k_values is None:
            k_values = [10, 20, 50, 100]
        n_total = len(importance_df)
        regions = list(self.marker_db.MOUSE_BRAIN_VISIUM_MARKERS.keys())
        results = {}
        for k in k_values:
            top_k = importance_df.head(k)["gene"].tolist()
            results[k] = {}
            for region in regions:
                score, count = self.compute_overlap(top_k, region, n_total)
                pval = self.hypergeometric_test(top_k, region, n_total)
                results[k][region] = {"overlap_score": score, "overlap_count": count, "pvalue": pval}
        return results

    def compare_baselines(
        self,
        importance_df: pd.DataFrame,
        baseline_dfs: dict[str, pd.DataFrame],
        region: str,
        k: int,
    ) -> pd.DataFrame:
        n_total = len(importance_df)
        rows = []
        our_genes = importance_df.head(k)["gene"].tolist()
        our_score, our_count = self.compute_overlap(our_genes, region, n_total)
        rows.append({"method": "ours", "overlap_score": our_score, "overlap_count": our_count})
        for name, df in baseline_dfs.items():
            genes = df.head(k)["gene"].tolist()
            score, count = self.compute_overlap(genes, region, n_total)
            rows.append({"method": name, "overlap_score": score, "overlap_count": count})
        return pd.DataFrame(rows)

    def plot_enrichment_curve(
        self,
        importance_df: pd.DataFrame,
        region: str,
        n_total: int,
        save_path: str | None = None,
    ):
        markers = self.marker_db.get_markers(self.tissue_type, region)
        k_vals = list(range(1, min(201, len(importance_df) + 1)))
        overlaps = []
        for k in k_vals:
            genes = importance_df.head(k)["gene"].tolist()
            score = len({g.lower() for g in genes} & {m.lower() for m in markers}) / max(1, len(markers))
            overlaps.append(score)
        expected = [k * len(markers) / max(1, n_total * len(markers)) for k in k_vals]

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(k_vals, overlaps, "b-", label="Our method", linewidth=2)
        ax.plot(k_vals, expected, "r--", label="Expected by chance", linewidth=1.5)
        ax.set_xlabel("k (number of top genes)")
        ax.set_ylabel("Marker overlap fraction")
        ax.set_title(f"Enrichment Curve — {region}")
        ax.legend()
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
