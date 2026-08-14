from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from src.interpretability.filter_importance import FilterImportanceExtractor
from src.interpretability.attention_rollout import AttentionRolloutExtractor
from src.interpretability.integrated_gradients import IntegratedGradientsExtractor
from src.data.marker_database import SpatialMarkerDatabase


class CombinedImportanceAnalyzer:
    def __init__(self):
        self.filter_extractor = FilterImportanceExtractor()
        self.attn_extractor = AttentionRolloutExtractor()
        self.ig_extractor = IntegratedGradientsExtractor()

    def compute_all(
        self,
        model: nn.Module,
        x_tensor: torch.Tensor,
        gene_names: list[str],
        n_ig_samples: int = 100,
        n_attn_samples: int = 200,
    ) -> dict:
        filter_df = self.filter_extractor.extract(model, gene_names)
        attn_df = self.attn_extractor.extract_batch(model, x_tensor, gene_names, n_samples=n_attn_samples)
        ig_df = self.ig_extractor.extract(model, x_tensor, gene_names, n_samples=n_ig_samples)
        return {"filter_df": filter_df, "attn_df": attn_df, "ig_df": ig_df}

    @staticmethod
    def normalize(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
        df = df.copy()
        mn, mx = df[score_col].min(), df[score_col].max()
        span = mx - mn
        df[score_col] = (df[score_col] - mn) / (span + 1e-8)
        return df

    def compute_combined_original(
        self,
        filter_df: pd.DataFrame,
        attn_df: pd.DataFrame,
        ig_df: pd.DataFrame,
        weights: tuple = (0.5, 0.5),
    ) -> pd.DataFrame:
        """Original combined method: filter + IG only (attention not meaningful for single-token architecture)."""
        f = self.normalize(filter_df[["gene", "filter_score"]], "filter_score")
        g = self.normalize(ig_df[["gene", "ig_score"]], "ig_score")

        merged = f.merge(g, on="gene", how="inner")
        merged["combined_score"] = (
            weights[0] * merged["filter_score"] +
            weights[1] * merged["ig_score"]
        )
        return merged.sort_values("combined_score", ascending=False).reset_index(drop=True)

    def compute_combined_gene_token(
        self,
        filter_df: pd.DataFrame,
        attn_df: pd.DataFrame,
        ig_df: pd.DataFrame,
        weights: tuple = (0.33, 0.33, 0.34),
    ) -> pd.DataFrame:
        """Gene-token combined method: all three methods contribute (attention is now meaningful)."""
        f = self.normalize(filter_df[["gene", "filter_score"]], "filter_score")
        a = self.normalize(attn_df[["gene", "attention_score"]], "attention_score")
        g = self.normalize(ig_df[["gene", "ig_score"]], "ig_score")

        merged = f.merge(a, on="gene", how="inner").merge(g, on="gene", how="inner")
        merged["combined_score"] = (
            weights[0] * merged["filter_score"] +
            weights[1] * merged["attention_score"] +
            weights[2] * merged["ig_score"]
        )
        return merged.sort_values("combined_score", ascending=False).reset_index(drop=True)

    def rank_correlation(
        self, filter_df: pd.DataFrame, attn_df: pd.DataFrame, ig_df: pd.DataFrame
    ) -> pd.DataFrame:
        f_scores = filter_df.set_index("gene")["filter_score"]
        a_scores = attn_df.set_index("gene")["attention_score"]
        g_scores = ig_df.set_index("gene")["ig_score"]

        common = list(set(f_scores.index) & set(a_scores.index) & set(g_scores.index))
        f_arr = f_scores[common].values
        a_arr = a_scores[common].values
        g_arr = g_scores[common].values

        corr_matrix = np.eye(3)
        corr_matrix[0, 1] = corr_matrix[1, 0] = spearmanr(f_arr, a_arr)[0]
        corr_matrix[0, 2] = corr_matrix[2, 0] = spearmanr(f_arr, g_arr)[0]
        corr_matrix[1, 2] = corr_matrix[2, 1] = spearmanr(a_arr, g_arr)[0]

        return pd.DataFrame(corr_matrix, index=["filter", "attention", "ig"], columns=["filter", "attention", "ig"])

    def top_k_consensus(
        self, filter_df: pd.DataFrame, attn_df: pd.DataFrame, ig_df: pd.DataFrame, k: int
    ) -> list[str]:
        top_f = set(filter_df.head(k)["gene"])
        top_a = set(attn_df.head(k)["gene"])
        top_g = set(ig_df.head(k)["gene"])
        return list(top_f & top_a & top_g)

    def plot_comparison(
        self,
        combined_df: pd.DataFrame,
        top_k: int = 20,
        save_path: str | None = None,
        tissue_type: str = "mouse_brain",
    ):
        marker_db = SpatialMarkerDatabase()
        known = set(marker_db.get_all_markers(tissue_type))

        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
        cols = ["filter_score", "attention_score", "ig_score", "combined_score"]
        titles = ["Filter", "Attention", "IG", "Combined"]

        for ax, col, title in zip(axes, cols, titles):
            top = combined_df.head(top_k)
            colors = ["coral" if g in known else "steelblue" for g in top["gene"]]
            ax.barh(range(len(top)), top[col].values[::-1], color=colors[::-1])
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels(top["gene"].values[::-1], fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Score")

        fig.suptitle(f"Top {top_k} Genes — Known Markers in coral", fontsize=10)
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
