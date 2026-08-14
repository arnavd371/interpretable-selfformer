from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import pandas as pd
import torch.nn as nn

from src.models.gene_filter import LearnableGeneFilter


class FilterImportanceExtractor:
    def extract(self, model: nn.Module, gene_names: list[str]) -> pd.DataFrame:
        gene_filter = None
        for module in model.modules():
            if isinstance(module, LearnableGeneFilter):
                gene_filter = module
                break
        if gene_filter is None:
            raise ValueError("Model does not have a LearnableGeneFilter")
        scores = gene_filter.get_importance().numpy()
        df = pd.DataFrame({"gene": gene_names, "filter_score": scores})
        df["rank"] = df["filter_score"].rank(ascending=False).astype(int)
        return df.sort_values("filter_score", ascending=False).reset_index(drop=True)

    def extract_top_k(self, model: nn.Module, gene_names: list[str], k: int) -> list[tuple[str, float]]:
        df = self.extract(model, gene_names)
        return list(zip(df["gene"].head(k), df["filter_score"].head(k)))

    def plot(self, df: pd.DataFrame, top_k: int = 20, title: str = "Filter Importance", save_path: str | None = None):
        top = df.head(top_k)
        fig, ax = plt.subplots(figsize=(5, max(3, top_k * 0.3)))
        ax.barh(range(len(top)), top["filter_score"].values[::-1], color="steelblue")
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top["gene"].values[::-1], fontsize=8)
        ax.set_xlabel("Filter Score")
        ax.set_title(title)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
