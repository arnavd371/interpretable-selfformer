from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import torch.nn as nn


class LearnableGeneFilter(nn.Module):
    def __init__(self, n_genes: int, sparsity_target: float = 0.3, temperature: float = 2.0):
        super().__init__()
        self.n_genes = n_genes
        self.sparsity_target = sparsity_target
        self.temperature = temperature
        self.gene_scores = nn.Parameter(torch.randn(n_genes) * 0.01)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.sigmoid(self.gene_scores / self.temperature)
        return x * weights.unsqueeze(0), weights

    def get_importance(self) -> torch.Tensor:
        return torch.sigmoid(self.gene_scores).detach().cpu()

    def sparsity_loss(self) -> torch.Tensor:
        return self.gene_scores.sigmoid().mean()

    def get_sparsity(self) -> float:
        with torch.no_grad():
            scores = torch.sigmoid(self.gene_scores / self.temperature)
            return (scores < 0.1).float().mean().item()

    def top_k(self, gene_names: list[str], k: int) -> list[tuple[str, float]]:
        scores = self.get_importance().numpy()
        indexed = sorted(enumerate(scores), key=lambda x: -x[1])
        return [(gene_names[i], float(s)) for i, s in indexed[:k]]

    def visualize(self, gene_names: list[str], k: int = 20, save_path: str | None = None):
        top = self.top_k(gene_names, k)
        genes, scores = zip(*top)
        fig, ax = plt.subplots(figsize=(5, max(3, k * 0.3)))
        ax.barh(range(len(genes)), scores[::-1], color="steelblue")
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(list(reversed(genes)), fontsize=8)
        ax.set_xlabel("Filter Score")
        ax.set_title(f"Top {k} Genes by Filter Score")
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
