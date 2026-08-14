from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.attention import InterpretableAttentionBlock, AttentionRollout


class AttentionRolloutExtractor:
    def extract_single(
        self, model: nn.Module, x: torch.Tensor, gene_names: list[str]
    ) -> pd.DataFrame:
        model.eval()
        with torch.no_grad():
            _ = model(x.unsqueeze(0) if x.dim() == 1 else x)
        attn_weights = []
        for module in model.modules():
            if isinstance(module, InterpretableAttentionBlock) and module.last_attn_weights is not None:
                attn_weights.append(module.last_attn_weights)
        if not attn_weights:
            scores = np.ones(len(gene_names)) / len(gene_names)
        else:
            rollout = AttentionRollout.compute_rollout(attn_weights)
            scores_t = rollout.mean(dim=(0, 1)).cpu().numpy()
            # Rollout is over sequence positions (here 1 token), replicate for genes
            scores = np.ones(len(gene_names)) * float(scores_t.mean())
        df = pd.DataFrame({"gene": gene_names, "attention_score": scores})
        df["rank"] = df["attention_score"].rank(ascending=False).astype(int)
        return df.sort_values("attention_score", ascending=False).reset_index(drop=True)

    def extract_batch(
        self,
        model: nn.Module,
        x_batch: torch.Tensor,
        gene_names: list[str],
        agg: str = "mean",
        n_samples: int = 200,
    ) -> pd.DataFrame:
        if len(x_batch) > n_samples:
            idx = np.random.choice(len(x_batch), n_samples, replace=False)
            x_batch = x_batch[idx]
        model.eval()
        all_scores = []
        for i in range(len(x_batch)):
            x = x_batch[i:i+1]
            with torch.no_grad():
                _ = model(x)
            attn_weights = []
            for module in model.modules():
                if isinstance(module, InterpretableAttentionBlock) and module.last_attn_weights is not None:
                    attn_weights.append(module.last_attn_weights)
            if attn_weights:
                rollout = AttentionRollout.compute_rollout(attn_weights)
                s = rollout.mean(dim=(0, 1)).cpu().numpy()
                all_scores.append(np.ones(len(gene_names)) * float(s.mean()))
            else:
                all_scores.append(np.ones(len(gene_names)) / len(gene_names))

        arr = np.stack(all_scores, axis=0)
        if agg == "mean":
            scores = arr.mean(axis=0)
        else:
            scores = np.median(arr, axis=0)

        df = pd.DataFrame({"gene": gene_names, "attention_score": scores})
        df["rank"] = df["attention_score"].rank(ascending=False).astype(int)
        return df.sort_values("attention_score", ascending=False).reset_index(drop=True)
