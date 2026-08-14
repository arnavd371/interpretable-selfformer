from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class InterpretableAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, store_attn: bool = True):
        super().__init__()
        self.store_attn = store_attn
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.last_attn_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm style
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, need_weights=True, average_attn_weights=False)
        if self.store_attn:
            self.last_attn_weights = attn_weights.detach()
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class AttentionRollout:
    @staticmethod
    def compute_rollout(attn_weights_list: list[torch.Tensor]) -> torch.Tensor:
        # Each: (batch, heads, seq, seq) - average over heads
        result = None
        for attn in attn_weights_list:
            # attn shape: (batch, heads, seq, seq)
            avg = attn.mean(dim=1)  # (batch, seq, seq)
            # Add residual
            identity = torch.eye(avg.shape[-1], device=avg.device).unsqueeze(0)
            A = avg + identity
            A = A / (A.sum(dim=-1, keepdim=True) + 1e-8)
            if result is None:
                result = A
            else:
                result = torch.bmm(result, A)
        return result  # (batch, seq, seq)

    @staticmethod
    def get_per_gene_importance(model: nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
        model.eval()
        with torch.no_grad():
            _ = model(input_tensor)
        attn_weights_list = []
        for module in model.modules():
            if isinstance(module, InterpretableAttentionBlock) and module.last_attn_weights is not None:
                attn_weights_list.append(module.last_attn_weights)
        if not attn_weights_list:
            return torch.ones(input_tensor.shape[0])
        rollout = AttentionRollout.compute_rollout(attn_weights_list)
        # Mean over batch and output positions
        importance = rollout.mean(dim=(0, 1))  # (seq,)
        return importance
