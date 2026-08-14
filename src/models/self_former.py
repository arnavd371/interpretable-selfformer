from __future__ import annotations

import torch
import torch.nn as nn

from src.models.gene_filter import LearnableGeneFilter
from src.models.attention import InterpretableAttentionBlock


class InterpretableSELFFormer(nn.Module):
    def __init__(
        self,
        n_genes: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        sparsity_target: float = 0.3,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.d_model = d_model

        self.gene_filter = LearnableGeneFilter(n_genes, sparsity_target)
        self.input_proj = nn.Linear(n_genes, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, d_model))

        self.attention_blocks = nn.ModuleList([
            InterpretableAttentionBlock(d_model, n_heads, dropout, store_attn=True)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 2),
        )

        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_filtered, _ = self.gene_filter(x)
        x_proj = self.input_proj(x_filtered).unsqueeze(1)  # (B, 1, d_model)
        x_proj = x_proj + self.pos_embedding
        for block in self.attention_blocks:
            x_proj = block(x_proj)
        x_out = self.norm(x_proj.squeeze(1))  # (B, d_model)
        return self.decoder(x_out)

    def forward_full(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list]:
        x_filtered, gene_weights = self.gene_filter(x)
        x_proj = self.input_proj(x_filtered).unsqueeze(1)
        x_proj = x_proj + self.pos_embedding
        attn_weights_list = []
        for block in self.attention_blocks:
            x_proj = block(x_proj)
            if block.last_attn_weights is not None:
                attn_weights_list.append(block.last_attn_weights)
        x_out = self.norm(x_proj.squeeze(1))
        coords = self.decoder(x_out)
        return coords, gene_weights, attn_weights_list

    def get_n_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @classmethod
    def from_config(cls, cfg) -> "InterpretableSELFFormer":
        return cls(
            n_genes=cfg.model.n_genes,
            d_model=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            n_layers=cfg.model.n_layers,
            dropout=cfg.model.dropout,
            sparsity_target=cfg.model.sparsity_target,
        )


class BlackBoxSELFFormer(nn.Module):
    def __init__(
        self,
        n_genes: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.d_model = d_model
        self.input_proj = nn.Linear(n_genes, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attention_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model * 4,
                                        dropout=dropout, batch_first=True, norm_first=True)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 2),
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.input_proj(x).unsqueeze(1) + self.pos_embedding
        for block in self.attention_blocks:
            x_proj = block(x_proj)
        x_out = self.norm(x_proj.squeeze(1))
        return self.decoder(x_out)

    def get_n_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @classmethod
    def from_config(cls, cfg) -> "BlackBoxSELFFormer":
        return cls(
            n_genes=cfg.model.n_genes,
            d_model=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            n_layers=cfg.model.n_layers,
            dropout=cfg.model.dropout,
        )


class GeneTokenSELFFormer(nn.Module):
    """
    Gene-token architecture: each gene is a separate token.
    This enables meaningful attention rollout per gene.
    """
    def __init__(
        self,
        input_dim: int = 3000,
        top_k_genes: int = 128,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.top_k_genes = top_k_genes
        self.embed_dim = embed_dim

        # Gene embedding: scalar expression -> embedding
        self.gene_embedding = nn.Linear(1, embed_dim)

        # Learnable positional embeddings for gene positions
        self.pos_embedding = nn.Parameter(torch.zeros(top_k_genes, embed_dim))

        # Attention blocks with attention storage
        self.attention_blocks = nn.ModuleList([
            InterpretableAttentionBlock(embed_dim, n_heads, dropout, store_attn=True)
            for _ in range(n_layers)
        ])

        # Global pooling and decoder
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor, filter_scores: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch_size, input_dim) - gene expression
        filter_scores: (batch_size, input_dim) - importance scores for top-k selection
        """
        if filter_scores is None:
            filter_scores = x

        # Top-K gene selection
        _, topk_indices = torch.topk(filter_scores, self.top_k_genes, dim=1)

        # Gather top-k genes
        batch_size = x.shape[0]
        topk_expr = x.gather(1, topk_indices)  # (batch_size, top_k_genes)

        # Reshape to sequence of gene tokens
        # Each gene becomes a token with scalar expression value
        gene_tokens = topk_expr.unsqueeze(-1)  # (batch_size, top_k_genes, 1)

        # Embed each gene
        x_embedded = self.gene_embedding(gene_tokens)  # (batch_size, top_k_genes, embed_dim)

        # Add positional embeddings
        x_embedded = x_embedded + self.pos_embedding.unsqueeze(0)

        # Apply attention blocks
        for block in self.attention_blocks:
            x_embedded = block(x_embedded)

        # Global average pooling over gene dimension
        x_pooled = x_embedded.mean(dim=1)  # (batch_size, embed_dim)
        x_pooled = self.norm(x_pooled)

        return self.decoder(x_pooled)

    def forward_full(self, x: torch.Tensor, filter_scores: torch.Tensor = None) -> tuple:
        """Forward with full outputs for interpretability."""
        if filter_scores is None:
            filter_scores = x

        _, topk_indices = torch.topk(filter_scores, self.top_k_genes, dim=1)
        topk_expr = x.gather(1, topk_indices)

        gene_tokens = topk_expr.unsqueeze(-1)
        x_embedded = self.gene_embedding(gene_tokens)
        x_embedded = x_embedded + self.pos_embedding.unsqueeze(0)

        attn_weights_list = []
        for block in self.attention_blocks:
            x_embedded = block(x_embedded)
            if hasattr(block, 'last_attn_weights') and block.last_attn_weights is not None:
                attn_weights_list.append(block.last_attn_weights)

        x_pooled = x_embedded.mean(dim=1)
        x_pooled = self.norm(x_pooled)
        coords = self.decoder(x_pooled)

        return coords, topk_indices, attn_weights_list

    @classmethod
    def from_config(cls, cfg) -> "GeneTokenSELFFormer":
        return cls(
            input_dim=getattr(cfg.model, 'n_genes', 3000),
            top_k_genes=cfg.model.top_k_genes,
            embed_dim=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            n_layers=cfg.model.n_layers,
            dropout=cfg.model.dropout,
        )
