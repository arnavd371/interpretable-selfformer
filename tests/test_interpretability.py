from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import torch

N_GENES = 100


@pytest.fixture(scope="module")
def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


@pytest.fixture(scope="module")
def model_and_data(device):
    from src.models.self_former import InterpretableSELFFormer
    model = InterpretableSELFFormer(N_GENES, d_model=32, n_heads=2, n_layers=2).to(device)
    gene_names = [f"Gene{i}" for i in range(N_GENES)]
    x = torch.randn(20, N_GENES).to(device)
    return model, gene_names, x


def test_filter_importance_sorted(model_and_data):
    from src.interpretability.filter_importance import FilterImportanceExtractor
    model, gene_names, _ = model_and_data
    extractor = FilterImportanceExtractor()
    df = extractor.extract(model, gene_names)
    assert list(df["filter_score"]) == sorted(df["filter_score"].tolist(), reverse=True), "Should be sorted descending"


def test_attention_rollout_shape(model_and_data):
    from src.interpretability.attention_rollout import AttentionRolloutExtractor
    model, gene_names, x = model_and_data
    extractor = AttentionRolloutExtractor()
    df = extractor.extract_batch(model, x, gene_names, n_samples=10)
    assert len(df) == N_GENES
    assert "attention_score" in df.columns


def test_ig_attribution_shape(model_and_data):
    from src.interpretability.integrated_gradients import IntegratedGradientsExtractor
    model, gene_names, x = model_and_data
    extractor = IntegratedGradientsExtractor(n_steps=5)
    df = extractor.extract(model, x, gene_names, n_samples=10)
    assert len(df) > 0
    assert "ig_score" in df.columns


def test_combined_scores_normalized(model_and_data):
    from src.interpretability.combined import CombinedImportanceAnalyzer
    model, gene_names, x = model_and_data
    analyzer = CombinedImportanceAnalyzer()
    results = analyzer.compute_all(model, x, gene_names, n_ig_samples=10, n_attn_samples=10)
    combined = analyzer.compute_combined_original(results["filter_df"], results["attn_df"], results["ig_df"])
    assert "combined_score" in combined.columns
    assert combined["combined_score"].notna().all()


def test_consensus_genes_in_all_methods(model_and_data):
    from src.interpretability.combined import CombinedImportanceAnalyzer
    model, gene_names, x = model_and_data
    analyzer = CombinedImportanceAnalyzer()
    results = analyzer.compute_all(model, x, gene_names, n_ig_samples=10, n_attn_samples=10)
    consensus = analyzer.top_k_consensus(results["filter_df"], results["attn_df"], results["ig_df"], k=50)
    # Consensus genes should be present in all three top-k lists
    top_f = set(results["filter_df"].head(50)["gene"])
    top_a = set(results["attn_df"].head(50)["gene"])
    top_g = set(results["ig_df"].head(50)["gene"])
    for gene in consensus:
        assert gene in top_f and gene in top_a and gene in top_g
