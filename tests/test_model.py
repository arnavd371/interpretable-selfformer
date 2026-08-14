from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


N_GENES = 200  # small for fast testing


@pytest.fixture(scope="module")
def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


@pytest.fixture(scope="module")
def interpretable_model(device):
    from src.models.self_former import InterpretableSELFFormer
    return InterpretableSELFFormer(N_GENES, d_model=64, n_heads=4, n_layers=2).to(device)


@pytest.fixture(scope="module")
def blackbox_model(device):
    from src.models.self_former import BlackBoxSELFFormer
    return BlackBoxSELFFormer(N_GENES, d_model=64, n_heads=4, n_layers=2).to(device)


def test_forward_output_shape(interpretable_model, device):
    x = torch.randn(4, N_GENES).to(device)
    with torch.no_grad():
        coords = interpretable_model(x)
    assert coords.shape == (4, 2), f"Expected (4,2), got {coords.shape}"


def test_gene_filter_weights_range(interpretable_model, device):
    weights = interpretable_model.gene_filter.get_importance()
    assert weights.shape == (N_GENES,)
    assert weights.min() >= 0.0
    assert weights.max() <= 1.0


def test_attention_weights_stored(interpretable_model, device):
    from src.models.attention import InterpretableAttentionBlock
    x = torch.randn(4, N_GENES).to(device)
    _ = interpretable_model(x)
    for module in interpretable_model.modules():
        if isinstance(module, InterpretableAttentionBlock):
            assert module.last_attn_weights is not None, "Attention weights should be stored"
            break


def test_blackbox_no_filter(blackbox_model, device):
    from src.models.gene_filter import LearnableGeneFilter
    has_filter = any(isinstance(m, LearnableGeneFilter) for m in blackbox_model.modules())
    assert not has_filter, "BlackBox model should not have LearnableGeneFilter"


def test_checkpoint_save_load(interpretable_model, device):
    from src.utils.checkpointing import CheckpointManager
    optimizer = torch.optim.Adam(interpretable_model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    try:
        CheckpointManager.save(interpretable_model, optimizer, scheduler, 3, {"median_err": 0.12}, path)
        epoch, metrics = CheckpointManager.load(path, interpretable_model, optimizer, scheduler)
        assert epoch == 3
        assert abs(metrics["median_err"] - 0.12) < 1e-6
    finally:
        os.unlink(path)


def test_n_parameters_reasonable(interpretable_model):
    total, trainable = interpretable_model.get_n_parameters()
    assert total > 0
    assert trainable == total
