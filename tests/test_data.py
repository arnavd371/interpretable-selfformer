from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import torch


@pytest.fixture(scope="module")
def dataset():
    from src.data.spatial_dataset import VisiumDataset
    return VisiumDataset.from_squidpy(split="train", n_top_genes=3000)


@pytest.fixture(scope="module")
def val_dataset():
    from src.data.spatial_dataset import VisiumDataset
    return VisiumDataset.from_squidpy(split="val", n_top_genes=3000)


@pytest.fixture(scope="module")
def test_dataset():
    from src.data.spatial_dataset import VisiumDataset
    return VisiumDataset.from_squidpy(split="test", n_top_genes=3000)


def test_squidpy_loads(dataset):
    assert len(dataset) > 0, "Dataset should not be empty"


def test_spatial_coords_normalized(dataset):
    for i in range(min(10, len(dataset))):
        item = dataset[i]
        coords = item["spatial_coords"].numpy()
        assert coords.min() >= -0.01, f"Coords should be >= 0, got {coords.min()}"
        assert coords.max() <= 1.01, f"Coords should be <= 1, got {coords.max()}"


def test_no_spatial_leakage_between_splits(dataset, val_dataset, test_dataset):
    train_ids = set(dataset.cell_ids)
    val_ids = set(val_dataset.cell_ids)
    test_ids = set(test_dataset.cell_ids)
    assert len(train_ids & val_ids) == 0, "Cell ID leakage between train and val"
    assert len(train_ids & test_ids) == 0, "Cell ID leakage between train and test"
    assert len(val_ids & test_ids) == 0, "Cell ID leakage between val and test"


def test_gene_names_correct_length(dataset):
    assert len(dataset.gene_names) == dataset.n_genes
    assert dataset.n_genes > 0
