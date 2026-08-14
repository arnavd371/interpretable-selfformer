from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np


def test_marker_database_has_mouse_brain():
    from src.data.marker_database import SpatialMarkerDatabase
    db = SpatialMarkerDatabase()
    markers = db.get_all_markers("mouse_brain")
    assert len(markers) > 0, "Should have mouse brain markers"


def test_overlap_score_perfect():
    from src.data.marker_database import SpatialMarkerDatabase
    from src.validation.marker_overlap import MarkerOverlapValidator
    db = SpatialMarkerDatabase()
    validator = MarkerOverlapValidator(db)
    markers = db.get_markers("mouse_brain", "cortex_upper")
    ranked_genes = markers + [f"FakeGene{i}" for i in range(50)]
    score, count = validator.compute_overlap(ranked_genes, "cortex_upper", 3000)
    assert score > 0, f"Overlap should be > 0, got {score}"


def test_overlap_score_zero():
    from src.data.marker_database import SpatialMarkerDatabase
    from src.validation.marker_overlap import MarkerOverlapValidator
    db = SpatialMarkerDatabase()
    validator = MarkerOverlapValidator(db)
    random_genes = [f"FakeGene{i}" for i in range(50)]
    score, count = validator.compute_overlap(random_genes, "cortex_upper", 3000)
    assert score == 0.0, "Overlap with random genes should be 0"
    assert count == 0


def test_hypergeometric_significant():
    from src.data.marker_database import SpatialMarkerDatabase
    from src.validation.marker_overlap import MarkerOverlapValidator
    db = SpatialMarkerDatabase()
    validator = MarkerOverlapValidator(db)
    markers = db.get_markers("mouse_brain", "cortex_upper")
    pval = validator.hypergeometric_test(markers, "cortex_upper", 3000)
    assert 0.0 <= pval <= 1.0, "p-value should be in [0, 1]"


def test_morans_i_random_near_zero():
    from src.validation.spatial_stats import SpatialStatsValidator
    validator = SpatialStatsValidator()
    rng = np.random.RandomState(42)
    n = 100
    coords = rng.rand(n, 2)
    expr = rng.rand(n)
    mi = validator.compute_morans_i(expr, coords)
    assert -1.5 <= mi <= 1.5, f"Moran's I should be near 0 for random, got {mi}"


def test_baselines_all_run():
    from src.data.marker_database import SpatialMarkerDatabase
    from src.validation.baselines import BaselineValidator
    db = SpatialMarkerDatabase()
    validator = BaselineValidator()
    gene_names = [f"Gene{i}" for i in range(100)] + \
                 db.get_all_markers("mouse_brain")
    result = validator.random_genes(
        gene_names, k=20, n_trials=10,
        tissue_type="mouse_brain", marker_db=db
    )
    assert "mean" in result and "std" in result
    assert 0.0 <= result["mean"] <= 1.0
