# InterpretableSELFFormer

**Biologically validated gene importance for spatial transcriptomics reconstruction from scRNA-seq**

InterpretableSELFFormer reconstructs 2D spatial coordinates from scRNA-seq expression while producing gene-level importance scores. Unlike spatial reconstruction methods that behave as black boxes, this model identifies which genes drive spatial localization using soft gene gating and integrated gradients, validated against Allen Brain Atlas markers.

## Key Results

| Method | Median Error | Overlap@50 | AUROC |
|---|---|---|---|
| Centroid (null) | 0.457 | -- | -- |
| PlainMLP | 0.157 ± 0.011 | -- | -- |
| BlackBoxSELFFormer | 0.167 ± 0.011 | -- | -- |
| **InterpretableSELFFormer** | **0.170 ± 0.007** | **0.291** | **0.836** |
| Integrated Gradients only | 0.170 ± 0.007 | 0.312 | -- |

- AUROC 0.836 (95% CI [0.793, 0.880]) for spatial marker recovery
- AUPRC 0.152 — competitive with Moran's I (0.149) without spatial coordinates
- Faithfulness AUC gap = 0.041 (deletion curve confirms causal gene scores)
- Known markers Nr4a2 and Gpr88 recovered without supervision
- Spearman ρ = 0.49 with Moran's I ranking (p < 10⁻¹⁸⁰)

## Repository Structure

```
interpretable-selfformer/
├── src/                          # Source code
│   ├── models/                   # Model architectures
│   │   ├── self_former.py        # InterpretableSELFFormer, BlackBoxSELFFormer, GeneTokenSELFFormer
│   │   └── gene_filter.py        # Learnable soft gene gating layer
│   ├── interpretability/         # Attribution methods
│   │   ├── integrated_gradients.py
│   │   ├── attention_rollout.py
│   │   └── combined.py           # CombinedImportanceAnalyzer
│   ├── data/                     # Data loading and preprocessing
│   │   ├── spatial_dataset.py    # VisiumDataset with 3x3 grid split
│   │   ├── preprocessing.py      # SpatialPreprocessor
│   │   └── marker_database.py    # SpatialMarkerDatabase (Allen Brain Atlas)
│   └── validation/               # Biological validation utilities
│       ├── marker_overlap.py     # MarkerOverlapValidator
│       └── spatial_stats.py      # Moran's I enrichment tests
├── scripts/                      # Experiment scripts
│   ├── run_experiments.py        # Main training + attribution ablation
│   ├── run_null_baselines.py     # Centroid, random, kNN, Ridge baselines
│   ├── run_mlp_ablation.py       # PlainMLP vs BlackBox vs Interpretable
│   ├── run_svg_comparison.py     # Head-to-head vs Moran's I
│   ├── run_faithfulness.py       # Deletion curve faithfulness analysis
│   ├── run_generalization.py     # Slide-seqV2 cross-platform evaluation
│   └── generate_figures.py       # Reproduce figures
├── experiments/
│   ├── results/                  # Result JSONs and CSVs
│   └── checkpoints/              # Saved model weights
├── figures/                      # Figures (PDF + PNG)
├── configs/                      # Training configurations
└── Makefile                      # Reproducibility targets
```

## Setup

```bash
git clone https://github.com/arnavd371/interpretable-selfformer.git
cd interpretable-selfformer
uv sync
```

## Reproducing Results

Run everything:

```bash
make all
```

Or run individual experiments:

```bash
make null_baselines      # Null baseline comparison
make mlp_ablation        # Architecture ablation
make svg_comparison      # Moran's I comparison
make faithfulness        # Deletion curve
make generalization      # Slide-seqV2 cross-platform
make experiments         # Main attribution ablation
make figures             # Regenerate figures
```

All scripts use fixed seeds {42, 123, 456} and identical data splits.

## Notes

- **Dense gating**: soft gene gates never achieved sparsity (= 0.000 in all runs). IG is the dominant attribution signal.
- **MLP beats transformer**: PlainMLP (0.157) outperforms InterpretableSELFFormer (0.170) at reconstruction, consistent with single-token attention being degenerate.
- **Slide-seqV2 transfer failed**: median error 0.397 and zero cerebellum marker recovery on the sparser Slide-seq platform.

## License

MIT
