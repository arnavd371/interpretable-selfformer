.PHONY: setup train eval experiments validate figures test clean \
        null_baselines faithfulness svg_comparison mlp_ablation generalization all

setup:
	uv sync

train:
	python scripts/train.py

eval:
	python scripts/evaluate.py

validate:
	python scripts/run_validation.py

experiments:
	python scripts/run_experiments.py

figures:
	python scripts/generate_figures.py

test:
	pytest tests/ -v

clean:
	rm -rf experiments/results/* figures/*

null_baselines:
	python scripts/run_null_baselines.py

faithfulness:
	python scripts/run_faithfulness.py

svg_comparison:
	python scripts/run_svg_comparison.py

mlp_ablation:
	python scripts/run_mlp_ablation.py

generalization:
	python scripts/run_generalization.py

all: null_baselines mlp_ablation svg_comparison faithfulness generalization
