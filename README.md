# Predicting Feynman Periods with GNNs (CS 224W project)

Ethan Katz, Evelyn Song, Colin McKhann.

This project asks whether a graph neural network can predict the Feynman period of a primitive phi^4 graph, which is an integral that takes hours of CPU time per graph at high loop order. We train GNNs in PyG on the periods computed by Balduf and Shaban (doi:10.5683/SP3/NLEDGH), compare them against linear baselines, and test how well they extrapolate to larger loop orders. The final results, including a hybrid with the Hepp bound that reaches 0.02% mean relative error on the grouped split, are in [results/final/REPORT.md](results/final/REPORT.md).

## Layout

The milestone pipeline lives in `code/`, and the main files are listed below.

- `code/data.py` parses the dataset into PyG `Data` objects with structural node features and builds grouped (leakage-free) train, validation and test splits.
- `code/models.py` defines the shared GCN, GraphSAGE and GIN graph-regression model.
- `code/train.py` trains and evaluates one (model, node feature) configuration.
- `code/baselines.py` runs the non-GNN baselines, which are a linear fit on L, ridge on cycle counts and the Hepp bound.
- `code/run_grid.sh` runs the main grid of 3 models, 8 feature sets and 2 seeds.
- `code/run_extra.sh` runs the random-permutation label control and the constant-feature control without BatchNorm, which replaces the diverged constant runs.
- `code/run_extrap.sh` and `code/run_extrap_resid.sh` run the extrapolation tests (train on L <= 11, test on L = 12), once plain and once as a residual on L.
- `code/make_figures.py` builds the summary table, the LaTeX tables and the figures.
- `milestone/` holds the milestone report (LaTeX and PDF), and `figures/` and `results/` hold the outputs.

The final experiments add the hybrid with the Hepp bound, physics-inspired features and extrapolation up to L = 13. Their files are described in [code/README.md](code/README.md), and their results are in [results/final/REPORT.md](results/final/REPORT.md).

## Final experiments

```bash
uv run python code/dataset_final.py      # features for L=3..12 + 50k sample of L=13
uv run python code/baselines_final.py    # ridge baselines
uv run python code/run_final.py          # all configs, resumable
uv run python code/report_final.py       # results/final/REPORT.md + figures/final/
```

## Reproduce

```bash
uv sync   # python >=3.13; builds ./.venv from pyproject.toml + uv.lock
mkdir -p data/raw   # then download periods_03..12 + README from Borealis (see download_data.sh)
bash code/download_data.sh
uv run python code/data.py          # builds data/processed cache
uv run python code/baselines.py
bash code/run_grid.sh
bash code/run_extra.sh && bash code/run_extrap.sh && bash code/run_extrap_resid.sh
uv run python code/make_figures.py
cd milestone && tectonic milestone.tex
```

The `.sh` scripts call `python`; run them as `uv run bash code/run_grid.sh` so they use `.venv`. The Colab notebook installs its own packages and does not need `pyproject.toml` or a requirements file.

Folders: `code/`, `colab/`, `figures/`, `milestone/`, `results/` each have a README. `cs_224w_project_proposal.pdf` is the original proposal. `local/` is private and not in this repo.
