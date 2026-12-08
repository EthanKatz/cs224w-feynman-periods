# Predicting Feynman Periods with GNNs (CS 224W project)

Ethan Katz, Evelyn Song, Colin McKhann.

## Layout
- `code/data.py` – parse the Balduf & Shaban dataset (doi:10.5683/SP3/NLEDGH) into PyG `Data`
  objects with structural node features; grouped (leakage-free) train/val/test splits.
- `code/models.py` – shared GCN / GraphSAGE / GIN graph-regression model.
- `code/train.py` – train + evaluate one (model, node-feature) configuration.
- `code/baselines.py` – non-GNN baselines (linear on L, ridge on cycle counts, Hepp-bound reference).
- `code/run_grid.sh` – main grid (3 models x 8 feature sets x 2 seeds).
- `code/run_extra.sh` – random-permutation labels + no-BatchNorm constant controls (overwrites the diverged const runs).
- `code/run_extrap.sh`, `code/run_extrap_resid.sh` – extrapolation (train L<=11, test L=12), plain and residual-on-L.
- `code/make_figures.py` – summary table, LaTeX tables, figures.
- `milestone/` – milestone report (LaTeX + PDF). `figures/`, `results/` – outputs.
- Final experiments (hybrid with the Hepp bound, physics features, extrapolation incl. L = 13):
  see `code/README.md`; results in `results/final/REPORT.md`.

## Final experiments
```bash
python code/dataset_final.py      # features for L=3..12 + 50k sample of L=13
python code/baselines_final.py    # ridge baselines
python code/run_final.py          # all configs, resumable
python code/report_final.py       # results/final/REPORT.md + figures/final/
```

## Reproduce
```bash
pip install -r requirements.txt   # python 3.12
mkdir -p data/raw   # then download periods_03..12 + README from Borealis (see download_data.sh)
bash code/download_data.sh
python code/data.py          # builds data/processed cache
python code/baselines.py
bash code/run_grid.sh
bash code/run_extra.sh && bash code/run_extrap.sh && bash code/run_extrap_resid.sh
python code/make_figures.py
cd milestone && tectonic milestone.tex
```
