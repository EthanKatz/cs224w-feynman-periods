# code/

Everything that builds data, trains models and makes tables/figures.

## Milestone pipeline
- `data.py` – parse the Balduf & Shaban files into PyG graphs; cycle / LapPE / RWSE node
  features; grouped (by period value) splits.
- `models.py` – shared GNN (GCN, GraphSAGE, GIN, GINE with edge features; several pooling choices;
  optional graph-level inputs concatenated after pooling).
- `train.py` – train one (model, features) config; `metrics()` is used everywhere.
- `baselines.py` – milestone linear baselines.
- `run_grid.sh`, `run_extra.sh`, `run_extrap.sh`, `run_extrap_resid.sh` – milestone sweeps.
- `make_figures.py` – milestone tables and figures.
- `download_data.sh` – fetch the raw data (L = 3..13) from Borealis.

## Final experiments
- `physics_features.py` – effective resistance (node block + edge feature), 3-/4-vertex-cut
  participation, and parsing of the graph-level invariants shipped in the files.
- `dataset_final.py` – all features for L = 3..12 plus a 50k random sample of L = 13
  (test only); caches `data/processed/final_L*.pt`; split specs `grouped` and `exA-B`.
- `experiment.py` – train/evaluate one config (features, edge features, graph-level inputs,
  Hepp hybrid residual, per-L feature normalisation, pooling, split).
- `run_final.py` – resumable priority queue of all configs (analyses A hybrid, B physics
  features, C extrapolation); writes `results/final/runs/`.
- `baselines_final.py` – ridge baselines (L, cheap invariants, Hepp, Martin) on every split.
- `report_final.py` – builds `results/final/REPORT.md` + `summary.csv`.
- `report_figures.py` – figures in `figures/final/` and per-subset breakdowns (used by the report).
