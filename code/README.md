# code/

This folder holds everything that builds the data, trains the models and makes the tables and figures. The files fall into two groups, which are the milestone pipeline and the final experiments.

## Milestone pipeline

- `data.py` parses the Balduf and Shaban files into PyG graphs, computes cycle, LapPE and RWSE node features, and builds splits grouped by period value.
- `models.py` defines the shared GNN, which supports GCN, GraphSAGE, GIN and GINE with edge features, several pooling choices, and optional graph-level inputs concatenated after pooling.
- `train.py` trains one (model, features) configuration, and its `metrics()` function is used everywhere.
- `baselines.py` runs the milestone linear baselines.
- `run_grid.sh`, `run_extra.sh`, `run_extrap.sh` and `run_extrap_resid.sh` run the milestone sweeps.
- `make_figures.py` builds the milestone tables and figures.
- `download_data.sh` fetches the raw data (L = 3 to 13) from Borealis.

## Final experiments

- `physics_features.py` computes the effective resistance (as a node block and as an edge feature) and the 3- and 4-vertex-cut participation, and parses the graph-level invariants that come with the data files.
- `dataset_final.py` builds all features for L = 3 to 12 plus a 50k random sample of L = 13 (used only for testing), caches them in `data/processed/final_L*.pt`, and defines the `grouped` and `exA-B` split specs.
- `experiment.py` trains and evaluates one configuration, which covers features, edge features, graph-level inputs, the Hepp hybrid residual, per-L feature normalization, pooling and split.
- `run_final.py` is a resumable priority queue of all configurations for analyses A (hybrid), B (physics features) and C (extrapolation), and it writes `results/final/runs/`.
- `baselines_final.py` runs the ridge baselines (L, cheap invariants, Hepp and Martin) on every split.
- `report_final.py` builds `results/final/REPORT.md` and `summary.csv` from the runs.
- `report_text.py` holds the prose of the report, which reads its numbers from the same summary as the tables.
- `report_figures.py` makes the figures in `figures/final/` and the per-subset breakdowns used by the report.
