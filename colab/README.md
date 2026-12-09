# colab/

Self-contained Google Colab notebook for the CS224W final project (Feynman periods of phi^4 graphs with GNNs in PyG). It does not import the repo; the code is a trimmed port of `code/`.

- `feynman_periods_gnn.ipynb` – task overview, download + parsing, features, splits, models (GraphSAGE / GIN, Hepp-residual hybrid), training, ridge baselines, headline-table reproduction, figures, takeaways. Saved with outputs from a QUICK run.

## Run
1. Colab: open the notebook (File > Upload, or from GitHub), Runtime > Run all. GPU runtime is optional in QUICK mode, recommended in full mode.
2. The first cells install `torch_geometric` if missing and download the Borealis files (L<=11: ~1 MB; full mode adds L=12 9 MB and L=13 94 MB).
3. Mode is the `QUICK` flag in the config cell.

| mode | data | seeds / epochs | time |
|---|---|---|---|
| `QUICK=True` | L<=11; grouped, 9->10, 10->11 | 1 / 40 | ~5 min on Colab |
| `QUICK=False` | L<=12 + 50k sample of L=13; grouped, 10->11, 11->12, 12->13 | 5 / 50 | feature building ~20-30 min, training ~2-3 h (GPU) |

Local use: set `FEYNMAN_RAW` to a folder that already has the raw files to skip the download, and `FEYNMAN_PROC` for the feature cache.
