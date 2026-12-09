# colab/

Self-contained Google Colab notebook for the CS224W final project, which predicts Feynman periods of phi^4 graphs with GNNs in PyG. It does not import the repo, and the code is a trimmed port of `code/`.

The only file is `feynman_periods_gnn.ipynb`, which covers the task overview, download and parsing, features, splits, models (GraphSAGE, GIN, and the Hepp-residual hybrid), training, ridge baselines, the headline table, figures, and takeaways. It is saved with outputs from a QUICK run.

## Run
In Colab, open the notebook (File > Upload, or from GitHub) and choose Runtime > Run all. A GPU runtime is optional in QUICK mode and recommended in full mode. The first cells install `torch_geometric` if it is missing and download the Borealis files (L<=11 is about 1 MB, and full mode adds L=12 at 9 MB and L=13 at 94 MB). The mode is the `QUICK` flag in the config cell.

| mode | data | seeds / epochs | time |
|---|---|---|---|
| `QUICK=True` | L<=11, grouped, 9->10, 10->11 | 3 / 40 | ~7 min on a laptop CPU, ~10-15 min on Colab |
| `QUICK=False` | L<=12 + 50k sample of L=13, grouped, 10->11, 11->12, 12->13 | 5 / 50 | feature building ~20-30 min, training ~2-3 h (GPU) |

For local use, set `FEYNMAN_RAW` to a folder that already has the raw files to skip the download, and `FEYNMAN_PROC` for the feature cache.
