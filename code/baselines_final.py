"""Non-GNN baselines for the final experiments, on every split.

Linear / ridge models on graph-level inputs (standardised on the train set):
  L              per-loop mean (grouped) or linear in L (extrapolation splits)
  L+phys         + cheap invariants shipped in the files (cuts, distances,
                   resistances, cycle counts, planarity, |Aut|)
  L+hepp         + log Hepp bound  (expensive; the reference to beat)
  L+hepp+phys    + both
  L+martin       + log Martin invariants (expensive)
  L+hepp+phys+martin

The ridge strength alpha is picked per (split, kind) from ALPHAS by val MAE of log P,
as a near-zero alpha lets the phys columns blow up when extrapolating.

Writes results/final/baselines.json (metrics + test predictions with uids).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_final import load_final, make_split  # noqa: E402
from experiment import baseline_design  # noqa: E402
from train import metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ["grouped", "ex10-11", "ex10-12", "ex11-12", "ex12-13"]
KINDS = ["L", "L+phys", "L+hepp", "L+hepp+phys", "L+martin", "L+hepp+phys+martin"]
ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def design(data, idx, kind, grouped):
    cols = [baseline_design(data, idx, "L", grouped)]
    for part in kind.split("+")[1:]:
        if part == "hepp":
            cols.append(np.array([float(data[i].log_hepp) for i in idx])[:, None])
        else:
            cols.append(np.stack([data[i][f"g_{part}"].numpy()[0] for i in idx]))
    return np.concatenate(cols, 1)


def main():
    data = load_final(13)
    y = np.array([float(d.y) for d in data])
    loops = np.array([int(d.loops) for d in data])
    out = {}
    for split in SPLITS:
        tr, va, te = make_split(data, split)
        grouped = split == "grouped"
        for kind in KINDS:
            Xtr, Xva, Xte = (design(data, ix, kind, grouped) for ix in (tr, va, te))
            nL = baseline_design(data, tr[:1], "L", grouped).shape[1]  # L columns stay raw
            mu, sd = Xtr[:, nL:].mean(0), Xtr[:, nL:].std(0) + 1e-9
            for X in (Xtr, Xva, Xte):
                X[:, nL:] = (X[:, nL:] - mu) / sd
            # alpha picked on val mae(log P), never on test
            fits = [Ridge(alpha=a, fit_intercept=False).fit(Xtr, y[tr]) for a in ALPHAS]
            val_mae = [np.abs(f.predict(Xva) - y[va]).mean() for f in fits]
            k = int(np.argmin(val_mae))
            model, alpha = fits[k], ALPHAS[k]
            pred = model.predict(Xte)
            m = metrics(pred, y[te], loops[te])
            out[f"{split}|{kind}"] = {"test": m, "alpha": alpha, "test_pred": {
                "pred": pred.round(6).tolist(), "uid": te.tolist()}}
            print(f"{split:8s} {kind:20s} alpha={alpha:g} mrel={m['mrel']*100:7.3f}% r2_within={m['r2_within']:.4f}",
                  flush=True)
    os.makedirs(os.path.join(ROOT, "results", "final"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "final", "baselines.json"), "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
