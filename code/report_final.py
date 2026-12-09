"""Turn the final run JSONs into results/final/REPORT.md (+ figures).

    python code/report_final.py          # safe to run while the queue is going

Reads results/final/runs/<split>/*.json (written by experiment.py via
run_final.py) and results/final/baselines.json (baselines_final.py).  Writes
  results/final/REPORT.md       headline numbers + one table per analysis
  results/final/summary.csv     mean/std over seeds for every (split, model, config)
  figures/final/*.png|pdf       via report_figures.py
All errors are the mean relative error of the period, mrel = mean |P_hat-P|/P,
reported as mean +- std over seeds (n = number of seeds finished).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_final import A, B, B_DROP, B_GINE, BASE, C, FULL, OUT  # noqa: E402

KEYS = ["features", "resid", "gfeat", "featnorm", "pool", "edge"]
SPLIT_NAMES = {"grouped": "grouped (L<=12)", "ex10-11": "train<=10 -> 11",
               "ex10-12": "train<=10 -> 12", "ex11-12": "train<=11 -> 12",
               "ex12-13": "train<=12 -> 13"}


def label(c: dict) -> str:
    """Short human label for a config dict (or row)."""
    f = c["features"].replace(FULL, "BASE+res+cut")
    f = f.replace(BASE, "BASE") if f != BASE else "BASE"
    parts = [f, f"resid={c['resid']}"]
    if c["gfeat"]:
        parts.append(f"g={c['gfeat']}")
    if c["featnorm"] != "none":
        parts.append(f"norm={c['featnorm']}")
    if c["pool"] != "sum+mean":
        parts.append(f"pool={c['pool']}")
    if c["edge"] != "none":
        parts.append("edge=R_e")
    return ", ".join(parts)


def load_runs() -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(OUT, "runs", "*", "*.json")):
        with open(path) as fh:
            r = json.load(fh)
        c = r["config"]
        row = {k: c[k] for k in KEYS} | {"split": c["split"], "model": c["model"],
                                          "seed": c["seed"], "path": path}
        row["gfeat"] = row["gfeat"] or ""
        for part in ["test", "val"]:
            row[f"{part}_mrel"] = r[part]["mrel"]
            row[f"{part}_r2w"] = r[part]["r2_within"]
        row["base_mrel"] = r.get("base_test", {}).get("mrel", np.nan)
        row["train_s"] = r["train_time_s"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["label"] = df.apply(label, axis=1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["split", "model"] + KEYS + ["label"], dropna=False)
    s = g.agg(mrel=("test_mrel", "mean"), mrel_sd=("test_mrel", "std"), n=("seed", "count"),
              r2w=("test_r2w", "mean"), base=("base_mrel", "mean"),
              val=("val_mrel", "mean"), train_min=("train_s", lambda x: x.mean() / 60))
    return s.reset_index()


def load_baselines() -> dict:
    p = os.path.join(OUT, "baselines.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def fmt(row) -> str:
    if row is None or pd.isna(row["mrel"]):
        return "-"
    sd = "" if pd.isna(row["mrel_sd"]) else f" ± {row['mrel_sd']*100:.2f}"
    return f"{row['mrel']*100:.2f}{sd} ({int(row['n'])})"


def lookup(s, split, model, c):
    m = (s.split == split) & (s.model == model)
    for k in KEYS:
        m &= s[k] == c[k]
    return s[m].iloc[0] if m.any() else None


def table(s, configs, splits, models, title) -> list[str]:
    """Markdown table: one row per (config, model), one column per split."""
    out = [f"\n### {title}\n", "| config | model | " + " | ".join(SPLIT_NAMES[x] for x in splits)
           + " |", "|---|---|" + "---|" * len(splits)]
    for c in configs:
        for m in models:
            cells = [fmt(lookup(s, sp, m, c)) for sp in splits]
            if any(x != "-" for x in cells):
                out.append(f"| {label(c)} | {m} | " + " | ".join(cells) + " |")
    return out


def baseline_table(bl, splits) -> list[str]:
    kinds = sorted({k.split("|")[1] for k in bl}, key=lambda k: (len(k), k))
    out = ["\n### Linear baselines (ridge, no GNN)\n",
           "| inputs | " + " | ".join(SPLIT_NAMES[x] for x in splits) + " |",
           "|---|" + "---|" * len(splits)]
    for k in kinds:
        cells = [f"{bl[f'{sp}|{k}']['test']['mrel']*100:.2f}" if f"{sp}|{k}" in bl else "-"
                 for sp in splits]
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    return out


def headline(s, bl) -> list[str]:
    out = ["## Headline numbers\n", "Best config per split by mean val mrel over seeds "
           "(selected on validation, never on test; the tables give every config).\n",
           "| split | best GNN (no Hepp) | mrel % | best hybrid (uses Hepp) | mrel % | "
           "Hepp+L ridge % |", "|---|---|---|---|---|---|"]
    for sp in SPLIT_NAMES:
        t = s[(s.split == sp) & (s.n > 0)]
        if not len(t):
            continue
        uses = (t.resid == "hepp") | t.gfeat.str.contains("hepp")
        cells = []
        for part in [t[~uses], t[uses]]:
            if len(part):
                b = part.loc[part.val.idxmin()]          # pick on val, report test
                cells += [f"{b.model}: {b.label}", fmt(b)]
            else:
                cells += ["-", "-"]
        h = bl.get(f"{sp}|L+hepp", {}).get("test", {}).get("mrel")
        hs = f"{h*100:.2f}" if h is not None else "-"
        out.append(f"| {SPLIT_NAMES[sp]} | " + " | ".join(cells) + f" | {hs} |")
    return out


def main():
    df = load_runs()
    bl = load_baselines()
    lines = ["# Final experiments: results\n",
             f"Generated by `code/report_final.py` from {len(df)} runs. Cells: test mrel % "
             "mean ± std over seeds (n seeds). Lower is better.\n"]
    if not len(df):
        lines.append("No runs finished yet.")
    else:
        s = summarize(df)
        s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
        lines += headline(s, bl)
        lines += ["\n## A. Hybrid with the Hepp bound",
                  "`resid=hepp`: GNN learns the residual of a linear fit on [L, log Hepp]. "
                  "`g=hepp`: log Hepp concatenated to the pooled embedding. "
                  "Compare with the ridge rows `L+hepp` below."]
        lines += table(s, A, ["grouped", "ex11-12", "ex12-13"], ["sage", "gin"], "A: hybrid")
        lines += ["\n## B. Physics-inspired features",
                  "res = effective resistance (spanning-tree probability) block, cut = "
                  "3-/4-vertex-cut participation, g=phys = 41 cheap invariants from the "
                  "data files, edge=R_e = GINE with resistance on edges."]
        lines += table(s, B, ["grouped", "ex11-12"], ["sage", "gin"], "B: feature sets")
        lines += table(s, B_GINE, ["grouped", "ex11-12"], ["gine"], "B: edge features (GINE)")
        lines += table(s, [dict(B[5])] + B_DROP, ["grouped"], ["sage", "gin"],
                       "B: drop-one from the full set (first row = full set)")
        lines += ["\n## C. Extrapolation to larger loop order",
                  "norm=perL: node features standardised within each loop order "
                  "(features only, no labels). pool variants change size sensitivity."]
        lines += table(s, C, ["ex10-11", "ex10-12", "ex11-12", "ex12-13"], ["sage", "gin"],
                       "C: extrapolation")
        lines += baseline_table(bl, list(SPLIT_NAMES))
        try:
            from report_figures import make_all
            lines += ["\n## Figures and breakdowns\n"] + make_all(df, s, bl)
        except Exception as e:  # figures must never block the tables
            lines.append(f"\n(figures failed: {e!r})")
    failed = os.path.join(OUT, "failed.txt")
    if os.path.exists(failed):
        n = open(failed).read().count(".json\n")
        lines.append(f"\n## Failed runs: {n} (details in results/final/failed.txt)")
    with open(os.path.join(OUT, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.join(OUT, 'REPORT.md')} ({len(df)} runs)")


if __name__ == "__main__":
    main()
