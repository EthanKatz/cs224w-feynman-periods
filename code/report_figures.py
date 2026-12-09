"""Figures and per-graph breakdowns for the final report (called by report_final.py).

Writes figures/final/{hybrid,extrapolation,drop_one,scatter}.png (+ .pdf) and
returns markdown lines (figure links, subset breakdown, worst graphs).
Graph metadata (planarity, |Aut|, 3-vertex cuts, period) is cached once in
results/final/meta.csv so the report does not reload the full dataset.
Style matches make_figures.py (milestone figures).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_final import A, B_DROP, BASE, FULL, OUT, ROOT, cfg  # noqa: E402

FIG = os.path.join(ROOT, "figures", "final")
# validated categorical slots (blue, orange, aqua, yellow) + neutral for references
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif"})
EXTRAP = ["ex10-11", "ex10-12", "ex11-12", "ex12-13"]


def meta() -> pd.DataFrame:
    path = os.path.join(OUT, "meta.csv")
    if not os.path.exists(path):
        from dataset_final import load_final
        rows = [{"uid": int(d.uid), "L": int(d.loops), "planar": int(d.g_phys[0, 0]),
                 "aut": int(round(float(np.exp(d.g_phys[0, 1])))), "n3cut": int(d.n3cut),
                 "logP": float(d.y)} for d in load_final(13)]
        pd.DataFrame(rows).to_csv(path, index=False)
    return pd.read_csv(path).set_index("uid")


def pick(s, split, model, c):
    m = (s.split == split) & (s.model == model)
    for k, v in c.items():
        m &= s[k] == v
    return s[m].iloc[0] if m.any() else None


def save(fig, name) -> str:
    name = name.replace("-", "_")  # snake_case file names (split ids look like ex11-12)
    os.makedirs(FIG, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    return f"![{name}](../../figures/final/{name}.png)"


def grid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_hybrid(s, bl, model="sage"):
    """Hepp alone vs GNN vs hybrid, per split."""
    splits = ["grouped", "ex11-12", "ex12-13"]
    series = [("ridge on L + log Hepp", lambda sp: bl.get(f"{sp}|L+hepp", {}).get("test", {})
               .get("mrel")),
              ("GNN (no Hepp)", lambda sp: getattr(pick(s, sp, model, A[0]), "mrel", None)),
              ("GNN on Hepp residual", lambda sp: getattr(pick(s, sp, model, A[1]), "mrel", None)),
              ("+ physics features", lambda sp: getattr(pick(s, sp, model, A[3]), "mrel", None))]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    w = 0.8 / len(series)
    for k, (name, get) in enumerate(series):
        vals = [get(sp) for sp in splits]
        xs = [i + (k - 1.5) * w for i, v in enumerate(vals) if v is not None]
        ys = [v * 100 for v in vals if v is not None]
        ax.bar(xs, ys, w * 0.92, color=SERIES[k], label=name)
    ax.set_xticks(range(len(splits)), ["random (L<=12)", "train<=11, test 12",
                                       "train<=12, test 13"])
    ax.set_ylabel("mean relative error (%)")
    ax.set_yscale("log")
    grid(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(f"Hybrid with the Hepp bound ({model})", loc="left", fontsize=10)
    return save(fig, "hybrid")


def fig_extrap(s, bl, model="sage"):
    """Test error vs extrapolation split for the main C configs."""
    from run_final import C
    picks = [("residual on L (milestone)", C[1]), ("per-L feature norm", C[3]),
             ("+ physics features, per-L", C[8]), ("+ Hepp residual", C[9])]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    x = np.arange(len(EXTRAP))
    for k, (name, c) in enumerate(picks):
        rows = [pick(s, sp, model, c) for sp in EXTRAP]
        pts = [(i, r.mrel * 100, (r.mrel_sd if r.mrel_sd == r.mrel_sd else 0) * 100)
               for i, r in enumerate(rows) if r is not None]
        if pts:
            i, m, e = map(np.array, zip(*pts))
            ax.errorbar(i, m, e, color=SERIES[k], lw=2, marker="o", ms=5, capsize=2, label=name)
    ref = [bl.get(f"{sp}|L+hepp", {}).get("test", {}).get("mrel") for sp in EXTRAP]
    if all(r is not None for r in ref):
        ax.plot(x, np.array(ref) * 100, color=MUTED, ls="--", lw=1.2, label="ridge on L + Hepp")
    ax.set_xticks(x, ["10 -> 11", "10 -> 12", "11 -> 12", "12 -> 13"])
    ax.set_xlabel("train on L <= a, test on L = b")
    ax.set_ylabel("mean relative error (%)")
    ax.set_yscale("log")
    grid(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title(f"Extrapolation to larger graphs ({model})", loc="left", fontsize=10)
    return save(fig, "extrapolation")


def fig_drop(s):
    full = cfg(FULL)
    rows = [("all", full)] + [(f"- {d}", c) for d, c in zip(["cycle", "LapPE", "RWSE"], B_DROP)]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    w = 0.38
    for k, m in enumerate(["sage", "gin"]):
        vals = [pick(s, "grouped", m, c) for _, c in rows]
        xs = [i + (k - 0.5) * w for i, v in enumerate(vals) if v is not None]
        ax.bar(xs, [v.mrel * 100 for v in vals if v is not None], w * 0.92, color=SERIES[k],
               label={"sage": "GraphSAGE", "gin": "GIN"}[m])
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylabel("mean relative error (%)")
    grid(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Drop one block from BASE+res+cut (grouped)", loc="left", fontsize=10)
    return save(fig, "drop_one")


def best_run(df, split, hepp: bool):
    uses = (df.resid == "hepp") | df.gfeat.str.contains("hepp")
    t = df[(df.split == split) & (uses == hepp)]
    if not len(t):
        return None
    # config and seed both picked on val mrel, never on test
    # group by (model, label) so sage and gin runs of one label are not pooled
    g = t.groupby(["model", "label"]).val_mrel.mean()
    model, lab = g.idxmin()
    t = t[(t.model == model) & (t.label == lab)]
    return t.loc[t.val_mrel.idxmin()] if len(t) else None


def fig_scatter(run, tag):
    tp = json.load(open(run.path))["test_pred"]
    y, p, L = map(np.array, (tp["y"], tp["pred"], tp["loops"]))
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.scatter(y, p, s=3, alpha=0.35, color=SERIES[0], lw=0)
    lo, hi = y.min(), y.max()
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.set_xlabel("true log period")
    ax.set_ylabel("predicted log period")
    ax.set_title(f"{run.split}: {run.model}, {run.label}", loc="left", fontsize=7)
    return save(fig, f"scatter_{run.split}_{tag}")


def breakdown(run, M) -> list[str]:
    """Error by planarity / 3-vertex reducibility / |Aut| / L, plus worst graphs."""
    tp = json.load(open(run.path))["test_pred"]
    d = M.loc[tp["uid"]].copy()
    d["rel"] = np.abs(np.expm1(np.array(tp["pred"]) - np.array(tp["y"])))
    d["aut_bin"] = pd.cut(d.aut, [0, 1, 2, 4, 8, 1e9], labels=["1", "2", "3-4", "5-8", ">8"])
    one, many = d[d.aut == 1].rel.mean() * 100, d[d.aut > 8].rel.mean() * 100
    out = [f"\n### Breakdown: {run.split}, {run.model}, {run.label}, seed {run.seed}\n",
           f"For this run, the mean error is {d.rel.mean()*100:.2f}% over {len(d)} test "
           f"graphs. Graphs with one automorphism have {one:.2f}% error, and graphs with more "
           f"than eight have {many:.2f}%, so we can compare how symmetry affects each model.\n",
           "| subset | value | n | mrel % |", "|---|---|---|---|"]
    for col, name in [("L", "loops"), ("planar", "planar"), ("n3cut", "#3-vertex cuts"),
                      ("aut_bin", "automorphisms")]:
        key = d[col].clip(upper=3) if col == "n3cut" else d[col]
        for v, g in d.groupby(key, observed=True):
            out.append(f"| {name} | {v}{'+' if col == 'n3cut' and v == 3 else ''} | {len(g)} | "
                       f"{g.rel.mean()*100:.2f} |")
    out += ["\nThe ten graphs with the largest relative error are listed below.\n",
            "| uid | L | planar | #3-cuts | automorphisms | rel err % |", "|---|---|---|---|---|---|"]
    for uid, r in d.nlargest(10, "rel").iterrows():
        out.append(f"| {uid} | {r.L} | {r.planar} | {r.n3cut} | {r.aut} | {r.rel*100:.1f} |")
    return out


def make_all(df, s, bl) -> list[str]:
    out = []
    for name, f in [("hybrid", lambda: fig_hybrid(s, bl)), ("extrap", lambda: fig_extrap(s, bl)),
                    ("drop", lambda: fig_drop(s))]:
        try:
            out.append(f())
        except Exception as e:
            out.append(f"({name} figure failed: {e!r})")
    M = meta()
    for split, hepp in [("grouped", False), ("grouped", True), ("ex11-12", False),
                        ("ex12-13", True)]:
        run = best_run(df, split, hepp)
        if run is not None:
            out.append(fig_scatter(run, "hybrid" if hepp else "gnn"))
            out += breakdown(run, M)
    return out
