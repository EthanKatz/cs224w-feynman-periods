"""Train / evaluate one configuration for the final experiments.

Builds on ``train.py`` (milestone) but uses ``dataset_final.py`` and adds:
  --features  node blocks joined by '+': cycle, lap, rwse, res, cut
  --edge      'res' feeds edge effective resistance to GINE (--model gine)
  --gfeat     graph-level inputs joined by '+': hepp, phys, martin
              (concatenated to the pooled embedding: "late fusion")
  --resid     what the GNN corrects:  none | L | hepp
              L    : GNN predicts the residual of a linear fit on L
                     (one-hot L on the grouped split, numeric L when extrapolating)
              hepp : residual of a linear fit on [L, log Hepp bound]  (hybrid)
  --featnorm  node-feature scaling: none | global (train stats) | perL
              (perL standardises each feature within its loop order, using
              features only, never labels; meant to help size extrapolation)
  --pool      sum+mean | sum | mean | mean+logn
  --split     grouped | ex<A>-<B>  (train on L<=A, test on L=B)

Example:
    python code/experiment.py --model sage --features cycle+lap+rwse+res \\
        --resid hepp --split ex11-12 --out results/final/x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_final import load_final, make_split  # noqa: E402
from models import PeriodGNN  # noqa: E402
from train import metrics  # noqa: E402


def standardize(X: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0)
    return (X - mu) / np.where(sd < 1e-6, 1.0, sd)


def scale(X, owner, loops, train_mask, mode):
    """Scale rows of X (nodes or graphs).  ``owner`` maps rows to graphs."""
    if mode == "none":
        return X
    if mode == "global":
        return standardize(X, train_mask[owner])
    out = np.empty_like(X)          # perL: each loop order on its own statistics
    for L in np.unique(loops[owner]):
        rows = loops[owner] == L
        out[rows] = standardize(X[rows], np.ones(rows.sum(), bool))
    return out


def baseline_design(data, idx, resid, grouped):
    """Design matrix of the linear model whose residual the GNN learns."""
    L = np.array([int(data[i].loops) for i in idx])
    cols = [np.eye(14)[L] if grouped else np.stack([np.ones_like(L), L], 1).astype(float)]
    if resid == "hepp":
        cols.append(np.array([float(data[i].log_hepp) for i in idx])[:, None])
    return np.concatenate(cols, 1)


def prepare(args):
    """Return lean Data lists for train/val/test plus model input sizes."""
    max_L = 13 if args.split.endswith("-13") else 12
    data = load_final(max_loops=max_L)
    tr, va, te = make_split(data, args.split, seed=args.split_seed)
    used = np.concatenate([tr, va, te])
    loops = np.array([int(data[i].loops) for i in used])
    train_mask = np.zeros(len(used), bool)
    train_mask[: len(tr)] = True

    # node features (LapPE is kept separate: its random sign flips happen per batch)
    blocks = [b for b in args.features.split("+") if b and b != "lap"]
    sizes = np.array([data[i].num_nodes for i in used])
    owner = np.repeat(np.arange(len(used)), sizes)
    X = (np.concatenate([torch.cat([data[i][f"x_{b}"] for b in blocks], 1).numpy()
                         for i in used]) if blocks else np.zeros((sizes.sum(), 0), np.float32))
    X = scale(X, owner, loops, train_mask, args.featnorm)
    X = np.split(X.astype(np.float32), np.cumsum(sizes)[:-1])

    # graph-level inputs: phys follows featnorm (perL or global); hepp/martin global
    gparts = []
    for g in [g for g in args.gfeat.split("+") if g]:
        G = np.stack([(data[i].log_hepp.numpy() if g == "hepp" else data[i][f"g_{g}"].numpy()[0])
                      for i in used]).reshape(len(used), -1)
        mode = "perL" if (g == "phys" and args.featnorm == "perL") else "global"
        gparts.append(scale(G, np.arange(len(used)), loops, train_mask, mode))
    G = np.concatenate(gparts, 1).astype(np.float32) if gparts else None

    # linear base model (resid); GNN learns y - base
    y = np.array([float(data[i].y) for i in used])
    base = np.zeros(len(used))
    if args.resid != "none":
        D = baseline_design(data, used, args.resid, args.split == "grouped")
        coef, *_ = np.linalg.lstsq(D[train_mask], y[train_mask], rcond=None)
        base = D @ coef

    lean = []
    for k, i in enumerate(used):
        d = data[i]
        lean.append(Data(x=torch.from_numpy(X[k]), x_lap=d.x_lap, edge_index=d.edge_index,
                         edge_attr=d.edge_res if args.edge == "res" else None,
                         g=torch.from_numpy(G[k:k + 1]) if G is not None else None,
                         y=d.y, base=torch.tensor([base[k]], dtype=torch.float32),
                         loops=d.loops, uid=torch.tensor([int(d.uid)])))
    n1, n2 = len(tr), len(tr) + len(va)
    in_dim = X[0].shape[1] + (8 if "lap" in args.features.split("+") else 0)
    g_dim = 0 if G is None else G.shape[1]
    return lean[:n1], lean[n1:n2], lean[n2:], in_dim, g_dim, base, y, loops, n1, n2


def inputs(b, use_lap: bool, train: bool):
    x = b.x
    if use_lap:
        pe = b.x_lap
        if train:  # eigenvector sign ambiguity: random flip per graph & vector
            pe = pe * (torch.randint(0, 2, (b.num_graphs, pe.size(1))) * 2 - 1)[b.batch]
        x = torch.cat([x, pe], 1)
    return x


@torch.no_grad()
def predict(model, loader, use_lap, mu, sd):
    model.eval()
    P, Y, L, U = [], [], [], []
    for b in loader:
        out = model(inputs(b, use_lap, False), b.edge_index, b.batch, b.edge_attr, b.get("g"))
        P.append(out * sd + mu + b.base)
        Y.append(b.y), L.append(b.loops), U.append(b.uid)
    return [torch.cat(t).numpy() for t in (P, Y, L, U)]


def run(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    t_prep = time.time()
    tr, va, te, in_dim, g_dim, base, y, loops, n1, n2 = prepare(args)
    use_lap = "lap" in args.features.split("+")
    r_tr = torch.cat([d.y - d.base for d in tr])
    mu, sd = float(r_tr.mean()), float(r_tr.std())
    mk = lambda ds, sh: DataLoader(ds, batch_size=args.batch, shuffle=sh)
    tr_l, va_l, te_l = mk(tr, True), mk(va, False), mk(te, False)

    model = PeriodGNN(in_dim, args.model, args.hidden, args.layers, 0.0, "batch",
                      args.pool, g_dim, 1 if args.edge == "res" else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, history = float("inf"), None, []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        tot = 0.0
        for b in tr_l:
            opt.zero_grad()
            out = model(inputs(b, use_lap, True), b.edge_index, b.batch, b.edge_attr, b.get("g"))
            loss = F.mse_loss(out, (b.y - b.base - mu) / sd)
            loss.backward()
            opt.step()
            tot += loss.item() * b.num_graphs
        sched.step()
        p, yy, _, _ = predict(model, va_l, use_lap, mu, sd)
        val = float(np.abs(p - yy).mean())
        history.append({"epoch": epoch, "train_mse_std": tot / len(tr), "val_mae_log": val})
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        if args.verbose:
            print(f"ep {epoch:3d} train {tot/len(tr):.4f} val {val:.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
    model.load_state_dict(best_state)
    res = {"config": vars(args), "n_params": sum(p.numel() for p in model.parameters()),
           "prep_time_s": t0 - t_prep, "train_time_s": time.time() - t0, "history": history,
           "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    # the linear base model alone, on the same test graphs (e.g. "Hepp bound alone")
    if args.resid != "none":
        res["base_test"] = metrics(base[n2:], y[n2:], loops[n2:])
    for name, ld in [("val", va_l), ("test", te_l)]:
        p, yy, ll, uu = predict(model, ld, use_lap, mu, sd)
        res[name] = metrics(p, yy, ll)
    res["test_pred"] = {"pred": p.round(6).tolist(), "y": yy.round(6).tolist(),
                        "loops": ll.tolist(), "uid": uu.tolist()}
    return res


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="sage", choices=["gcn", "sage", "gin", "gine"])
    ap.add_argument("--features", default="cycle+lap+rwse")
    ap.add_argument("--edge", default="none", choices=["none", "res"])
    ap.add_argument("--gfeat", default="")
    ap.add_argument("--resid", default="L", choices=["none", "L", "hepp"])
    ap.add_argument("--featnorm", default="none", choices=["none", "global", "perL"])
    ap.add_argument("--pool", default="sum+mean", choices=["sum+mean", "sum", "mean", "mean+logn"])
    ap.add_argument("--split", default="grouped")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    assert (args.model == "gine") == (args.edge == "res"), "GINE <=> edge features"
    return args


def main():
    args = parse_args()
    res = run(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    t = res["test"]
    b = res.get("base_test", {}).get("mrel", float("nan"))
    print(f"{os.path.basename(args.out)}: test mrel={t['mrel']:.4f} r2_within={t['r2_within']:.4f} "
          f"base mrel={b:.4f} ({res['prep_time_s']:.0f}+{res['train_time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
