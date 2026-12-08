"""Dataset for the final experiments: all node, edge and graph-level features.

Extends ``data.py`` (which built the milestone cache) with
  * node blocks  x_cycle, x_lap, x_rwse            (from data.py)
                 x_res  (effective resistance)       (physics_features.py)
                 x_cut  (3-/4-vertex-cut participation)
  * edge feature edge_res  (effective resistance = spanning-tree probability)
  * graph level  log_hepp, g_phys (cheap file invariants), g_martin (expensive)
and L = 13.  L = 13 has 755,643 graphs; we use a uniform random sample of
``N_L13`` of them as a pure extrapolation *test* set (never trained on).

Caches one file per loop order in data/processed/final_L{L}.pt.
Run ``python code/dataset_final.py`` to build everything (~several minutes).

Splits:
  grouped            80/10/10 over L <= 12, grouped by period value (data.py)
  ex<A>-<B>          train/val on L <= A (grouped val), test on all L = B
"""
from __future__ import annotations

import bz2
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import EDGE_RE, PROC_DIR, cycle_features, grouped_split, laplacian_pe, raw_path, rwse  # noqa: E402
from physics_features import cut_features, parse_graph_columns, resistance_features  # noqa: E402

N_L13 = 50_000
SAMPLE_SEED = 0


def iter_lines(loops: int):
    path = raw_path(loops)
    opener = bz2.open if path.endswith(".bz2") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#") and line.strip():
                yield line


def build_row(line: str) -> Data:
    """Parse one data line and compute every feature."""
    cols = [c.strip() for c in line.split(";")]
    edges = np.array([(int(a), int(b)) for a, b in EDGE_RE.findall(cols[4])], dtype=np.int64)
    n = int(edges.max()) + 1
    L = int(cols[5])
    assert n == L + 2 and len(edges) == 2 * n
    adj = np.zeros((n, n))
    adj[edges[:, 0], edges[:, 1]] = adj[edges[:, 1], edges[:, 0]] = 1
    assert (adj.sum(1) == 4).all()
    x_res, r_edge = resistance_features(adj, edges)
    x_cut, n3 = cut_features(adj)
    phys, martin, n3_file = parse_graph_columns(cols)
    period = float(cols[2])
    return Data(
        edge_index=torch.from_numpy(np.concatenate([edges, edges[:, ::-1]], 0).T.copy()),
        edge_res=torch.from_numpy(np.concatenate([r_edge, r_edge])[:, None]),
        num_nodes=n,
        x_cycle=torch.from_numpy(cycle_features(adj)),
        x_lap=torch.from_numpy(laplacian_pe(adj)),
        x_rwse=torch.from_numpy(rwse(adj)),
        x_res=torch.from_numpy(x_res),
        x_cut=torch.from_numpy(x_cut),
        g_phys=torch.from_numpy(phys)[None],
        g_martin=torch.from_numpy(martin)[None],
        log_hepp=torch.tensor([np.log(float(cols[1]))], dtype=torch.float32),
        y=torch.tensor([np.log(period)], dtype=torch.float32),
        loops=torch.tensor([L]),
        rel_unc=torch.tensor([float(cols[3]) / period], dtype=torch.float32),
        n3cut=torch.tensor([n3]), n3cut_file=torch.tensor([n3_file]),
        group=zlib.crc32(cols[2].encode()),
    )


def build_loop(L: int, procs: int = 8) -> list[Data]:
    path = os.path.join(PROC_DIR, f"final_L{L}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    lines = list(iter_lines(L))
    if L == 13:  # uniform random test sample (the L=13 file is complete)
        rng = np.random.default_rng(SAMPLE_SEED)
        keep = np.sort(rng.choice(len(lines), N_L13, replace=False))
        lines = [lines[i] for i in keep]
    with Pool(procs) as pool:
        data = pool.map(build_row, lines, chunksize=256)
    torch.save(data, path)
    print(f"L={L:2d}: {len(data)} graphs -> {path}", flush=True)
    return data


def load_final(max_loops: int = 13) -> list[Data]:
    """All graphs with 3 <= L <= max_loops; d.uid is the index in this list."""
    os.makedirs(PROC_DIR, exist_ok=True)
    data = []
    for L in range(3, max_loops + 1):
        data.extend(build_loop(L))
    for i, d in enumerate(data):
        d.uid = i
    return data


def make_split(data: list[Data], spec: str, seed: int = 0):
    """Return (train, val, test) index arrays for a split spec (see module doc)."""
    loops = np.array([int(d.loops) for d in data])
    if spec == "grouped":
        sub = np.where(loops <= 12)[0]
        tr, va, te = grouped_split([data[i] for i in sub], seed=seed)
        return sub[tr], sub[va], sub[te]
    a, b = (int(x) for x in spec[2:].split("-"))
    groups = np.array([d.group for d in data])
    low = np.where(loops <= a)[0]
    ug = np.unique(groups[low])
    np.random.default_rng(seed).shuffle(ug)
    val_g = set(ug[: int(0.1 * len(ug))])
    is_val = np.array([groups[i] in val_g for i in low])
    return low[~is_val], low[is_val], np.where(loops == b)[0]


if __name__ == "__main__":
    ds = load_final()
    bad = sum(int(d.n3cut) != int(d.n3cut_file) for d in ds)
    print(f"{len(ds)} graphs; 3-vertex-cut count mismatches vs file: {bad}")
    for s in ["grouped", "ex10-11", "ex10-12", "ex11-12", "ex12-13"]:
        print(s, [len(x) for x in make_split(ds, s)])
