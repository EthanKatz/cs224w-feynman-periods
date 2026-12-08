"""Physics-inspired structural features for completed phi^4 graphs.

Motivation (see the blog post / milestone Section 4):
  * The period is an integral of 1/Psi^2, where Psi is the Kirchhoff
    (spanning-tree) polynomial of the graph.  For unit edge weights, the
    effective resistance R_e of an edge equals the probability that e lies in a
    uniformly random spanning tree, i.e. d log Psi / d x_e at x = 1.  So
    effective resistances are a cheap "first-order" summary of Psi.
  * A 3-vertex cut makes a completed graph a "product": its period factorises
    into the periods of the two sides.  4-vertex cuts are the next level of
    near-factorisation.  We count, per vertex, the cuts it belongs to.
  * The dataset files also ship cheap graph-level invariants (planarity, |Aut|,
    cut counts, distances, resistances, cycle counts) and the expensive Martin
    invariants; ``parse_graph_columns`` turns those into fixed-length vectors.

Used by ``dataset_final.py``.  Older features (cycles, LapPE, RWSE) live in
``data.py``.
"""
from __future__ import annotations

import numpy as np
from numba import njit

N_RES = 5        # node resistance block: mean, std, min, max of R_v., mean incident R_e
N_CUT = 2        # node cut block: log1p(#3-vertex cuts), log1p(#nontrivial 4-vertex cuts)
N_PHYS = 41      # cheap graph-level invariants from the data files
N_MARTIN = 2     # ln M[1], ln M[2]  (expensive)


# --------------------------------------------------------------------------
# Effective resistance
# --------------------------------------------------------------------------
def resistance_features(adj: np.ndarray, edges: np.ndarray):
    """Return (node block (n, N_RES), edge resistances (E,)) for a simple graph.

    R_uv = Lp_uu + Lp_vv - 2 Lp_uv with Lp the Laplacian pseudo-inverse.
    By Foster's theorem sum_e R_e = n - 1, a handy sanity check.
    """
    n = adj.shape[0]
    lap = np.diag(adj.sum(1)) - adj
    lp = np.linalg.pinv(lap)
    d = np.diag(lp)
    R = d[:, None] + d[None, :] - 2 * lp
    r_edge = R[edges[:, 0], edges[:, 1]]
    off = ~np.eye(n, dtype=bool)
    Roff = R[off].reshape(n, n - 1)
    inc = np.zeros(n)
    np.add.at(inc, edges[:, 0], r_edge)
    np.add.at(inc, edges[:, 1], r_edge)
    inc /= adj.sum(1)
    node = np.stack([Roff.mean(1), Roff.std(1), Roff.min(1), Roff.max(1), inc], 1)
    return node.astype(np.float32), r_edge.astype(np.float32)


# --------------------------------------------------------------------------
# Vertex cuts
# --------------------------------------------------------------------------
@njit(cache=True)
def _components(adj, removed):
    """Component sizes of the graph with ``removed`` vertices deleted."""
    n = adj.shape[0]
    comp = -np.ones(n, dtype=np.int64)
    sizes = np.zeros(n, dtype=np.int64)
    stack = np.zeros(n, dtype=np.int64)
    nc = 0
    for s in range(n):
        if removed[s] or comp[s] >= 0:
            continue
        top = 0
        stack[0] = s
        comp[s] = nc
        while top >= 0:
            v = stack[top]
            top -= 1
            sizes[nc] += 1
            for u in range(n):
                if adj[v, u] and not removed[u] and comp[u] < 0:
                    comp[u] = nc
                    top += 1
                    stack[top] = u
        nc += 1
    return sizes[:nc]


@njit(cache=True)
def _cut_counts(adj):
    """Per-vertex counts of 3-vertex cuts and nontrivial 4-vertex cuts.

    A 4-set is a *nontrivial* cut if removing it leaves >= 2 components of
    size >= 2 (removing the 4 neighbours of a vertex trivially isolates it).
    Also returns the graph-level number of 3-vertex cuts, which we check
    against the dataset's own column.
    """
    n = adj.shape[0]
    out = np.zeros((n, 2), dtype=np.int64)
    removed = np.zeros(n, dtype=np.bool_)
    n3 = 0
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                removed[a] = removed[b] = removed[c] = True
                if len(_components(adj, removed)) > 1:
                    n3 += 1
                    out[a, 0] += 1
                    out[b, 0] += 1
                    out[c, 0] += 1
                for d in range(c + 1, n):
                    removed[d] = True
                    sizes = _components(adj, removed)
                    if (sizes >= 2).sum() >= 2:
                        out[a, 1] += 1
                        out[b, 1] += 1
                        out[c, 1] += 1
                        out[d, 1] += 1
                    removed[d] = False
                removed[a] = removed[b] = removed[c] = False
    return out, n3


def cut_features(adj: np.ndarray):
    """(n, N_CUT) log1p cut-participation block and the number of 3-vertex cuts."""
    counts, n3 = _cut_counts(adj.astype(np.bool_))
    return np.log1p(counts).astype(np.float32), int(n3)


# --------------------------------------------------------------------------
# Graph-level invariants shipped in the dataset files
# --------------------------------------------------------------------------
def _nums(col: str, width: int | None = None) -> list[float]:
    """Comma-separated numbers, zero-padded to ``width`` (small graphs, L <= 4,
    have shorter edge-cut and cycle-count columns)."""
    v = [float(x) for x in col.split(",")]
    return v + [0.0] * (width - len(v)) if width else v


def parse_graph_columns(cols: list[str]):
    """Turn one row's extra columns into (phys (N_PHYS,), martin (N_MARTIN,)).

    Column order (from the file header): 6 planar?, 7 |Aut|, 8 #decompletions,
    9-10 planar decompletion info (skipped), 11 vertex cuts 3..5,
    12 edge cuts 6..14, 13 2-component edge cuts 6..14, 14 radius,
    15 diameter, 16 mean distance, 17 resistance mean/std/min/max,
    18 connected-cycle counts, 19 ln M1, ln M2.
    """
    phys = ([float(cols[6]), np.log(float(cols[7])), np.log1p(float(cols[8]))]
            + list(np.log1p(_nums(cols[11]))) + list(np.log1p(_nums(cols[12], 5)))
            + list(np.log1p(_nums(cols[13], 5))) + [float(cols[14]), float(cols[15]),
                                                 float(cols[16])]
            + _nums(cols[17]) + list(np.log1p(_nums(cols[18], 18))))
    assert len(phys) == N_PHYS, len(phys)
    martin = _nums(cols[19])
    return np.array(phys, np.float32), np.array(martin, np.float32), int(_nums(cols[11])[0])
