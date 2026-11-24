"""Hand-crafted, direction-aware graph features for tree models.

Bitcoin edges are directed (money flows src -> dst). The 72 Elliptic "aggregated"
features summarise the undirected 1-hop neighbourhood. Here we add:
  * structural features: in/out degree, 2-hop in/out reach, PageRank, fan-in/fan-out ratio
  * direction-aware message passing: mean of local features over in-neighbours
    (where the money came from) and over out-neighbours (where it went), 1 and 2 hops.
This is a SIGN-style precomputation (Frasca et al., 2020), so any classifier can use it.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import ROOT, Elliptic

CACHE = ROOT / "data" / "graph_feats.npz"


def _row_norm(a: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
    return sp.diags(inv) @ a


def pagerank(a: sp.csr_matrix, alpha: float = 0.85, iters: int = 50) -> np.ndarray:
    n = a.shape[0]
    p = _row_norm(a).T.tocsr()
    dangling = np.asarray(a.sum(1)).ravel() == 0
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = alpha * (p @ r + r[dangling].sum() / n) + (1 - alpha) / n
    return r


def build(d: Elliptic) -> tuple[np.ndarray, list[str]]:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z["x"], list(z["names"])
    n = d.num_nodes
    src, dst = d.edges
    a_out = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))   # i -> j
    a_in = a_out.T.tocsr()                                                  # j <- i
    a_und = ((a_out + a_in) > 0).astype(np.float64)

    out_deg = np.asarray(a_out.sum(1)).ravel()
    in_deg = np.asarray(a_in.sum(1)).ravel()
    out2 = np.asarray((a_out @ a_out).sum(1)).ravel()
    in2 = np.asarray((a_in @ a_in).sum(1)).ravel()
    pr = pagerank(a_out) * n
    pr_rev = pagerank(a_in) * n
    struct = np.column_stack([
        in_deg, out_deg, in2, out2, np.log1p(pr), np.log1p(pr_rev),
        (in_deg + 1) / (out_deg + 1),
        (in_deg == 0).astype(float), (out_deg == 0).astype(float),
    ])
    names = ["in_deg", "out_deg", "in_2hop", "out_2hop", "log_pagerank", "log_pagerank_rev",
             "fanin_fanout_ratio", "is_source", "is_sink"]

    x = d.x_local.astype(np.float64)
    blocks = [struct]
    for tag, a in [("in", a_in), ("out", a_out)]:
        an = _row_norm(a)
        h1 = an @ x
        h2 = an @ h1
        blocks += [h1, h2]
        names += [f"{tag}1_L{i}" for i in range(x.shape[1])] + [f"{tag}2_L{i}" for i in range(x.shape[1])]
    # neighbourhood heterogeneity: std of local feature 0..9 over undirected neighbours
    an = _row_norm(a_und)
    m1 = an @ x[:, :10]
    m2 = an @ (x[:, :10] ** 2)
    blocks.append(np.sqrt(np.clip(m2 - m1 ** 2, 0, None)))
    names += [f"nbr_std_L{i}" for i in range(10)]

    out = np.hstack(blocks).astype(np.float32)
    np.savez_compressed(CACHE, x=out, names=np.array(names))
    return out, names


if __name__ == "__main__":
    from .data import load
    x, names = build(load())
    print(x.shape, names[:9])
