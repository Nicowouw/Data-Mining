"""Leakage-free hybrid: out-of-fold (OOF) GNN scores as a feature for LightGBM.

The naive hybrid (src/hybrid.py) feeds embeddings of a GNN trained on the same labels into the
trees; on training rows those embeddings already 'know' the label, so the trees over-trust them.
Here, training timesteps 1-34 are split into 5 contiguous blocks. For each block, DirSAGE is trained
on the other 4 blocks and scores the held-out block, so every training row gets a GNN score from a
model that never saw its label. Test rows use the GNN trained on all of 1-34 (results/gnn_prob_DirSAGE.npy).
Two features are added: the node's own GNN score and the mean GNN score of its neighbours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .classic import SEEDS, make_model
from .data import ROOT, TRAIN_END, load
from .features import build
from .gnn import predict, prepare, train
from .metrics import evaluate

OUT = ROOT / "results"
EPOCHS = 80   # selected for DirSAGE on the inner validation split (see gnn_results.csv)


def main():
    d = load()
    x, ei_und, ei_dir, y = prepare(d)
    blocks = np.array_split(np.arange(1, TRAIN_END + 1), 5)
    oof = np.load(OUT / "gnn_prob_DirSAGE.npy").copy()      # test rows: full-train model
    for b in blocks:
        hold = np.isin(d.timestep, b)
        fit_mask = d.train_mask & ~hold
        model, _ = train("DirSAGE", x, ei_und, ei_dir, y, fit_mask, EPOCHS, seed=0)
        oof[hold] = predict(model, x, ei_und, ei_dir)[hold]
        print("block", b[0], "-", b[-1], "done", flush=True)
    np.save(OUT / "dirsage_oof.npy", oof)

    n = d.num_nodes
    a = sp.csr_matrix((np.ones(d.edges.shape[1]), (d.edges[0], d.edges[1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(float)
    deg = np.asarray(a.sum(1)).ravel()
    nbr = (a @ oof) / np.maximum(deg, 1)
    g, _ = build(d)
    xs = np.hstack([d.x_all, g, oof[:, None], nbr[:, None]])
    tr, te = d.train_mask, d.test_mask
    rows = []
    for m in ["RandomForest", "LightGBM"]:
        res = [evaluate(d.y[te], make_model(m, s).fit(xs[tr], d.y[tr]).predict_proba(xs[te])[:, 1]) for s in SEEDS]
        r = pd.DataFrame(res)
        row = {"model": m, "features": "AF+Graph+GNN score (OOF)", "n_feats": xs.shape[1]}
        for k in r.columns:
            row[k], row[k + "_std"] = r[k].mean(), r[k].std(ddof=0)
        rows.append(row)
        print(f"{m:12s} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}±{row['f1_std']:.3f}", flush=True)
    old = pd.read_csv(OUT / "hybrid_results.csv")
    old = old[~old.features.str.contains("OOF")]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(OUT / "hybrid_results.csv", index=False)


if __name__ == "__main__":
    main()
