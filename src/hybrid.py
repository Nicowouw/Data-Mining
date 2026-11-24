"""Hybrid: GNN embeddings as extra features for gradient boosting (cf. Weber et al. RF+EGCN).

Caveat (stated on the poster): the DirSAGE encoder was trained on the same t<=34 labels, so the
embeddings of *training* nodes are label-informed; test nodes never contribute labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .classic import SEEDS, make_model
from .data import ROOT, load
from .features import build
from .metrics import evaluate

OUT = ROOT / "results"


def main():
    d = load()
    g, _ = build(d)
    emb = np.load(OUT / "dirsage_embeddings.npy")
    sets = {"AF+Emb": np.hstack([d.x_all, emb]), "AF+Graph+Emb": np.hstack([d.x_all, g, emb])}
    rows = []
    tr, te = d.train_mask, d.test_mask
    for fs, x in sets.items():
        for m in ["RandomForest", "LightGBM"]:
            res = [evaluate(d.y[te], make_model(m, s).fit(x[tr], d.y[tr]).predict_proba(x[te])[:, 1]) for s in SEEDS]
            r = pd.DataFrame(res)
            row = {"model": m, "features": fs, "n_feats": x.shape[1]}
            for k in r.columns:
                row[k], row[k + "_std"] = r[k].mean(), r[k].std(ddof=0)
            rows.append(row)
            print(f"{m:12s} {fs:13s} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}±{row['f1_std']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "hybrid_results.csv", index=False)


if __name__ == "__main__":
    main()
