"""Explainability + demo bundle.

Fits LightGBM on AF+Graph (t<=34), computes exact TreeSHAP contributions (LightGBM pred_contrib)
for every node in the test period, aggregates them by feature family, and writes the compact
bundle that the Streamlit demo reads (data/demo/*).
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import ROOT, TRAIN_END, load
from .features import build
from .style import ILLICIT, INK2, LICIT, SERIES, plt, save

DEMO = ROOT / "data" / "demo"
OUT = ROOT / "results"


def family(name: str) -> str:
    if name.startswith("L"):
        return "Local tx features"
    if name.startswith("A"):
        return "Elliptic 1-hop aggregates"
    if name.startswith("in"):
        return "Ours: in-flow (where money came from)" if name[2] in "12" else "Ours: graph structure"
    if name.startswith("out"):
        return "Ours: out-flow (where money went)" if name[3] in "12" else "Ours: graph structure"
    if name.startswith("nbr_std"):
        return "Ours: neighbour heterogeneity"
    return "Ours: graph structure"


def main():
    DEMO.mkdir(parents=True, exist_ok=True)
    d = load()
    g, gnames = build(d)
    names = [f"L{i}" for i in range(93)] + [f"A{i}" for i in range(72)] + gnames
    x = np.hstack([d.x_all, g])
    clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.5, random_state=0, verbose=-1, n_jobs=8)
    clf.fit(x[d.train_mask], d.y[d.train_mask])
    prob = clf.predict_proba(x)[:, 1]

    test_nodes = np.where(d.timestep > TRAIN_END)[0]
    fams = sorted(set(family(n) for n in names))
    fam_idx = np.array([fams.index(family(n)) for n in names])
    top_k = 6
    top_feat = np.zeros((len(test_nodes), top_k), dtype=np.int32)
    top_val = np.zeros((len(test_nodes), top_k), dtype=np.float32)
    fam_contrib = np.zeros((len(test_nodes), len(fams)), dtype=np.float32)
    abs_sum = np.zeros(len(names))
    n_lab = 0
    for s in range(0, len(test_nodes), 5000):
        idx = test_nodes[s:s + 5000]
        c = clf.booster_.predict(x[idx], pred_contrib=True)[:, :-1]   # last column = bias
        order = np.argsort(-np.abs(c), 1)[:, :top_k]
        top_feat[s:s + len(idx)] = order
        top_val[s:s + len(idx)] = np.take_along_axis(c, order, 1)
        for f in range(len(fams)):
            fam_contrib[s:s + len(idx), f] = c[:, fam_idx == f].sum(1)
        lab = d.y[idx] >= 0
        abs_sum += np.abs(c[lab]).sum(0)
        n_lab += lab.sum()
    imp = abs_sum / n_lab
    fam_imp = pd.Series({f: imp[fam_idx == i].sum() for i, f in enumerate(fams)}).sort_values()
    feat_imp = pd.Series(imp, index=names).sort_values(ascending=False)
    fam_imp.to_csv(OUT / "shap_family_importance.csv")
    feat_imp.head(40).to_csv(OUT / "shap_top_features.csv")
    print(fam_imp.round(3).to_string())
    print(feat_imp.head(15).round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    cols = [SERIES[2] if f.startswith("Ours") else LICIT for f in fam_imp.index]
    ax.barh(fam_imp.index, fam_imp.values, color=cols, height=0.6)
    for i, v in enumerate(fam_imp.values):
        ax.text(v, i, f" {v:.2f}", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("Mean |SHAP| on test transactions (log-odds)")
    ax.set_title("Which feature families drive the illicit score?")
    save(fig, "fig7_shap_families.png")

    # ---- demo bundle ----------------------------------------------------------------------
    nodes = pd.DataFrame({"txId": d.tx_id, "t": d.timestep, "y": d.y, "p_lgbm": prob.astype(np.float32),
                          "in_deg": g[:, 0].astype(int), "out_deg": g[:, 1].astype(int)})
    nodes.to_csv(DEMO / "nodes.csv.gz", index_label="idx", compression="gzip")
    np.savez_compressed(DEMO / "explain.npz", nodes=test_nodes, top_feat=top_feat, top_val=top_val,
                        fam_contrib=fam_contrib, fams=np.array(fams), names=np.array(names))
    np.save(DEMO / "edges.npy", d.edges)
    print("demo bundle written to", DEMO)


if __name__ == "__main__":
    main()
