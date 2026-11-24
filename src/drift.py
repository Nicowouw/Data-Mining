"""Temporal robustness: what happens when the dark market shuts down (t=43)?

Compares three deployment strategies for LightGBM on AF+Graph features:
  static            train once on t<=34, predict every test timestep
  rolling           before predicting t, retrain on all labeled t' < t   (labels arrive 1 step late)
  rolling+recency   same, sample weight exp(-(t-1-t')/tau) emphasises recent behaviour
The shift diagnostic lives in src/shift.py.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import DARK_MARKET_SHUTDOWN, ROOT, TRAIN_END, load
from .features import build
from .metrics import evaluate
from .style import ILLICIT, INK2, MUTED, SERIES, plt, save

OUT = ROOT / "results"
TAU = 5.0


def lgbm(seed=0):
    return lgb.LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.5, random_state=seed, verbose=-1, n_jobs=6)


def main():
    d = load()
    g, _ = build(d)
    x = np.hstack([d.x_all, g])
    y, ts = d.y, d.timestep
    lab = y >= 0
    test_ts = range(TRAIN_END + 1, 50)

    static = lgbm().fit(x[d.train_mask], y[d.train_mask])
    rec = {k: {} for k in ["static", "rolling", "rolling+recency"]}
    preds = {k: np.zeros(len(y)) for k in rec}
    for t in test_ts:
        m = lab & (ts == t)
        hist = lab & (ts < t)
        preds["static"][m] = static.predict_proba(x[m])[:, 1]
        preds["rolling"][m] = lgbm().fit(x[hist], y[hist]).predict_proba(x[m])[:, 1]
        w = np.exp(-(t - 1 - ts[hist]) / TAU)
        preds["rolling+recency"][m] = lgbm().fit(x[hist], y[hist], sample_weight=w).predict_proba(x[m])[:, 1]
        for k in rec:
            rec[k][t] = evaluate(y[m], preds[k][m])
        print(t, {k: round(rec[k][t]["f1"], 3) for k in rec}, flush=True)

    te = d.test_mask
    before = te & (ts < DARK_MARKET_SHUTDOWN)
    after = te & (ts >= DARK_MARKET_SHUTDOWN)
    summary = []
    for k in rec:
        row = {"strategy": k}
        for name, m in [("all", te), ("pre_shutdown", before), ("post_shutdown", after)]:
            e = evaluate(y[m], preds[k][m])
            row.update({f"{name}_{mm}": e[mm] for mm in ["precision", "recall", "f1"]})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "drift_summary.csv", index=False)
    print(summary.round(3).to_string())

    json.dump({"per_timestep": {k: {str(t): v for t, v in r.items()} for k, r in rec.items()}},
              open(OUT / "drift.json", "w"), indent=1)

    plot()


def plot():
    """Redraw fig 5 from results/drift.json (no retraining)."""
    d = load()
    y, ts = d.y, d.timestep
    rec = {k: {int(t): v for t, v in r.items()} for k, r in json.load(open(OUT / "drift.json"))["per_timestep"].items()}
    tt = list(range(TRAIN_END + 1, 50))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, col in zip(rec, SERIES[:3]):
        ax.plot(tt, [rec[k][t]["f1"] for t in tt], color=col, marker="o", ms=5, label=k)
    for a in (ax, ax2):
        a.axvline(DARK_MARKET_SHUTDOWN - 0.5, color=MUTED, ls=":", lw=1.2)
    ax.text(DARK_MARKET_SHUTDOWN - 0.3, 1.02, "dark market shutdown", color=INK2, fontsize=10)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("Illicit F1")
    ax.set_title("Detection quality per test timestep, by deployment strategy")
    ax.legend(loc="lower left")
    n_ill = [int(((ts == t) & (y == 1)).sum()) for t in tt]
    ax2.bar(tt, n_ill, color=ILLICIT, width=0.7)
    ax2.set_ylabel("Illicit txs")
    ax2.set_xlabel("Timestep")
    ax2.set_xticks(tt)
    ax2.set_title("Illicit transactions per timestep (F1 is noisy where this is tiny)", fontsize=10, color=INK2)
    save(fig, "fig5_drift.png")



if __name__ == "__main__":
    import sys
    plot() if "--plot" in sys.argv else main()
