"""Feature-based baselines: LogReg / RF / XGBoost / LightGBM on LF, AF, AF+Graph features.

Protocol: train on labeled txs of timesteps 1-34, test on 35-49, threshold 0.5,
metric = illicit-class precision/recall/F1 (Weber et al., 2019). Mean +- std over 5 seeds.
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ROOT, load
from .features import build
from .metrics import evaluate, per_timestep_f1

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]
OUT = ROOT / "results"


def make_model(name: str, seed: int):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, random_state=seed))
    if name == "RandomForest":   # Weber et al. setting
        return RandomForestClassifier(n_estimators=100, max_features=50, n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.5, n_jobs=-1, random_state=seed, verbosity=0)
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.5, random_state=seed, verbose=-1)
    raise ValueError(name)


def feature_sets(d):
    g, _ = build(d)
    return {"LF": d.x_local, "AF": d.x_all, "AF+Graph": np.hstack([d.x_all, g])}


def main():
    d = load()
    tr, te = d.train_mask, d.test_mask
    rows, curves = [], {}
    for fs_name, x in feature_sets(d).items():
        for m in ["LogReg", "RandomForest", "XGBoost", "LightGBM"]:
            seeds = SEEDS[:1] if m == "LogReg" else SEEDS
            res, probs = [], []
            for s in seeds:
                clf = make_model(m, s).fit(x[tr], d.y[tr])
                p = clf.predict_proba(x[te])[:, 1]
                res.append(evaluate(d.y[te], p))
                probs.append(p)
            r = pd.DataFrame(res)
            row = {"model": m, "features": fs_name, "n_feats": x.shape[1]}
            for k in r.columns:
                row[k] = r[k].mean()
                row[k + "_std"] = r[k].std(ddof=0)
            rows.append(row)
            curves[f"{m} | {fs_name}"] = per_timestep_f1(d.y[te], np.mean(probs, 0), d.timestep[te])
            print(f"{m:12s} {fs_name:9s} P={row['precision']:.3f} R={row['recall']:.3f} "
                  f"F1={row['f1']:.3f}±{row['f1_std']:.3f} AUPRC={row['auprc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "classic_results.csv", index=False)
    (OUT / "classic_per_timestep.json").write_text(json.dumps(curves, indent=1))


if __name__ == "__main__":
    main()
