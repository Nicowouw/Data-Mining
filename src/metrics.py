from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def evaluate(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "micro_f1": f1_score(y_true, pred, average="micro"),
        "auprc": average_precision_score(y_true, prob),
    }


def per_timestep_f1(y_true, prob, timestep, threshold: float = 0.5) -> dict[int, float]:
    out = {}
    for t in np.unique(timestep):
        m = timestep == t
        out[int(t)] = float(f1_score(y_true[m], (prob[m] >= threshold).astype(int), zero_division=0))
    return out
