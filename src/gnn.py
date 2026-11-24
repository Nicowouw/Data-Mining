"""Graph neural networks for illicit-transaction detection.

Models (all 2 message-passing layers, hidden 64, weighted CE 0.3/0.7 as in Weber et al.):
  MLP        - no graph, same features (isolates the value of message passing)
  GCN        - Kipf & Welling 2017, undirected
  GraphSAGE  - Hamilton et al. 2017, undirected mean aggregation
  GAT        - Velickovic et al. 2018, undirected attention
  DirSAGE    - direction-aware SAGE (cf. Dir-GNN, Rossi et al. 2023):
               h' = W_self h + W_in mean_{u->v} h_u + W_out mean_{v->w} h_w
               i.e. separate weights for "where the money came from" vs "where it went".

Protocol: model selection (epoch count) on an inner temporal split train 1-29 / val 30-34,
then retrain on 1-34 for that many epochs and test on 35-49. 5 seeds.
Transductive: test nodes' features are visible during message passing, their labels never are.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from .data import ROOT, TRAIN_END, VAL_START, load
from .metrics import evaluate, per_timestep_f1

torch.set_num_threads(max(1, torch.get_num_threads()))
OUT = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS = 200
HIDDEN = 64


class MLP(nn.Module):
    def __init__(self, d_in, h=HIDDEN, p=0.3):
        super().__init__()
        self.l1, self.l2, self.out, self.p = nn.Linear(d_in, h), nn.Linear(h, h), nn.Linear(h, 2), p

    def embed(self, x, *_):
        x = F.dropout(F.relu(self.l1(x)), self.p, self.training)
        return F.relu(self.l2(x))

    def forward(self, x, *a):
        return self.out(F.dropout(self.embed(x, *a), self.p, self.training))


class GNN(nn.Module):
    def __init__(self, kind, d_in, h=HIDDEN, p=0.3):
        super().__init__()
        self.kind, self.p = kind, p
        if kind == "GCN":
            self.c1, self.c2 = GCNConv(d_in, h), GCNConv(h, h)
        elif kind == "GraphSAGE":
            self.c1, self.c2 = SAGEConv(d_in, h), SAGEConv(h, h)
        elif kind == "GAT":
            self.c1, self.c2 = GATConv(d_in, h // 4, heads=4), GATConv(h, h // 4, heads=4)
        elif kind == "DirSAGE":
            self.c1_in, self.c1_out = SAGEConv(d_in, h), SAGEConv(d_in, h, root_weight=False)
            self.c2_in, self.c2_out = SAGEConv(h, h), SAGEConv(h, h, root_weight=False)
        self.skip = nn.Linear(d_in, h)      # residual from raw features (Skip-GCN style)
        self.out = nn.Linear(h, 2)

    def _layer(self, i, x, ei_und, ei_dir):
        if self.kind == "DirSAGE":
            a, b = (self.c1_in, self.c1_out) if i == 1 else (self.c2_in, self.c2_out)
            return a(x, ei_dir) + b(x, ei_dir.flip(0))   # in-neighbours + out-neighbours
        return (self.c1 if i == 1 else self.c2)(x, ei_und)

    def embed(self, x, ei_und, ei_dir):
        h = F.relu(self._layer(1, x, ei_und, ei_dir))
        h = F.dropout(h, self.p, self.training)
        return F.relu(self._layer(2, h, ei_und, ei_dir) + self.skip(x))

    def forward(self, x, ei_und, ei_dir):
        return self.out(F.dropout(self.embed(x, ei_und, ei_dir), self.p, self.training))


def make(kind, d_in):
    return MLP(d_in) if kind == "MLP" else GNN(kind, d_in)


def prepare(d):
    x = d.x_all.astype(np.float32)
    tr = d.mask(1, TRAIN_END, labeled=False)
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    x = torch.tensor((x - mu) / sd)
    ei_dir = torch.tensor(d.edges)                 # message u -> v aggregates v's in-neighbours
    ei_und = to_undirected(ei_dir)
    y = torch.tensor(d.y)
    return x, ei_und, ei_dir, y


def train(kind, x, ei_und, ei_dir, y, train_mask, epochs, seed, val_mask=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make(kind, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    w = torch.tensor([0.3, 0.7])
    tm = torch.tensor(train_mask)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei_und, ei_dir)[tm], y[tm], weight=w)
        loss.backward()
        opt.step()
        if val_mask is not None and (ep % 5 == 0):
            p = predict(model, x, ei_und, ei_dir)
            hist.append((ep, evaluate(y.numpy()[val_mask], p[val_mask])["f1"]))
    return model, hist


@torch.no_grad()
def predict(model, x, ei_und, ei_dir):
    model.eval()
    return F.softmax(model(x, ei_und, ei_dir), 1)[:, 1].numpy()


def main(kinds=("DirSAGE", "GraphSAGE", "GCN", "MLP", "GAT")):
    d = load()
    x, ei_und, ei_dir, y = prepare(d)
    te = d.test_mask
    rows, curves = [], {}
    for kind in kinds:
        t0 = time.time()
        # 1) epoch selection on the inner temporal split
        _, hist = train(kind, x, ei_und, ei_dir, y, d.mask(1, VAL_START - 1), MAX_EPOCHS, 0,
                        val_mask=d.mask(VAL_START, TRAIN_END))
        best_ep, best_val = max(hist, key=lambda h: h[1])
        # 2) retrain on 1-34 with 5 seeds
        res, probs = [], []
        for s in SEEDS:
            model, _ = train(kind, x, ei_und, ei_dir, y, d.train_mask, best_ep, s)
            p = predict(model, x, ei_und, ei_dir)
            res.append(evaluate(d.y[te], p[te]))
            probs.append(p)
            if kind == "DirSAGE" and s == 0:
                with torch.no_grad():
                    model.eval()
                    np.save(OUT / "dirsage_embeddings.npy", model.embed(x, ei_und, ei_dir).numpy())
                    torch.save(model.state_dict(), OUT / "dirsage.pt")
        p_mean = np.mean(probs, 0)
        np.save(OUT / f"gnn_prob_{kind}.npy", p_mean)
        r = pd.DataFrame(res)
        row = {"model": kind, "features": "AF", "best_epoch": best_ep, "val_f1": best_val}
        for k in r.columns:
            row[k], row[k + "_std"] = r[k].mean(), r[k].std(ddof=0)
        rows.append(row)
        curves[f"{kind} | AF"] = per_timestep_f1(d.y[te], p_mean[te], d.timestep[te])
        print(f"{kind:10s} ep={best_ep:3d} val={best_val:.3f} P={row['precision']:.3f} R={row['recall']:.3f} "
              f"F1={row['f1']:.3f}±{row['f1_std']:.3f} AUPRC={row['auprc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gnn_results.csv", index=False)
    (OUT / "gnn_per_timestep.json").write_text(json.dumps(curves, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--timing":
        d = load()
        x, ei_und, ei_dir, y = prepare(d)
        for k in ["MLP", "GCN", "GraphSAGE", "GAT", "DirSAGE"]:
            t0 = time.time()
            train(k, x, ei_und, ei_dir, y, d.train_mask, 3, 0)
            print(k, f"{(time.time()-t0)/3:.2f}s/epoch", flush=True)
    else:
        main()
