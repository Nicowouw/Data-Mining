"""Download, load and split the Elliptic Bitcoin transaction graph.

Raw files (mirrored by PyTorch Geometric, no Kaggle login needed):
  elliptic_txs_features.csv  : txId, timestep, 93 local feats, 72 aggregated feats (no header)
  elliptic_txs_classes.csv   : txId, class in {"1" (illicit), "2" (licit), "unknown"}
  elliptic_txs_edgelist.csv  : txId1, txId2  (directed: BTC flows from txId1 to txId2)
"""
from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "elliptic.npz"
URL = "https://data.pyg.org/datasets/elliptic"
FILES = ["elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv"]

# Temporal protocol from Weber et al. (2019): train on timesteps 1-34, test on 35-49.
TRAIN_END = 34
VAL_START = 30          # inner split for model selection: train 1-29, val 30-34
DARK_MARKET_SHUTDOWN = 43


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (RAW / f).exists():
            continue
        zpath = RAW / f"{f}.zip"
        print(f"downloading {f} ...")
        urllib.request.urlretrieve(f"{URL}/{f}.zip", zpath)
        with zipfile.ZipFile(zpath) as z:
            member = [m for m in z.namelist() if m.endswith(f)][0]
            (RAW / f).write_bytes(z.read(member))
        zpath.unlink()


@dataclass
class Elliptic:
    tx_id: np.ndarray       # [N] original transaction ids
    timestep: np.ndarray    # [N] 1..49
    x_local: np.ndarray     # [N, 93] local features (timestep column removed)
    x_agg: np.ndarray       # [N, 72] neighbourhood-aggregated features provided by Elliptic
    y: np.ndarray           # [N] 1 = illicit, 0 = licit, -1 = unknown
    edges: np.ndarray       # [2, E] directed edges as node indices (src -> dst)

    @property
    def x_all(self) -> np.ndarray:
        return np.hstack([self.x_local, self.x_agg])

    @property
    def num_nodes(self) -> int:
        return len(self.y)

    def mask(self, t_lo: int, t_hi: int, labeled: bool = True) -> np.ndarray:
        m = (self.timestep >= t_lo) & (self.timestep <= t_hi)
        return m & (self.y >= 0) if labeled else m

    @property
    def train_mask(self):
        return self.mask(1, TRAIN_END)

    @property
    def test_mask(self):
        return self.mask(TRAIN_END + 1, 49)


def load() -> Elliptic:
    if CACHE.exists():
        d = np.load(CACHE)
        return Elliptic(**{k: d[k] for k in d.files})
    download()
    feats = pd.read_csv(RAW / FILES[0], header=None)
    classes = pd.read_csv(RAW / FILES[1])
    edges = pd.read_csv(RAW / FILES[2])

    tx_id = feats[0].to_numpy()
    idx = pd.Series(np.arange(len(tx_id)), index=tx_id)
    cls = classes.set_index("txId")["class"].reindex(tx_id).astype(str).to_numpy()
    y = np.where(cls == "1", 1, np.where(cls == "2", 0, -1)).astype(np.int64)
    e = np.vstack([idx[edges["txId1"]].to_numpy(), idx[edges["txId2"]].to_numpy()]).astype(np.int64)

    data = Elliptic(
        tx_id=tx_id.astype(np.int64),
        timestep=feats[1].to_numpy().astype(np.int64),
        x_local=feats.iloc[:, 2:95].to_numpy(np.float32),
        x_agg=feats.iloc[:, 95:].to_numpy(np.float32),
        y=y,
        edges=e,
    )
    np.savez_compressed(CACHE, **data.__dict__)
    return data


if __name__ == "__main__":
    d = load()
    print(f"nodes={d.num_nodes:,} edges={d.edges.shape[1]:,} local={d.x_local.shape[1]} agg={d.x_agg.shape[1]}")
    print("labels:", {k: int((d.y == v).sum()) for k, v in [("illicit", 1), ("licit", 0), ("unknown", -1)]})
    same_t = (d.timestep[d.edges[0]] == d.timestep[d.edges[1]]).mean()
    print(f"edges within same timestep: {same_t:.4f}")
    print("train labeled:", int(d.train_mask.sum()), "test labeled:", int(d.test_mask.sum()))
