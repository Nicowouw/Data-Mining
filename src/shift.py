"""Why does detection collapse after the dark-market shutdown (t=43)?

Model-agnostic diagnostic: for every labeled test transaction, find its k=5 nearest labeled
*training* transactions (standardised local features) and record the share that are illicit.
If post-shutdown illicit transactions have mostly licit look-alikes in training, no model trained
on the past can flag them: the behaviour is new, not just mis-modelled.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .data import DARK_MARKET_SHUTDOWN, ROOT, TRAIN_END, load
from .style import ILLICIT, INK2, LICIT, MUTED, plt, save

K = 5


def main():
    d = load()
    tr = d.train_mask
    sc = StandardScaler().fit(d.x_local[tr])
    nn = NearestNeighbors(n_neighbors=K).fit(sc.transform(d.x_local[tr]))
    ytr = d.y[tr]
    out = {"illicit": {}, "licit": {}, "n_illicit": {}}
    for t in range(TRAIN_END + 1, 50):
        for c, name in [(1, "illicit"), (0, "licit")]:
            m = (d.timestep == t) & (d.y == c)
            if m.sum() == 0:
                continue
            _, idx = nn.kneighbors(sc.transform(d.x_local[m]))
            out[name][t] = float((ytr[idx] == 1).mean())
        out["n_illicit"][t] = int(((d.timestep == t) & (d.y == 1)).sum())
    te = d.timestep > TRAIN_END
    for period, mm in [("pre", te & (d.timestep < DARK_MARKET_SHUTDOWN)), ("post", d.timestep >= DARK_MARKET_SHUTDOWN)]:
        m = mm & (d.y == 1)
        _, idx = nn.kneighbors(sc.transform(d.x_local[m]))
        out[f"illicit_{period}_shutdown"] = float((ytr[idx] == 1).mean())
    (ROOT / "results" / "shift.json").write_text(json.dumps(out, indent=1))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if "shutdown" in k})
    print("illicit:", {t: round(v, 2) for t, v in out["illicit"].items()})

    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name, col, lab in [("illicit", ILLICIT, "true illicit test txs"), ("licit", LICIT, "true licit test txs")]:
        s = out[name]
        ax.plot(list(s), list(s.values()), color=col, marker="o", ms=5, label=lab)
    ax.axvline(DARK_MARKET_SHUTDOWN - 0.5, color=MUTED, ls=":", lw=1.2)
    ax.text(DARK_MARKET_SHUTDOWN - 0.3, 1.0, "dark market shutdown", color=INK2, fontsize=10, va="top")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Test timestep")
    ax.set_ylabel(f"Illicit share among\n{K} nearest training txs")
    ax.set_title("After the shutdown, illicit transactions no longer resemble past illicit ones")
    ax.legend(loc="center left")
    save(fig, "fig6_shift.png")


if __name__ == "__main__":
    main()
