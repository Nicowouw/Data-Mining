"""Exploratory analysis: temporal label distribution, homophily, degree structure."""
from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd

from .data import DARK_MARKET_SHUTDOWN, ROOT, TRAIN_END, load
from .style import ILLICIT, INK2, LICIT, MUTED, UNKNOWN, plt, save


def main():
    d = load()
    t = d.timestep
    df = pd.DataFrame({"t": t, "y": d.y})
    per_t = df.groupby("t")["y"].value_counts().unstack(fill_value=0).rename(columns={-1: "unknown", 0: "licit", 1: "illicit"})
    per_t["illicit_rate"] = per_t["illicit"] / (per_t["illicit"] + per_t["licit"])

    # ---- Fig 1: labeled transactions per timestep --------------------------------------
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ts = per_t.index.to_numpy()
    ax.bar(ts, per_t["licit"], color=LICIT, width=0.8, label="Licit", edgecolor="#fcfcfb", linewidth=1)
    ax.bar(ts, per_t["illicit"], bottom=per_t["licit"], color=ILLICIT, width=0.8, label="Illicit",
           edgecolor="#fcfcfb", linewidth=1)
    ax.axvline(TRAIN_END + 0.5, color=MUTED, ls="--", lw=1.2)
    ax.text(TRAIN_END + 0.7, ax.get_ylim()[1] * 0.95, "train | test", color=INK2, va="top", fontsize=10)
    ax.axvline(DARK_MARKET_SHUTDOWN - 0.5, color=INK2, ls=":", lw=1.2)
    ax.text(DARK_MARKET_SHUTDOWN - 0.3, ax.get_ylim()[1] * 0.8, "dark market\nshutdown", color=INK2, va="top", fontsize=10)
    ax.set_xlabel("Timestep (~2 weeks each)")
    ax.set_ylabel("Labeled transactions")
    ax.set_title("Labeled Bitcoin transactions per timestep")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.0))
    ax.set_xlim(0.3, 49.7)
    save(fig, "fig1_timeline.png")

    # ---- Homophily on labeled-labeled edges ---------------------------------------------
    s, o = d.edges
    ys, yo = d.y[s], d.y[o]
    both = (ys >= 0) & (yo >= 0)
    pairs = pd.crosstab(pd.Series(ys[both], name="src"), pd.Series(yo[both], name="dst"))
    edge_homophily = float((ys[both] == yo[both]).mean())
    # class-conditional: fraction of an illicit node's labeled neighbours that are illicit
    nbr_stats = {}
    und = np.concatenate([d.edges, d.edges[::-1]], axis=1)
    lab = (d.y[und[0]] >= 0) & (d.y[und[1]] >= 0)
    u, v = und[:, lab]
    for c, name in [(1, "illicit"), (0, "licit")]:
        m = d.y[u] == c
        nbr_stats[name] = float((d.y[v[m]] == c).mean())
    base_illicit = float((d.y == 1).sum() / (d.y >= 0).sum())

    # ---- Degree structure -----------------------------------------------------------------
    n = d.num_nodes
    out_deg = np.bincount(s, minlength=n)
    in_deg = np.bincount(o, minlength=n)
    deg_tbl = {}
    for c, name in [(1, "illicit"), (0, "licit"), (-1, "unknown")]:
        m = d.y == c
        deg_tbl[name] = {"in_mean": float(in_deg[m].mean()), "out_mean": float(out_deg[m].mean()),
                         "in_median": float(np.median(in_deg[m])), "out_median": float(np.median(out_deg[m])),
                         "isolated_frac": float(((in_deg + out_deg)[m] == 0).mean())}

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, deg, title in [(axes[0], in_deg, "In-degree (inputs from)"), (axes[1], out_deg, "Out-degree (pays to)")]:
        bins = np.arange(0, 12)
        for c, name, col in [(0, "Licit", LICIT), (1, "Illicit", ILLICIT)]:
            vals = np.clip(deg[d.y == c], 0, 10)
            h = np.bincount(vals, minlength=11)[:11] / len(vals)
            off = -0.2 if c == 0 else 0.2
            ax.bar(bins[:-1] + off, h, width=0.38, color=col, label=name)
        ax.set_xticks(range(11), [str(i) for i in range(10)] + ["10+"])
        ax.set_title(title)
        ax.set_xlabel("Degree")
    axes[0].set_ylabel("Share of class")
    axes[0].legend()
    save(fig, "fig2_degree.png")

    # ---- Fig 3: an illicit neighbourhood -------------------------------------------------
    g = nx.DiGraph()
    g.add_edges_from(d.edges.T.tolist())
    gu = g.to_undirected(as_view=False)
    ill = np.where(d.y == 1)[0]
    # pick the illicit node with the largest 2-hop neighbourhood under 120 nodes
    best, best_sz = None, 0
    rng = np.random.default_rng(0)
    for i in rng.choice(ill, 600, replace=False):
        if int(i) not in gu:
            continue
        sub = nx.ego_graph(gu, int(i), radius=2)
        if best_sz < sub.number_of_nodes() <= 120 and sum(d.y[list(sub.nodes)] == 1) >= 5:
            best, best_sz = int(i), sub.number_of_nodes()
    sub = g.subgraph(nx.ego_graph(gu, best, radius=2).nodes)
    pos = nx.spring_layout(sub, seed=3, k=0.35)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.grid(False)
    ax.axis("off")
    colors = [ILLICIT if d.y[x] == 1 else LICIT if d.y[x] == 0 else UNKNOWN for x in sub.nodes]
    sizes = [260 if x == best else 70 for x in sub.nodes]
    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#c3c2b7", width=0.8, arrowsize=7)
    nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=colors, node_size=sizes, edgecolors="#fcfcfb", linewidths=1)
    for col, name in [(ILLICIT, "Illicit"), (LICIT, "Licit"), (UNKNOWN, "Unknown")]:
        ax.scatter([], [], c=col, s=50, label=name)
    ax.legend(loc="lower left")
    ax.set_title(f"2-hop neighbourhood of an illicit transaction (t={d.timestep[best]})")
    save(fig, "fig3_ego_illicit.png")

    stats = {
        "nodes": int(n), "edges": int(d.edges.shape[1]),
        "labels": {"illicit": int((d.y == 1).sum()), "licit": int((d.y == 0).sum()), "unknown": int((d.y == -1).sum())},
        "illicit_rate_labeled": base_illicit,
        "edge_homophily_labeled": edge_homophily,
        "same_class_neighbour_frac": nbr_stats,
        "edge_label_pairs(src->dst; 0 licit,1 illicit)": {f"{a}->{b}": int(pairs.loc[a, b]) for a in pairs.index for b in pairs.columns},
        "degree": deg_tbl,
        "illicit_rate_by_timestep": per_t["illicit_rate"].round(4).to_dict(),
        "ego_example_node": best,
    }
    (ROOT / "results" / "eda.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "illicit_rate_by_timestep"}, indent=2))


if __name__ == "__main__":
    main()
