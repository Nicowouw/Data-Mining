"""Fig 4: poster leaderboard (illicit F1 on test timesteps 35-49, mean +- std over 5 seeds)."""
import pandas as pd

from .data import ROOT
from .style import INK2, SERIES, plt, save

PICK = [  # (model, features, poster label, family)
    ("LogReg", "AF", "Logistic regression", "Feature-based"),
    ("RandomForest", "AF", "Random forest (Weber et al. setup)", "Feature-based"),
    ("LightGBM", "AF", "LightGBM", "Feature-based"),
    ("LightGBM", "AF+Graph", "LightGBM + our direction-aware features", "Feature-based"),
    ("MLP", "AF", "MLP (no graph)", "GNN"),
    ("GCN", "AF", "GCN", "GNN"),
    ("GraphSAGE", "AF", "GraphSAGE", "GNN"),
    ("GAT", "AF", "GAT", "GNN"),
    ("DirSAGE", "AF", "DirSAGE (direction-aware GNN)", "GNN"),
    ("LightGBM", "AF+Graph+Emb (naive)", "LightGBM + GNN embeddings (naive, leaks)", "Hybrid"),
    ("RandomForest", "AF+Graph+GNN score (OOF)", "Random forest + out-of-fold GNN score", "Hybrid"),
]
COLORS = {"Feature-based": SERIES[0], "GNN": SERIES[1], "Hybrid": SERIES[2]}


def main():
    r = pd.concat([pd.read_csv(ROOT / "results" / n) for n in ["classic_results.csv", "gnn_results.csv", "hybrid_results.csv"]])
    rows = []
    for m, f, lab, fam in PICK:
        x = r[(r.model == m) & (r.features == f)].iloc[0]
        rows.append((lab, fam, x.f1, x.f1_std))
    df = pd.DataFrame(rows, columns=["label", "family", "f1", "std"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    y = list(range(len(df)))[::-1]
    for fam, c in COLORS.items():
        s = df[df.family == fam]
        ax.barh([y[i] for i in s.index], s.f1, xerr=s["std"], color=c, height=0.62, label=fam,
                error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for i, row in df.iterrows():
        ax.text(row.f1 + row["std"] + 0.01, y[i], f"{row.f1:.3f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, df.label)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Illicit-class F1 on test timesteps 35-49 (mean ± std, 5 seeds)")
    ax.set_title("Trees with graph features beat every GNN", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    save(fig, "fig4_leaderboard.png")


if __name__ == "__main__":
    main()
