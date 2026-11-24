"""AML Investigator - interactive demo for the Elliptic Bitcoin project.

Run from the project root:   python -m streamlit run app/app.py
Requires the results bundle:  python -m src.explain   (after src.classic / src.gnn / src.drift)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
DEMO, RES = ROOT / "data" / "demo", ROOT / "results"
LICIT, ILLICIT, UNKNOWN, AQUA = "#2a78d6", "#eb6834", "#898781", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SHUTDOWN, TRAIN_END = 43, 34
LABEL = {1: "illicit", 0: "licit", -1: "unknown"}

st.set_page_config(page_title="AML Investigator | Elliptic", page_icon="🔎", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_bundle():
    nodes = pd.read_csv(DEMO / "nodes.csv.gz", index_col="idx")
    for k in ["DirSAGE", "GraphSAGE", "GCN", "GAT"]:          # GNN scores straight from the experiments
        p = RES / f"gnn_prob_{k}.npy"
        if p.exists():
            nodes[f"p_{k}"] = np.load(p).astype(np.float32)
    edges = np.load(DEMO / "edges.npy")
    ex = np.load(DEMO / "explain.npz", allow_pickle=True)
    explain = {k: ex[k] for k in ex.files}
    return nodes, edges, explain


@st.cache_resource
def load_graph():
    _, edges, _ = load_bundle()
    g = nx.DiGraph()
    g.add_edges_from(edges.T.tolist())
    return g, g.to_undirected(as_view=False), g.reverse(copy=True)


def read_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


def pretty(name: str) -> str:
    m = re.fullmatch(r"L(\d+)", name)
    if m:
        return f"Local feature #{m[1]}"
    m = re.fullmatch(r"A(\d+)", name)
    if m:
        return f"Elliptic neighbour aggregate #{m[1]}"
    m = re.fullmatch(r"(in|out)([12])_L(\d+)", name)
    if m:
        who = "payers" if m[1] == "in" else "recipients"
        return f"Local #{m[3]} averaged over {m[2]}-hop {who}"
    m = re.fullmatch(r"nbr_std_L(\d+)", name)
    if m:
        return f"Spread of local #{m[1]} among neighbours"
    return {"in_deg": "Number of input txs (in-degree)", "out_deg": "Number of output txs (out-degree)",
            "in_2hop": "2-hop upstream reach", "out_2hop": "2-hop downstream reach",
            "log_pagerank": "PageRank (money-flow centrality)", "log_pagerank_rev": "Reverse PageRank",
            "fanin_fanout_ratio": "Fan-in / fan-out ratio", "is_source": "Has no inputs",
            "is_sink": "Has no outputs"}.get(name, name)


def risk_color(p: float) -> str:
    """Diverging blue - gray - orange around the 0.5 decision threshold."""
    lo, mid, hi = np.array([42, 120, 214]), np.array([200, 199, 194]), np.array([235, 104, 52])
    c = mid + (hi - mid) * (p - 0.5) / 0.5 if p >= 0.5 else mid + (lo - mid) * (0.5 - p) / 0.5
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def style_fig(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=80, b=10), plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                      font=dict(family="system-ui, Segoe UI, sans-serif", color=INK2, size=13),
                      title=dict(y=0.98, yanchor="top", x=0.01),
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(linecolor="#c3c2b7", tickfont=dict(color=INK2))
    fig.update_yaxes(zeroline=False, tickfont=dict(color=INK2))
    return fig


if not (DEMO / "nodes.csv.gz").exists():
    st.error("Demo bundle missing. Run `python -m src.explain` from the project root first.")
    st.stop()

nodes, edges, explain = load_bundle()
G, G_und, G_rev = load_graph()
models = {"LightGBM + graph features": "p_lgbm"}
for k in ["DirSAGE", "GraphSAGE", "GCN", "GAT"]:
    if f"p_{k}" in nodes:
        models[f"{k} (GNN)"] = f"p_{k}"
pos_in_explain = {int(n): i for i, n in enumerate(explain["nodes"])}

st.title("🔎 AML Investigator: finding illicit Bitcoin flows with graph mining")
st.caption("Elliptic dataset: 203,769 transactions, 234,355 payment edges, 49 two-week timesteps. "
           "Models are trained on timesteps 1-34 and only meet the future (35-49) at test time.")

tab_data, tab_inv, tab_lb, tab_drift = st.tabs(
    ["① Problem & data", "② Investigator", "③ Model leaderboard", "④ Dark-market drift"])

# ------------------------------------------------------------------ tab 1
with tab_data:
    eda = read_json("eda.json")
    c = st.columns(4)
    c[0].metric("Transactions", f"{len(nodes):,}")
    c[1].metric("Payment edges", f"{edges.shape[1]:,}")
    c[2].metric("Unlabeled", f"{(nodes.y == -1).mean():.0%}")
    c[3].metric("Illicit among labeled", f"{(nodes.y == 1).sum() / (nodes.y >= 0).sum():.1%}")
    per_t = nodes.groupby("t")["y"].value_counts().unstack(fill_value=0)
    fig = go.Figure()
    fig.add_bar(x=per_t.index, y=per_t[0], name="Licit", marker_color=LICIT,
                marker_line=dict(color=SURFACE, width=1))
    fig.add_bar(x=per_t.index, y=per_t[1], name="Illicit", marker_color=ILLICIT,
                marker_line=dict(color=SURFACE, width=1))
    fig.update_layout(barmode="stack", title="Labeled transactions per timestep", bargap=0.2,
                      legend_traceorder="normal",
                      xaxis_title="Timestep (~2 weeks)", yaxis_title="Transactions")
    fig.add_vline(x=TRAIN_END + 0.5, line_dash="dash", line_color=MUTED, annotation_text="train | test")
    fig.add_vline(x=SHUTDOWN - 0.5, line_dash="dot", line_color=INK2, annotation_text="dark market shutdown")
    fig.update_yaxes(gridcolor=GRID)
    st.plotly_chart(style_fig(fig), width="stretch")
    if eda:
        sc = eda["same_class_neighbour_frac"]
        st.markdown(
            f"**Why is this hard for graph models?** Overall, {eda['edge_homophily_labeled']:.0%} of labeled edges "
            f"join two transactions of the same class, but that is driven by the licit majority. For an **illicit** "
            f"transaction, only **{sc['illicit']:.0%}** of its labeled neighbours are also illicit, against "
            f"{sc['licit']:.0%} for licit ones. Naively averaging neighbours dilutes the illicit signal.")

# ------------------------------------------------------------------ tab 2
with tab_inv:
    left, right = st.columns([1, 2.2])
    with left:
        model_name = st.selectbox("Model", list(models))
        col = models[model_name]
        t_sel = st.slider("Timestep", TRAIN_END + 1, 49, 42)
        thr = st.slider("Alert threshold", 0.05, 0.95, 0.5, 0.05)
        sub = nodes[nodes.t == t_sel]
        lab = sub[sub.y >= 0]
        flagged = sub[sub[col] >= thr]
        tp = int(((lab[col] >= thr) & (lab.y == 1)).sum())
        k = st.columns(3)
        k[0].metric("Alerts", f"{len(flagged):,}")
        k[1].metric("Precision", f"{tp / max(1, (lab[col] >= thr).sum()):.0%}", help="Measured on labeled txs only")
        k[2].metric("Recall", f"{tp / max(1, (lab.y == 1).sum()):.0%}", help="Share of true illicit txs caught")
        only_unknown = st.toggle("Only unlabeled txs (new leads)", False)
        q = flagged[flagged.y == -1] if only_unknown else flagged
        q = q.sort_values(col, ascending=False).head(200)
        table = q.assign(truth=q.y.map(LABEL), risk=q[col].round(3))[["txId", "risk", "truth", "in_deg", "out_deg"]]
        st.caption("Riskiest transactions at this timestep (click a row)")
        ev = st.dataframe(table, hide_index=True, width="stretch", height=300,
                          column_config={"risk": st.column_config.NumberColumn(format="%.3f"),
                                         "txId": st.column_config.NumberColumn(format="%d")},
                          on_select="rerun", selection_mode="single-row", key=f"tbl_{t_sel}_{col}_{thr}_{only_unknown}")
        rows = ev.selection.rows if ev is not None and ev.selection else []
        default_idx = int(q.index[0]) if len(q) else int(sub[col].idxmax())
        node = int(q.index[rows[0]]) if rows else default_idx
        hops = st.radio("Neighbourhood", [1, 2, 3], index=1, horizontal=True, format_func=lambda h: f"{h}-hop")
        direction = st.radio("Follow the money", ["both directions", "downstream (where it went)",
                                                  "upstream (where it came from)"])

    with right:
        r = nodes.loc[node]
        st.subheader(f"Transaction {int(r.txId)} · risk {r[col]:.2f} · ground truth: {LABEL[int(r.y)]}")
        gv = G_und if direction.startswith("both") else (G if direction.startswith("down") else G_rev)
        members = list(nx.ego_graph(gv, node, radius=hops).nodes) if node in gv else [node]
        if len(members) > 400:
            members = [node] + [m for m in members if m != node][:399]
        sg = G.subgraph(members)
        net = Network(height="470px", width="100%", directed=True, bgcolor=SURFACE, font_color=INK,
                      cdn_resources="in_line")
        net.toggle_physics(False)   # fixed, precomputed layout: instant and stable during a live demo
        layout = nx.kamada_kawai_layout(sg.to_undirected()) if len(members) > 1 else {node: (0.0, 0.0)}
        for n in members:
            rr = nodes.loc[n]
            shape = "star" if n == node else {1: "triangle", 0: "dot", -1: "diamond"}[int(rr.y)]
            px, py = layout[n]
            net.add_node(int(n), label=" ", shape=shape, color=risk_color(float(rr[col])), size=26 if n == node else 12,
                         x=float(px) * 420, y=float(py) * 420, physics=False, borderWidth=2,
                         title=f"tx {int(rr.txId)}\nrisk {rr[col]:.3f}\ntruth: {LABEL[int(rr.y)]}\n"
                               f"in {int(rr.in_deg)} / out {int(rr.out_deg)}")
        for u, v in sg.edges:
            net.add_edge(int(u), int(v), color="#c3c2b7", width=1, arrows="to")
        st.iframe(net.generate_html(), height=490)
        st.caption("Colour = model risk (blue low, gray 0.5, orange high). Shape = ground truth: ▲ illicit, "
                   "● licit, ◆ unlabeled, ★ selected. Arrows follow the BTC flow. Hover a node for details.")
        b1, b2 = st.columns(2)
        nb = [m for m in members if m != node]
        b1.metric("Neighbours shown", len(nb))
        b2.metric("High-risk neighbours", int((nodes.loc[nb, col] >= thr).sum()) if nb else 0)

        if col == "p_lgbm" and node in pos_in_explain:
            i = pos_in_explain[node]
            names = explain["names"]
            feats = [pretty(str(names[j])) for j in explain["top_feat"][i]]
            vals = explain["top_val"][i]
            o = np.argsort(np.abs(vals))
            fig = go.Figure(go.Bar(x=vals[o], y=[feats[j] for j in o], orientation="h",
                                   marker_color=[ILLICIT if v > 0 else LICIT for v in vals[o]],
                                   hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
            fig.update_layout(title="Why this score? Top SHAP contributions (orange pushes toward illicit)")
            fig.update_xaxes(gridcolor=GRID, showgrid=True, zeroline=True, zerolinecolor="#c3c2b7")
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(style_fig(fig, 300), width="stretch")
            fam = pd.Series(explain["fam_contrib"][i], index=explain["fams"]).sort_values()
            st.caption("Contribution by feature family: " + " · ".join(f"{k}: {v:+.2f}" for k, v in fam.items()))
        elif col != "p_lgbm":
            st.info("Feature-level explanations are available for the LightGBM model.")

# ------------------------------------------------------------------ tab 3
with tab_lb:
    parts = [read_csv(n) for n in ["classic_results.csv", "gnn_results.csv", "hybrid_results.csv"]]
    parts = [p for p in parts if p is not None]
    if parts:
        lb = pd.concat(parts, ignore_index=True)
        lb["name"] = lb["model"] + " · " + lb["features"]
        lb = lb.sort_values("f1")
        gnns = {"MLP", "GCN", "GraphSAGE", "GAT", "DirSAGE"}
        lb["family"] = ["GNN / neural" if m in gnns else ("Hybrid" if ("Emb" in f or "GNN" in f) else "Feature-based")
                        for m, f in zip(lb.model, lb.features)]
        fig = go.Figure()
        for f, c in [("Feature-based", LICIT), ("GNN / neural", ILLICIT), ("Hybrid", AQUA)]:
            s = lb[lb.family == f]
            fig.add_bar(y=s["name"], x=s["f1"], orientation="h", name=f, marker_color=c,
                        error_x=dict(type="data", array=s["f1_std"], color=INK2, thickness=1),
                        customdata=np.c_[s["precision"], s["recall"]],
                        hovertemplate="%{y}<br>F1 %{x:.3f}<br>P %{customdata[0]:.3f} · R %{customdata[1]:.3f}<extra></extra>")
        fig.update_layout(title="Illicit-class F1 on test timesteps 35-49 (mean ± std over seeds)", barmode="overlay")
        fig.update_xaxes(range=[0, 1], gridcolor=GRID, showgrid=True)
        fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=list(lb["name"]))
        st.plotly_chart(style_fig(fig, 80 + 24 * len(lb)), width="stretch")
        show = lb.sort_values("f1", ascending=False)[["model", "features", "precision", "recall", "f1", "f1_std", "auprc"]]
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        st.caption("LF = 93 local features. AF = LF + 72 Elliptic neighbour aggregates. Graph = our 391 "
                   "direction-aware graph features. Emb (naive) = DirSAGE embeddings from a model trained on the "
                   "same labels, which leaks. GNN score (OOF) = out-of-fold DirSAGE score, the leakage-free version.")
    else:
        st.info("Run the experiments to populate this tab.")

# ------------------------------------------------------------------ tab 4
with tab_drift:
    dj = read_json("drift.json")
    ds = read_csv("drift_summary.csv")
    if dj:
        fig = go.Figure()
        for (k, series), c in zip(dj["per_timestep"].items(), [LICIT, ILLICIT, AQUA]):
            ts = sorted(series, key=int)
            fig.add_scatter(x=[int(t) for t in ts], y=[series[t]["f1"] for t in ts], name=k, mode="lines+markers",
                            line=dict(color=c, width=2), marker=dict(size=8),
                            customdata=[[series[t]["precision"], series[t]["recall"]] for t in ts],
                            hovertemplate=k + ": F1 %{y:.3f} (P %{customdata[0]:.2f}, R %{customdata[1]:.2f})<extra></extra>")
        fig.add_vline(x=SHUTDOWN - 0.5, line_dash="dot", line_color=INK2, annotation_text="dark market shutdown")
        fig.update_layout(title="Illicit F1 per test timestep, by deployment strategy", hovermode="x unified",
                          xaxis_title="Timestep", yaxis_title="Illicit F1")
        fig.update_yaxes(range=[-0.03, 1.05], gridcolor=GRID)
        st.plotly_chart(style_fig(fig, 400), width="stretch")
        if ds is not None:
            st.dataframe(ds.round(3), hide_index=True, width="stretch")
    sj = read_json("shift.json")
    if sj:
        st.markdown(
            f"**Why does every strategy collapse?** For each test transaction we look up its 5 most similar "
            f"*training* transactions. Before the shutdown, **{sj['illicit_pre_shutdown']:.0%}** of an illicit "
            f"transaction's look-alikes were illicit. After it, only **{sj['illicit_post_shutdown']:.0%}**. "
            f"The new illicit behaviour looks like past *licit* behaviour, so no model trained on history can flag it.")
        fig = go.Figure()
        for key, name, c in [("illicit", "true illicit test txs", ILLICIT), ("licit", "true licit test txs", LICIT)]:
            s = sj[key]
            fig.add_scatter(x=[int(t) for t in s], y=list(s.values()), name=name, mode="lines+markers",
                            line=dict(color=c, width=2), marker=dict(size=8),
                            hovertemplate=name + ": %{y:.0%}<extra></extra>")
        fig.add_vline(x=SHUTDOWN - 0.5, line_dash="dot", line_color=INK2)
        fig.update_layout(title="Illicit share among the 5 nearest training transactions",
                          xaxis_title="Timestep", yaxis_title="Share illicit", hovermode="x unified")
        fig.update_yaxes(gridcolor=GRID, range=[-0.03, 1.05], tickformat=".0%")
        st.plotly_chart(style_fig(fig, 320), width="stretch")
    else:
        st.info("Run `python -m src.drift` to populate this tab.")
