# Following the Money: Graph Mining for Bitcoin Anti-Money-Laundering

AI3602 Data Mining, Fall 2026-27 final project · Topic: graph data mining (node classification + temporal mining)
on the **Elliptic Bitcoin dataset**.

> **One-line pitch:** We detect illicit Bitcoin transactions in a 200k-node payment graph, show *why* graph neural
> networks lose to trees here, and show *why every model fails* after a dark market shut down.

## Key findings (all numbers on test timesteps 35-49, mean of 5 seeds)

1. **Direction-aware graph features give the best detector.** LightGBM on Elliptic's features plus our
   391 direction-aware graph features reaches **illicit F1 0.829** (precision 0.969). This beats the Weber
   et al. (2019) random-forest setup, which we reproduce at 0.815. SHAP shows our *out-flow* features
   ("where the money went") are the 3rd most important feature family.
2. **GNNs lose to trees, and we can say why.** The best GNN (GCN) reaches 0.676. An MLP with *no graph* reaches
   0.631, so message passing adds little. Cause: class-level heterophily. 95% of labeled edges join same-class
   nodes, but only **54%** of an illicit transaction's labeled neighbours are illicit, so neighbour averaging
   dilutes the illicit signal. Trees use neighbour statistics as just another feature and can ignore them.
3. **Naive GNN+tree hybrids leak.** Feeding GNN embeddings into LightGBM *drops* F1 from 0.83 to 0.56, because
   the embeddings were fitted on the same labels. Out-of-fold stacking fixes the leak (0.827) but adds nothing.
4. **The dark-market shutdown (t=43) breaks every model.** Pre-shutdown F1 ≈ 0.92, post-shutdown 0.03.
   Retraining every timestep lifts post-shutdown F1 to 0.26, about 8× better, but far from recovered.
   Why: before the shutdown, **78%** of an illicit transaction's 5 nearest training look-alikes were illicit.
   After it, only **8%**. The new laundering behaviour looks like old licit behaviour.

## Quick start

```bash
pip install -r requirements.txt
# results/ and data/demo/ must exist; if not, run the pipeline below first
python -m streamlit run app/app.py
```

The demo (`app/app.py`) is an **AML Investigator** with four tabs:

| Tab | What to show visitors |
|---|---|
| ① Problem & data | Dataset scale, labels over time, the homophily insight |
| ② Investigator | Pick a timestep and model, click a flagged transaction, see its money-flow neighbourhood and a SHAP explanation. Try timestep 42 (works) vs 45 (post-shutdown, fails) |
| ③ Model leaderboard | All 23 model × feature combinations with error bars |
| ④ Dark-market drift | Per-timestep F1 for 3 deployment strategies, and the nearest-neighbour explanation |

The demo works offline (no CDN needed), which matters if classroom Wi-Fi is unreliable.

## Full pipeline

Run from the project root. Total CPU time is about 2-3 hours, dominated by GNN training.

```bash
python -m src.data          # download from the PyG mirror (no Kaggle login) + cache
python -m src.features      # 391 direction-aware graph features
python -m src.eda           # figures 1-3, results/eda.json
python -m src.classic       # LogReg / RF / XGBoost / LightGBM × {LF, AF, AF+Graph}
python -W ignore -m src.gnn # MLP / GCN / GraphSAGE / GAT / DirSAGE
python -m src.hybrid        # naive hybrid (shows leakage)
python -W ignore -m src.stacking  # leakage-free out-of-fold hybrid
python -W ignore -m src.drift     # deployment strategies across the shutdown (~10-25 min)
python -m src.shift         # nearest-neighbour shift diagnostic
python -m src.leaderboard   # figure 4
python -W ignore -m src.explain   # SHAP + demo bundle
```

## Repository layout

```
src/data.py         loading, temporal split constants
src/features.py     direction-aware graph features (degrees, PageRank, in/out-neighbour means, 1-2 hops)
src/eda.py          temporal distribution, homophily, degree structure, example neighbourhood
src/classic.py      feature-based baselines
src/gnn.py          GNN models + training protocol
src/hybrid.py       naive embedding hybrid (kept to show the leakage)
src/stacking.py     out-of-fold GNN score hybrid
src/drift.py        static vs rolling vs recency-weighted retraining
src/shift.py        why models fail after the shutdown
src/explain.py      TreeSHAP by feature family + demo bundle
src/leaderboard.py  poster leaderboard figure
app/app.py          Streamlit demo
figures/            poster-ready PNGs (200 dpi)
results/            all metrics as CSV / JSON
docs/AI_USAGE_LOG.md  draft AI usage report (has TODOs for the team)
```

## Experimental protocol (for the "technical correctness" criterion)

- **Temporal split** as in Weber et al.: train on labeled transactions of timesteps 1-34, test on 35-49.
  The graph is 49 disconnected snapshots, so no edge crosses the split.
- **Metric:** illicit-class precision / recall / F1 at threshold 0.5, plus AUPRC. Accuracy is meaningless at
  a 9.8% positive rate.
- **No test-set tuning.** GNN epoch counts are selected on an inner split (train 1-29, validate 30-34), then
  models are retrained on 1-34. Feature scaling is fitted on training timesteps only.
- **Timestep removed from features**, since test timesteps never occur in training.
- **5 seeds** for every stochastic model, reported as mean ± std.
- **Transductive GNNs:** test nodes' features take part in message passing, their labels never do.

## Results

| Model | Features | Precision | Recall | Illicit F1 |
|---|---|---|---|---|
| LightGBM | AF + our graph features | 0.969 | 0.724 | **0.829 ± 0.002** |
| Random forest | AF + graph + OOF GNN score | 0.989 | 0.711 | 0.827 ± 0.002 |
| LightGBM | AF | 0.944 | 0.729 | 0.822 ± 0.001 |
| Random forest | AF (Weber et al. setup) | 0.932 | 0.724 | 0.815 ± 0.004 |
| LightGBM | LF (local only) | 0.868 | 0.702 | 0.776 ± 0.003 |
| GCN | AF | 0.825 | 0.575 | 0.676 ± 0.023 |
| GraphSAGE | AF | 0.799 | 0.535 | 0.640 ± 0.029 |
| MLP (no graph) | AF | 0.807 | 0.522 | 0.631 ± 0.034 |
| LightGBM | AF + graph + GNN embeddings (naive) | 0.640 | 0.503 | 0.564 ± 0.004 |
| DirSAGE (direction-aware GNN) | AF | 0.584 | 0.529 | 0.555 ± 0.013 |
| GAT | AF | 0.571 | 0.475 | 0.517 ± 0.035 |
| Logistic regression | AF | 0.283 | 0.659 | 0.396 |

LF = 93 local features. AF = LF + 72 Elliptic neighbour aggregates. Full table: `results/*.csv`.

**Deployment strategies (LightGBM, AF + graph):**

| Strategy | F1 before shutdown (t 35-42) | F1 after shutdown (t 43-49) |
|---|---|---|
| Static, trained once on 1-34 | 0.918 | 0.032 |
| Rolling retrain every timestep | 0.917 | 0.261 |
| Rolling + recency weighting | 0.908 | 0.141 |

## Honest limitations (say these before a TA asks)

- Feature names are anonymised by Elliptic, so SHAP can rank feature *families* but cannot say
  "transaction fee" or "number of inputs".
- Rolling retraining assumes labels arrive one timestep (about two weeks) late, which is optimistic in practice.
- Post-shutdown timesteps hold very few illicit transactions (2 at t=46), so per-timestep F1 there is noisy.
  Pooled post-shutdown numbers are more reliable.
- Our direction-aware *GNN* did not beat plain GCN. Direction helped as hand-crafted features, not as an
  architecture. Hyperparameters were not tuned beyond epoch count.
- GNNs ran on CPU with one fixed architecture (2 layers, 64 hidden). A tuned GNN may close some of the gap,
  though published results on Elliptic show the same ordering.

## Poster plan (A1 portrait)

| Block | Content | Figure |
|---|---|---|
| Header | Title, team, one-line pitch, QR code to the repo or demo video | |
| 1. Problem | AML on Bitcoin, 203k txs, 77% unlabeled, 9.8% illicit | `fig1_timeline.png` |
| 2. Graph insight | Fan-in "collector" pattern + 54% vs 98% neighbour statistic | `fig3_ego_illicit.png` |
| 3. Method | Direction-aware features, GNNs, leakage-free stacking (a small diagram) | |
| 4. Results | Leaderboard + feature-family SHAP | `fig4_leaderboard.png`, `fig7_shap_families.png` |
| 5. Drift | The shutdown collapse + why | `fig5_drift.png`, `fig6_shift.png` |
| 6. Takeaways | 3 bullets, limitations, "try the live demo" | |

**60-second pitch:** "Criminals launder Bitcoin through chains of transactions. We model 200,000 transactions
as a payment graph. Surprise one: graph neural networks lose to decision trees, because illicit transactions
are mostly surrounded by licit ones, so averaging neighbours hides them. Instead, we hand trees features about
where the money came from and where it went, and get 0.83 F1, with 97% precision. Surprise two: when a dark
market shut down, every model collapsed to almost zero. That's not a bug. The new laundering looks like
normal past behaviour. Let me show you on the live investigator..."

## Suggested split for 3 people (showcase Tue 1 Dec, submission Sun 6 Dec)

| Who | Owns | By |
|---|---|---|
| Member A | Re-run and understand the pipeline, own the results and the Q&A on methodology | Thu 26 Nov |
| Member B | Poster design (A1), figures, the method diagram | Sat 28 Nov |
| Member C | Demo rehearsal, 2-minute screen recording as a Wi-Fi backup, Canvas thread post | Sun 29 Nov |
| Everyone | Fill in the TODOs in `docs/AI_USAGE_LOG.md`, rehearse the pitch, dry run Mon 30 Nov | Mon 30 Nov |
| Everyone | Final submission: poster, recording, code, AI usage report | Sun 6 Dec |

## References

- Weber et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for
  Financial Forensics.* KDD Workshop on Anomaly Detection in Finance.
- Kipf & Welling (2017) GCN · Hamilton et al. (2017) GraphSAGE · Veličković et al. (2018) GAT.
- Rossi et al. (2023). *Edge Directionality Improves Learning on Heterophilic Graphs* (Dir-GNN).
- Frasca et al. (2020). *SIGN: Scalable Inception Graph Neural Networks* (precomputed propagation features).
- Lundberg et al. (2020). *From local explanations to global understanding with explainable AI for trees* (TreeSHAP).
