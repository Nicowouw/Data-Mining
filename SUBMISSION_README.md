# Following the Money: Graph Mining for Bitcoin Anti-Money Laundering

**AI3602 Data Mining · Fall 2026–27 · Final Course Project**\
**Topic area:** Graph Data Mining (node classification and temporal graph mining)\
**Team:** Nicodemus Noel Lee · Xin Bowen · Ong Yi Cheng\
**Code repository:** https://github.com/Nicowouw/Data-Mining

---

## 1. Submission contents

| Item | Location | Description |
|---|---|---|
| Poster | `poster_A1.pdf` (submitted on Canvas) | A1 poster presented at the in-class showcase |
| Live demo | `app/app.py` | Streamlit "AML Investigator" app, runs offline |
| Source code | `src/`, `app/` | Full experimental pipeline and demo |
| Results | `results/`, `figures/` | All metrics (CSV / JSON) and the figures used on the poster |
| AI usage report | `docs/AI_USAGE_LOG.md` | Answers to the nine required questions |

## 2. Abstract

We study illicit-transaction detection on the Elliptic Bitcoin dataset, a temporal payment graph of 203,769
transactions and 234,355 directed edges across 49 two-week snapshots. Under a strict temporal protocol
(train on timesteps 1–34, test on 35–49), we benchmark 23 model and feature configurations: linear and
tree-based classifiers, five graph neural networks, and two hybrid designs. We find that gradient-boosted
trees with our direction-aware graph features achieve the best illicit-class F1 (0.829), outperforming the
random-forest setup of Weber et al. (2019) and every GNN we trained. We explain this gap by class-level
heterophily: although 95.4% of labelled edges connect same-class transactions, only 54.1% of an illicit
transaction's labelled neighbours are illicit, so neighbour averaging dilutes the illicit signal. We further
show that a naive GNN-to-tree hybrid leaks labels, and correct it with temporal out-of-fold stacking. Finally,
we diagnose why every detector collapses after a dark-market shutdown at timestep 43: post-shutdown illicit
transactions no longer resemble past illicit transactions in feature space.

## 3. Contributions

1. **Direction-aware graph features.** Bitcoin edges carry money in one direction, but Elliptic's provided
   neighbour aggregates and standard GCN/GAT layers treat the graph as undirected. We precompute 391 features
   that summarise payers ("where the money came from") and recipients ("where it went") separately, at one
   and two hops, in the style of SIGN (Frasca et al., 2020). With LightGBM they give the best result.
2. **An explanation of why GNNs underperform on Elliptic.** We measure class-conditional homophily and show
   that the overall edge homophily figure hides a strong asymmetry between the classes. We also include an MLP
   control with no graph input, which isolates how much message passing actually contributes.
3. **Detection and correction of label leakage in hybrid models.** Feeding GNN embeddings into a tree model
   lowers F1 from 0.829 to 0.564, because the embeddings were fitted on the same labels. Temporal out-of-fold
   stacking removes the leak and restores 0.827.
4. **A concept-drift diagnosis of the dark-market shutdown.** We compare three deployment strategies across
   the shutdown, and use a nearest-neighbour analysis to show why retraining recovers only part of the
   performance.
5. **An interactive investigator demo** that shows flagged transactions, their money-flow neighbourhoods and
   per-transaction TreeSHAP explanations.

## 4. Main results

All scores are on labelled test transactions of timesteps 35–49, at a decision threshold of 0.5.
Stochastic models report the mean ± standard deviation over 5 seeds.

| Model | Features | Precision | Recall | Illicit F1 | AUPRC |
|---|---|---|---|---|---|
| **LightGBM** | **AF + direction-aware graph (ours)** | **0.969** | 0.724 | **0.829 ± 0.002** | 0.806 |
| Random forest | AF + graph + out-of-fold GNN score | 0.989 | 0.711 | 0.827 ± 0.002 | 0.788 |
| LightGBM | AF + graph + out-of-fold GNN score | 0.979 | 0.711 | 0.824 ± 0.002 | 0.810 |
| LightGBM | AF | 0.944 | 0.729 | 0.822 ± 0.001 | 0.807 |
| Random forest | AF (Weber et al. setup) | 0.932 | 0.724 | 0.815 ± 0.004 | 0.785 |
| LightGBM | LF | 0.868 | 0.702 | 0.776 ± 0.003 | 0.790 |
| GCN | AF | 0.825 | 0.575 | 0.676 ± 0.023 | 0.696 |
| GraphSAGE | AF | 0.799 | 0.535 | 0.640 ± 0.029 | 0.650 |
| MLP (no graph) | AF | 0.807 | 0.522 | 0.631 ± 0.034 | 0.607 |
| LightGBM | AF + graph + GNN embeddings (naive, leaks) | 0.640 | 0.503 | 0.564 ± 0.004 | 0.651 |
| DirSAGE (direction-aware GNN) | AF | 0.584 | 0.529 | 0.555 ± 0.013 | 0.573 |
| GAT | AF | 0.571 | 0.475 | 0.517 ± 0.035 | 0.537 |
| Logistic regression | AF | 0.283 | 0.659 | 0.396 | 0.381 |

LF = 93 local features. AF = LF plus Elliptic's 72 neighbour-aggregated features.
All 23 configurations are listed in `results/classic_results.csv`, `results/gnn_results.csv` and
`results/hybrid_results.csv`.

**Deployment strategies across the dark-market shutdown** (LightGBM, AF + graph, seed 0):

| Strategy | F1, t 35–42 | F1, t 43–49 | Precision / recall, t 43–49 |
|---|---|---|---|
| Static: trained once on t 1–34 | 0.918 | 0.032 | 0.167 / 0.018 |
| Rolling: retrained before each t on all labels with t′ < t | 0.917 | 0.261 | 0.867 / 0.154 |
| Rolling with exponential recency weighting, τ = 5 | 0.908 | 0.141 | 0.867 / 0.077 |

**Shift diagnostic.** For each labelled illicit test transaction we find its 5 nearest labelled training
transactions in standardised local-feature space. The share of those neighbours that are illicit falls from
**78.1%** before the shutdown to **8.3%** after it, close to the level seen for licit transactions. Models
trained on history therefore cannot separate post-shutdown illicit activity from licit activity.

**Explainability.** Mean |TreeSHAP| by feature family on test transactions ranks local features first (7.25),
Elliptic aggregates second (2.99), our out-flow features third (2.14) and our in-flow features fourth (1.50).
Where the money went carries about 43% more weight than where it came from.

## 5. Method and experimental protocol

**Data.** The three Elliptic CSV files are downloaded automatically from the PyTorch Geometric mirror, so no
Kaggle account is needed. Label counts match the published dataset: 4,545 illicit, 42,019 licit and 157,205
unknown. Every edge connects two transactions in the same timestep.

**Split.** Training uses labelled transactions of timesteps 1–34 (29,894 nodes). Testing uses timesteps
35–49 (16,670 nodes). Hyperparameter choices for GNNs use an inner split: train on 1–29, validate on 30–34.
No test data is used for any model choice. Feature standardisation is fitted on training timesteps only. The
raw timestep column is removed from the features, because test timesteps never occur during training.

**Graph features (391).** Nine structural features: in- and out-degree, two-hop in- and out-reach, PageRank on
the graph and on its reverse, fan-in/fan-out ratio, and source and sink indicators. Then the mean of the 93
local features over in-neighbours and over out-neighbours, each at one and two hops (372 features). Finally,
the standard deviation of ten local features across undirected neighbours (10 features).

**Feature-based models.** Logistic regression (C = 0.5); random forest (100 trees, max_features = 50, as in
Weber et al.); XGBoost (400 trees, depth 6, learning rate 0.05); LightGBM (400 trees, 31 leaves, learning rate
0.05, row subsample 0.8, column subsample 0.5). Hyperparameters were fixed in advance and not tuned.

**Graph neural networks.** MLP, GCN, GraphSAGE, GAT (4 heads) and DirSAGE, our direction-aware variant of
GraphSAGE with separate weights for in- and out-neighbours, following Dir-GNN (Rossi et al., 2023). All use two
layers, 64 hidden units, dropout 0.3, a residual connection from the input features, Adam (learning rate 0.01,
weight decay 5e-4) and class-weighted cross-entropy (0.3 licit / 0.7 illicit, as in Weber et al.). The epoch
count, up to 200, is chosen by validation F1 on the inner split, then each model is retrained on timesteps
1–34 with 5 seeds. Training is transductive: test nodes' features take part in message passing, but their
labels are never used.

**Hybrids.** The naive hybrid concatenates 64-dimensional DirSAGE embeddings to the tree features. The
out-of-fold hybrid splits timesteps 1–34 into five contiguous blocks, trains DirSAGE on four blocks and scores
the fifth, so every training row is scored by a model that never saw its label. Two features are added: the
transaction's out-of-fold GNN score and the mean score of its neighbours. Test rows use the GNN trained on all
of timesteps 1–34.

**Metrics.** Illicit-class precision, recall and F1 at threshold 0.5, plus the area under the
precision-recall curve (AUPRC). Accuracy is not reported because a classifier that predicts "licit" for every
transaction already exceeds 90%.

## 6. Reproducing the results

**Environment.** Python 3.12. Tested on Windows 11 with a 20-thread laptop CPU. No GPU is required: all GNNs
were trained full-batch on CPU with PyTorch.

```bash
git clone https://github.com/Nicowouw/Data-Mining.git
cd Data-Mining
pip install -r requirements.txt
```

**Option A: run the demo only (about 1 minute).** Precomputed predictions, explanations and metrics are
included in the repository, so no training is needed.

```bash
python -m streamlit run app/app.py
```

| Demo tab | Content |
|---|---|
| ① Problem & data | Dataset statistics, label distribution over time, class-level homophily |
| ② Investigator | Choose a model, timestep and alert threshold. Select a flagged transaction to view its 1–3 hop money-flow neighbourhood and its TreeSHAP explanation. Timestep 42 shows successful detection and timestep 45 shows the post-shutdown failure |
| ③ Model leaderboard | All 23 configurations with error bars |
| ④ Dark-market drift | Per-timestep F1 for the three deployment strategies and the nearest-neighbour diagnostic |

**Option B: rerun the full pipeline (about 3 hours on CPU).** Run each step from the repository root, in order.
Runtimes were measured on the machine above. Some steps ran concurrently, so standalone runs may be faster.

| Step | Command | Output | Time |
|---|---|---|---|
| 1 | `python -m src.data` | Downloads and caches the dataset | ~1 min |
| 2 | `python -m src.features` | 391 graph features | ~1 min |
| 3 | `python -m src.eda` | Figures 1–3, `results/eda.json` | <1 min |
| 4 | `python -m src.classic` | Feature-based baselines | ~9 min |
| 5 | `python -W ignore -m src.gnn` | Five GNNs × 5 seeds | ~2 h |
| 6 | `python -m src.hybrid` | Naive embedding hybrid | ~15 min |
| 7 | `python -W ignore -m src.stacking` | Out-of-fold hybrid | ~20 min |
| 8 | `python -W ignore -m src.drift` | Deployment strategies, figure 5 | ~25 min |
| 9 | `python -m src.shift` | Nearest-neighbour diagnostic, figure 6 | <1 min |
| 10 | `python -m src.leaderboard` | Figure 4 | <1 min |
| 11 | `python -W ignore -m src.explain` | TreeSHAP, figure 7, demo bundle | ~3 min |

Steps 6 and 7 require step 5. Step 11 should run last because it rebuilds the demo bundle. The same sequence
is in `run_all.sh`. Tree-model results are reproducible with the fixed seeds. GNN scores may differ slightly
across hardware and library versions.

## 7. Repository structure

```
app/app.py            Streamlit demo
src/data.py           data download, loading and temporal split
src/features.py       direction-aware graph features
src/eda.py            exploratory analysis and homophily statistics
src/classic.py        logistic regression, random forest, XGBoost, LightGBM
src/gnn.py            MLP, GCN, GraphSAGE, GAT, DirSAGE and training protocol
src/hybrid.py         naive embedding hybrid (kept to document the leakage)
src/stacking.py       out-of-fold GNN-score hybrid
src/drift.py          static vs rolling vs recency-weighted deployment
src/shift.py          nearest-neighbour drift diagnostic
src/explain.py        TreeSHAP analysis and demo bundle export
src/leaderboard.py    leaderboard figure
src/metrics.py        evaluation metrics
src/style.py          shared plotting style
data/demo/            precomputed demo bundle
results/              all metrics (CSV / JSON) and GNN predictions
figures/              figures used on the poster
docs/AI_USAGE_LOG.md  AI usage report
```

The raw dataset (about 670 MB) and intermediate caches are not committed. Step 1 downloads them automatically.

## 8. Limitations

- Elliptic anonymises its features, so TreeSHAP can rank feature families but cannot name the semantic field
  behind a feature, such as a fee or an input count.
- The rolling strategy assumes labels arrive one timestep, about two weeks, after a transaction. This is
  optimistic for real investigations.
- Very few illicit transactions occur after the shutdown (for example, 2 at timestep 46), so per-timestep F1
  in that period is noisy. Pooled post-shutdown figures are more reliable. The drift study uses one seed.
- GNNs used one fixed architecture under a CPU budget, and only the epoch count was tuned. More extensive
  tuning might narrow the gap, although published results on Elliptic show the same ordering of trees and GNNs.
- Our direction-aware GNN did not outperform GCN. Edge direction helped as precomputed tree features, not as a
  GNN architecture.

## 9. Use of AI tools

An AI coding agent (Claude Code) was used to design and implement the pipeline, run the experiments and draft
documentation. Results were checked by comparing label counts with the published dataset, reproducing the
Weber et al. (2019) baselines, running five seeds per stochastic model, and investigating anomalous results.
That last check is how the hybrid leakage and an uninformative drift metric were caught. The full account, including prompts, tool
use and validation steps, is in `docs/AI_USAGE_LOG.md`.

## 10. References

- Weber, M. et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for
  Financial Forensics. *KDD Workshop on Anomaly Detection in Finance.*
- Kipf, T. N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR.*
- Hamilton, W. L., Ying, R. & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *NeurIPS.*
- Veličković, P. et al. (2018). Graph Attention Networks. *ICLR.*
- Frasca, F. et al. (2020). SIGN: Scalable Inception Graph Neural Networks. *ICML Workshop on Graph
  Representation Learning.*
- Rossi, E. et al. (2023). Edge Directionality Improves Learning on Heterophilic Graphs. *Learning on Graphs
  Conference.*
- Lundberg, S. M. et al. (2020). From Local Explanations to Global Understanding with Explainable AI for Trees.
  *Nature Machine Intelligence.*
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS.*
