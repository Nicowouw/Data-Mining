# AI Usage Report

## 1. Which AI tools did we use?

| Tool | Type | Used for |
|---|---|---|
| Claude Code (Anthropic, model Claude Opus 5.5) in VS Code | AI coding agent with shell, file and package-install tools | Reading the brief, project design, writing all of `src/` and `app/`, running experiments, debugging, drafting docs |
| Gemini | Gemini | Interpreting the results, suggesting the style and content of the poster |

## 2. Evaluating candidate topics (value and feasibility)

The team chose the Elliptic topic before the agent session. 

What the agent checked for feasibility on 2026-11-24:
- The dataset is downloadable without a Kaggle login from the PyTorch Geometric mirror, and its counts match
  the paper exactly (4,545 illicit, 42,019 licit, 157,205 unknown, 234,355 edges).
- A full-batch GNN on 203k nodes trains on CPU at roughly 1-2 s per epoch, so no GPU setup is needed.

## 3. Developing innovative ideas with AI

The initial prompt to the agent was:

```
Read through the markdown file and help me with this project. We are doing graph data mining,
specifically 2. Social, E-Commerce & Anomaly Graphs (Best for Visual Demos)
Elliptic Bitcoin Dataset: ... Ideal for node classification (anti-money laundering) and temporal
graph mining ...
```

The agent read the brief's grading table, noted that presentation + oral + peer vote are 50% of the grade,
and proposed a story with three contributions beyond reproducing the Weber et al. (2019) baselines:

1. **Direction matters.** Money flows along edges, but the provided Elliptic aggregate features and standard
   GCN/GAT treat the graph as undirected. We added direction-aware graph features (separate statistics for
   payers vs recipients, 1 and 2 hops, PageRank both ways) and a direction-aware GNN (DirSAGE, following
   Dir-GNN by Rossi et al. 2023).
2. **Why do GNNs lose to random forests here?** EDA found a class-level heterophily effect: 95% of labeled
   edges are same-class overall, but only 54% of an illicit transaction's labeled neighbours are illicit.
3. **What happens when the dark market shuts down (t=43)?** A drift study comparing static vs rolling
   retraining, plus adversarial validation to measure distribution shift.


## 4. AI-assisted technical design (libraries, frameworks)

The agent selected and installed: PyTorch Geometric (GNN layers), LightGBM / XGBoost / scikit-learn
(tabular baselines), LightGBM's built-in TreeSHAP (`pred_contrib=True`) for explanations instead of the
`shap` package, Streamlit + pyvis + Plotly for the live demo. Reasons given: all pip-installable on Windows
without compiled extensions, and PyG needs no CUDA build for CPU training.

## 5. How AI-generated code was debugged and validated

Validation steps actually performed during the session:

- **Data integrity:** label counts and edge count checked against the published dataset statistics.
  Found that 100% of edges stay within one timestep (the graph is 49 disjoint snapshots).
- **Reproduction as a sanity check:** RF on all features reached F1 0.815 vs 0.788 in Weber et al.;
  LogReg 0.40-0.51 vs 0.48 in the paper. Same order and gap, so the pipeline is behaving.
- **No test leakage:** GNN epoch counts are chosen on an inner temporal split (train 1-29, validate 30-34),
  never on test timesteps. Feature standardisation is fitted on training timesteps only.
  The raw `timestep` column was removed from the features because test timesteps never appear in training.
- **Variance:** every stochastic model is run with 5 seeds and reported as mean ± std.
- **Bugs found and fixed:**
  - The first EDA script ran for over 10 minutes. Cause: `networkx.ego_graph(..., undirected=True)` copies the
    whole 200k-node graph on every call, and it was called 600 times. Fix: build the undirected graph once.
    Runtime fell to 7 seconds.
  - A shell heredoc failed to parse the Streamlit file. The agent checked that nothing had been written,
    then wrote the file with the editor tool instead.
- **A metric that looked fine but meant nothing:** the agent first measured drift with adversarial validation
  (a classifier separating each test timestep from the training period). Every timestep scored AUC ≈ 0.99,
  before and after the shutdown alike, so the metric could not explain anything: any timestep is trivially
  separable from the others. The agent discarded it and replaced it with a nearest-neighbour check (share of
  illicit among the 5 most similar training transactions), which drops from 78% before to 8% after the shutdown.
- **Leakage caught by a result that looked wrong:** feeding GNN embeddings into LightGBM dropped F1 from 0.83
  to 0.56. The agent had flagged the risk in the code docstring beforehand: the embeddings were trained on the
  same labels, so on training rows they encode the answer. It added a leakage-free version (out-of-fold GNN
  scores over 5 temporal blocks), which recovered 0.827, and kept the naive version in the results as a lesson.
- **Checking the GNN gap is real:** the agent split GNN scores into pre- and post-shutdown periods
  (DirSAGE 0.63 vs LightGBM 0.92 before t=43), confirming the gap is not only caused by the shutdown.
- **Visual check:** the agent rendered each figure and inspected it, and moved legends that covered data.
- **Demo testing:** the Streamlit app was tested headlessly with `streamlit.testing.v1.AppTest`, switching every
  model, timestep and toggle and asserting no exceptions. It was then screenshotted in headless Chrome via
  Playwright. Screenshots revealed two bugs the functional test could not see: the network graph's physics
  simulation pushed nodes off-screen (fixed with a precomputed Kamada-Kawai layout), and a legend overlapped
  a chart title.


## 6. Steps done without AI, and why

Choosing the topic of bitcoin graph mining, rehearsing the oral presentation, poster layout decisions and design,
interpreting results for the audience.

## 7. Other AI uses (data, evaluation, LLM-as-a-judge)

- No data was generated by AI. All labels come from Elliptic.
- The agent analysed result tables and proposed the narrative for the poster.
- AI was used to suggest style and content for the poster

## 8. Highlight moments

Candidate from this project: the agent diagnosed why GNNs underperform tree models by
measuring class-conditional homophily, which turned a negative result into the poster's central insight.

## 9. Summary and reflection

**What worked well**

- Using an AI coding agent compressed weeks of boilerplate—data loading, multi-seed benchmarking, feature engineering, and building the Streamlit demo—into a fraction of the time. That speed freed us to focus on why models behaved the way they did rather than just getting a pipeline to run. The biggest payoff was investigative: instead of stopping at "tree models beat GNNs," we used the agent to test hypotheses quickly, which led to the class-conditional homophily finding and the pre/post-shutdown drift breakdown. Automated visual checks (Playwright screenshots) also caught UI bugs that standard functional tests missed.

**Limitations and pitfalls**

- AI-generated analysis still produces plausible-looking dead ends if left unchecked. Two moments in this project stood out:

**Uninformative metrics:** 
- Adversarial validation returned an AUC of ~0.99 across every timestep, which looked decisive at first glance but actually measured nothing useful about the dark-market shutdown.

**Subtle data leakage:** 
- Stacking GNN embeddings into LightGBM caused a severe F1 drop (0.83 to 0.56) because the embeddings memorized training labels. Catching this required inspecting unexpected results rather than accepting the first pipeline output.

**Key takeaway for future projects**
- Because the agent wrote all of src/ and app/, the main risk for our team was passive reliance—shipping code we didn't deeply understand. Keeping human ownership over topic selection, result interpretation, poster design, and oral rehearsal forced us to scrutinize every claim and verify that the numbers actually supported our story. Going forward, the best workflow is treating AI as a fast research partner whose code and metrics are hypotheses to be validated, not final answers.
