# Research gap and contribution statement

This document exists to prevent the paper from claiming novelty it does not have.
It states, component by component, what is already established, and what is left that
this study can actually defend with executed experiments.

---

## 1. What is *not* novel

| Component | Already published | Consequence for this work |
|---|---|---|
| Graph + temporal forecasting | STGCN [B1], DCRNN [B2] | no claim; used as baseline family |
| Learned/adaptive adjacency | Graph WaveNet [B3], AGCRN [B5] | no claim; ablated |
| Time-varying dynamic graphs | DST-GTN [B7], AST-DGCN [B8], DGCRN [B10], Diao et al. [B18] | no claim; ablated |
| Attention / Transformer backbones | Vaswani [B20], STAEformer [B6] | no claim; ablated against a TCN |
| Weather + context fusion for speed | MCGCN [B11], Context-KG [B12], incident-aware DGCN [B13] | **explicitly not claimed**; measured |
| Multi-task speed + congestion | Li et al. [B14], MuGIL [B15], Traffic4cast [B16] | **explicitly not claimed**; measured |
| Multi-scale temporal modelling | MegaCRN [B17] and multi-scale STGNNs | no claim; only dilation scales 1/2/4 are ablated |
| Multi-graph / multi-view fusion | Liu & Zhang [B9], MuGIL [B15] | no claim |
| "Context-aware dynamic graph + multi-task" as a package | the combination appears in [B7], [B8], [B11]–[B13] | **the combination is not the contribution** |

The brief that motivated this project listed *weather-aware*, *context-aware*,
*multi-task* and *dynamic-graph* as design targets. All four are published. Writing a
paper whose contribution is "we combined them" would be a novelty claim that the
literature does not support, so it is not made anywhere in the manuscript.

## 2. What the literature does not settle

1. **Does context-conditioned adjacency beat a static or a traffic-only dynamic graph
   once a strong seasonal prior is in place?** Published context models compare
   against weaker or differently tuned baselines and rarely isolate the graph regime
   under one protocol. The answer may be "no".
2. **How much of the reported accuracy is the daily cycle?** On provider-smoothed
   speed feeds a per-segment × hour-of-day profile already explains ~96 % of the
   variance. If a paper does not report this baseline, its claimed gain is not
   identifiable as spatio-temporal learning. This is measurable and rarely reported.
3. **Do multi-task heads help the minority congestion class, or does the class prior
   dominate?** With 73 % free-flow cells, a node × hour modal-class predictor is a
   strong baseline. Joint learning must be compared against *that*, not only against
   single-task networks.
4. **Indian-city evidence is thin.** Most benchmark evidence is from METR-LA,
   PEMS-BAY and Chinese/British networks. Two real Indian datasets with different
   reporting conventions are a genuine (if modest) contribution to external validity.
5. **Leakage-audited protocols are rarely published in full.** Train-only scalers,
   train-only class thresholds, causal imputation, origin-based window assignment and
   no future weather are cheap to get wrong and are audited here with tests.

## 3. The contribution this study can defend

> **A controlled, leakage-audited measurement of which components of a
> context-aware dynamic-graph forecaster earn their keep on two real Indian urban
> datasets, *after* anchoring every learned model to the strongest trainable seasonal
> prior.**

Concretely:

* **C1 — A profile-anchored multi-task backbone.** Every learned model (proposed and
  baselines) predicts the *deviation* from a train-only node × hour-of-day speed
  profile, and the class head starts from a train-only node × hour class prior. This
  makes the comparison about deviation modelling instead of about rediscovering the
  daily cycle, and it is ablated (anchoring on/off).
* **C2 — A graph-regime ladder under one protocol.** Static → adaptive → traffic-only
  dynamic → context-conditioned dynamic, with identical inputs, optimiser, early
  stopping and window set. Reported with paired per-window tests, not just mean MAE.
* **C3 — Context value measured, not asserted.** Weather-only, calendar-only and
  no-context variants; the monsoon window (230 rain hours) in Delhi and the dry
  winter window (7 rain hours) in Bhubaneswar are contrasted so the *absence* of a
  weather effect where there is no weather is itself evidence.
* **C4 — Multi-task value measured against the class prior.** The class-prior
  baseline is reported next to the joint model, with per-class recall so a gain cannot
  hide behind the majority class.
* **C5 — An honest negative/neutral result where it occurs.** If the context-conditioned
  graph does not beat the static graph on this data, that is reported as the finding,
  with the statistical test and the confidence interval that support it.

## 4. Why the "Delhi" name is kept

The framework is developed against the Delhi probe-count network (500 segments,
20 days, monsoon) and validated for speed/congestion on the Bhubaneswar speed
benchmark. The manuscript states this split explicitly in the abstract, the data
section and the limitations. The name refers to the project, not to a claim of Delhi
speed ground truth.

## 5. Threats to validity (stated in the paper)

1. Short windows (394 h and 480 h) → no weekly seasonality; only 12 h history, 6 h
   horizon.
2. CPU-scale models (≈50 k parameters, top-6 sparse graphs) → absolute numbers are not
   comparable to GPU-scale published results; only the *ranking under one protocol* is
   interpretable, and even that is labelled as such.
3. Two seeds for most configurations, three for the primary model → seed-level
   significance is not claimed; the paired test is over test windows, which is a
   different (and correctly labelled) inferential target.
4. Provider-smoothed speed feeds (66.1 % of consecutive observations identical) cap the
   achievable improvement.
5. TomTom-derived topology is the provider's segment graph, not a surveyed lane network.
6. Delhi has no speed ground truth (see `DATASET_SOURCES.md`); the Delhi study is
   volume/demand only.
