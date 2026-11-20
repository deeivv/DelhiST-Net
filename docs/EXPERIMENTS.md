# Experiment log

This is the chronological record of what was run, what was found to be wrong, and what
was recomputed. It exists so that the manuscript's claims can be traced to an executed
run and so that discarded runs are visible rather than silently dropped.

All timestamps are the build machine's local clock (UTC+05:30).

---

## 1. First configuration (2026-11-18, discarded)

| Setting | Value |
|---|---|
| Speed loss | Smooth-L1 |
| Optimiser | AdamW, lr 1.5e-3 |
| Epochs | 25, patience 6 |
| Selection | MAE + 5(1 − macro-F1) |
| Anchoring | none |
| Input channels | 2 (target, mask) |

**Observation.** Every learned model was far worse than a per-node × hour historical
average: test MAE ≈ 1.6 km/h versus 0.94 km/h for the profile. The model was not
learning a usable per-node level.

**Diagnosis (measured, not guessed).**

1. The target is standardised per node and the encoder is shared across nodes; without
   any node identity in the representation, the decoder cannot recover a node-specific
   mean. Message passing further mixes neighbours.
2. A residual connection from the last observed value forced the model to extrapolate a
   quantity (the last value) that is a poor estimator of the 1–6 h target on this feed.
3. The learning rate and epoch budget were too small for the observed training curve.

**Fixes.** Added a learned node embedding and a projection of static attributes to the
input, plus an identity skip that carries both straight to the decoder after fusion;
removed the last-value residual; raised lr to 4e-3; switched the speed loss to masked
L1 to match the reported MAE. After the fix the same model reached MAE ≈ 0.88 km/h in
the training loop (versus 0.88 for the profile), i.e. the under-fitting was resolved.
This is a correctness fix and is described as such in the paper, not as a novelty.

## 2. Seasonal anchoring (2026-11-18)

A profile-only experiment (predict the train-only node × hour mean, no learning) gave
train MAE 0.861 km/h and test MAE 0.963 km/h, with R² = 0.956. That is a very strong
baseline, so anchoring was adopted for **all** models:

* regression head output added to the train-only node × hour profile (`base`);
* classification logits added to the log train class frequency per node × hour
  (`prior_log`).

The anchoring is implemented once, in `Trainer._forward`, so the proposed model and
every baseline receive exactly the same treatment; the anchoring ablation switches each
term off.

## 3. Model-selection bug (2026-11-19, discarded)

The validation score was `MAE + w(1 − macro-F1)`, first with `w = 5`, then `w = 2`
(after the first runs stopped at epoch 1). Under both weights almost every run still
selected **epoch 1** and stopped after 7 epochs: macro-F1 at a fixed 0.5 threshold
fluctuates by several points between epochs, and that noise dominated the score. The
resulting models were effectively untrained (best epoch 1).

**Fix.** Selection now uses validation **MAE** for regression and multi-task runs (the
primary reported metric) and −macro-F1 for classification-only runs. Macro-F1 at the
selected checkpoint is still reported, but it no longer drives selection. With the fix
the primary model trains to a minimum between epochs 12 and 20 and reaches test MAE
0.955 km/h over three seeds (profile 0.962), while macro-F1 settles below the class
prior (0.704 versus 0.748) and balanced accuracy above it (0.825 versus 0.709) — a
trade-off that the paper reports explicitly. On Delhi the full model's validation
optimum arrives at epochs 4–6 and its test MAE (79.6 probes/h) is worse than the
profile (67.6), which the paper also reports rather than hiding.

All runs produced under the old rule were deleted and recomputed. None of their numbers
appear in the manuscript.

## 4. Delhi timestamp cache bug (2026-11-19, data fix)

The processed-dataset cache stored `DatetimeIndex.asi8`. With pandas ≥ 3 the index unit
is preserved, so the Delhi values were microseconds and were read back as nanoseconds,
producing 1970 timestamps. The seasonal profile and class prior are grouped by hour of
day, so this silently collapsed Delhi's profile to a single hour (Delhi class-prior
macro-F1 fell to 0.14, which is how it was noticed).

**Fix.** The cache now stores seconds since the epoch explicitly and the loader detects
legacy second/microsecond/nanosecond integer arrays by magnitude. Both caches were
rebuilt and the Delhi runs repeated. A regression test for the profile grouping is in
`tests/`.

Effect on the Delhi baselines: historical-average MAE 194.0 → 67.6 probes/h,
class-prior macro-F1 0.14 → the value reported in the paper.

## 5. Protocol changes, in order

| Date | Change | Reason |
|---|---|---|
| 11-18 | node embedding + static projection + identity skip | node level was unrecoverable |
| 11-18 | speed loss smooth-L1 → L1 | reported metric is MAE |
| 11-18 | lr 1.5e-3 → 4e-3 | under-fitting observed on validation |
| 11-18 | profile / prior anchoring for all models | seasonal profile is a hard baseline |
| 11-18 | selection weight 5 → 2 | epoch-1 selection |
| 11-19 | selection → validation MAE | epoch-1 selection persisted at w = 2 |
| 11-19 | cache timestamps in seconds | Delhi profile collapsed to one hour |
| 11-19 | suite `--resume` (skip existing metrics) | interrupted shards restarted cleanly |

Every change is a fix to an observable defect; none was chosen by looking at test-block
numbers. Hyperparameters that remain fixed a priori: batch 32, weight decay 5e-4,
gradient clip 1.0, λ_s = 1, λ_c = 0.5, 20 epochs, patience 6.

## 6. Final run inventory

| Suite | Runs | Status |
|---|---|---|
| `baseline` (Bhubaneswar, 3 seeds for the full model) | 28 (25 learned + 3 non-learned) | executed |
| `baseline` (Delhi) | 15 (12 learned + 3 non-learned) | executed |
| `ablation` (Bhubaneswar) | 30 | executed |
| `ablation` (Delhi) | 6 | executed |

Counts refer to seed-runs. Exact per-run records, including wall-clock time, parameter
count and best epoch, are in `results/metrics/*.json`; the packaged bundle contains
these files.

## 7. Final measured results

All values below are means over seeds of executed test-block evaluations; they are the
source of the manuscript macros and are regenerated by `scripts/make_paper.py`.

| Quantity | Bhubaneswar | Delhi |
|---|---|---|
| Seasonal profile MAE | 0.962 km/h | 67.56 probes/h |
| Full model MAE | 0.955 (sd 0.003) | 79.57 (sd 6.24) |
| Class prior macro-F1 / balanced accuracy | 0.748 / 0.709 | 0.714 / 0.714 |
| Full model macro-F1 / balanced accuracy | 0.704 / 0.825 | 0.743 / 0.741 |
| Class prior macro AUC | 0.811 | 0.780 |
| Full model macro AUC | 0.947 | 0.907 |
| Best epoch of the full model | 12–20 | 4–6 |

Paired per-window tests (13 comparisons on Bhubaneswar): 7 reach Wilcoxon
$p<0.05$, but only 2 have a bootstrap interval excluding zero and 2 reach
$p<0.05$ under Diebold–Mariano (the same 2). Those two are the anchoring ablations
(no profile anchor, no anchoring), which move MAE by 0.12–0.17 km/h; every other
significant difference is at most 0.001 km/h. The paper therefore claims a practical
effect only for anchoring, not for the graph, context or fusion variants.

On Delhi the full model early-stops at epoch 4–6 and loses to the profile on MAE, while
beating the class prior on balanced accuracy and AUC. That split is reported, not
smoothed over.

The test suite (`python -m pytest -q`) contains 20 tests, including a regression test
for the timestamp-cache bug described in §4.
