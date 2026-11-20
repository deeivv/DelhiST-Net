# Methodology

Every equation below corresponds to code in `src/models/` and `src/training/`; nothing
is described that is not implemented.

---

## 1. Problem definition

Let a road network be a graph \(G=(V,E)\), \(|V|=N\), with \(N=700\) (Bhubaneswar) or
\(N=500\) (Delhi). At hourly step \(t\) node \(n\) carries a traffic state
\(x_{t,n}\in\mathbb{R}\) (speed in km/h or probe count per hour) and a context vector
\(c_t\in\mathbb{R}^{C}\) (weather + calendar, city-level).

Given a history window of length \(T=12\) and horizon \(H=6\),

\[
\hat{y}^{\text{speed}}_{t+1:t+H,n}=f_\theta\big(X_{t-T+1:t},\, C_{t-T+1:t},\, C^{\text{cal}}_{t+1:t+H},\, S\big)_n
\]

\[
\hat{y}^{\text{class}}_{t+1:t+H,n}\in\{0,\dots,K-1\}
\]

where \(S\in\mathbb{R}^{N\times F_s}\) are static node attributes (road class,
length, free-flow speed / speed limit). \(K=3\) in both datasets
(free-flow/mild/heavy; low/medium/high demand).

**Objective.** Minimise a weighted multi-task loss on observed cells only:

\[
\mathcal{L}=\lambda_s\,\mathcal{L}_{\text{speed}}+\lambda_c\,\mathcal{L}_{\text{class}},
\qquad
\mathcal{L}_{\text{speed}}=\frac{1}{|\mathcal{M}|}\sum_{(h,n)\in\mathcal{M}}\mathrm{SmoothL1}\!\left(\hat y_{h,n},y_{h,n}\right),
\qquad
\mathcal{L}_{\text{class}}=-\frac{1}{|\mathcal{V}|}\sum_{(h,n)\in\mathcal{V}} w_{k(h,n)}\log p_{h,n,k(h,n)}
\]

with \(\mathcal{M}\) the observed speed cells, \(\mathcal{V}\) the observed class
cells, and \(w_k\propto 1/n_k\) the balanced class weights computed on the training
block.

---

## 2. Inputs

* Traffic tensor \(X\in\mathbb{R}^{T\times N\times 11}\): (i) the standardised target
  with missing values causally forward-filled, (ii) the observation mask, (iii) the
  train-only seasonal profile, (iv) eight calendar features. Standardisation per node
  uses the **training block only**; the mask channel lets the model distinguish
  "missing" from "zero".
* Context \(C\in\mathbb{R}^{T\times C}\): 7 standardised weather variables and 8
  calendar features (hour/dow/month sine-cosine, weekend, holiday).
* Future calendar \(C^{\text{cal}}\in\mathbb{R}^{H\times 8}\): deterministic, hence
  legitimately known at forecast time. Weather is never available for the future.
* Static attributes \(S\in\mathbb{R}^{N\times F_s}\), standardised across nodes.

### 2.1 Seasonal anchoring

Two train-only statistics anchor both tasks:

\[
\pi_{n}(h)=\operatorname*{mean}_{\substack{t\in\mathcal{T}_{\text{train}}\\ \operatorname{hour}(t)=h}} y_{t,n},
\qquad
\ell_{n,k}(h)=\log\frac{c_{n,k}(h)+\tfrac12}{\sum_{k'}\big(c_{n,k'}(h)+\tfrac12\big)}
\]

with \(c_{n,k}(h)\) the count of class \(k\) at node \(n\) in hour \(h\) inside the
training block. The regression head predicts the deviation from \(\pi\), and the
classification head adds \(\ell\) as a log-prior:

\[
\hat y_{t+h,n}=\underbrace{\pi_n(h)}_{\text{profile}}+\underbrace{\Delta_\theta(\cdot)_{h,n}}_{\text{learned}},
\qquad
\hat p_{t+h,n}=\operatorname*{softmax}\big(\underbrace{\ell_n(h)}_{\text{prior}}+g_\theta(\cdot)_{h,n}\big).
\]

Both anchors are applied **identically to every learned model**, including the
published baselines, and can be switched off (`training.profile_anchor`,
`training.prior_anchor`) for the anchoring ablation. This is standard residual/prior
anchoring, not a novelty claim; it exists so that architectural comparisons are not
dominated by the daily cycle.


---

## 3. Graphs

**Static prior.** A Gaussian-kernel \(k\)-NN graph on segment centroids
(\(k=8\)), fused with road-topology edges (shared endpoints within 25 m for Delhi,
shared OSM way for Bhubaneswar), row-normalised:

\[
A^{s}_{ij}=\frac{\tilde A_{ij}}{\sum_j \tilde A_{ij}},\qquad
\tilde A_{ij}=\max\!\left(\exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right), \mathbb{1}[\text{topology}_{ij}]\right)
\]

with \(\sigma\) the median k-NN distance. Self-loops are excluded; the residual
connection in each convolution supplies the self-information.

**Adaptive graph.** Learnable node embeddings \(E_1,E_2\in\mathbb{R}^{N\times r}\)
(\(r=8\)): \(A^{a}=\mathrm{rowsoftmax}\big(\mathrm{ReLU}(E_1E_2^\top)\big)\).

**Context-conditioned dynamic graph.** The implemented form is a low-rank,
prior-masked attention kernel:

\[
u_{t,n}=\big[z_{t,n}\,\|\, \bar c_t\big],\qquad
q_{t,n}=W_q u_{t,n},\quad k_{t,n}=W_k u_{t,n}
\]

\[
s_{t,nm}=\frac{q_{t,n}^\top k_{t,m}}{\sqrt r},\qquad
\ell_{t,nm}=\log\big(A^{s}_{nm}+\epsilon\big)+\log\big(A^{a}_{nm}+\epsilon\big)+\tau\, s_{t,nm}
\]

\[
\mathcal{N}_k(n)=\mathrm{topk}_m\ \ell_{t,nm},\qquad
\alpha_{t,nm}=\frac{\exp(\ell_{t,nm})}{\sum_{m'\in\mathcal{N}_k(n)}\exp(\ell_{t,nm'})}
\]

where \(z_{t,n}\) is the temporal encoding of node \(n\) over the history window,
\(\bar c_t\) the window-mean context, and \(\tau\) a learned temperature. This is the
only mechanism by which context changes *spatial* relationships; it is ablated
against static, adaptive and traffic-only dynamic graphs. **We make no claim that
context-conditioned adjacency is itself novel** — see `RESEARCH_GAP.md`.

Because the kernel is low-rank and the adjacency is sparsified to \(k=6\) neighbours,
message passing costs \(O(BTNk d)\) rather than \(O(BTN^2 d)\).

---

## 4. Encoders

**Temporal (node-wise, shared weights).** Two variants, ablated:

* *Transformer*: 2 pre-norm layers, 4 heads, \(d=32\), learned positional encoding,
  GELU feed-forward, final layer norm on the last token.
* *Multi-scale TCN*: parallel dilated causal convolutions at dilations 1/2/4 with
  GLU activations, fused by a learned softmax over scales.

**Spatial.** Two residual sparse graph-convolution layers on \((\alpha_t,\mathcal{N}_k)\):

\[
H^{(l+1)}_n=\mathrm{LN}\Big(H^{(l)}_n+\mathrm{Dropout}\big(\mathrm{GELU}(W^{(l)}\textstyle\sum_{m\in\mathcal{N}_k(n)}\alpha_{nm}H^{(l)}_m)\big)\Big)
\]

**Context fusion.** The node representation \(H\) and the encoded context
\(g(\bar c)\in\mathbb{R}^d\) (broadcast to nodes) are combined by
attention fusion \(H'=\sum_{i\in\{H,g\}}\beta_i v_i\),
\(\beta=\mathrm{softmax}(\mathrm{MLP}(\cdot))\); `concat` and `gate` variants exist
for the fusion ablation.

**Heads.** A shared horizon decoder conditions each node embedding on the future
calendar embedding for step \(h\), then emits \(\hat y_{h,n}\in\mathbb{R}\) and
\(\hat p_{h,n}\in\Delta^{K-1}\) through separate linear heads.

---

## 5. Training protocol

| Item | Value |
|---|---|
| Optimiser | AdamW, lr \(4\times10^{-3}\), weight decay \(5\times10^{-4}\) |
| Batch | 32 windows |
| Speed loss | masked \(\ell_1\) on standardised residuals (MAE-aligned) |
| Class loss | class-weighted cross-entropy, `ignore_index = -1` |
| Gradient clipping | 1.0 (global norm) |
| Max epochs | 20 (suites), early stopping patience 6 (4 in ablation overrides) |
| Model selection | validation **MAE** for regression and multi-task runs (the primary reported metric); −macro-F1 for classification-only runs. Macro-F1 at the selected checkpoint is reported but does not drive selection. |
| Seeds | 13, 29 for baselines and ablations; 13, 29, 47 for the primary model |
| Loss weights | \(\lambda_s=1.0,\ \lambda_c=0.5\) (fixed a priori, not tuned on test) |
| Hardware | CPU, 4 threads per worker, 3 workers |

Model selection uses the validation block only; the test block is touched once, for
the reported numbers. The learning rate and the \(\ell_1\) speed loss were chosen on
the validation block after an observed under-fitting regime (the first configuration
reported in the experiment log), and the change is recorded rather than hidden.

**Why selection is MAE-only.** A first pass used `MAE + 2(1 − macro-F1)` as the
validation score. Because macro-F1 at a fixed threshold fluctuates by several points
between epochs early in training, that score selected epoch 1 for almost every run and
stopped training before the regression head had converged (best epoch 1, 7 epochs
run). The rule was replaced with validation MAE and the affected runs were recomputed;
the earlier results are not reported.

---

## 6. Baselines

All learned baselines share the same inputs, window set, decoder, optimiser and early
stopping, so differences are attributable to the modelling assumption:

| Baseline | Temporal | Graph | Context |
|---|---|---|---|
| Persistence | last observed value | – | – |
| Historical average | node × hour-of-day mean (train) | – | – |
| Class prior | modal class per node × hour | – | – |
| Linear AR (VAR-style) | linear map over \(T\times2\) inputs | – | – |
| LSTM / GRU | recurrent | – | – |
| Multi-scale TCN | dilated conv | – | – |
| Temporal Transformer | attention | – | – |
| STGCN\* | TCN | static | – |
| AGCRN\* | GRU | adaptive | – |
| Graph WaveNet\* | TCN | adaptive | – |
| ASTGCN\* | Transformer | traffic-only dynamic | – |
| STAEformer\* | Transformer | adaptive | – |
| Context + static graph | Transformer | static | weather + calendar |

\*Re-implementations of the published *idea* under our protocol and compute budget
(top-k sparse message passing, small hidden size), not the authors' code. They are
labelled with an asterisk everywhere, including in the paper.

---

## 7. Metrics

Regression (observed cells only): MAE, RMSE, MAPE (cells with \(y>5\) km/h), WMAPE, R².
Classification: accuracy, macro/weighted F1, balanced accuracy, MCC, macro one-vs-rest
ROC-AUC and PR-AUC, per-class precision/recall/F1, confusion matrix.

Stratification: per horizon \(h=1..6\), hour of day, weekday/weekend, weather
condition (dry / light rain / rain), observed congestion regime, and per node
(spatial maps).

## 8. Statistical analysis

Predictions are aligned window-by-window, so comparisons are paired:

* Wilcoxon signed-rank test on per-window MAE;
* percentile bootstrap (1,000 resamples) of the mean MAE difference, 95 % interval;
* Diebold–Mariano statistic on the loss differential.

With two seeds per configuration we do **not** claim seed-level significance; the
paired test operates on the ~52 test windows, and the multi-seed spread is reported
separately as mean ± SD. This is stated in the paper.

## 9. Ablation ladder

A0 static graph → A1 adaptive → A2 traffic-only dynamic → A3 context-conditioned
dynamic (full) → plus context removal, fusion variants, temporal-encoder swap,
single- vs multi-scale, and single-task vs multi-task. Each rung differs from the
full model in exactly one component.

## 10. Reproducibility

All runs are seeded (`torch`, `numpy`, `random`, hash seed), executed sequentially per
worker, and write a JSON record containing the seed, parameter count, best epoch,
per-epoch history and both validation and test metrics. Dataset arrays are cached to
`data/processed/*.npz` after construction so every run sees byte-identical inputs.
