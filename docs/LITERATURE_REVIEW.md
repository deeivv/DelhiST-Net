# Literature review

Scope: classical forecasting → deep learning → graph models → attention → dynamic
graphs → context-aware models → multi-task / multi-scale. Bibliographic details below
were checked against OpenAlex records at build time (titles, venues, years, DOIs).
Entries that could not be verified are explicitly marked and are not used as evidence
for any claim.

---

## 1. Classical and statistical forecasting

Univariate ARIMA and multivariate VAR models remain the standard statistical
reference for short-horizon traffic series. They are linear, assume (weak)
stationarity after differencing, and scale poorly to thousands of interacting
segments, but they are the reference a reviewer expects. State-space/Kalman
formulations handle missing observations naturally and were the backbone of
pre-deep-learning traffic estimation. This project therefore includes a per-node
linear autoregression (VAR-style) and two seasonal references (persistence,
historical average) rather than comparing only against deep models.

## 2. Deep sequence models

LSTM/GRU encoders handle temporal dependence but treat each sensor independently
unless paired with a spatial operator. Temporal convolutional networks (TCN) replace
recurrence with dilated causal convolutions, giving larger receptive fields and better
parallelism. The multi-scale TCN used here follows that line: dilations 1/2/4 over a
12-hour window cover 3-, 6- and 12-hour structure.

## 3. Graph neural networks for traffic

* **STGCN** (Yu, Yin & Zhu, IJCAI 2018, DOI 10.24963/ijcai.2018/505) — Chebyshev
  spectral graph convolution stacked with gated temporal convolution; the canonical
  "graph + temporal" template.
* **DCRNN** (Li et al., ICLR 2018, arXiv 1707.01926) — diffusion convolution inside a
  GRU, directed graphs, scheduled sampling.
* **Graph WaveNet** (Wu et al., IJCAI 2019, DOI 10.24963/ijcai.2019/264) — adaptive
  adjacency learned from node embeddings plus dilated temporal convolution.
* **ASTGCN** (Guo et al., AAAI 2019, DOI 10.1609/aaai.v33i01.3301922) — spatial and
  temporal attention on top of graph convolution.
* **AGCRN** (Bai et al., NeurIPS 2020, arXiv 2007.02842) — node-specific parameters and
  a data-adaptive adjacency inside a recurrent encoder.

These five define the baseline families that any dynamic-graph claim must beat, and
all of them are re-implemented (asterisked) in this project under one protocol.

## 4. Attention and Transformers

The Transformer (Vaswani et al., NeurIPS 2017, arXiv 1706.03762) replaced recurrence
with self-attention. **STAEformer** (Liu et al., CIKM 2023, DOI 10.1145/3583780.3615160)
showed that a plain Transformer with spatio-temporal adaptive embeddings is competitive
with specialised graph architectures — a direct challenge to the assumption that graph
inductive bias is always necessary. This is precisely why the present study includes a
graph-free Transformer baseline and an explicit "does the Transformer help?" ablation
rather than asserting attention is beneficial.

## 5. Dynamic and adaptive graphs

Static adjacency cannot express that two segments become coupled only under rain,
peak demand or an incident. The literature has moved in three directions:

1. **Learned static-but-adaptive** adjacency from node embeddings (Graph WaveNet,
   AGCRN).
2. **Time-varying** adjacency generated per time step from hidden states.
3. **Graph Transformers** where attention *is* the adjacency, e.g. **DST-GTN**
   (Huang et al., 2024, arXiv 2404.11996), which builds dynamic spatial-temporal graph
   representations with a Transformer backbone, and **AST-DGCN** (Xiao et al.,
   *Scientific Reports* 2025, DOI 10.1038/s41598-025-12261-7), which generates
   time-evolving adaptive graphs and jointly models spatial-temporal dependence.
4. **Interactive/multi-graph learning**, e.g. Liu & Zhang (IEEE T-ITS 2024,
   DOI 10.1109/TITS.2024.3362145) and the benchmark/solution study of Li et al.
   (ACM TKDD 2022, DOI 10.1145/3532611).

**Consequence for this project:** "dynamic adjacency" is not a contribution. What can
still be studied is *what the dynamics are conditioned on* and whether that conditioning
is worth its cost. This work isolates context-conditioned adjacency and tests it against
three weaker graph regimes.

## 6. Context-aware traffic forecasting

* **MCGCN** (Zhang, Zhao, Gao & Raubal, IJGIS 2023,
  DOI 10.1080/13658816.2023.2234959) fuses spatial and temporal context through
  hierarchical spatial embedding, multivariate temporal modelling and attention-based
  multimodal fusion for speed forecasting.
* **Context-aware knowledge graph framework** (Zhang, Wang, Gao & Raubal, IEEE T-ITS
  2025, DOI 10.1109/TITS.2024.3520511) combines contextual representations with
  multi-head self-attention and GNN prediction.
* **Incident-aware dynamic graph convolution** (Zheng, Luo & Hu, *ESWA* 2025,
  DOI 10.1016/j.eswa.2025.130689) conditions dynamic graph convolution on traffic
  incidents alongside weather.

The overlap with the present architecture is substantial: weather + dynamic graph +
attention fusion has been published. **Weather-awareness is therefore treated as a
component to be measured, not a novelty claim.**

*Unverified:* the project brief refers to a 2026 "STIDGCN" study combining traffic,
incidents, weather, dynamic graph convolution, spatio-temporal attention and
multi-feature fusion. No bibliographic record for it could be retrieved during this
build, so it is not cited; if it exists as described, it further reduces any novelty
attributable to weather/context fusion. This is stated in `RESEARCH_GAP.md`.

## 7. Multi-task traffic prediction

* **Multi-task learning for sparse traffic forecasting** (Li, Li & Gong, 2022,
  arXiv 2211.09984) predicts congestion classes and speeds jointly with graph
  learning.
* **MuGIL** (Liu et al., *Knowledge-Based Systems* 2024,
  DOI 10.1016/j.knosys.2024.112709) is a multi-graph interaction network for multi-task
  traffic prediction, with shared and task-specific representations.
* **Traffic4cast** (Kopp et al., NeurIPS 2021 competition report,
  arXiv 2203.17070) established city-scale congestion-class prediction on road graphs
  as a community benchmark.

**Consequence:** jointly predicting speed and congestion is not novel. The open
question is narrower — whether a *shared* representation improves the minority
congestion classes without hurting regression, measured against matched single-task
models.

## 8. Multi-scale temporal modelling

Multi-scale designs (recent multi-scale spatio-temporal graph models; MegaCRN-style
meta-graph learning, Jiang et al., AAAI 2023, DOI 10.1609/aaai.v37i7.25976) argue that
short-term fluctuations and daily/weekly structure need different receptive fields.
With only 16.4 days of Bhubaneswar data, a genuine weekly branch is not identifiable,
so this work implements and ablates **multi-scale dilation** (1/2/4) rather than
claiming multi-scale weekly modelling.

## 9. Open-source implementations consulted (conceptual reference only)

| Repository | Licence status observed | Use in this project |
|---|---|---|
| `jeongwhanchoi/STGCN` | MIT (per repository) | conceptual: graph+temporal pipeline |
| `ZhangWeiT/ASTGCN` | no explicit licence on inspection | conceptual only, no code copied |
| `LeiBAI/AGCRN` | no explicit licence on inspection | conceptual only |
| `aprbw/traffic_prediction` | collection of third-party code, mixed | index only; original papers used |
| `aprbw/G-SWaN` | see repository | conceptual: sensor-specific dynamics |
| `trafficpre/MuGIL` | see repository | conceptual: multi-task interaction |
| `iarai/NeurIPS2022-traffic4cast` | competition baseline, see repository | conceptual: city-graph task framing |
| `omarsaud/AccelTraffic` | see repository | conceptual: causal preprocessing, multi-seed evaluation |

No code from these repositories was copied. All models here are independent
implementations of the published mathematical ideas; licences are recorded in
`THIRD_PARTY_NOTICES.md`. Where a repository had no explicit licence, it was used only
to understand the method, never as a source of code.

## 10. Positioning summary

| Theme | Established | This work |
|---|---|---|
| Graph + temporal forecasting | STGCN, DCRNN, Graph WaveNet | re-implemented as baselines |
| Adaptive graph | Graph WaveNet, AGCRN | ablated |
| Dynamic graph | DST-GTN, AST-DGCN, Li et al. 2022 | ablated |
| Context fusion | MCGCN, context-KG, incident-aware DGCN | ablated, not claimed as novel |
| Multi-task speed+congestion | Li et al. 2022, MuGIL, Traffic4cast | ablated, not claimed as novel |
| Multi-scale | MegaCRN-style, multi-scale STGNNs | ablated |
| Indian-city evidence | sparse | two real Indian datasets, documented gap |

The contribution therefore cannot be "we combine context, dynamic graphs,
Transformers and multi-task learning". It has to be an empirical, controlled statement
about *which* of those components earns its keep on real Indian urban data, under a
leakage-audited protocol — see `RESEARCH_GAP.md`.
