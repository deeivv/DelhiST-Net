# Third-party notices

This repository contains **original code** (MIT, see `LICENSE`). No source code was
copied from the papers or repositories listed below. They are acknowledged either
because a dependency is used at run time or because a published *idea* was
re-implemented from its mathematical description.

---

## 1. Software dependencies

| Package | Version used | Licence | Role |
|---|---|---|---|
| Python | 3.14.0 | PSF-2.0 | interpreter |
| NumPy | 2.5.5 | BSD-3-Clause | numerics |
| pandas | 3.1.1 | BSD-3-Clause | tabular data, time handling |
| SciPy | 1.18.1 | BSD-3-Clause | Wilcoxon, bootstrap support |
| scikit-learn | 1.9.1 | BSD-3-Clause | metrics |
| Matplotlib | 3.11.2 | PSF-based (matplotlib licence) | figures |
| NetworkX | 3.x | BSD-3-Clause | graph utilities |
| PyArrow | 15.x | Apache-2.0 | Parquet reading |
| PyYAML | 6.x | MIT | configuration |
| PyTorch | 2.15.0+cpu | BSD-3-Clause | models, training |
| pytest | 9.2.0 | MIT | test suite |

Full text of each licence is distributed with the corresponding package.

## 2. Typesetting

`paper/IEEEtran.cls` and `paper/IEEEtran.bst` are the official IEEEtran LaTeX class
and bibliography style by Michael Shell and contributors, distributed under the
**LaTeX Project Public License (LPPL) 1.3**. They are included unmodified so the
manuscript compiles offline. The class is *not* a product of this project.

## 3. Published methods re-implemented from their descriptions

| Method | Reference | What was re-implemented | Code copied |
|---|---|---|---|
| STGCN | Yu, Yin & Zhu, IJCAI 2018 | gated temporal conv + static spectral-style graph conv | no |
| DCRNN | Li et al., ICLR 2018 | diffusion-style neighbourhood aggregation (concept) | no |
| Graph WaveNet | Wu et al., IJCAI 2019 | adaptive adjacency from node embeddings | no |
| ASTGCN | Guo et al., AAAI 2019 | spatial/temporal attention over graph convolution | no |
| AGCRN | Bai et al., NeurIPS 2020 | node embeddings + recurrent encoder | no |
| STAEformer | Liu et al., CIKM 2023 | adaptive spatio-temporal embeddings with a Transformer | no |
| DST-GTN | Huang et al., arXiv 2024 | dynamic graph + Transformer framing (concept) | no |
| AST-DGCN | Xiao et al., *Sci. Rep.* 2025 | time-varying adaptive adjacency (concept) | no |
| MCGCN | Zhang et al., IJGIS 2023 | multimodal context fusion for speed (concept) | no |
| Context-KG | Zhang et al., IEEE T-ITS 2025 | context representation + GNN head (concept) | no |

All implementations here are deliberately *protocol-matched* rather than
architecture-faithful: one shared backbone with switchable graph/temporal/fusion
modules, small hidden width and top-k sparse message passing so that everything runs
on a CPU. They are labelled with an asterisk (`STGCN*`, `AGCRN*`, …) in every table
and in the manuscript. They are **not** the authors' code and their published numbers
are not reproduced.

## 4. Repositories inspected (conceptual reference only)

| Repository | Licence status at inspection | Use |
|---|---|---|
| `jeongwhanchoi/STGCN` | MIT | understanding the graph+temporal pipeline |
| `ZhangWeiT/ASTGCN` | no explicit licence file observed | conceptual only |
| `LeiBAI/AGCRN` | no explicit licence file observed | conceptual only |
| `aprbw/traffic_prediction` | mixed third-party collection | index only; original papers used |
| `aprbw/G-SWaN` | see repository | conceptual: sensor-specific dynamics |
| `trafficpre/MuGIL` | see repository | conceptual: multi-task interaction |
| `iarai/NeurIPS2022-traffic4cast` | competition baseline, see repository | conceptual: task framing |
| `omarsaud/AccelTraffic` | see repository | conceptual: causal preprocessing |

Where no explicit licence was found, the repository was read for understanding only
and **no code, data or weights were copied**. Nothing in this repository is derived
from them at the source level.

## 5. Data

Neither raw dataset is redistributed in this repository or in the submitted bundle.
Both are CC BY 4.0 and are downloaded by `scripts/fetch_data.py` from their original
public locations. See `DATASET_SOURCES.md` for attribution text and licence terms.
Weather data are from the Open-Meteo ERA5 archive (CC BY 4.0).
