# References

Every item below was checked against an OpenAlex record (title, venue, year, DOI)
at build time. Items that could not be verified are listed in §C and are **not cited
as evidence** anywhere in the manuscript or in `docs/`.

## A. Datasets

[D1] S. Routaray, *Bhubaneswar City Hourly Traffic Dataset*, Kaggle, 2026.
CC BY 4.0. https://www.kaggle.com/datasets/shibhamroutaray/bhubaneswar-city-hourly-traffic-dataset

[D2] R. Madhuwala, *New Delhi Traffic Probe and Analytics 2024*, Kaggle, 2024.
CC BY 4.0. https://www.kaggle.com/datasets/rawsi18/new-delhi-traffic-probe-and-analytics-2024

[D3] Open-Meteo, *Historical Weather API (ERA5 archive)*, CC BY 4.0.
https://archive-api.open-meteo.com/v1/archive

## B. Methods and benchmarks

[B1] B. Yu, H. Yin, Z. Zhu, "Spatio-Temporal Graph Convolutional Networks: A Deep
Learning Framework for Traffic Forecasting," *IJCAI*, 2018. doi:10.24963/ijcai.2018/505

[B2] Y. Li, R. Yu, C. Shahabi, Y. Liu, "Diffusion Convolutional Recurrent Neural
Network: Data-Driven Traffic Forecasting," *ICLR*, 2018. arXiv:1707.01926.
doi:10.48550/arXiv.1707.01926

[B3] Z. Wu, S. Pan, G. Long, J. Jiang, C. Zhang, "Graph WaveNet for Deep
Spatial-Temporal Graph Modeling," *IJCAI*, 2019. doi:10.24963/ijcai.2019/264

[B4] S. Guo, Y. Lin, N. Feng, C. Song, H. Wan, "Attention Based Spatial-Temporal
Graph Convolutional Networks for Traffic Flow Forecasting," *AAAI*, 2019.
doi:10.1609/aaai.v33i01.3301922

[B5] L. Bai, L. Yao, C. Li, X. Wang, C. Wang, "Adaptive Graph Convolutional Recurrent
Network for Traffic Forecasting," *NeurIPS*, 2020. arXiv:2007.02842.
doi:10.48550/arXiv.2007.02842

[B6] H. Liu, Z. Dong, R. Jiang, J. Deng, J. Deng, Z. Chen, G. Song, "Spatio-Temporal
Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting," *CIKM*,
2023. doi:10.1145/3583780.3615160

[B7] Y. Huang, et al., "DST-GTN: Dynamic Spatio-Temporal Graph Transformer Network for
Traffic Forecasting," arXiv:2404.11996, 2024. doi:10.48550/arXiv.2404.11996

[B8] Z. Xiao, Q. Shen, C. Li, D. Li, Q. Liu, "An adaptive spatiotemporal dynamic graph
convolutional network for traffic prediction," *Scientific Reports*, 2025.
doi:10.1038/s41598-025-12261-7

[B9] A. Liu, Y. Zhang, "Spatial–Temporal Dynamic Graph Convolutional Network With
Interactive Learning for Traffic Forecasting," *IEEE Trans. Intell. Transp. Syst.*,
2024. doi:10.1109/TITS.2024.3362145

[B10] Y. Zhang, et al., "Dynamic Graph Convolutional Recurrent Network for Traffic
Prediction: Benchmark and Solution," *ACM Trans. Knowl. Discov. Data*, 2022.
doi:10.1145/3532611

[B11] Z. Zhang, M. Zhao, H. Gao, M. Raubal, "Incorporating multimodal context
information into traffic speed forecasting through graph deep learning,"
*Int. J. Geogr. Inf. Sci.*, 2023. doi:10.1080/13658816.2023.2234959

[B12] Z. Zhang, et al., "Context-Aware Knowledge Graph Framework for Traffic Speed
Forecasting Using Graph Neural Network," *IEEE Trans. Intell. Transp. Syst.*, 2024.
doi:10.1109/TITS.2024.3520511

[B13] X. Zheng, et al., "Spatial-temporal incident-aware dynamic graph convolution
networks for traffic flow prediction," *Expert Syst. Appl.*, 2025.
doi:10.1016/j.eswa.2025.130689

[B14] Z. Li, Z. Li, et al., "Multi-task Learning for Sparse Traffic Forecasting,"
arXiv:2211.09984, 2022. doi:10.48550/arXiv.2211.09984

[B15] Y. Liu, et al., "MuGIL: A Multi-Graph Interaction Learning Network for
Multi-Task Traffic Prediction," *Knowledge-Based Systems*, 2024.
doi:10.1016/j.knosys.2024.112709

[B16] M. Kopp, et al., "Traffic4cast at NeurIPS 2021 — Temporal and Spatial Few-Shot
Transfer Learning in Gridded Geo-Spatial Processes," arXiv:2203.17070, 2022.
doi:10.48550/arXiv.2203.17070

[B17] R. Jiang, et al., "Spatio-Temporal Meta-Graph Learning for Traffic Forecasting,"
*AAAI*, 2023. doi:10.1609/aaai.v37i7.25976

[B18] Z. Diao, X. Wang, D. Zhang, Y. Liu, K. Xie, "Dynamic Spatial-Temporal Graph
Convolutional Neural Networks for Traffic Forecasting," *AAAI*, 2019.
doi:10.1609/aaai.v33i01.3301890

[B19] F. Huang, P. Yi, J. Wang, M. Li, J. Peng, "A dynamical spatial-temporal graph
neural network for traffic demand prediction," *Information Sciences*, 2022.
doi:10.1016/j.ins.2022.02.031

[B20] A. Vaswani, et al., "Attention Is All You Need," *NeurIPS*, 2017.
arXiv:1706.03762. doi:10.48550/arXiv.1706.03762

[B21] J. Jiang, et al., "Graph neural network for traffic forecasting: A survey,"
*Expert Syst. Appl.*, 2022. doi:10.1016/j.eswa.2022.117921

## C. Referenced in the project brief but NOT verifiable at build time

[C1] A 2026 "STIDGCN" study combining traffic, incidents, weather, dynamic graph
convolution, spatio-temporal attention and multi-feature fusion. No bibliographic
record was retrievable from OpenAlex, Crossref-indexed search or arXiv listing during
this build. It is therefore **not cited** and no claim in the manuscript relies on it.
If it exists as described, it directly reduces any novelty that could be attributed to
weather/context fusion, and §5 of `docs/RESEARCH_GAP.md` says so.

## D. Statistical procedures

Wilcoxon signed-rank test (Wilcoxon, 1945), percentile bootstrap (Efron, 1979) and the
Diebold–Mariano test (Diebold & Mariano, 1995) are standard procedures implemented via
`scipy.stats`; no methodological novelty is claimed for them.
