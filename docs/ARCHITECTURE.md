# Architecture

`DelhiSTNet` (`src/models/delhist.py`) is one backbone with switchable graph,
temporal, fusion and context modules, so every row of the ablation ladder is produced
by the same code path.

---

## 1. Tensors

| Symbol | Shape | Meaning |
|---|---|---|
| `x` | `[B, T, N, 11]` | ch0 causally imputed standardised target, ch1 observation mask, ch2 seasonal profile, ch3–10 calendar |
| `ctx` | `[B, T, 15]` | 7 standardised weather variables + 8 calendar features (window) |
| `ctx_future` | `[B, H, 8]` | deterministic calendar for the target hours |
| `static` | `[N, F_s]` | road-class one-hot, speed limit, log length (Bhubaneswar adds road type) |
| `prior` | `[N, N]` | row-normalised static graph (kNN-Gaussian ∪ topology) |
| `base` | `[B, H, N]` | train-only node × hour-of-day speed profile (standardised) |
| `prior_log` | `[B, H, N, K]` | log train class frequency per node × hour of day |
| `y` | `[B, H, N]` | standardised target |
| `mask` | `[B, H, N]` | 1 where observed |
| `cls` | `[B, H, N]` | class label, −1 where unobserved |

With `T = 12`, `H = 6`, `N ∈ {700, 500}`, `K = 3`, `d = 32`.

## 2. Forward pass

```
x ──Linear(11→d)──► + node_emb[N,d] + static_proj(static)[N,d]
                     │
                     ▼
        node-wise temporal encoder (shared over nodes)
        transformer: 2 pre-norm layers, 4 heads, d=32
        tcn:         3 dilated branches (1,2,4) + GLU + softmax scale gate
                     │  z [B,N,d]
                     ▼
        ┌── dynamic graph builder ─────────────────────────────┐
        │  q = W_q [z ‖ c̄],  k = W_k [z ‖ c̄]                   │
        │  logits = τ·qkᵀ/√r + log(A_static+ε) + log(A_adapt+ε)│
        │  top-k (k=6) → row-softmax → (values, indices)        │
        └──────────────────────────────────────────────────────┘
                     │
                     ▼
        2 × sparse graph conv (residual + LayerNorm + GELU + dropout)
                     │  zs [B,N,d]
                     ▼
        context fusion: attention / gate / concat with g(context)
                     │
                     ▼
        + node_emb + static_proj          (identity skip)
                     │
                     ▼
        horizon decoder: z + W_c cal[h]  →  shared MLP
                     ├── speed head:  Linear(d→1)  + base[h,n]      → [B,H,N]
                     └── class head:  Linear(d→K)  + prior_log[h,n] → [B,H,N,K]
```

The two `+ base` / `+ prior_log` terms are applied in `Trainer._forward`
(`profile_anchor`, `prior_anchor`), not in the model, so **every** model in the zoo
gets the identical anchoring and the ablation is a configuration flag.

## 3. Why the identity skip exists

The target is standardised **per node**, so two segments with the same local dynamics
are indistinguishable to a weight-shared encoder. Message passing also mixes each node
with its neighbours. Without a residual path carrying the node embedding (and static
attributes) straight to the decoder, the decoder cannot recover a node-specific level.
This was measured: removing it kept training MAE at ≈1.43 km/h against a 0.88 km/h
profile baseline; with it, the same model reaches ≈0.88. It is a correctness fix, not
a novelty claim.

## 4. Graph builder

`GraphBuilder(mode)`:

| mode | adjacency |
|---|---|
| `static` | `A_static` only (kNN ∪ topology, row-normalised) |
| `adaptive` | `rowsoftmax(ReLU(E₁E₂ᵀ))`, `E ∈ R^{N×8}` |
| `dynamic` | low-rank attention from `z` only, top-k |
| `context_dynamic` | attention from `[z ‖ c̄]` + log-prior masking (`A_static`, `A_adapt`), top-k |

Top-k sparsification gives `O(B·T·N·k·d)` message passing instead of `O(B·T·N²·d)`;
the dense logits are still `N × N` but only materialised per batch item once.

## 5. Parameter budget

| Configuration | Parameters |
|---|---|
| DelhiST-Net, `d=32`, `N=700`, `r=8`, `k=6` | 60,598 |
| Context + static graph (`context_static`) | 48,646 |
| Temporal Transformer baseline (`transformer`) | 45,988 |
| Multi-scale TCN baseline (`tcn`) | 45,479 |
| STGCN* | 45,480 |
| AGCRN* | 50,725 |
| Graph WaveNet* | 56,680 |
| ASTGCN* | 57,701 |
| STAEformer* | 57,189 |
| GRU baseline (`gru`) | 33,188 |
| LSTM baseline (`lstm`) | 35,300 |
| Linear AR (`linear_ar`) | 3,192 |

Parameter count is recorded per run in `results/metrics/*.json` (field `n_params`) and
reported in the cost table. The node embedding (`700 × 32`) is the main difference
between the full model and the encoder-only baselines.

## 6. Cost

Measured on a 12-core CPU with 4 threads, batch 32, Bhubaneswar (700 nodes, 239
training windows, 8 batches/epoch). Seconds per epoch are `train_seconds / epochs_run`,
averaged over seeds, and include the validation pass:

| Configuration | s / epoch | 20-epoch budget |
|---|---|---|
| ASTGCN* | 50.7 | ≈ 17 min |
| Graph WaveNet* | 48.2 | ≈ 16 min |
| Temporal Transformer | 34.6 | ≈ 12 min |
| DelhiST-Net (transformer encoder) | 28.2 | ≈ 9 min |
| STAEformer* | 27.0 | ≈ 9 min |
| Context + static graph | 26.9 | ≈ 9 min |
| AGCRN* | 13.5 | ≈ 4.5 min |
| Multi-scale TCN | 9.5 | ≈ 3 min |
| STGCN* | 9.2 | ≈ 3 min |
| GRU / LSTM | 6.0 / 5.8 | ≈ 2 min |
| Linear AR | 0.5 | < 1 min |

Delhi (500 nodes, 271 training windows) costs less per epoch: 18.6 s for DelhiST-Net,
21.7 for ASTGCN*, 9.1 for AGCRN*, 8.2 for STGCN*, 4.6 for LSTM — but the full model
early-stops after ~11 epochs there, so its wall-clock advantage over Bhubaneswar is
larger than the per-epoch ratio suggests.

The node-wise Transformer encoder is the dominant cost inside the proposed model
(`O(B·N·T·d²)` because it is applied to every node sequence independently); attention
over nodes is restricted to top-6 neighbours, which is why the graph operations cost
comparatively little. ASTGCN* and Graph WaveNet* are slower than the proposed model
under this implementation because their attention/convolution stacks are applied more
densely. Multi-task heads add no measurable cost.

## 7. Files

| File | Contents |
|---|---|
| `src/models/blocks.py` | `MultiScaleTCN`, `TemporalTransformer`, `RecurrentTemporal`, `NodeTemporalEncoder`, `GraphBuilder`, `SparseGraphConv`, `AttentionFusion`, `ContextEncoder`, `HorizonDecoder` |
| `src/models/delhist.py` | `DelhiSTNet` |
| `src/models/registry.py` | `MODEL_ZOO`, `build_model`, `LinearAR` |
| `src/training/trainer.py` | optimisation loop, anchoring, early stopping, denormalised evaluation |
| `src/graph/static_graph.py` | `haversine_matrix`, `knn_gaussian_graph`, `connectivity_from_segments`, `row_normalize` |
