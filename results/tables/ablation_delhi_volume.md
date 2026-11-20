**delhi_volume: ablation ladder**

| Model | MAE | MAE sd | RMSE | MAPE (%) | R² | Macro F1 | Bal. acc. | Params | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| DelhiST-Net (traffic-only dynamic) | 76.544 | 4.564 | 117.021 | 19.329 | 0.909 | 0.740 | 0.735 | 50,822 | 2 |
| DelhiST-Net (full) | 79.571 | 6.243 | 121.780 | 20.457 | 0.902 | 0.743 | 0.741 | 51,062 | 2 |
| Context + static graph | 81.220 | 5.941 | 125.992 | 19.788 | 0.895 | 0.723 | 0.721 | 42,310 | 2 |
| DelhiST-Net (static graph) | 81.220 | 5.941 | 125.992 | 19.788 | 0.895 | 0.723 | 0.721 | 42,310 | 2 |
| DelhiST-Net (full) | 98.019 | 2.166 | 145.812 | 32.193 | 0.859 | 0.670 | 0.667 | 51,062 | 2 |
