**Paired test-set comparisons (per-window MAE, identical windows)**

| Comparison | Dataset | ΔMAE | 95% bootstrap CI | Wilcoxon p | rel. change |
|---|---|---|---|---|---|
| delhist vs stgcn | bbsr_speed | +0.003 | [-0.006, +0.012] | 4.55e-01 | +0.34% |
| delhist vs astgcn | bbsr_speed | +0.001 | [-0.009, +0.011] | 2.82e-02 | +0.13% |
| delhist vs context_static | bbsr_speed | +0.006 | [-0.000, +0.012] | 9.13e-01 | +0.60% |
| delhist vs delhist_static | bbsr_speed | +0.006 | [-0.000, +0.012] | 9.13e-01 | +0.60% |
| delhist vs delhist_dynamic | bbsr_speed | +0.005 | [-0.002, +0.011] | 5.42e-01 | +0.50% |
| delhist vs transformer | bbsr_speed | +0.004 | [-0.006, +0.013] | 7.85e-01 | +0.38% |
| delhist vs historical_average | bbsr_speed | -0.005 | [-0.013, +0.002] | 3.87e-01 | -0.51% |
| delhist vs stgcn | delhi_volume | +15.353 | [+10.184, +20.628] | 6.86e-07 | +18.28% |
| delhist vs astgcn | delhi_volume | +15.797 | [+10.768, +21.084] | 3.69e-06 | +18.81% |
| delhist vs context_static | delhi_volume | -1.436 | [-6.817, +4.365] | 2.55e-01 | -1.71% |
| delhist vs delhist_static | delhi_volume | -1.436 | [-6.817, +4.365] | 2.55e-01 | -1.71% |
| delhist vs historical_average | delhi_volume | +16.423 | [+10.161, +22.652] | 8.27e-08 | +19.55% |
