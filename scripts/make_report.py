"""Build every table and figure used by the paper from recorded results.

    python scripts/make_report.py

Nothing here invents numbers: every cell is read from ``results/metrics`` or
``results/predictions`` produced by actual runs. Missing runs are shown as "–".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import plots  # noqa: E402
from src.evaluation.report import aggregate, collect, paired_comparison, to_markdown  # noqa: E402
from src.utils.config import dump_json, load_config  # noqa: E402

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PAPER_TABLES = ROOT / "paper" / "tables"
PAPER_FIGURES = ROOT / "paper" / "figures"

BASELINES = ["persistence", "historical_average", "linear_ar", "lstm", "gru", "tcn",
             "transformer", "stgcn", "agcrn", "gwnet", "astgcn", "staeformer",
             "context_static"]
ABLATION = ["delhist_static", "delhist_adaptive", "delhist_dynamic", "delhist_nocontext",
            "delhist_concat", "delhist_gate", "delhist_scale1", "delhist_tcn", "delhist"]


def _md_table(df: pd.DataFrame) -> str:
    """GitHub-flavoured markdown table without an optional tabulate dependency."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, float) and np.isnan(v):
                cells.append("–")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _write(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def dataset_tables(cfg) -> None:
    from src.experiments.run import get_dataset

    rows = []
    for name in ("bbsr_speed", "delhi_volume"):
        ds = get_dataset(name, cfg)
        s = ds.summary()
        rows.append({
            "Dataset": name, "City": s["city"], "Task": s["task"], "Unit": s["target_unit"],
            "Nodes": s["n_nodes"], "Hours": s["n_steps"], "From": s["start"][:16],
            "To": s["end"][:16], "Observed": round(s["observed_rate"], 3),
            "Mean": round(s["target_mean"], 2), "SD": round(s["target_std"], 2),
            "Graph density": round(s["adjacency_density"], 4),
            "Topology edges": s["connectivity_edges"],
        })
        dump_json(s, RESULTS / "metrics" / f"dataset_summary_{name}.json")
    df = pd.DataFrame(rows)
    md = "**Datasets used in this study**\n\n" + _md_table(df) + "\n"
    _write(md, TABLES / "dataset_summary.md")
    _write(md, PAPER_TABLES / "dataset_summary.tex.md")

    # class distribution
    lines = ["**Class support (all observed cells)**", ""]
    for name in ("bbsr_speed", "delhi_volume"):
        ds = get_dataset(name, cfg)
        s = ds.summary()
        total = sum(s["class_counts"].values())
        parts = [f"{k}: {v:,} ({100 * v / total:.2f}%)" for k, v in s["class_counts"].items()]
        lines.append(f"- **{name}** — " + "; ".join(parts))
    _write("\n".join(lines) + "\n", TABLES / "class_distribution.md")


def main() -> int:
    cfg = load_config()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)

    dataset_tables(cfg)
    df = collect(RESULTS)
    if df.empty:
        print("no results yet")
        return 0
    df.to_csv(RESULTS / "metrics" / "all_runs.csv", index=False)

    stats_out = {}
    for dataset, task_name in (("bbsr_speed", "speed"), ("delhi_volume", "volume")):
        agg = aggregate(df, dataset)
        if agg.empty:
            continue
        base = agg[agg["task_mode"].isin(["both", "n/a"]) & agg["context"].isin(["both", "n/a"])]
        md = to_markdown(base, f"{dataset}: baseline comparison (mean over seeds)")
        _write(md, TABLES / f"baselines_{dataset}.md")

        abl = agg[(agg["model"].isin(ABLATION + ["context_static"])) &
                  (agg["task_mode"] == "both") & (agg["context"] == "both")]
        _write(to_markdown(abl, f"{dataset}: ablation ladder"),
               TABLES / f"ablation_{dataset}.md")

        ctx = agg[(agg["model"] == "delhist")]
        _write(to_markdown(ctx, f"{dataset}: DelhiST-Net context / task variants"),
               TABLES / f"variants_{dataset}.md")

    # ---------------- paired statistical comparisons ------------------------
    simple = {"persistence", "historical_average", "class_prior"}
    comparisons = []
    delhis_stem = _find_stem(RESULTS / "predictions", "bbsr_speed", "delhist", "both", "both")
    for base_model in ["stgcn", "astgcn", "context_static", "delhist_static",
                       "delhist_dynamic", "transformer", "historical_average"]:
        task, ctx = ("na", "na") if base_model in simple else ("both", "both")
        stem = _find_stem(RESULTS / "predictions", "bbsr_speed", base_model, task, ctx)
        if not stem or not delhis_stem:
            continue
        res = paired_comparison(RESULTS / "predictions", delhis_stem, stem)
        res["comparison"] = f"delhist vs {base_model}"
        res["dataset"] = "bbsr_speed"
        comparisons.append(res)
    delhi_stem = _find_stem(RESULTS / "predictions", "delhi_volume", "delhist", "both", "both")
    for base_model in ["stgcn", "astgcn", "context_static", "delhist_static",
                       "historical_average"]:
        task, ctx = ("na", "na") if base_model in simple else ("both", "both")
        stem = _find_stem(RESULTS / "predictions", "delhi_volume", base_model, task, ctx)
        if not stem or not delhi_stem:
            continue
        res = paired_comparison(RESULTS / "predictions", delhi_stem, stem)
        res["comparison"] = f"delhist vs {base_model}"
        res["dataset"] = "delhi_volume"
        comparisons.append(res)
    dump_json(comparisons, TABLES / "statistics.json")
    _write(_stats_markdown(comparisons), TABLES / "statistics.md")

    # ---------------- runtime / parameter table -----------------------------
    runtime = df.dropna(subset=["mae"]).groupby(["dataset", "model"]).agg(
        params=("n_params", "max"), train_s=("train_seconds", "mean"),
        epochs=("epochs_run", "mean"), windows=("n_test_windows", "max"),
    ).reset_index()
    _write("**Computational cost (CPU, 4 threads)**\n\n" + _md_table(runtime) + "\n",
           TABLES / "runtime.md")

    # ---------------- figures ------------------------------------------------
    _figures(df, delhis_stem, delhi_stem)
    print(f"tables -> {TABLES}")
    return 0


def _find_stem(pred_dir: Path, dataset: str, model: str, task: str, ctx: str) -> str | None:
    pattern = f"{dataset}__{model}__{task}__{ctx}"
    cands = [p.stem for p in pred_dir.glob(pattern + "*.npz")]
    return sorted(cands)[0] if cands else None


def _stats_markdown(comparisons) -> str:
    if not comparisons:
        return "No paired comparisons available yet.\n"
    lines = ["**Paired test-set comparisons (per-window MAE, identical windows)**", "",
             "| Comparison | Dataset | ΔMAE | 95% bootstrap CI | Wilcoxon p | rel. change |",
             "|---|---|---|---|---|---|"]
    for c in comparisons:
        if not c.get("available"):
            continue
        lines.append(
            f"| {c['comparison']} | {c['dataset']} | {c['delta']:+.3f} | "
            f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['wilcoxon_p']:.2e} | "
            f"{c['rel_improvement_pct']:+.2f}% |"
        )
    return "\n".join(lines) + "\n"


def _figures(df: pd.DataFrame, delhis_stem, delhi_stem) -> None:
    try:
        plots.training_curves(RESULTS, FIGURES / "training_curves.png", "bbsr_speed",
                              ["delhist"] + (["stgcn"] if "stgcn" in set(df.model) else []))
    except Exception as exc:
        print("training curve figure failed:", exc)

    try:
        plots.mae_by_horizon(df, RESULTS, FIGURES / "mae_by_horizon_bbsr.png", "bbsr_speed",
                             [m for m in ["historical_average", "stgcn", "astgcn", "context_static",
                                          "delhist_static", "delhist"] if m in set(df.model)])
        plots.mae_by_horizon(df, RESULTS, FIGURES / "mae_by_horizon_delhi.png", "delhi_volume",
                             [m for m in ["historical_average", "stgcn", "astgcn",
                                          "context_static", "delhist"] if m in set(df.model)])
    except Exception as exc:
        print("horizon figure failed:", exc)

    # confusion matrix and spatial map for the primary model
    for dataset, stem in (("bbsr_speed", delhis_stem), ("delhi_volume", delhi_stem)):
        if not stem:
            continue
        meta_path = RESULTS / "metrics" / f"{dataset}__delhist__both__both__s13.json"
        if not meta_path.exists():
            continue
        d = json.load(open(meta_path, encoding="utf-8"))
        cm = d["classification"].get("confusion_matrix")
        cfg = load_config()
        from src.experiments.run import get_dataset
        ds = get_dataset(dataset, cfg)
        names = ds.class_names
        pred = None
        if cm:
            plots.confusion_matrix_figure(cm, names, FIGURES / f"confusion_{dataset}.png",
                                          f"{dataset}: DelhiST-Net")
        try:
            plots.spatial_error_map(ds.meta, d.get("node_mae", []),
                                    FIGURES / f"spatial_error_{dataset}.png", ds.city)
        except Exception as exc:
            print("spatial figure failed:", exc)
        try:
            pred = np.load(RESULTS / "predictions" / f"{stem}.npz")
            limit = 90 if dataset == "bbsr_speed" else None
            plots.predicted_vs_actual(RESULTS / "predictions" / f"{stem}.npz",
                                      FIGURES / f"parity_{dataset}.png",
                                      "km/h" if dataset == "bbsr_speed" else "probes/h", limit)
        except Exception as exc:
            print("parity figure failed:", exc)
        try:
            plots.error_by_group(d["by_hour"], FIGURES / f"error_by_hour_{dataset}.png",
                                 "hour of day", "MAE")
        except Exception as exc:
            print("hour figure failed:", exc)
        if d.get("by_weather"):
            try:
                plots.error_by_group(d["by_weather"], FIGURES / f"error_by_weather_{dataset}.png",
                                     "weather condition", "MAE")
            except Exception as exc:
                print("weather figure failed:", exc)
        if pred is not None and "adj_values" in pred and dataset == "bbsr_speed":
            try:
                plots.adjacency_heatmap(pred["adj_values"][0], pred["adj_index"][0], 80,
                                        FIGURES / "adjacency_sample.png", "Learned adjacency (window 0)")
            except Exception as exc:
                print("adjacency figure failed:", exc)

    # Figures that the manuscript includes are copied next to the sources so that
    # the paper directory is self-contained for the submission bundle.
    import shutil
    wanted = {
        "training_curves.png": "fig_training.png",
        "mae_by_horizon_bbsr.png": "fig_horizon_bbsr.png",
        "mae_by_horizon_delhi.png": "fig_horizon_delhi.png",
        "parity_bbsr_speed.png": "fig_parity_bbsr.png",
        "confusion_bbsr_speed.png": "fig_confusion_bbsr.png",
        "confusion_delhi_volume.png": "fig_confusion_delhi.png",
        "error_by_weather_delhi_volume.png": "fig_weather_delhi.png",
        "spatial_error_bbsr_speed.png": "fig_spatial_bbsr.png",
    }
    for src_name, dst_name in wanted.items():
        src = FIGURES / src_name
        if src.exists():
            shutil.copyfile(src, PAPER_FIGURES / dst_name)


if __name__ == "__main__":
    raise SystemExit(main())
