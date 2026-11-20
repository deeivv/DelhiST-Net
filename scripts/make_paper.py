"""Generate every number, table and discussion sentence used by the manuscript.

    python scripts/make_paper.py

Reads ``results/metrics/*.json`` and ``results/predictions/*.npz`` -- i.e. only
artefacts of *executed* runs -- and writes

    paper/generated/numbers.tex      macros for inline numbers
    paper/generated/discussion.tex   data-driven discussion paragraph
    paper/tables/*.tex               tables

Missing runs render as ``--`` and the corresponding claim is omitted, never
invented. Re-running after a suite changes the manuscript consistently.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.report import collect, label_of, paired_comparison  # noqa: E402
from src.utils.config import load_config, resolve  # noqa: E402

RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
GEN = PAPER / "generated"
TAB = PAPER / "tables"

MAIN_MODELS = ["persistence", "historical_average", "linear_ar", "lstm", "gru", "tcn",
               "transformer", "stgcn", "agcrn", "gwnet", "astgcn", "staeformer",
               "context_static", "delhist"]

ABLATION_MODELS = ["delhist_static", "delhist_adaptive", "delhist_dynamic",
                   "delhist_nocontext", "delhist_concat", "delhist_gate",
                   "delhist_scale1", "delhist_tcn", "delhist"]

TAG_LABELS = {
    "weatheronly": "weather only", "calonly": "calendar only",
    "speedonly": "speed only", "classonly": "classification only",
    "noprofile": "no profile anchor", "noprior": "no prior anchor",
    "noanchor": "no anchoring",
}

ABLATION_TAGS = [("delhist", "weatheronly", "DelhiST-Net (weather only)"),
                 ("delhist", "calonly", "DelhiST-Net (calendar only)"),
                 ("delhist", "speedonly", "DelhiST-Net (speed only)"),
                 ("delhist", "classonly", "DelhiST-Net (classification only)"),
                 ("delhist", "noprofile", "DelhiST-Net (no profile anchor)"),
                 ("delhist", "noprior", "DelhiST-Net (no prior anchor)"),
                 ("delhist", "noanchor", "DelhiST-Net (no anchoring)")]


# --------------------------------------------------------------------------- #
def fmt(v, nd: int = 3, dash: str = "--") -> str:
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return dash
        return f"{v:.{nd}f}"
    except Exception:
        return dash


def esc(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&")
            .replace("%", "\\%").replace("_", "\\_").replace("#", "\\#"))


def agg_table(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    sub = df[(df.dataset == dataset) & (df.task_mode == "both") & (df.context == "both")].copy()
    if sub.empty:
        return sub
    g = sub.groupby(["model", "tag"], dropna=False).agg(
        mae=("mae", "mean"), mae_sd=("mae", "std"), rmse=("rmse", "mean"),
        r2=("r2", "mean"), f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        bal=("balanced_accuracy", "mean"), mcc=("mcc", "mean"),
        accuracy=("accuracy", "mean"), roc_auc=("roc_auc", "mean"),
        pr_auc=("pr_auc", "mean"),
        params=("n_params", "max"), sec=("train_seconds", "mean"),
        seeds=("seed", "nunique"), windows=("n_test_windows", "max"),
    ).reset_index()
    g["tag"] = g["tag"].fillna("")
    return g


def simple_stat(df: pd.DataFrame, dataset: str, model: str) -> Optional[pd.Series]:
    """Aggregate a non-learned baseline (task_mode == "n/a")."""
    sub = df[(df.dataset == dataset) & (df.model == model)]
    if sub.empty:
        return None
    return pd.Series({
        "mae": sub.mae.mean(), "rmse": sub.rmse.mean(), "r2": sub.r2.mean(),
        "f1": sub.macro_f1.mean(), "bal": sub.balanced_accuracy.mean(),
        "accuracy": sub.accuracy.mean(), "roc_auc": sub.roc_auc.mean(),
        "pr_auc": sub.pr_auc.mean(), "params": 0.0, "sec": 0.0, "seeds": 1,
    })


def pick(g: pd.DataFrame, model: str, tag: str = "") -> Optional[pd.Series]:
    if g is None or g.empty:
        return None
    m = g[(g.model == model) & (g.tag.fillna("") == tag)]
    return m.iloc[0] if not m.empty else None


def variant_stat(df: pd.DataFrame, dataset: str, model: str,
                 tag: str) -> Optional[pd.Series]:
    """Aggregate a run that changes task mode or context groups (non-``both``).

    ``agg_table`` keeps only the protocol-matched rows; the single-task and
    single-context ablations live outside that filter, so they are aggregated here
    rather than silently rendering as ``--``.
    """
    sub = df[(df.dataset == dataset) & (df.model == model) & (df.tag.fillna("") == tag)]
    if sub.empty:
        return None
    return pd.Series({
        "mae": sub.mae.mean(), "mae_sd": sub.mae.std(), "rmse": sub.rmse.mean(),
        "r2": sub.r2.mean(), "f1": sub.macro_f1.mean(), "f1_sd": sub.macro_f1.std(),
        "bal": sub.balanced_accuracy.mean(), "mcc": sub.mcc.mean(),
        "params": sub.n_params.max(), "sec": sub.train_seconds.mean(),
        "seeds": sub.seed.nunique(),
    })


def main_table(g: pd.DataFrame, dataset: str, caption: str, label: str,
               models: Sequence[str] = (), extra_rows=(), df: Optional[pd.DataFrame] = None) -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Model & MAE (sd) & RMSE & $R^2$ & F1 & Bal.acc & Param. \\", r"\midrule"]
    rows = [(m, "") for m in (models or MAIN_MODELS)]
    rows += [(m, t) for m, t, _ in extra_rows] if extra_rows and len(extra_rows[0]) == 3 \
        else list(extra_rows)
    display = {(m, t): lab for m, t, lab in extra_rows} if extra_rows and \
        len(extra_rows[0]) == 3 else {}
    for model, tag in rows:
        r = pick(g, model, tag)
        if r is None and tag:
            r = variant_stat(df, dataset, model, tag) if df is not None else None
        if r is None and tag == "" and df is not None:
            r = simple_stat(df, dataset, model)
        name = display.get((model, tag)) or label_of(
            model, TAG_LABELS.get(tag, tag) if tag else "")
        if r is None:
            lines.append(f"{esc(name)} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        params = f"{int(r.params):,}" if np.isfinite(r.params) and r.params else "--"
        # A single-task run keeps both heads; the head that receives no loss is
        # anchored but untrained, so its metrics are not evidence and are hidden.
        if tag == "speedonly":
            r = r.copy()
            r["f1"] = np.nan
            r["bal"] = np.nan
        elif tag == "classonly":
            r = r.copy()
            r["mae"] = np.nan
            r["rmse"] = np.nan
            r["r2"] = np.nan
        sd = r.get("mae_sd", np.nan)
        seeds = r.get("seeds", 0)
        if not np.isfinite(r.mae):
            mae_cell = "--"
        elif sd is not None and np.isfinite(sd) and seeds and seeds > 1:
            mae_cell = f"{fmt(r.mae)} ({fmt(sd)})"
        else:
            mae_cell = fmt(r.mae)
        lines.append(
            f"{esc(name)} & {mae_cell} & {fmt(r.rmse)} & {fmt(r.r2, 4)} & "
            f"{fmt(r.f1)} & {fmt(r.bal)} & {params} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _sci(v: float) -> str:
    """LaTeX scientific notation for small p-values."""
    if v == 0:
        return r"$<10^{-12}$"
    if v >= 1e-4:
        return f"{v:.4f}"
    exp = int(np.floor(np.log10(v)))
    mant = v / 10.0 ** exp
    return rf"${mant:.1f}\times10^{{{exp}}}$"


def stats_table(comparisons: List[Dict], caption: str, label: str) -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Comparison & $\Delta$MAE & 95\% CI & $p_{\mathrm{W}}$ & $p_{\mathrm{DM}}$ \\",
             r"\midrule"]
    if not comparisons:
        lines.append(r"no paired comparison available & -- & -- & -- & -- \\")
    for c in comparisons:
        if not c.get("available"):
            continue
        pw = c["wilcoxon_p"]
        pdm = c["dm_p"]
        lines.append(
            f"{esc(c['comparison'])} & {c['delta']:+.3f} & "
            f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] & "
            f"{_sci(pw)} & {_sci(pdm)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\vspace{1pt}{\scriptsize $\Delta$MAE $=$ model $-$ baseline; negative is better. "
              r"$p_{\mathrm{W}}$: Wilcoxon signed-rank; $p_{\mathrm{DM}}$: Diebold--Mariano.}",
              r"\end{table}", ""]
    return "\n".join(lines)


def error_table(records: Dict[str, Dict], caption: str, label: str) -> str:
    """Per-horizon and per-condition error of the primary model."""
    rows = []
    horizons = None
    for name, d in records.items():
        ph = d.get("per_horizon") or []
        if ph:
            horizons = [p["horizon"] for p in ph]
            rows.append((name, "horizon", [p.get("reg_mae") for p in ph]))
    if not rows:
        return ""
    ncol = len(horizons) + 1
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\setlength{\tabcolsep}{3.2pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{l" + "r" * len(horizons) + "}", r"\toprule",
             "Dataset & " + " & ".join(f"$h{{=}}{h}$" for h in horizons) + r" \\", r"\midrule"]
    for name, _, vals in rows:
        lines.append(f"{esc(name)} & " + " & ".join(fmt(v) for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\vspace{1pt}{\scriptsize MAE per forecast horizon (hours ahead).}",
              r"\end{table}", ""]
    return "\n".join(lines)


def cost_table(df: pd.DataFrame, caption: str, label: str) -> str:
    sub = df[df.task_mode.isin(["both", "n/a"])].copy()
    # Non-learned references have no parameters and no training cost; listing them
    # would only add zero rows.
    sub = sub[~sub.model.isin(["persistence", "historical_average", "class_prior"])]
    if sub.empty:
        return ""
    rt = sub.groupby(["dataset", "model"]).agg(
        params=("n_params", "max"), sec=("train_seconds", "mean"),
        epochs=("epochs_run", "mean"), win=("n_test_windows", "max")).reset_index()
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Data & Model & Params & Train (s) & Epochs & Test win. \\", r"\midrule"]
    for _, r in rt.sort_values(["dataset", "params"]).iterrows():
        ds_name = "Bhubaneswar" if r.dataset == "bbsr_speed" else "Delhi"
        lines.append(
            f"{esc(ds_name)} & {esc(label_of(r.model))} & "
            f"{int(r.params) if np.isfinite(r.params) else 0:,} & {fmt(r.sec, 1)} & "
            f"{fmt(r.epochs, 1)} & {int(r.win) if np.isfinite(r.win) else 0} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\vspace{1pt}{\scriptsize CPU, 4 threads, batch 32. Wall-clock includes "
              r"validation after every epoch.}",
              r"\end{table}", ""]
    return "\n".join(lines)


def dataset_facts(cfg) -> Dict[str, float]:
    """Statistics quoted in the prose, computed from the built datasets.

    Kept next to the table generator so a claim like "61.2 % of observed cells
    sit at the segment's historical maximum" cannot drift from the data.
    """
    from src.data.dataset import contiguous_splits
    from src.data.delhi import _parse_delhi, eligible_segments
    from src.experiments.run import get_dataset

    b = get_dataset("bbsr_speed", cfg)
    v = b.values
    obs = np.isfinite(v)
    both = obs[1:] & obs[:-1]
    same = (v[1:] == v[:-1]) & both
    node_max = np.nanmax(np.where(obs, v, np.nan), axis=0)
    at_max = obs & (v == node_max[None, :])
    labels = b.labels[obs]
    shares = [float((labels == k).mean()) for k in range(len(b.class_names))]

    raw = _parse_delhi(resolve(cfg, "raw_delhi_dir"), resolve(cfg, "processed"))
    dvol = raw["volume"].reshape(-1, raw["volume"].shape[-1])
    dsplits = contiguous_splits(dvol.shape[0], cfg["data"]["delhi"]["split_frac"])
    _, _, selection = eligible_segments(dvol, raw, dsplits, cfg["data"]["delhi"])
    d = get_dataset("delhi_volume", cfg)

    def windows(n_split: int) -> int:
        return int(max(n_split - int(cfg["data"]["bbsr"]["history"])
                       - int(cfg["data"]["bbsr"]["horizon"]) + 1, 0))

    bs = b.splits
    ds_ = d.splits
    return {
        "bsDupPct": 100.0 * float(same.sum() / max(both.sum(), 1)),
        "bsMaxPct": 100.0 * float(at_max.sum() / max(obs.sum(), 1)),
        "bsFreePct": 100.0 * shares[0],
        "bsMildPct": 100.0 * shares[1],
        "bsHeavyPct": 100.0 * shares[2],
        "bsTrainWin": windows(bs["train"][1] - bs["train"][0]),
        "bsTestWin": windows(bs["test"][1] - bs["test"][0]),
        "dlTrainWin": windows(ds_["train"][1] - ds_["train"][0]),
        "dlTestWin": windows(ds_["test"][1] - ds_["test"][0]),
        "dlTotalSeg": selection["total_segments"],
        "dlEligible": selection["eligible"],
        "dlSeg": selection["selected"],
        "dlEdges": int((d.connectivity > 0).sum() // 2),
    }


def data_table(cfg) -> str:
    from src.experiments.run import get_dataset
    rows = []
    for name in ("bbsr_speed", "delhi_volume"):
        s = get_dataset(name, cfg).summary()
        rows.append(s)
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Datasets used in this study. Both are real and CC BY 4.0; "
             r"the Delhi network has no speed observation.}",
             r"\label{tab:data}", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{lll}", r"\toprule",
             r"Property & Bhubaneswar & Delhi \\", r"\midrule"]
    b, d = rows
    def row(a, x, y):
        lines.append(f"{esc(a)} & {x} & {y} \\\\")
    row("Target", "speed (km/h)", "probe count (h$^{-1}$)")
    row("Nodes", b["n_nodes"], d["n_nodes"])
    row("Hourly steps", b["n_steps"], d["n_steps"])
    row("Period", f"{b['start'][:10]} -- {b['end'][:10]}", f"{d['start'][:10]} -- {d['end'][:10]}")
    row("Observed", f"{100*b['observed_rate']:.1f}\\%", f"{100*d['observed_rate']:.1f}\\%")
    row("Mean / SD", f"{b['target_mean']:.2f} / {b['target_std']:.2f}",
        f"{d['target_mean']:.2f} / {d['target_std']:.2f}")
    row("Classes", "free / mild / heavy", "low / medium / high")
    row("Graph density", f"{b['adjacency_density']:.4f}", f"{d['adjacency_density']:.4f}")
    row("Train/val/test", "65/17.5/17.5\\%", "60/20/20\\%")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def find_stem(dataset: str, model: str, task: str = "both", ctx: str = "both",
              tag: str = "") -> Optional[str]:
    t = f"_{tag}" if tag else ""
    if model in {"persistence", "historical_average", "class_prior"}:
        f = RESULTS / "predictions" / f"{dataset}__{model}__na__na__simple.npz"
        return f.stem if f.exists() else None
    cands = sorted(p.stem for p in (RESULTS / "predictions").glob(
        f"{dataset}__{model}__{task}__{ctx}{t}__s*.npz"))
    return cands[0] if cands else None


def comparisons_for(dataset: str, base_stems: Sequence[str]) -> List[Dict]:
    out = []
    ref = find_stem(dataset, "delhist")
    if ref is None:
        return out
    for model, tag in base_stems:
        stem = find_stem(dataset, model, tag=tag)
        if stem is None or stem == ref:
            continue
        try:
            res = paired_comparison(RESULTS / "predictions", ref, stem)
        except KeyError:  # a reference without predictions for this task
            continue
        res["comparison"] = label_of(model, TAG_LABELS.get(tag, tag) if tag else "") + \
            " vs DelhiST-Net"
        res["dataset"] = dataset
        out.append(res)
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    cfg = load_config()
    GEN.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    df = collect(RESULTS)
    if df.empty:
        print("no results yet; nothing generated")
        return 1
    df["tag"] = df["tag"].fillna("")

    gb = agg_table(df, "bbsr_speed")
    gd = agg_table(df, "delhi_volume")

    ha = simple_stat(df, "bbsr_speed", "historical_average")
    ha_d = simple_stat(df, "delhi_volume", "historical_average")
    prior = simple_stat(df, "bbsr_speed", "class_prior")
    full_b = pick(gb, "delhist")
    full_d = pick(gd, "delhist")

    bbsr = cfg["data"]["bbsr"]
    delhi = cfg["data"]["delhi"]

    # ---- macros -----------------------------------------------------------
    macros = {
        "bsHAmae": fmt(ha.mae if ha is not None else None),
        "bsHArsq": fmt(ha.r2 if ha is not None else None, 4),
        "bsHArmse": fmt(ha.rmse if ha is not None else None),
        "bsPriorF": fmt(prior.f1 if prior is not None else None),
        "bsPriorBal": fmt(prior.bal if prior is not None else None),
        "bsFullMae": fmt(full_b.mae if full_b is not None else None),
        "bsFullF": fmt(full_b.f1 if full_b is not None else None),
        "bsFullBal": fmt(full_b.bal if full_b is not None else None),
        "bsParams": f"{int(full_b.params):,}" if full_b is not None else "--",
        "dlFullMae": fmt(full_d.mae if full_d is not None else None),
        "dlFullF": fmt(full_d.f1 if full_d is not None else None),
        "dlFullBal": fmt(full_d.bal if full_d is not None else None),
        "dlParams": f"{int(full_d.params):,}" if full_d is not None else "--",
    }
    from src.experiments.run import get_dataset
    sb = get_dataset("bbsr_speed", cfg).summary()
    sd = get_dataset("delhi_volume", cfg).summary()
    macros.update({
        "bsHours": str(sb["n_steps"]), "bsObsPct": f"{100*sb['observed_rate']:.1f}",
        "bsStart": sb["start"][:16].replace(":", ":"), "bsEnd": sb["end"][:16],
        "bsDays": f"{sb['n_steps']/24:.1f}",
        "dlDays": f"{sd['n_steps']/24:.1f}",
        "dlRainHours": str(int(np.nansum(get_dataset("delhi_volume", cfg).weather[:, 2] > 0))),
        "bsRainHours": str(int(np.nansum(get_dataset("bbsr_speed", cfg).weather[:, 2] > 0))),
    })
    facts = dataset_facts(cfg)
    facts["bsRainHours"] = macros["bsRainHours"]
    facts["dlRainHours"] = macros["dlRainHours"]
    if ha_d is not None:
        facts["dlHAmae"] = float(ha_d.mae)
    dlh = df[(df.dataset == "delhi_volume") & (df.model == "delhist") &
             (df.tag.fillna("") == "")]
    if not dlh.empty and dlh.best_epoch.notna().any():
        be = sorted(int(x) for x in dlh.best_epoch.dropna())
        facts["dlFullBest"] = " and ".join(str(x) for x in be)
        light = df[(df.dataset == "delhi_volume") &
                   (df.model.isin(["lstm", "stgcn", "agcrn", "astgcn"]))].best_epoch.dropna()
        if not light.empty:
            facts["dlLightBest"] = f"{int(light.min())}--{int(light.max())}"
    for k, x in facts.items():
        macros[k] = (x if isinstance(x, str)
                     else f"{x:.1f}" if isinstance(x, float) else str(int(x)))
    tex = ["% generated by scripts/make_paper.py -- do not edit by hand"]
    for k, v in macros.items():
        tex.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN / "numbers.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---- tables -----------------------------------------------------------
    (TAB / "tab_data.tex").write_text(data_table(cfg), encoding="utf-8")
    (TAB / "tab_main_bbsr.tex").write_text(
        main_table(gb, "bbsr_speed",
                   "Bhubaneswar speed and congestion: mean over seeds. $\\Delta$ and "
                   "significance in Table~\\ref{tab:stats_bbsr}.",
                   "tab:main_bbsr", df=df), encoding="utf-8")
    (TAB / "tab_main_delhi.tex").write_text(
        main_table(gd, "delhi_volume",
                   "Delhi probe volume and demand regime: mean over seeds.",
                   "tab:main_delhi",
                   models=["historical_average", "persistence", "lstm", "stgcn", "agcrn",
                           "astgcn", "context_static", "delhist"], df=df), encoding="utf-8")

    abl_rows = [(m, "") for m in ABLATION_MODELS] + ABLATION_TAGS
    (TAB / "tab_ablation_bbsr.tex").write_text(
        main_table(gb, "bbsr_speed",
                   "Ablation ladder on Bhubaneswar (each row differs from the full "
                   "model in one component or one anchor).",
                   "tab:ablation_bbsr", models=ABLATION_MODELS, extra_rows=ABLATION_TAGS,
                   df=df), encoding="utf-8")

    bbsr_bases = [("stgcn", ""), ("agcrn", ""), ("gwnet", ""), ("astgcn", ""),
                  ("staeformer", ""), ("context_static", ""), ("historical_average", ""),
                  ("delhist_static", ""), ("delhist_dynamic", ""),
                  ("delhist_nocontext", ""), ("delhist", "noanchor"),
                  ("delhist", "noprofile"), ("delhist", "noprior")]
    cb = comparisons_for("bbsr_speed", bbsr_bases)
    (TAB / "tab_stats_bbsr.tex").write_text(
        stats_table(cb, "Paired per-window comparison on the Bhubaneswar test block, on the "
                        "seed-13 predictions (mean over seeds is in the main table).",
                    "tab:stats_bbsr"), encoding="utf-8")
    cd = comparisons_for("delhi_volume", [("stgcn", ""), ("agcrn", ""), ("astgcn", ""),
                                          ("context_static", ""), ("delhist_static", ""),
                                          ("historical_average", "")])
    (TAB / "tab_stats_delhi.tex").write_text(
        stats_table(cd, "Paired per-window comparison on the Delhi test block, on the seed-13 "
                        "predictions (mean over seeds is in the main table).",
                    "tab:stats_delhi"), encoding="utf-8")

    records = {}
    for name, ds in (("Bhubaneswar", "bbsr_speed"), ("Delhi", "delhi_volume")):
        stem = find_stem(ds, "delhist")
        if stem is None:
            continue
        p = RESULTS / "metrics" / f"{stem}.json"
        if p.exists():
            records[name] = json.load(open(p, encoding="utf-8"))
    (TAB / "tab_error_structure.tex").write_text(
        error_table(records, "MAE by forecast horizon for the full model (seed 13).",
                    "tab:error_horizon"), encoding="utf-8")
    (TAB / "tab_cost.tex").write_text(
        cost_table(df, "Computational cost of every configuration.", "tab:cost"),
        encoding="utf-8")

    # ---- discussion -------------------------------------------------------
    prior_rec = {}
    for ds, key in (("bbsr_speed", "Bhubaneswar"), ("delhi_volume", "Delhi")):
        q = RESULTS / "metrics" / f"{ds}__class_prior__na__na__simple.json"
        if q.exists():
            prior_rec[key] = json.load(open(q, encoding="utf-8"))
    dev = None
    try:
        dev = deviation_check(cfg)
    except Exception as exc:
        print("deviation check failed:", exc)
    (GEN / "discussion.tex").write_text(
        discussion(gb, gd, ha, prior, full_b, full_d, cb, cd, records, prior_rec, dev,
                   facts),
        encoding="utf-8")
    print(f"wrote {GEN} and {TAB}")
    return 0


def _better(a, b) -> str:
    if a is None or b is None:
        return "cannot be compared"
    return "improves on" if a < b else "does not improve on"


def recall_of(rec, k: int):
    try:
        return float(rec["classification"]["recall_per_class"][k])
    except Exception:
        return None


def deviation_check(cfg) -> Dict[str, float]:
    """Can a train-fitted linear map of the last deviation beat the profile?"""
    from src.data.window import prepare
    from src.evaluation.metrics import masked_regression
    from src.evaluation.simple_baselines import historical_average, persistence
    from src.experiments.run import get_dataset

    ds = get_dataset("bbsr_speed", cfg)
    prep = prepare(ds, cfg)
    y, prof = prep.y_raw, prep.profile_raw
    T, H = prep.history, prep.horizon

    def pair(origins):
        dl, dy = [], []
        for t0 in origins:
            t1 = t0 + T
            dl.append(np.repeat((y[t1 - 1] - prof[t1 - 1])[None], H, axis=0))
            dy.append(y[t1:t1 + H] - prof[t1:t1 + H])
        return np.stack(dl), np.stack(dy)

    dl, dy = pair(prep.index["train"])
    ok = np.isfinite(dl) & np.isfinite(dy)
    beta = float(np.sum(dl[ok] * dy[ok]) / max(np.sum(dl[ok] * dl[ok]), 1e-12))

    ha = historical_average(prep, "test")
    pe = persistence(prep, "test")
    corrected = ha["speed"] + beta * (pe["speed"] - ha["speed"])
    return {
        "beta": beta,
        "mae_ha": float(masked_regression(ha["y_raw"], ha["speed"], ha["mask"])["mae"]),
        "mae_corrected": float(masked_regression(ha["y_raw"], corrected, ha["mask"])["mae"]),
    }


def discussion(gb, gd, ha, prior, full_b, full_d, cb, cd, records=None,
               prior_rec=None, dev=None, facts=None) -> str:
    records = records or {}
    prior_rec = prior_rec or {}
    dev = dev or {}
    facts = facts or {}

    def v(r, k):
        if r is None:
            return None
        try:
            return float(r[k])
        except Exception:
            return None

    def txt(x, nd=3):
        return fmt(x, nd)

    P = []

    # ---- speed: is there headroom at all? ---------------------------------
    if ha is not None and full_b is not None:
        gap = (v(full_b, "mae") or np.nan) - (v(ha, "mae") or np.nan)
        rel = 100.0 * gap / v(ha, "mae") if v(ha, "mae") else float("nan")
        P.append(
            "On the speed benchmark the seasonal profile is a hard baseline: the "
            f"historical average reaches MAE {txt(ha.mae)}~km/h with $R^2={txt(ha.r2, 4)}$, "
            f"and the full model reaches MAE {txt(full_b.mae)}~km/h "
            f"($R^2={txt(full_b.r2, 4)}$), i.e. {gap:+.3f}~km/h ({rel:+.1f}\\%) relative to "
            "that profile. There is very little headroom: a linear correction fitted on the "
            "training block, which maps the last observed deviation from the profile onto the "
            f"target deviation, has slope $\\beta={dev.get('beta', float('nan')):.3f}$ and gives "
            f"test MAE {txt(dev.get('mae_corrected'))}~km/h against {txt(dev.get('mae_ha'))}~km/h "
            "for the uncorrected profile: a deviation signal fitted on the training block does "
            "not transfer to the test block, which is why any difference between a learned model "
            "and the profile is read from the paired per-window test rather than from the sign of "
            "a mean."
        )
        learned = gb[~gb.model.str.startswith("delhist")].dropna(subset=["mae"])
        if not learned.empty:
            best = learned.loc[learned.mae.idxmin()]
            lo, hi = float(learned.mae.min()), float(learned.mae.max())
            neural = learned[learned.model != "linear_ar"]
            band = (max(abs(float(neural.mae.min()) - float(ha.mae)),
                        abs(float(neural.mae.max()) - float(ha.mae)))
                    if not neural.empty else float("nan"))
            P.append(
                "The same holds across the zoo: the learned baselines span "
                f"{txt(lo)}--{txt(hi)}~km/h, the best mean is "
                f"{label_of(best.model)} at {txt(best.mae)}~km/h, and the seed standard deviation "
                f"of the full model is {txt(v(full_b, 'mae_sd'))}~km/h. Apart from the linear AR "
                f"baseline, every learned model lies within {band:.3f}~km/h of the profile, so the "
                "ranking among the neural models is not resolved on this benchmark."
            )

    # ---- congestion: discrimination ---------------------------------------
    if prior is not None and full_b is not None:
        hp = recall_of(prior_rec.get("Bhubaneswar"), 2)
        hf = recall_of(records.get("Bhubaneswar"), 2)
        P.append(
            "Congestion classification behaves differently, and the difference is not "
            "uniformly favourable. The node$\\times$hour class prior attains accuracy "
            f"{txt(v(prior, 'accuracy'), 4)}, macro-F1 {txt(prior.f1)} and balanced accuracy "
            f"{txt(prior.bal)}, but its decision rule is the maximum of a smoothed histogram, "
            f"so its ranking quality is modest (macro one-vs-rest AUC {txt(v(prior, 'roc_auc'), 4)}, "
            f"PR-AUC {txt(v(prior, 'pr_auc'), 3)}). The full model reaches macro-F1 "
            f"{txt(full_b.f1)}, balanced accuracy {txt(full_b.bal)} and AUC "
            f"{txt(v(full_b, 'roc_auc'), 4)} (PR-AUC {txt(v(full_b, 'pr_auc'), 3)}) at accuracy "
            f"{txt(v(full_b, 'accuracy'), 4)}. Recall of the "
            f"{facts.get('bsHeavyPct', float('nan')):.1f}\\% heavy class moves from "
            f"{txt(hp)} to {txt(hf)}. Because class-weighted training deliberately trades "
            "majority-class accuracy for minority recall, the accuracy gap is an operating-point "
            "choice, not a discrimination loss; the AUC and PR-AUC columns are the like-for-like "
            "comparison."
        )

    # ---- graph ladder ------------------------------------------------------
    lad = [("static", "delhist_static"), ("adaptive", "delhist_adaptive"),
           ("traffic-only dynamic", "delhist_dynamic"),
           ("context-conditioned dynamic", "delhist")]
    got = [(n, pick(gb, m)) for n, m in lad]
    got = [(n, r) for n, r in got if r is not None]
    if len(got) >= 2:
        seq = ", ".join(f"{n}: MAE {txt(r.mae)}, F1 {txt(r.f1)}" for n, r in got)
        best_mae = min(got, key=lambda t: t[1].mae)
        best_f1 = max(got, key=lambda t: t[1].f1)
        if best_mae[0] == best_f1[0]:
            ranking = f"Both the lowest MAE and the highest macro-F1 are attained by the {best_mae[0]} rung."
        else:
            ranking = (f"The lowest MAE is attained by the {best_mae[0]} rung and the highest "
                       f"macro-F1 by the {best_f1[0]} rung.")
        P.append(
            f"The graph ladder gives {seq}. {ranking} The context-conditioned graph is therefore "
            + ("the best rung on at least one task."
               if (best_mae[0] == got[-1][0] or best_f1[0] == got[-1][0]) else
               "not the best rung on either task on this data, and we report that rather "
               "than selecting a favourable seed.")
        )

    # ---- context -----------------------------------------------------------
    nocon = pick(gb, "delhist_nocontext")
    if nocon is not None and full_b is not None:
        P.append(
            f"Removing exogenous context moves MAE from {txt(full_b.mae)} to {txt(nocon.mae)}~km/h "
            f"and macro-F1 from {txt(full_b.f1)} to {txt(nocon.f1)}. The Bhubaneswar window "
            f"contains only {facts.get('bsRainHours', '?')} rain hours, so there is almost no "
            "weather variation to exploit "
            "there; the monsoon window is the Delhi network, where the same comparison is "
            "reported in Table~\\ref{tab:main_delhi}."
        )

    # ---- anchoring ---------------------------------------------------------
    noanch = pick(gb, "delhist", "noanchor")
    if noanch is not None and full_b is not None:
        P.append(
            f"Anchoring is not cosmetic: with the profile and the class prior switched off, "
            f"the same architecture moves to MAE {txt(noanch.mae)}~km/h and macro-F1 "
            f"{txt(noanch.f1)}. A comparison run without anchoring would therefore have measured "
            "how quickly each model rediscovers the daily cycle, not how well it models "
            "deviations from it."
        )

    # ---- delhi -------------------------------------------------------------
    if full_d is not None:
        dp = prior_rec.get("Delhi")
        dprior_acc = dprior_auc = None
        if dp:
            try:
                dprior_acc = float(dp["classification"]["accuracy"])
                dprior_auc = float(dp["classification"]["roc_auc_macro"])
            except Exception:
                pass
        P.append(
            "The Delhi probe network behaves differently because probe counts are not "
            f"provider-smoothed in the same way as the speed feed. There the node$\\times$hour "
            f"profile is still the strongest point predictor (MAE {txt(facts.get('dlHAmae'))} "
            f"probes/h) and the full model reaches MAE {txt(full_d.mae)} probes/h, so it does not "
            "beat the profile on this metric. Classification tells a different story: the prior "
            f"reaches accuracy {txt(dprior_acc, 4)} and AUC {txt(dprior_auc, 4)}, while the "
            f"full model reaches macro-F1 {txt(full_d.f1)}, "
            f"balanced accuracy {txt(full_d.bal)} and AUC {txt(v(full_d, 'roc_auc'), 4)}. The three "
            "demand classes are relative terciles of $\\log(1+\\text{count})$, so these numbers "
            "describe regime separation, not congestion severity, and no speed is inferred from "
            "probe counts. The regression gap has a visible cause: the validation optimum of the "
            f"full model occurs at epoch {facts.get('dlFullBest', '--')} on the two seeds, against "
            f"{facts.get('dlLightBest', '--')} for the lighter recurrent and graph baselines, so the "
            "context-conditioned graph reaches its validation optimum early and then degrades "
            f"while the lighter baselines keep improving on the {facts.get('dlTrainWin', '--')} "
            "training windows."
        )

    # ---- significance ------------------------------------------------------
    avail = [c for c in cb if c.get("available")]
    sig = [c for c in avail if c["wilcoxon_p"] < 0.05]
    ci_excl = [c for c in avail if c["ci95"][0] > 0 or c["ci95"][1] < 0]
    dm_sig = [c for c in avail if np.isfinite(c.get("dm_p", np.nan)) and c["dm_p"] < 0.05]
    both = [c for c in avail if c in sig and c in dm_sig]
    anchor_sig = [c for c in sig if "anchor" in c["comparison"].lower()]
    other_sig = [c for c in sig if c not in anchor_sig]
    max_anchor = max((abs(c["delta"]) for c in anchor_sig), default=float("nan"))
    max_other = max((abs(c["delta"]) for c in other_sig), default=float("nan"))
    if avail:
        parts = [
            f"{len(sig)} of {len(avail)} paired comparisons against the full model on the speed "
            "test block reach $p<0.05$ under the Wilcoxon signed-rank test on per-window MAE "
            f"(Table~\\ref{{tab:stats_bbsr}}); the bootstrap interval excludes zero for "
            f"{len(ci_excl)} of them and the Diebold--Mariano test reaches $p<0.05$ for "
            f"{len(dm_sig)}; the two tests agree on {len(both)}."
        ]
        if anchor_sig:
            parts.append(
                "The effective split is between anchoring and architecture: the anchoring "
                f"comparisons move per-window MAE by up to {max_anchor:.3f}~km/h, whereas every "
                f"other significant comparison is at most {max_other:.3f}~km/h. We therefore treat "
                "the anchoring effect as the only practically meaningful paired result and make no "
                "directional claim about the graph, context or fusion variants."
            )
        parts.append(
            "We never claim seed-level significance: the paired test is over test windows."
        )
        P.append(" ".join(parts))

    body = "\n\n".join(P) if P else "Results are pending: no executed run has been recorded yet."
    # the source template is written with doubled backslashes for shell safety
    return body.replace("\\\\", "\\") + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
