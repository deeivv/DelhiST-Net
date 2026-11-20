"""Experiment suites with sharding for parallel CPU execution.

    python -m src.experiments.suite --suite baseline --shard 0 --nshards 3

Each shard takes every ``nshards``-th run, so three shards execute the whole
suite with comparable wall time and never touch the same output file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..data.window import prepare
from ..evaluation.metrics import masked_classification, masked_regression, per_horizon
from ..evaluation.simple_baselines import class_prior, historical_average, persistence
from ..utils.config import dump_json, load_config, resolve, set_threads
from .run import evaluate_predictions, get_dataset, run_experiment

SEEDS = [13, 29]

Run = Dict[str, object]


def _run(dataset: str, model: str, seeds=SEEDS, task="both", ctx="both", tag="",
         overrides=()) -> List[Run]:
    return [dict(dataset=dataset, model=model, seed=s, task_mode=task, context_groups=ctx,
                 tag=tag, overrides=list(overrides)) for s in seeds]


SUITES: Dict[str, List[Run]] = {
    "smoke": _run("bbsr_speed", "delhist", seeds=[13], tag="smoke"),
    "baseline": (
        _run("bbsr_speed", "historical_average", seeds=[0])
        + _run("bbsr_speed", "persistence", seeds=[0])
        + _run("bbsr_speed", "class_prior", seeds=[0])
        + _run("bbsr_speed", "linear_ar")
        + _run("bbsr_speed", "lstm") + _run("bbsr_speed", "gru")
        + _run("bbsr_speed", "tcn") + _run("bbsr_speed", "transformer")
        + _run("bbsr_speed", "stgcn") + _run("bbsr_speed", "agcrn")
        + _run("bbsr_speed", "gwnet") + _run("bbsr_speed", "astgcn")
        + _run("bbsr_speed", "staeformer") + _run("bbsr_speed", "context_static")
        + _run("bbsr_speed", "delhist", seeds=[13, 29, 47])
        + _run("delhi_volume", "historical_average", seeds=[0])
        + _run("delhi_volume", "persistence", seeds=[0])
        + _run("delhi_volume", "class_prior", seeds=[0])
        + _run("delhi_volume", "lstm") + _run("delhi_volume", "stgcn")
        + _run("delhi_volume", "agcrn") + _run("delhi_volume", "astgcn")
        + _run("delhi_volume", "context_static")
        + _run("delhi_volume", "delhist")
    ),
    "ablation": (
        _run("bbsr_speed", "delhist_static")
        + _run("bbsr_speed", "delhist_adaptive")
        + _run("bbsr_speed", "delhist_dynamic")
        + _run("bbsr_speed", "delhist_nocontext")
        + _run("bbsr_speed", "delhist_concat")
        + _run("bbsr_speed", "delhist_gate")
        + _run("bbsr_speed", "delhist_tcn")
        + _run("bbsr_speed", "delhist_scale1")
        + _run("bbsr_speed", "delhist", ctx="weather", tag="weatheronly")
        + _run("bbsr_speed", "delhist", ctx="calendar", tag="calonly")
        + _run("bbsr_speed", "delhist", task="speed", tag="speedonly")
        + _run("bbsr_speed", "delhist", task="class", tag="classonly")
        + _run("delhi_volume", "delhist_static")
        + _run("delhi_volume", "delhist_dynamic")
        # anchoring ablations (both datasets, primary model)
        + _run("bbsr_speed", "delhist", tag="noprofile", overrides=["training.profile_anchor=false"])
        + _run("bbsr_speed", "delhist", tag="noprior", overrides=["training.prior_anchor=false"])
        + _run("bbsr_speed", "delhist", tag="noanchor",
               overrides=["training.profile_anchor=false", "training.prior_anchor=false"])
        + _run("delhi_volume", "delhist", tag="noanchor",
               overrides=["training.profile_anchor=false", "training.prior_anchor=false"])
    ),
    "final": [],  # filled from baseline + ablation at reporting time
}


# --------------------------------------------------------------------------- #
# Simple (non-learned) baselines
# --------------------------------------------------------------------------- #
def _regime_mae(pred: Dict, prep, class_names) -> Dict[str, Dict]:
    """MAE restricted to cells whose *observed* class is k (tail analysis)."""
    cls, y, p, m = pred["cls"], pred["y_raw"], pred["speed"], pred["mask"]
    out = {}
    for k, cname in enumerate(class_names):
        sel = (cls == k).astype(np.float32)
        if sel.sum() > 0:
            out[cname] = masked_regression(y, p, m * sel)
    return out


def run_simple(dataset: str, name: str, cfg: Dict) -> Dict:
    ds = get_dataset(dataset, cfg)
    prep = prepare(ds, cfg)
    if name in {"persistence", "historical_average"}:
        pred = persistence(prep, "test") if name == "persistence" else historical_average(prep, "test")
        out = {"regression": masked_regression(pred["y_raw"], pred["speed"], pred["mask"]),
               "per_horizon": per_horizon(pred["y_raw"], pred["speed"], pred["mask"]),
               "classification": {"macro_f1": float("nan")},
               "by_congestion_regime": _regime_mae(pred, prep, ds.class_names),
               "n_test_windows": int(len(pred["origin"]))}
    elif name == "class_prior":
        pred = class_prior(prep, "test")
        n = pred["logits"].shape[0]
        cls = np.full((n, prep.horizon, prep.n_nodes), -1, dtype=np.int64)
        for i, o in enumerate(pred["origin"]):
            tgt = o + prep.history
            cls[i] = np.where(np.isfinite(prep.y_raw[tgt:tgt + prep.horizon]),
                              prep.labels[tgt:tgt + prep.horizon], -1)
        logits = pred["logits"]
        z = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        cl = masked_classification(cls.ravel(), logits.argmax(-1).ravel(),
                                   len(ds.class_names), probs=probs.reshape(-1, probs.shape[-1]))
        out = {"regression": {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")},
               "classification": cl, "per_horizon": [],
               "n_test_windows": int(len(pred["origin"]))}
    else:
        raise KeyError(name)
    result = {"dataset": dataset, "model": name, "seed": 0, "task_mode": "n/a",
              "context_groups": "n/a", "tag": "simple", "n_params": 0,
              "train_seconds": 0.0, **out}
    dump_json(result, resolve(cfg, "results") / "metrics" / f"{dataset}__{name}__na__na__simple.json")
    # Save the reference predictions so the paired per-window tests can include
    # them; without this the profile baseline could only be compared by mean MAE.
    pred_dir = resolve(cfg, "results") / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    save = {"origin": np.asarray(pred["origin"])}
    for k in ("speed", "y_raw", "mask"):
        if k in pred:
            save[k] = np.asarray(pred[k], dtype=np.float32)
    np.savez_compressed(pred_dir / f"{dataset}__{name}__na__na__simple.npz", **save)
    r = result.get("regression", {})
    print(f"[simple] {dataset}/{name} MAE={r.get('mae')} "
          f"macroF1={result.get('classification', {}).get('macro_f1')}", flush=True)
    return result


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--force", action="store_true",
                   help="re-run configurations whose metrics file already exists")
    args = p.parse_args(argv)

    set_threads(args.threads)
    cfg = load_config(overrides=args.set)
    cfg["training"]["epochs"] = args.epochs
    cfg["training"]["patience"] = 6
    runs = SUITES[args.suite]
    if args.seeds:
        runs = [r for r in runs if r["seed"] in args.seeds]

    out_dir = resolve(cfg, "results") / "metrics"

    def _done(r: Run) -> bool:
        tag_s = f"_{r['tag']}" if r["tag"] else ""
        stem = (f"{r['dataset']}__{r['model']}__{r['task_mode']}__"
                f"{r['context_groups']}{tag_s}__s{r['seed']}")
        return (out_dir / f"{stem}.json").exists()

    started = time.time()
    for i, r in enumerate(runs):
        if i % args.nshards != args.shard:
            continue
        if not args.force:
            simple = r["model"] in {"persistence", "historical_average", "class_prior"}
            done = ((out_dir / f"{r['dataset']}__{r['model']}__na__na__simple.json").exists()
                    if simple else _done(r))
            if done:
                print(f"=== [{i + 1}/{len(runs)}] skip (done) {r['dataset']}/{r['model']} "
                      f"s{r['seed']}", flush=True)
                continue
        print(f"=== [{i + 1}/{len(runs)}] {r}", flush=True)
        try:
            if r["model"] in {"persistence", "historical_average", "class_prior"}:
                run_simple(r["dataset"], r["model"], cfg)
            else:
                run_cfg = cfg
                if r.get("overrides"):
                    run_cfg = load_config(overrides=[*args.set, *r["overrides"]])
                    run_cfg["training"]["epochs"] = args.epochs
                    run_cfg["training"]["patience"] = 4
                run_experiment(r["dataset"], r["model"], r["seed"], run_cfg,
                               task_mode=r["task_mode"], context_groups=r["context_groups"],
                               tag=r["tag"], quiet=False, epochs=args.epochs)
        except Exception as exc:  # keep the shard alive, record the failure
            print(f"FAILED {r}: {type(exc).__name__}: {exc}", flush=True)
            dump_json({"run": r, "error": f"{type(exc).__name__}: {exc}"},
                      resolve(cfg, "results") / "logs" / f"failed_{args.suite}_{i}.json")
    print(f"suite={args.suite} shard={args.shard} done in {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
