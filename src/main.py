"""Command line entry point.

Examples
--------
    python -m src.main --dataset bbsr_speed --model delhist --seed 13
    python -m src.main --smoke
    python -m src.main --dataset delhi_volume --model stgcn --task-mode speed
"""
from __future__ import annotations

import argparse
import sys

from .experiments.run import run_experiment
from .utils.config import load_config
from .utils.seeding import environment_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DelhiST-Net experiment runner")
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", default="bbsr_speed", choices=["bbsr_speed", "delhi_volume"])
    p.add_argument("--model", default="delhist")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--task-mode", default="both", choices=["both", "speed", "class"])
    p.add_argument("--context", default="both", choices=["both", "weather", "calendar", "none"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--env", action="store_true", help="print environment report and exit")
    p.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.env:
        import json

        print(json.dumps(environment_report(), indent=2))
        return 0
    if args.smoke:
        cfg["training"]["epochs"] = 2
        cfg["training"]["patience"] = 2
        args.dataset = "bbsr_speed"
        args.model = "delhist"
        args.tag = "smoke"
    run_experiment(
        dataset_name=args.dataset, model_name=args.model, seed=args.seed, cfg=cfg,
        task_mode=args.task_mode, context_groups=args.context, tag=args.tag,
        epochs=args.epochs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
