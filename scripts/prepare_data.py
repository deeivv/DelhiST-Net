"""Build cached datasets, print their statistics and run leakage/quality checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.window import prepare  # noqa: E402
from src.experiments.run import get_dataset  # noqa: E402
from src.utils.config import dump_json, load_config  # noqa: E402


def main() -> int:
    cfg = load_config()
    out = {}
    for name in ("bbsr_speed", "delhi_volume"):
        ds = get_dataset(name, cfg)
        prep = prepare(ds, cfg)
        summary = ds.summary()
        summary["windows"] = {k: int(len(v)) for k, v in prep.index.items()}
        summary["leakage_checks"] = {
            "train_last_origin": int(prep.index["train"].max()),
            "val_last_origin": int(prep.index["val"].max()),
            "test_first_origin": int(prep.index["test"].min()),
            "splits_contiguous": bool(
                ds.splits["train"][1] == ds.splits["val"][0] and ds.splits["val"][1] == ds.splits["test"][0]
            ),
        }
        out[name] = summary
        print(json.dumps(summary, indent=2)[:1600])
    dump_json(out, ROOT / "results" / "metrics" / "datasets.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
