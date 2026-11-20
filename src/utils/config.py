"""Configuration loading and path resolution."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    """Load the YAML config and apply ``key.sub=value`` overrides.

    Values are parsed with ``yaml.safe_load`` so ``true``/``1.5``/``[1,2]`` work.
    """
    path = Path(path) if path is not None else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    cfg.setdefault("project_root", str(PROJECT_ROOT))
    return cfg


def resolve(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a configured path relative to the project root."""
    value = cfg["paths"][key] if key in cfg.get("paths", {}) else key
    p = Path(value)
    if not p.is_absolute():
        p = Path(cfg.get("project_root", PROJECT_ROOT)) / p
    return p


def deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def dump_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def _json_default(o: Any):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def set_threads(n: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    try:
        import torch

        torch.set_num_threads(int(n))
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        pass
