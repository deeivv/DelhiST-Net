"""Seeding and reproducibility helpers."""
from __future__ import annotations

import os
import random
import sys
import platform
from typing import Dict, Any

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover
        pass


def environment_report() -> Dict[str, Any]:
    """Record the software/hardware footprint for reproducibility."""
    report: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "torch", "matplotlib"):
        try:
            mod = __import__(pkg)
            report[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            report[pkg] = None
    try:
        import torch

        report["torch_cuda"] = torch.cuda.is_available()
        report["torch_threads"] = torch.get_num_threads()
    except Exception:
        report["torch_cuda"] = None
    return report
