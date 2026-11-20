"""Training loop with masked multi-task loss, early stopping and checkpointing."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .losses import MultiTaskLoss
from ..evaluation.metrics import masked_classification, masked_regression


@dataclass
class TrainState:
    epoch: int = 0
    best_score: float = float("inf")
    best_epoch: int = -1
    history: List[Dict] = field(default_factory=list)
    seconds: float = 0.0
    best_state: Optional[dict] = None


class Trainer:
    def __init__(self, model: torch.nn.Module, cfg: Dict, n_classes: int,
                 prior: torch.Tensor, y_mean: np.ndarray, y_std: np.ndarray,
                 class_weights: Optional[np.ndarray] = None, task_mode: str = "both",
                 device: str = "cpu", seed: int = 0, transform: str = "identity",
                 static: Optional[np.ndarray] = None, profile_anchor: bool = True,
                 prior_anchor: bool = True):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.task_mode = task_mode
        self.seed = seed
        self.y_mean = np.asarray(y_mean, dtype=np.float64)
        self.y_std = np.asarray(y_std, dtype=np.float64)
        self.transform = transform
        self.profile_anchor = bool(profile_anchor)
        self.prior_anchor = bool(prior_anchor)
        self.prior = prior.to(device)
        self.static = (
            torch.tensor(np.asarray(static), dtype=torch.float32, device=device)
            if static is not None else None
        )
        weights = None
        if class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        self.criterion = MultiTaskLoss(
            lambda_speed=float(cfg["training"]["lambda_speed"]),
            lambda_class=float(cfg["training"]["lambda_class"]),
            class_weights=weights,
            mode=task_mode,
            speed_loss=str(cfg["training"].get("speed_loss", "l1")),
        )
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=float(cfg["training"]["lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        self.state = TrainState()

    # ------------------------------------------------------------------ helpers
    def _forward(self, batch):
        speed, logits, extra = self.model(
            batch["x"].to(self.device), batch["ctx"].to(self.device),
            batch["ctx_future"].to(self.device), self.static, self.prior,
        )
        if self.profile_anchor and "base" in batch:
            # Seasonal-profile anchoring: every learned model predicts the deviation
            # from a train-only node x hour-of-day profile, so the comparison between
            # architectures is about the deviation model, not about who rediscovers
            # the daily cycle.
            speed = speed + batch["base"].to(self.device)
        if self.prior_anchor and "prior_log" in batch:
            # Same idea for the discrete task: the head starts from the train-only
            # node x hour class prior and learns log-odds corrections.
            logits = logits + batch["prior_log"].to(self.device)
        return speed, logits, extra

    def _inverse(self, z: np.ndarray) -> np.ndarray:
        out = z * self.y_std[None, None, :] + self.y_mean[None, None, :]
        if self.transform == "log1p":
            out = np.clip(np.expm1(out), 0.0, None)
        return out

    # ------------------------------------------------------------------ training
    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            log: Optional[Callable[[Dict], None]] = None) -> TrainState:
        epochs = int(self.cfg["training"]["epochs"])
        patience = int(self.cfg["training"]["patience"])
        clip = float(self.cfg["training"]["grad_clip"])
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            self.model.train()
            losses = []
            for batch in train_loader:
                self.opt.zero_grad(set_to_none=True)
                speed, logits, _ = self._forward(batch)
                loss, _ = self.criterion(
                    speed, batch["y"].to(self.device), batch["mask"].to(self.device),
                    logits, batch["cls"].to(self.device),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.opt.step()
                losses.append(float(loss.detach()))

            val = self.evaluate(val_loader)
            rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val}
            self.state.history.append(rec)
            if log:
                log(rec)
            if val["score"] < self.state.best_score - 1e-5:
                self.state.best_score = val["score"]
                self.state.best_epoch = epoch
                self.state.best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                self.state.epoch = epoch
            elif epoch - self.state.best_epoch >= patience:
                break
        self.state.seconds = time.time() - t0
        if self.state.best_state is not None:
            self.model.load_state_dict(self.state.best_state)
        return self.state

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        preds, ys, masks, logits_all, cls_all = [], [], [], [], []
        for batch in loader:
            speed, logits, _ = self._forward(batch)
            preds.append(speed.cpu().numpy())
            ys.append(batch["y"].numpy())
            masks.append(batch["mask"].numpy())
            logits_all.append(logits.cpu().numpy())
            cls_all.append(batch["cls"].numpy())
        speed = np.concatenate(preds)
        y = np.concatenate(ys)
        mask = np.concatenate(masks)
        logits = np.concatenate(logits_all)
        cls = np.concatenate(cls_all)

        reg = masked_regression(self._inverse(y), self._inverse(speed), mask)
        cl = masked_classification(cls, logits.argmax(-1), logits.shape[-1])
        out = {"mae": reg["mae"], "rmse": reg["rmse"],
               "macro_f1": cl.get("macro_f1", float("nan")),
               "accuracy": cl.get("accuracy", float("nan"))}
        if self.task_mode == "speed":
            out["score"] = reg["mae"]
        elif self.task_mode == "class":
            out["score"] = -cl.get("macro_f1", float("nan"))
        else:
            # Model selection uses validation MAE (the primary reported metric).
            # The earlier rule ``MAE + w(1 - F1)`` selected epoch 1 for almost
            # every run because macro-F1 fluctuates by a few points per epoch,
            # which stopped training before the regression head had converged.
            # The F1 at the selected checkpoint is still reported.
            w = float(self.cfg["training"].get("selection_f1_weight", 0.0))
            out["score"] = reg["mae"] + w * (1.0 - cl.get("macro_f1", float("nan")))
        return out

    @torch.no_grad()
    def predict(self, loader: DataLoader, keep_adjacency: bool = False) -> Dict[str, np.ndarray]:
        self.model.eval()
        speed, logits, y_raw, mask, cls, origins = [], [], [], [], [], []
        adjacency, attn = [], []
        for batch in loader:
            sp, lg, extra = self._forward(batch)
            speed.append(sp.cpu().numpy())
            logits.append(lg.cpu().numpy())
            y_raw.append(batch["y_raw"].numpy())
            mask.append(batch["mask"].numpy())
            cls.append(batch["cls"].numpy())
            origins.append(batch["origin"].numpy())
            if keep_adjacency and extra.get("adjacency") is not None:
                v, i = extra["adjacency"]
                adjacency.append((v[:, :, :4].cpu().numpy(), i[:, :, :4].cpu().numpy()))
        out = {
            "speed": self._inverse(np.concatenate(speed)),
            "logits": np.concatenate(logits),
            "y_raw": np.concatenate(y_raw),
            "mask": np.concatenate(mask),
            "cls": np.concatenate(cls),
            "origin": np.concatenate(origins),
        }
        if adjacency:
            out["adj_values"] = np.concatenate([a[0] for a in adjacency])
            out["adj_index"] = np.concatenate([a[1] for a in adjacency])
        return out
