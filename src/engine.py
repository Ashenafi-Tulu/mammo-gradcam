"""Training / prediction loops shared by all experiments."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch

from .data import make_loader, pos_weight
from .metrics import safe_auc
from .models import set_stage


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, df, batch_size=32, size=None, workers=2):
    model.eval(); dev = next(model.parameters()).device
    ys, ps = [], []
    for x, y in make_loader(df, False, batch_size, size, workers=workers):
        ps.append(torch.sigmoid(model(x.to(dev))).squeeze(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def _train_stage(model, train_df, val_df, epochs, lr, batch_size, size, seed, patience, workers, log):
    dev = next(model.parameters()).device
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight(train_df)], device=dev))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    loader = make_loader(train_df, True, batch_size, size, seed, workers)
    best_auc, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0
    for ep in range(epochs):
        model.train(); total = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x.to(dev)).squeeze(1), y.to(dev))
            loss.backward(); opt.step(); total += loss.item()
        if val_df is not None and len(val_df):
            auc = safe_auc(*predict(model, val_df, batch_size, size, workers))
            log(f"    epoch {ep + 1}/{epochs}  loss {total / max(len(loader), 1):.4f}  val AUC {auc:.4f}")
            if auc > best_auc:
                best_auc, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    log("    early stopping"); break
        else:
            log(f"    epoch {ep + 1}/{epochs}  loss {total / max(len(loader), 1):.4f}")
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_auc


def fit(model, train_df, val_df, cfg, log=print):
    """Two-stage transfer learning: (1) head only, (2) head + upper blocks with a small learning rate."""
    seed_everything(cfg.get("seed", 0))
    log("  stage 1: new head only")
    set_stage(model, 1)
    _train_stage(model, train_df, val_df, cfg["epochs_head"], cfg["lr_head"], cfg["batch_size"], cfg.get("size"),
                 cfg.get("seed", 0), cfg.get("patience", 3), cfg.get("workers", 2), log)
    log("  stage 2: upper layers fine-tuned")
    set_stage(model, 2)
    best = _train_stage(model, train_df, val_df, cfg["epochs_ft"], cfg["lr_ft"], cfg["batch_size"], cfg.get("size"),
                        cfg.get("seed", 0), cfg.get("patience", 3), cfg.get("workers", 2), log)
    return model, best
