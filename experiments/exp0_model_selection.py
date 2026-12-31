"""Phase 3 – model development: train EfficientNetB0, ResNet50 and DenseNet121 on CBIS-DDSM,
pick the best on the official CBIS-DDSM test set.

    python -m experiments.exp0_model_selection --meta data/cbis_cache/metadata.csv
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from experiments.common import base_args, setup
from src.data import cbis_splits
from src.engine import device, fit, predict
from src.metrics import full_report, youden_threshold
from src.models import BACKBONES, build_model


def main():
    ap = base_args(__doc__)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--backbones", nargs="*", default=list(BACKBONES))
    a = ap.parse_args()
    cfg, log = setup(a, "exp0_model_selection")
    meta = pd.read_csv(a.meta)
    os.makedirs(f"{a.out}/models", exist_ok=True)
    rows = []
    for bb in a.backbones:
        for seed in cfg["seeds"]:
            log(f"== {bb} | seed {seed}")
            train, val, test = cbis_splits(meta, seed=seed)
            log(f"  train {len(train)} | val {len(val)} | test {len(test)} images")
            model = build_model(bb, pretrained=cfg["pretrained"]).to(device())
            model, _ = fit(model, train, val, {**cfg, "seed": seed}, log)
            t = youden_threshold(*predict(model, val, cfg["batch_size"], cfg["size"], cfg["workers"]))
            y, p = predict(model, test, cfg["batch_size"], cfg["size"], cfg["workers"])
            rep = full_report(y, p, t, cfg["n_boot"])
            path = f"{a.out}/models/{bb}_seed{seed}.pth"
            torch.save(model.state_dict(), path)
            rows.append(dict(backbone=bb, seed=seed, weights=path, **rep))
            log(f"  test AUC {rep['auc']:.3f} ({rep['auc_ci_low']:.3f}-{rep['auc_ci_high']:.3f}) "
                f"sens {rep['sensitivity']:.3f} spec {rep['specificity']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}/exp0_model_selection.csv", index=False)
    summary = res.groupby("backbone")["auc"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    log("\n" + summary.to_string())
    best_bb = summary.index[0]
    best = res[res.backbone == best_bb].sort_values("auc", ascending=False).iloc[0]
    json.dump(dict(backbone=best_bb, weights=best["weights"], threshold=float(best["threshold"]),
                   cbis_test_auc=float(best["auc"])), open(f"{a.out}/best_model.json", "w"), indent=2)
    log(f"best backbone: {best_bb} -> {a.out}/best_model.json")


if __name__ == "__main__":
    main()
