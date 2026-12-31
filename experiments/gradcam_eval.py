"""Grad-CAM evaluation: do heatmaps highlight the lesions outlined by experts (CBIS-DDSM test set)?
Pointing game, energy inside lesion and IoU, each compared with chance (Wilcoxon signed-rank test).

    python -m experiments.gradcam_eval --meta data/cbis_cache/metadata.csv
"""
import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.common import base_args, load_best, setup
from src.data import to_tensor
from src.engine import device
from src.gradcam import GradCAM, chance_levels, energy_inside, iou, overlay, pointing_game
from src.models import gradcam_layer


def main():
    ap = base_args(__doc__)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--only_malignant", action="store_true")
    ap.add_argument("--n_examples", type=int, default=12)
    a = ap.parse_args()
    cfg, log = setup(a, "gradcam_eval")
    model, info = load_best(a.out)
    cam_fn = GradCAM(model, gradcam_layer(model))
    test = pd.read_csv(a.meta)
    test = test[(test.split == "test") & test.mask_path.notna() & (test.mask_path.astype(str) != "")]
    if a.only_malignant:
        test = test[test.label == 1]
    os.makedirs(f"{a.out}/gradcam_examples", exist_ok=True)
    rows, rng = [], np.random.default_rng(0)
    for i, r in enumerate(test.itertuples()):
        img = cv2.imread(r.image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or (mask > 0).sum() == 0:
            continue
        if cfg["size"] and img.shape[0] != cfg["size"]:
            img = cv2.resize(img, (cfg["size"], cfg["size"]), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (cfg["size"], cfg["size"]), interpolation=cv2.INTER_NEAREST)
        cam, prob = cam_fn(to_tensor(img)[None].to(device()))
        ch = chance_levels(cam, mask, rng=rng)
        rows.append(dict(image=r.image_path, label=r.label, prob=prob,
                         pointing=pointing_game(cam, mask), energy=energy_inside(cam, mask), iou=iou(cam, mask),
                         pointing_chance=ch["pointing"], energy_chance=ch["energy"], iou_chance=ch["iou"]))
        if i < a.n_examples:
            vis = overlay(img, cam)
            cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
            cv2.imwrite(f"{a.out}/gradcam_examples/{i:03d}_label{r.label}_p{prob:.2f}.png", vis)
    res = pd.DataFrame(rows); res.to_csv(f"{a.out}/gradcam_eval.csv", index=False)
    log(f"evaluated {len(res)} lesions")
    for m in ("pointing", "energy", "iou"):
        obs, ch = res[m].values, res[f"{m}_chance"].values
        try:
            p = wilcoxon(obs, ch, alternative="greater").pvalue
        except ValueError:
            p = float("nan")
        log(f"{m:9s} mean {obs.mean():.3f}  chance {ch.mean():.3f}  (Wilcoxon one-sided p={p:.2g})")
    cam_fn.remove()


if __name__ == "__main__":
    main()
