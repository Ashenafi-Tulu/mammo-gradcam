"""Preprocess local (Ethiopian) full mammograms into a 512x512 cache.

Input CSV columns: patient_id, image_path, label (1 malignant / 0 benign), laterality (L/R)
Optional: view, birads, mask_path
Output: <out>/images/*.png and <out>/metadata.csv (same format as the CBIS cache, split='local')

Run this ONLY on the approved, secure machine. Never commit the output to git.

    python -m src.prepare_local --csv /secure/local_records.csv --out data/local_cache
"""
from __future__ import annotations

import argparse
import os

import cv2
import pandas as pd
from tqdm import tqdm

from .preprocess import preprocess_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", default="data/local_cache")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/images", exist_ok=True)
    df = pd.read_csv(a.csv)
    rows = []
    for i, r in tqdm(df.iterrows(), total=len(df)):
        img = cv2.imread(str(r["image_path"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        out = f"{a.out}/images/{r['patient_id']}_{i}.png"
        cv2.imwrite(out, preprocess_full(img, r.get("laterality", "L"), a.size))
        rows.append(dict(patient_id=r["patient_id"], split="local", label=int(r["label"]), image_path=out,
                         mask_path=r.get("mask_path", ""), laterality=r.get("laterality", "L"),
                         view=r.get("view", ""), abnormality="local"))
    pd.DataFrame(rows).to_csv(f"{a.out}/metadata.csv", index=False)
    print(f"saved {len(rows)} images")


if __name__ == "__main__":
    main()
