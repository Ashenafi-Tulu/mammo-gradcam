"""Build a preprocessed CBIS-DDSM cache + metadata.csv.

Works with the JPEG release of CBIS-DDSM (e.g. the Kaggle "CBIS-DDSM: Breast Cancer Image Dataset"),
which contains:  csv/{mass,calc}_case_description_{train,test}_set.csv, csv/dicom_info.csv, jpeg/...

Output: data/cbis_cache/{images,masks}/*.png and data/cbis_cache/metadata.csv with columns
patient_id, split (train/test = official split), label (1 malignant, 0 benign), image_path,
mask_path, laterality, view, abnormality.

Usage:
    python -m src.prepare_cbis --root /path/to/cbis-ddsm --out data/cbis_cache --size 512
"""
from __future__ import annotations

import argparse
import os

import cv2
import pandas as pd
from tqdm import tqdm

from .preprocess import lesion_patch


def series_uid(path: str) -> str:
    """The DICOM series UID is the second-to-last folder in the description CSV paths."""
    parts = str(path).strip().replace("\\", "/").split("/")
    return parts[-2] if len(parts) >= 2 else ""


def build_uid_map(dicom_info: pd.DataFrame, root: str) -> dict:
    """SeriesInstanceUID -> list of jpeg files (full image, ROI mask, cropped image)."""
    out = {}
    for _, r in dicom_info.iterrows():
        p = str(r["image_path"]).replace("CBIS-DDSM/", "")
        out.setdefault(str(r["SeriesInstanceUID"]), []).append(
            (os.path.join(root, p), str(r.get("SeriesDescription", ""))))
    return out


def pick(files, keyword):
    for f, desc in files:
        if keyword in desc.lower():
            return f
    return files[0][0] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="data/cbis_cache")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/images", exist_ok=True); os.makedirs(f"{a.out}/masks", exist_ok=True)
    uid_map = build_uid_map(pd.read_csv(f"{a.root}/csv/dicom_info.csv"), a.root)
    rows = []
    for kind in ("mass", "calc"):
        for split in ("train", "test"):
            df = pd.read_csv(f"{a.root}/csv/{kind}_case_description_{split}_set.csv")
            for i, r in tqdm(df.iterrows(), total=len(df), desc=f"{kind}-{split}"):
                full_f = pick(uid_map.get(series_uid(r["image file path"]), []), "full")
                mask_f = pick(uid_map.get(series_uid(r["ROI mask file path"]), []), "roi")
                if not full_f or not mask_f or not os.path.exists(full_f) or not os.path.exists(mask_f):
                    continue
                img, mask = cv2.imread(full_f, cv2.IMREAD_UNCHANGED), cv2.imread(mask_f, cv2.IMREAD_GRAYSCALE)
                if img is None or mask is None:
                    continue
                lat = r["left or right breast"]
                patch, pmask = lesion_patch(img, mask, lat, a.size)
                name = f"{kind}_{split}_{r['patient_id']}_{lat}_{r['image view']}_{r['abnormality id']}"
                ip, mp = f"{a.out}/images/{name}.png", f"{a.out}/masks/{name}.png"
                cv2.imwrite(ip, patch); cv2.imwrite(mp, pmask)
                rows.append(dict(patient_id=r["patient_id"], split=split,
                                 label=int(str(r["pathology"]).upper() == "MALIGNANT"),
                                 image_path=ip, mask_path=mp, laterality=lat,
                                 view=r["image view"], abnormality=kind))
    meta = pd.DataFrame(rows)
    meta.to_csv(f"{a.out}/metadata.csv", index=False)
    print(meta.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
