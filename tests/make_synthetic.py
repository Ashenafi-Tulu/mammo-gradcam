"""Create a tiny FAKE dataset in the CBIS-DDSM (Kaggle JPEG) layout plus a fake local set,
so every script can be tested in minutes on a laptop CPU. No real patient data.

    python -m tests.make_synthetic --out /tmp/synth
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/synth"); a = ap.parse_args()
    rng = np.random.default_rng(0); root = os.path.abspath(os.path.join(a.out, "root"))
    os.makedirs(f"{root}/csv", exist_ok=True); info = []

    def fake(lab):
        img = rng.normal(60, 15, (300, 220)).clip(0, 255).astype(np.uint8)
        cv2.ellipse(img, (110, 150), (90, 130), 0, 0, 360, 120, -1)
        cy, cx, r = int(rng.integers(100, 200)), int(rng.integers(60, 160)), int(rng.integers(12, 25))
        cv2.circle(img, (cx, cy), r, 230 if lab else 150, -1)
        mask = np.zeros_like(img); cv2.circle(mask, (cx, cy), r, 255, -1)
        return img, mask

    for kind in ("mass", "calc"):
        for split, n in (("train", 40), ("test", 16)):
            rows = []
            for i in range(n):
                lab = i % 2; img, mask = fake(lab)
                s1, s2 = f"1.2.{kind}.{split}.{i}.1", f"1.2.{kind}.{split}.{i}.2"
                for s, arr, desc in ((s1, img, "full mammogram images"), (s2, mask, "ROI mask images")):
                    os.makedirs(f"{root}/jpeg/{s}", exist_ok=True); cv2.imwrite(f"{root}/jpeg/{s}/1-1.jpg", arr)
                    info.append(dict(image_path=f"CBIS-DDSM/jpeg/{s}/1-1.jpg", SeriesInstanceUID=s, SeriesDescription=desc))
                rows.append({"patient_id": f"P_{kind}{split}{i:03d}", "left or right breast": "RIGHT" if i % 3 == 0 else "LEFT",
                             "image view": "CC", "abnormality id": 1, "pathology": "MALIGNANT" if lab else "BENIGN",
                             "image file path": f"X/s/{s1}/000000.dcm", "ROI mask file path": f"X/s/{s2}/000001.dcm"})
            pd.DataFrame(rows).to_csv(f"{root}/csv/{kind}_case_description_{split}_set.csv", index=False)
    pd.DataFrame(info).to_csv(f"{root}/csv/dicom_info.csv", index=False)

    loc = os.path.abspath(os.path.join(a.out, "local_raw")); os.makedirs(loc, exist_ok=True); rows = []
    for i in range(60):
        img, _ = fake(i % 2); p = f"{loc}/{i}.png"; cv2.imwrite(p, img)
        rows.append(dict(patient_id=f"L{i // 2}", image_path=p, label=i % 2, laterality="L"))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "local_raw.csv"), index=False)
    print(f"fake data written to {a.out}")


if __name__ == "__main__":
    main()
