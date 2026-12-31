# mammo-gradcam: Breast cancer detection from mammograms with transfer learning and Grad-CAM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25835506.svg)](https://doi.org/10.5281/zenodo.25835506)

Developed by **Ashenafi Tulu Alemu**, Gazi University, Ankara.

Benign vs malignant classification of mammogram lesions on the public **CBIS-DDSM** dataset,
with Grad-CAM heatmaps checked against the expert lesion outlines.

| Part | Script |
|---|---|
| Preprocessing (crop, flip, CLAHE, resize, lesion patches) | `src/preprocess.py`, `src/prepare_cbis.py` |
| Training and selecting EfficientNetB0 / ResNet50 / DenseNet121 | `experiments/train_models.py` |
| Grad-CAM evaluation (pointing game, energy, IoU vs chance) | `experiments/gradcam_eval.py` |

Metrics: AUC with bootstrap 95 % CI, sensitivity, specificity, precision, F1 and confusion matrix (`src/metrics.py`).

## 1. Install
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A GPU is recommended for real training (Colab or Kaggle GPU works).

## 2. Test on fake data first (2–3 min, CPU)
```bash
bash tests/smoke_test.sh
```

## 3. Run on CBIS-DDSM
```bash
python -m src.prepare_cbis --root data/cbis-ddsm --out data/cbis_cache
python -m experiments.train_models --meta data/cbis_cache/metadata.csv
python -m experiments.gradcam_eval --meta data/cbis_cache/metadata.csv
```
Change any setting without editing code, e.g. `--set batch_size=8 epochs_ft=30`.
Defaults are in `src/config.py`. All outputs go to `results/`.

## How to cite

> Alemu, A. T. (2026). *mammo-gradcam: Breast cancer detection from mammograms
> with transfer learning and Grad-CAM* [Computer software].
> Zenodo. https://doi.org/10.5281/zenodo.25835506

## License
MIT (see LICENSE). © 2026 Ashenafi Tulu Alemu.
