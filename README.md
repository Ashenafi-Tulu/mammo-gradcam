# Deep-learning decision support for early breast cancer detection in Ethiopian women

Code for the PhD dissertation of **Ashenafi Tulu Alemu**, Gazi University, Institute of Informatics
(advisor Prof. Dr. M. Ali Akçayol). Public code sample (part of the full study).

It follows the methods in the dissertation proposal:

| Proposal part | Script |
|---|---|
| Preprocessing (crop, flip, CLAHE, 512×512, lesion patches) | `src/preprocess.py`, `src/prepare_cbis.py`, `src/prepare_local.py` |
| Model development: EfficientNetB0 / ResNet50 / DenseNet121, two-stage fine-tuning, class weights, augmentation | `experiments/exp0_model_selection.py` |
| **RQ1** – performance drop on Ethiopian images, recovery with 10/25/50/100 % local data, 3 seeds, paired bootstrap | `experiments/exp1_local_adaptation.py` |
| **RQ3** – Grad-CAM vs expert lesion outlines: pointing game, energy, IoU vs chance | `experiments/exp3_gradcam.py` |
| **RQ4** – BI-RADS-style recommendation, Ethiopian referral path, red flags, worklist, web prototype | `src/decision.py`, `app/streamlit_app.py` |
| Usability: SUS (target mean > 68) and appropriateness (target ≥ 4) with 95 % CI | `src/usability.py` |

Metrics: AUC with 1,000-sample bootstrap 95 % CI, Youden threshold chosen on validation data, sensitivity,
specificity, precision, F1, confusion matrix (`src/metrics.py`).

## 1. Install
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A GPU is strongly recommended for real training (Colab / Kaggle GPU is fine for CBIS-DDSM — **never for local data**).

## 2. Test everything on fake data first (3–5 min, CPU)
```bash
bash tests/smoke_test.sh
```

## 3. Run the study
```bash
# public data
python -m src.prepare_cbis --root data/cbis-ddsm --out data/cbis_cache
python -m experiments.exp0_model_selection --meta data/cbis_cache/metadata.csv     # picks best backbone
python -m experiments.exp3_gradcam        --meta data/cbis_cache/metadata.csv     # RQ3

# Ethiopian data – secure machine only, after ethics approval
python -m src.prepare_local --csv local_list.csv --out data/local_cache
python -m experiments.exp1_local_adaptation --meta data/local_cache/metadata.csv  # RQ1

# web prototype for the usability study
streamlit run app/streamlit_app.py -- --results results

# usability questionnaire (CSV with q1..q10 and a1..a3)
python -m src.usability --csv sus_responses.csv
```
Change any setting without editing code, e.g. `--set batch_size=8 epochs_ft=30 seeds=0,1,2`.
Defaults are in `src/config.py`. All outputs (CSV tables, logs, plots, Grad-CAM examples) go to `results/`.

## Data protection
No images, patient data or trained weights are ever committed (`.gitignore`). Ethiopian data stays on the
approved secure computer. The web app is a research prototype for usability testing, not for patient care.

## License
MIT (see LICENSE). © 2026 Ashenafi Tulu Alemu.
