"""Web prototype (proposal §3.5, phase 6): upload mammograms -> prediction, Grad-CAM heatmap,
BI-RADS-style recommendation with Ethiopian referral pathway, ranked worklist, downloadable report.

Research prototype for usability evaluation only. All clinical decisions remain with health professionals.

    streamlit run app/streamlit_app.py -- --results results
"""
import argparse
import io
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import to_tensor  # noqa: E402
from src.decision import RED_FLAGS, categorize, worklist  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import build_model, gradcam_layer  # noqa: E402
from src.preprocess import preprocess_full  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
args, _ = ap.parse_known_args()


@st.cache_resource
def load_model(results):
    info = json.load(open(os.path.join(results, "best_model.json")))
    m = build_model(info["backbone"], pretrained=False)
    m.load_state_dict(torch.load(info["weights"], map_location="cpu")); m.eval()
    return m, info


def read_upload(f):
    data = np.frombuffer(f.read(), np.uint8)
    if f.name.lower().endswith(".dcm"):
        import pydicom  # optional dependency
        return pydicom.dcmread(io.BytesIO(data.tobytes())).pixel_array
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


st.set_page_config(page_title="Mammogram Decision Support", layout="wide")
st.title("Mammogram Decision Support – research prototype")
st.warning("For research and usability testing only. Not for patient care. All clinical decisions remain with health professionals.")

try:
    model, info = load_model(args.results)
except FileNotFoundError:
    st.error(f"No trained model found in '{args.results}'. Run experiments/exp0_model_selection.py first.")
    st.stop()
cam_fn = GradCAM(model, gradcam_layer(model))
st.caption(f"Model: {info['backbone']}  ·  CBIS-DDSM test AUC {info['cbis_test_auc']:.3f}")

files = st.file_uploader("Upload mammograms (PNG, JPG or DICOM)", type=["png", "jpg", "jpeg", "dcm"], accept_multiple_files=True)
cases = []
for k, f in enumerate(files or []):
    with st.expander(f"Case {k + 1}: {f.name}", expanded=True):
        c1, c2, c3 = st.columns([1, 1, 1.2])
        lat = c3.radio("Breast", ["L", "R"], horizontal=True, key=f"lat{k}")
        flags = c3.multiselect("Clinical red flags", list(RED_FLAGS), format_func=RED_FLAGS.get, key=f"rf{k}")
        img = preprocess_full(read_upload(f), lat, 512)
        cam, prob = cam_fn(to_tensor(img)[None])
        rec = categorize(prob, flags)
        c1.image(img, caption="Preprocessed", use_container_width=True)
        c2.image(cv2.cvtColor(overlay(img, cam), cv2.COLOR_BGR2RGB), caption="Grad-CAM heatmap", use_container_width=True)
        c3.metric("Probability of malignancy", f"{prob:.2f}")
        c3.markdown(f"**{rec.category}** ({rec.birads}){' – raised by red flags' if rec.raised_by_red_flags else ''}")
        c3.markdown(f"**Next step:** {rec.next_step}  \n**Referral:** {rec.referral}")
        cases.append(dict(case_id=f.name, probability=prob, red_flags=flags))

if cases:
    st.subheader("Worklist – most urgent first")
    wl = pd.DataFrame(worklist(cases))[["case_id", "probability", "category", "birads", "next_step", "referral", "raised_by_red_flags"]]
    wl["probability"] = wl["probability"].round(3)
    st.dataframe(wl, use_container_width=True)
    st.download_button("Download report (CSV)", wl.to_csv(index=False).encode("utf-8"), "mammogram_report.csv", "text/csv")
