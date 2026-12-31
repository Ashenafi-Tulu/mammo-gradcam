from __future__ import annotations

import argparse
import json
import os
import time

import torch

from src.config import parse_overrides
from src.engine import device
from src.models import build_model


def base_args(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. --set epochs_ft=10 batch_size=8")
    return ap


def setup(a, name):
    cfg = parse_overrides(a.set)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, f"{name}.log")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"config: {cfg}")
    return cfg, log


def load_best(out, pretrained=False):
    info = json.load(open(os.path.join(out, "best_model.json")))
    m = build_model(info["backbone"], pretrained=pretrained)
    m.load_state_dict(torch.load(info["weights"], map_location="cpu"))
    return m.to(device()), info
