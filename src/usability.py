"""Usability analysis (proposal §3.4): SUS (Brooke, 1996) and appropriateness ratings.

Input CSV: one row per participant, columns q1..q10 (SUS, 1-5) and a1..a3 (appropriateness, 1-5).
    python -m src.usability --csv results/usability_responses.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats


def sus_score(row) -> float:
    odd = sum(row[f"q{i}"] - 1 for i in (1, 3, 5, 7, 9))
    even = sum(5 - row[f"q{i}"] for i in (2, 4, 6, 8, 10))
    return (odd + even) * 2.5


def mean_ci(x):
    x = np.asarray(x, float); m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, m - h, m + h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); a = ap.parse_args()
    df = pd.read_csv(a.csv)
    df["sus"] = df.apply(sus_score, axis=1)
    m, lo, hi = mean_ci(df["sus"])
    print(f"SUS mean {m:.1f} (95% CI {lo:.1f}-{hi:.1f}) -> {'above' if m > 68 else 'not above'} average (68)")
    for c in ("a1", "a2", "a3"):
        if c in df:
            mm = df[c].mean()
            print(f"{c}: mean {mm:.2f} -> {'acceptable' if mm >= 4 else 'below 4'}")


if __name__ == "__main__":
    main()
