"""Evaluation (proposal §3.4): AUC + 1,000-sample bootstrap 95% CI, Youden J threshold,
confusion-matrix metrics, paired bootstrap test."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def bootstrap_auc(y, p, n: int = 1000, seed: int = 0):
    """AUC with percentile 95% CI from n bootstrap resamples."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return safe_auc(y, p), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_test(y, p_a, p_b, n: int = 1000, seed: int = 0):
    """Two-sided paired bootstrap test of AUC(b) - AUC(a) on the same cases.
    Returns (mean difference, 95% CI low, high, p-value)."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            diffs.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    diffs = np.array(diffs)
    p_val = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(min(p_val, 1.0))


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    t = float(thr[int(np.argmax(tpr - fpr))])
    return min(t, 1.0)


def confusion_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return dict(threshold=threshold, TP=tp, TN=tn, FP=fp, FN=fn, accuracy=(tp + tn) / len(y),
                sensitivity=sens, specificity=spec, precision=prec, f1=f1)


def full_report(y, p, threshold: float, n_boot: int = 1000) -> dict:
    auc, lo, hi = bootstrap_auc(y, p, n_boot)
    return dict(auc=auc, auc_ci_low=lo, auc_ci_high=hi, **confusion_metrics(y, p, threshold))
