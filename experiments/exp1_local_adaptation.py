"""RQ1 – performance drop on Ethiopian mammograms and recovery with 10/25/50/100% local data.

    python -m experiments.exp1_local_adaptation --meta data/local_cache/metadata.csv
"""
import copy

import pandas as pd

from experiments.common import base_args, load_best, setup
from src.data import local_splits, patient_subset
from src.engine import fit, predict
from src.metrics import full_report, paired_bootstrap_test, safe_auc, youden_threshold


def main():
    ap = base_args(__doc__)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--fractions", nargs="*", type=float, default=[0.10, 0.25, 0.50, 1.00])
    ap.add_argument("--split_seed", type=int, default=42)
    a = ap.parse_args()
    cfg, log = setup(a, "exp1_local_adaptation")
    base, info = load_best(a.out)
    pool, val, test = local_splits(pd.read_csv(a.meta), seed=a.split_seed)
    log(f"local pool {len(pool)} | local val {len(val)} | local test {len(test)} images")
    bs, sz, wk = cfg["batch_size"], cfg["size"], cfg["workers"]

    # zero-shot: model trained only on CBIS-DDSM
    y, p0 = predict(base, test, bs, sz, wk)
    base_val_auc = safe_auc(*predict(base, val, bs, sz, wk))
    t_local = youden_threshold(*predict(base, val, bs, sz, wk))
    rows = [dict(setting="zero-shot (CBIS threshold)", fraction=0.0, seed=-1, **full_report(y, p0, info["threshold"], cfg["n_boot"])),
            dict(setting="zero-shot (local threshold)", fraction=0.0, seed=-1, **full_report(y, p0, t_local, cfg["n_boot"]))]
    log(f"zero-shot local test AUC {rows[0]['auc']:.3f} (CBIS test AUC was {info['cbis_test_auc']:.3f})")

    for frac in a.fractions:
        for seed in cfg["seeds"]:
            sub = patient_subset(pool, frac, seed)
            log(f"== fine-tune with {int(frac * 100)}% of pool ({len(sub)} images) | seed {seed}")
            model = copy.deepcopy(base)
            model, val_auc = fit(model, sub, val, {**cfg, "seed": seed}, log)
            kept_original = val_auc < base_val_auc
            if kept_original:  # proposal: retain original weights if fine-tuning hurts local validation
                model = copy.deepcopy(base); log("  local validation got worse -> original weights retained")
            t = youden_threshold(*predict(model, val, bs, sz, wk))
            _, p = predict(model, test, bs, sz, wk)
            diff, lo, hi, pval = paired_bootstrap_test(y, p0, p, cfg["n_boot"], seed)
            rows.append(dict(setting="fine-tuned", fraction=frac, seed=seed, n_images=len(sub),
                             kept_original=kept_original, auc_gain=diff, gain_ci_low=lo, gain_ci_high=hi,
                             p_value=pval, **full_report(y, p, t, cfg["n_boot"])))
            log(f"  local test AUC {rows[-1]['auc']:.3f} | gain {diff:+.3f} ({lo:+.3f},{hi:+.3f}) p={pval:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}/exp1_local_adaptation.csv", index=False)
    ft = res[res.setting == "fine-tuned"]
    if len(ft):
        log("\n" + ft.groupby("fraction")[["auc", "sensitivity", "specificity", "auc_gain"]].agg(["mean", "std"]).round(3).to_string())
        full = ft[ft.fraction == ft.fraction.max()]["auc"].mean()
        pd.Series({"full_pool_auc": full}).to_json(f"{a.out}/full_pool_auc.json")


if __name__ == "__main__":
    main()
