"""Summarise repeated training runs (several seeds, I/Q-only vs I/Q+amplitude+phase).

Expects run folders named <input>_s<seed> (e.g. iqap_s0, iq_s3) under one root, each
written by train.py.  Usage:
  python amc/aggregate_seeds.py runs/seeds
Writes runs/seeds/seed_runs.csv (one row per model, input and seed),
runs/seeds/seed_summary.csv (mean, SD, min, max over seeds) and
runs/seeds/seed_pairs.csv (paired per-seed differences, 95 % paired-t intervals).

MCLDNN ignores the amplitude and phase rows, so its runs are labelled "iq" whatever
folder they sit in; its like-for-like comparison is CNN-LSTM (iq).
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402


def metrics(d, mods):
    ok = d["pred"] == d["y"]; hi = d["snr"] >= 0
    per = [ok[d["snr"] == s].mean() for s in np.unique(d["snr"])]
    out = dict(overall=ok.mean() * 100, snr_ge_0=ok[hi].mean() * 100, peak=max(per) * 100)
    for c in ("QAM16", "QAM64", "WBFM"):
        k = mods.index(c); m = hi & (d["y"] == k)
        out[f"{c}_ge0"] = (d["pred"][m] == k).mean() * 100
    return out


def main(root):
    rows = []
    for run in sorted(glob.glob(os.path.join(root, "*_s*"))):
        m = re.match(r"(iq|iqap)_s(\d+)$", os.path.basename(run))
        if not m:
            continue
        P = evaluate.load_preds(run)
        for name, d in P.items():
            inp = "iq" if name == "MCLDNN" else m.group(1)
            rows.append(dict(model=name, input=inp, seed=int(m.group(2)),
                             **metrics(d, list(d["mods"]))))
    if not rows:
        sys.exit(f"no finished runs named iq_s<seed> or iqap_s<seed> under {root}")
    R = pd.DataFrame(rows).drop_duplicates(["model", "input", "seed"]).sort_values(["model", "input", "seed"])
    R.to_csv(os.path.join(root, "seed_runs.csv"), index=False)
    cols = ["overall", "snr_ge_0", "peak", "QAM16_ge0", "QAM64_ge0", "WBFM_ge0"]
    S = R.groupby(["model", "input"])[cols].agg(["mean", "std", "min", "max", "count"]).round(2)
    S.to_csv(os.path.join(root, "seed_summary.csv"))
    print(S.to_string())
    # paired per-seed differences in SNR >= 0 accuracy
    piv = R.pivot_table(index="seed", columns=["model", "input"], values="snr_ge_0")
    pairs = []
    keys = list(piv.columns)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            diff = (piv[a] - piv[b]).dropna()
            if len(diff) >= 2:
                half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                pairs.append(dict(a=f"{a[0]} ({a[1]})", b=f"{b[0]} ({b[1]})", n_seeds=len(diff),
                                  mean_diff=diff.mean(), sd_diff=diff.std(ddof=1),
                                  ci95_lo=diff.mean() - half, ci95_hi=diff.mean() + half,
                                  a_better_in=int((diff > 0).sum())))
    Pp = pd.DataFrame(pairs).round(3)
    Pp.to_csv(os.path.join(root, "seed_pairs.csv"), index=False)
    print("\nPaired differences in SNR>=0 accuracy (percentage points):\n", Pp.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/seeds")
