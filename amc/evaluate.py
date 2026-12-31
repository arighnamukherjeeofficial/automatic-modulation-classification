"""Metrics from saved test predictions (preds_<model>.npz written by train.py)."""
import glob, os
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for a binomial proportion k/n."""
    p = k / n; d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def load_preds(run_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "preds_*.npz"))):
        name = os.path.basename(f)[6:-4]
        d = np.load(f)
        out[name] = {k: d[k] for k in d.files}
    return out


def acc_by_snr(P):
    """Long table: model, snr, n, correct, acc, lo, hi."""
    rows = []
    for name, d in P.items():
        for s in np.unique(d["snr"]):
            m = d["snr"] == s
            k = int((d["pred"][m] == d["y"][m]).sum()); n = int(m.sum())
            lo, hi = wilson(k, n)
            rows.append(dict(model=name, snr=int(s), n=n, correct=k, acc=k / n, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def acc_by_class_snr(d, mods):
    rows = []
    for c, mname in enumerate(mods):
        for s in np.unique(d["snr"]):
            m = (d["y"] == c) & (d["snr"] == s)
            rows.append(dict(mod=mname, snr=int(s), n=int(m.sum()),
                             acc=float((d["pred"][m] == c).mean())))
    return pd.DataFrame(rows)


def confusion(d, n_classes, snr_min=None, snr_max=None):
    m = np.ones(len(d["y"]), bool)
    if snr_min is not None: m &= d["snr"] >= snr_min
    if snr_max is not None: m &= d["snr"] <= snr_max
    C = np.zeros((n_classes, n_classes), int)
    np.add.at(C, (d["y"][m], d["pred"][m]), 1)
    return C


def summary_table(P):
    rows = []
    for name, d in P.items():
        ok = d["pred"] == d["y"]
        rows.append(dict(model=name, overall=ok.mean(),
                         snr_ge_0=ok[d["snr"] >= 0].mean(),
                         snr_18=ok[d["snr"] == 18].mean(),
                         peak=max(ok[d["snr"] == s].mean() for s in np.unique(d["snr"])),
                         snr_lt_m10=ok[d["snr"] < -10].mean()))
    return pd.DataFrame(rows).sort_values("snr_ge_0", ascending=False)
