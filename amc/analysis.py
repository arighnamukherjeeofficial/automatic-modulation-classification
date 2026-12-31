"""All result tables used in the README, from a run folder written by train.py.

Usage:
  python amc/analysis.py results/                       # tables from saved predictions
  python amc/analysis.py results/ --data RML2016.10a_dict.pkl   # also the envelope /
                                                        # frequency check on raw frames
Writes into the run folder:
  summary_table.csv          overall, SNR>=0, peak (and its SNR), 18 dB, SNR<-10 accuracy
  per_class_snr_ge0.csv      per-class accuracy at SNR >= 0 dB, every model
  mcnemar.csv                exact McNemar tests, best model vs each other model
  wbfm_error_share.csv       WBFM->AM-DSB share of WBFM frames and of all high-SNR errors
  low_snr_predictions.csv    predicted-class distribution below -10 dB, accuracy per class
  analog_envelope_freq.csv   (with --data) envelope and inst.-frequency spread, AM-DSB vs WBFM
  wbfm_frequency_split.csv   (with --data) WBFM accuracy for frames above / below the 99th
                             percentile of AM-DSB frequency spread, per SNR and model
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402


def summary(P):
    rows = []
    for name, d in P.items():
        ok = d["pred"] == d["y"]
        per = {int(s): ok[d["snr"] == s].mean() for s in np.unique(d["snr"])}
        peak_snr = max(per, key=per.get)
        rows.append(dict(model=name, overall=ok.mean(), snr_ge_0=ok[d["snr"] >= 0].mean(),
                         peak=per[peak_snr], peak_snr=peak_snr, snr_18=per.get(18, np.nan),
                         snr_lt_m10=ok[d["snr"] < -10].mean()))
    return pd.DataFrame(rows).sort_values("snr_ge_0", ascending=False)


def per_class(P, mods, order):
    out = {}
    for m in order:
        C = evaluate.confusion(P[m], len(mods), snr_min=0)
        out[m] = np.diag(C) / C.sum(1) * 100
    return pd.DataFrame(out, index=mods).round(2)


def mcnemar(P, best, order):
    snr = P[best]["snr"]
    rows = []
    for other in [m for m in order if m != best]:
        for subset, mask in [("all SNRs", np.ones(len(snr), bool)), ("SNR >= 0 dB", snr >= 0)]:
            a = (P[best]["pred"] == P[best]["y"])[mask]
            b = (P[other]["pred"] == P[other]["y"])[mask]
            n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
            rows.append(dict(best=best, other=other, subset=subset, best_only=n01, other_only=n10,
                             acc_gap_pct=100 * (a.mean() - b.mean()),
                             p_value=binomtest(n01, n01 + n10, 0.5).pvalue))
    return pd.DataFrame(rows)


def wbfm_share(P, mods, order):
    w, am = mods.index("WBFM"), mods.index("AM-DSB")
    rows = []
    for m in order:
        d = P[m]; hi = d["snr"] >= 0
        y, p = d["y"][hi], d["pred"][hi]
        n_err = int((p != y).sum()); n_w2a = int(((y == w) & (p == am)).sum())
        rows.append(dict(model=m, wbfm_to_amdsb_pct_of_wbfm=100 * n_w2a / (y == w).sum(),
                         wbfm_to_amdsb_pct_of_all_errors=100 * n_w2a / n_err,
                         all_wbfm_errors_pct_of_all_errors=100 * ((y == w) & (p != y)).sum() / n_err))
    return pd.DataFrame(rows)


def low_snr(P, mods, order):
    rows = []
    for m in order:
        d = P[m]; lo = d["snr"] < -10
        pred_share = np.bincount(d["pred"][lo], minlength=len(mods)) / lo.sum() * 100
        acc = [(d["pred"][lo & (d["y"] == c)] == c).mean() * 100 for c in range(len(mods))]
        for c, name in enumerate(mods):
            rows.append(dict(model=m, cls=name, predicted_share_pct=pred_share[c], accuracy_pct=acc[c]))
    return pd.DataFrame(rows)


def load_raw(path):
    from data import load_rml2016
    if path.endswith(".npz"):                     # cached arrays X, Y, S, mods
        d = np.load(path)
        return d["X"], d["Y"], d["S"], list(d["mods"])
    return load_rml2016(path)


def frequency_sd(X):
    """SD of the instantaneous frequency (cycles / sample) of each I/Q frame."""
    z = X[:, 0] + 1j * X[:, 1]
    return np.diff(np.unwrap(np.angle(z), axis=1), axis=1).std(1) / (2 * np.pi)


def frequency_split(raw, P, order, test_idx):
    """WBFM accuracy for frames whose frequency spread is above / below the 99th
    percentile of the AM-DSB frames at the same SNR (threshold from all 1,000 frames)."""
    X, y, snr, mods = raw
    w, am = mods.index("WBFM"), mods.index("AM-DSB")
    for m in order:
        if not (np.array_equal(P[m]["y"], y[test_idx]) and np.array_equal(P[m]["snr"], snr[test_idx])):
            raise ValueError(f"predictions of {m} do not line up with split.npz and the raw data")
    rows = []
    for s in [s for s in np.unique(snr) if s >= 0]:
        fw = np.where((y == w) & (snr == s))[0]
        thr = np.quantile(frequency_sd(X[(y == am) & (snr == s)]), 0.99)
        above = frequency_sd(X[fw]) > thr
        high = np.zeros(len(y), bool); high[fw[above]] = True
        for m in order:
            q = (y[test_idx] == w) & (snr[test_idx] == s); h = high[test_idx]
            ok = P[m]["pred"] == w; a = (y[test_idx] == am) & (snr[test_idx] == s)
            row = dict(snr=int(s), model=m, threshold=thr, wbfm_above_pct_all_frames=100 * above.mean())
            for lab, g in (("high", q & h), ("low", q & ~h)):
                k, n = int(ok[g].sum()), int(g.sum())
                lo, hi = evaluate.wilson(k, n) if n else (np.nan, np.nan)
                row.update({f"{lab}_correct": k, f"{lab}_n": n, f"{lab}_acc_pct": 100 * k / n if n else np.nan,
                            f"{lab}_lo": 100 * lo, f"{lab}_hi": 100 * hi})
            row["amdsb_called_wbfm_pct"] = 100 * ok[a].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def analog_check(raw):
    """Envelope and instantaneous-frequency spread of AM-DSB vs WBFM frames at 18 dB."""
    from data import normalize_rms
    X, y, snr, mods = raw
    rows = []
    for name in ("AM-DSB", "WBFM"):
        Z = normalize_rms(X[(y == mods.index(name)) & (snr == 18)])
        z = Z[:, 0] + 1j * Z[:, 1]
        env = np.abs(z); env_sd = env.std(1) / env.mean(1)
        f = np.diff(np.unwrap(np.angle(z), axis=1), axis=1) / (2 * np.pi)   # cycles / sample
        rows.append(dict(cls=name, n=len(z), env_sd_median=np.median(env_sd),
                         frac_env_sd_below_0p05=(env_sd < 0.05).mean(),
                         freq_sd_median=np.median(f.std(1)),
                         freq_sd_q10=np.quantile(f.std(1), 0.1), freq_sd_q90=np.quantile(f.std(1), 0.9),
                         freq_mean_abs_median=np.median(np.abs(f.mean(1)))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="folder with preds_*.npz")
    ap.add_argument("--data", help="RML2016.10a_dict.pkl, for the analog-signal check")
    a = ap.parse_args()
    P = evaluate.load_preds(a.run)
    S = summary(P); order = list(S.model); best = order[0]
    mods = list(P[best]["mods"])
    tables = {"summary_table": S, "per_class_snr_ge0": per_class(P, mods, order),
              "mcnemar": mcnemar(P, best, order), "wbfm_error_share": wbfm_share(P, mods, order),
              "low_snr_predictions": low_snr(P, mods, order)}
    if a.data:
        raw = load_raw(a.data)
        tables["analog_envelope_freq"] = analog_check(raw)
        tables["wbfm_frequency_split"] = frequency_split(raw, P, order, np.load(os.path.join(a.run, "split.npz"))["te"])
    for k, t in tables.items():
        t.to_csv(os.path.join(a.run, f"{k}.csv"), index=(k == "per_class_snr_ge0"))
        print(f"\n== {k}\n{t.round(4).to_string()}")


if __name__ == "__main__":
    main()
