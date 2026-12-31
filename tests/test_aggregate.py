"""Test for the seed summary: MCLDNN label and paired-t interval."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "amc"))
import aggregate_seeds  # noqa: E402

MODS = ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK", "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"]


def test_label_and_interval(tmp_path):
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(11), 200); snr = np.repeat([0, 18], 1100)
    for seed in range(4):
        for inp, models in (("iqap", ["CNN-LSTM", "MCLDNN"]), ("iq", ["CNN-LSTM"])):
            run = tmp_path / f"{inp}_s{seed}"; run.mkdir()
            for m in models:
                pred = np.where(rng.random(len(y)) < 0.8, y, rng.integers(0, 11, len(y)))
                np.savez(run / f"preds_{m}.npz", y=y, snr=snr, pred=pred, mods=np.array(MODS))
    aggregate_seeds.main(str(tmp_path))
    R = pd.read_csv(tmp_path / "seed_runs.csv")
    assert set(R[R.model == "MCLDNN"].input) == {"iq"}
    Q = pd.read_csv(tmp_path / "seed_pairs.csv")
    row = Q[(Q.a == "CNN-LSTM (iq)") & (Q.b == "MCLDNN (iq)")].iloc[0]
    a = R[(R.model == "CNN-LSTM") & (R.input == "iq")].sort_values("seed").snr_ge_0.values
    b = R[R.model == "MCLDNN"].sort_values("seed").snr_ge_0.values
    ci = ttest_rel(a, b).confidence_interval(0.95)
    assert np.allclose([row.ci95_lo, row.ci95_hi], [ci.low, ci.high], atol=1e-3)
