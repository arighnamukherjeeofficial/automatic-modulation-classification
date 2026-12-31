"""Tests for the stratified split and input preprocessing."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "amc"))
import data  # noqa: E402


def _labels():
    y = np.repeat(np.arange(11), 20 * 50)
    snr = np.tile(np.repeat(np.arange(-20, 20, 2), 50), 11)
    return y, snr


def test_split_is_disjoint_complete_and_stratified():
    y, snr = _labels()
    tr, va, te = data.stratified_split(y, snr)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert len(tr) + len(va) + len(te) == len(y)
    for c in range(11):
        for s in np.unique(snr):
            cell = (y == c) & (snr == s)
            assert cell[tr].sum() == 30 and cell[va].sum() == 10 and cell[te].sum() == 10


def test_split_is_reproducible():
    y, snr = _labels()
    a, b = data.stratified_split(y, snr), data.stratified_split(y, snr)
    assert all(np.array_equal(i, j) for i, j in zip(a, b))


def test_normalize_and_amp_phase():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 2, 128)).astype(np.float32) * 3
    Xn = data.normalize_rms(X)
    assert np.allclose((Xn ** 2).sum(1).mean(1), 1.0, atol=1e-5)
    X4 = data.add_amp_phase(Xn)
    assert X4.shape == (5, 4, 128)
    assert np.allclose(X4[:, 2].mean(1), 1.0, atol=1e-5)
    assert np.all(np.abs(X4[:, 3]) <= 1.0 + 1e-6)
