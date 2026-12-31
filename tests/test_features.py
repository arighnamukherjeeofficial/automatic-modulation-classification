"""Tests for the cumulant features: exactness and carrier-phase invariance."""
import os
import sys
from math import factorial

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "amc"))
import features  # noqa: E402


def _set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def _joint_cumulant(z, conj_flags):
    """Sample joint cumulant of (z or conj z) by the moment-cumulant partition formula."""
    v = [np.conj(z) if c else z for c in conj_flags]
    total = 0
    for part in _set_partitions(list(range(len(v)))):
        k = len(part)
        term = (-1) ** (k - 1) * factorial(k - 1)
        for block in part:
            term *= np.mean(np.prod([v[i] for i in block], axis=0))
        total += term
    return total


ORDERS = {"C40": [0, 0, 0, 0], "C41": [0, 0, 0, 1], "C42": [0, 0, 1, 1],
          "C60": [0] * 6, "C61": [0] * 5 + [1], "C63": [0, 0, 0, 1, 1, 1]}


def _signals(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "bpsk": rng.choice([-1.0, 1.0], n).astype(complex),
        "qpsk": (rng.choice([-1, 1], n) + 1j * rng.choice([-1, 1], n)) / np.sqrt(2),
        "pam4": rng.choice([-3.0, -1.0, 1.0, 3.0], n).astype(complex),
        "asymmetric": rng.exponential(size=n) + 0.3j * rng.normal(size=n),
    }


def test_cumulants_match_partition_formula():
    for name, z in _signals().items():
        C = features.cumulants(z[None, :])
        zc = z - z.mean()
        for key, flags in ORDERS.items():
            exact = _joint_cumulant(zc, flags)
            got = C[key][0]
            assert np.isclose(got, exact, rtol=1e-9, atol=1e-9), (name, key, got, exact)


def test_cumulant_features_are_phase_invariant():
    rng = np.random.default_rng(1)
    for name, z in _signals().items():
        base = features._cum(z[None, :])[0]
        for theta in rng.uniform(0, 2 * np.pi, 5):
            rot = features._cum((z * np.exp(1j * theta))[None, :])[0]
            assert np.allclose(base, rot, rtol=1e-9, atol=1e-9), (name, theta, base, rot)


def test_known_bpsk_values():
    z = np.tile([1.0, -1.0], 2000).astype(complex)
    C = features.cumulants(z[None, :])
    c21 = C["C21"][0].real
    assert np.isclose(abs(C["C40"][0]) / c21 ** 2, 2.0)
    assert np.isclose(abs(C["C63"][0]) / c21 ** 3, 16.0)


def test_extract_shape_and_finite():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(8, 2, 128)).astype(np.float32)
    F = features.extract(X)
    assert F.shape == (8, 18) and np.isfinite(F).all()
