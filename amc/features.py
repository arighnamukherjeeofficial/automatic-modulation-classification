"""Hand-crafted features for a classical AMC baseline: higher-order cumulants
(Swami & Sadler 2000) plus amplitude / phase / frequency statistics."""
import numpy as np


def cumulants(z):
    """Exact sample cumulants of zero-mean complex frames z (N, L).

    M_pq = E[z^(p-q) conj(z)^q].  The sixth-order expressions are the full
    moment-to-cumulant expansions for a zero-mean signal, including the
    third-order products (M30, M31) that vanish only for symmetric constellations.
    Returns a dict of complex arrays, one value per frame.
    """
    zc = z - z.mean(1, keepdims=True)
    m = lambda p, q: (zc ** (p - q) * np.conj(zc) ** q).mean(1)
    M20, M21 = m(2, 0), m(2, 1)
    M30, M31 = m(3, 0), m(3, 1)
    M40, M41, M42 = m(4, 0), m(4, 1), m(4, 2)
    M60, M61, M63 = m(6, 0), m(6, 1), m(6, 3)
    C = {"C20": M20, "C21": M21,
         "C40": M40 - 3 * M20 ** 2,
         "C41": M41 - 3 * M20 * M21,
         "C42": M42 - np.abs(M20) ** 2 - 2 * M21 ** 2,
         "C60": M60 - 15 * M20 * M40 - 10 * M30 ** 2 + 30 * M20 ** 3,
         "C61": M61 - 5 * M21 * M40 - 10 * M20 * M41 - 10 * M30 * M31 + 30 * M20 ** 2 * M21,
         "C63": (M63 - 9 * M21 * M42 - 3 * M20 * np.conj(M41) - 3 * np.conj(M20) * M41
                 - np.abs(M30) ** 2 - 9 * np.abs(M31) ** 2
                 + 18 * np.abs(M20) ** 2 * M21 + 12 * M21 ** 3)}
    return C


def _cum(z):
    """Normalised cumulant magnitudes of complex frames z (N, L); phase invariant."""
    C = cumulants(z)
    C20, C21, C40, C41, C42, C60, C61, C63 = (C[k] for k in
                                               ("C20", "C21", "C40", "C41", "C42", "C60", "C61", "C63"))
    p = np.abs(C21) + 1e-12
    return np.stack([np.abs(C20) / p,
                     np.abs(C40) / p ** 2, np.abs(C41) / p ** 2, np.abs(C42) / p ** 2,
                     np.abs(C60) / p ** 3, np.abs(C61) / p ** 3, np.abs(C63) / p ** 3], 1)


def extract(X):
    """X (N,2,L) float -> feature matrix (N, F)."""
    z = X[:, 0] + 1j * X[:, 1]
    a = np.abs(z); an = a / (a.mean(1, keepdims=True) + 1e-12)
    ph = np.unwrap(np.angle(z), axis=1)
    f = np.diff(ph, axis=1)
    k = lambda v: ((v - v.mean(1, keepdims=True)) ** 4).mean(1) / (v.var(1) ** 2 + 1e-12)
    spec = np.abs(np.fft.fft(z, axis=1)) ** 2
    spec = spec / spec.sum(1, keepdims=True)
    feats = [_cum(z),
             np.stack([an.std(1), k(an), np.abs(np.diff(an, axis=1)).mean(1),
                       f.std(1), k(f), np.abs(np.diff(f, axis=1)).mean(1),
                       -(spec * np.log(spec + 1e-12)).sum(1),           # spectral entropy
                       spec.max(1),
                       np.abs(np.fft.fft(z ** 2, axis=1)).max(1) / (np.abs(z) ** 2).sum(1),
                       np.abs(np.fft.fft(z ** 4, axis=1)).max(1) / (np.abs(z) ** 4).sum(1),
                       np.abs((z ** 2).mean(1)) / (a ** 2).mean(1),     # real-valuedness
                       ], 1)]
    return np.log1p(np.concatenate(feats, 1).astype(np.float64))
