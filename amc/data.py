"""Loading and splitting RadioML 2016.10a (and 2018.01A) for AMC."""
import pickle
import numpy as np


def load_rml2016(pkl_path):
    """Read RML2016.10a_dict.pkl -> X (N,2,128) float32, y (N,), snr (N,), mods list.
    NOTE: the file is a Python pickle; only load copies you trust."""
    with open(pkl_path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    mods = sorted({k[0] for k in d})
    X, y, s = [], [], []
    for (m, snr), a in d.items():
        X.append(a)
        y += [mods.index(m)] * len(a)
        s += [snr] * len(a)
    return (np.concatenate(X).astype(np.float32), np.array(y, np.int64),
            np.array(s, np.int64), mods)


def load_rml2018(h5_path, max_per_class_snr=None, seed=0):
    """Read GOLD_XYZ_OSC.0001_1024.hdf5 (2018.01A): X (N,1024,2) -> (N,2,1024)."""
    import h5py
    with h5py.File(h5_path, "r") as f:
        X = f["X"][:]; Y = f["Y"][:].argmax(1); Z = f["Z"][:].ravel()
    if max_per_class_snr:
        rng = np.random.default_rng(seed); keep = []
        for c in np.unique(Y):
            for s in np.unique(Z):
                idx = np.where((Y == c) & (Z == s))[0]
                keep.append(rng.choice(idx, min(len(idx), max_per_class_snr), replace=False))
        keep = np.sort(np.concatenate(keep)); X, Y, Z = X[keep], Y[keep], Z[keep]
    return X.transpose(0, 2, 1).astype(np.float32), Y.astype(np.int64), Z.astype(np.int64)


def normalize_rms(X):
    """Scale every frame to unit average power (removes the dataset's arbitrary gain)."""
    p = np.sqrt((X ** 2).sum(1).mean(1, keepdims=True))[:, None, :]
    return X / np.maximum(p, 1e-12)


def add_amp_phase(X):
    """Append amplitude and phase rows to unit-power I/Q frames: (N,2,L) -> (N,4,L).
    Amplitude is scaled to unit mean; phase is divided by pi (range -1..1)."""
    amp = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    amp = amp / np.maximum(amp.mean(1, keepdims=True), 1e-12)
    ph = np.arctan2(X[:, 1], X[:, 0]) / np.pi
    return np.concatenate([X, amp[:, None], ph[:, None]], 1).astype(np.float32)


def stratified_split(y, snr, frac=(0.6, 0.2, 0.2), seed=2016):
    """Split indices so every (modulation, SNR) cell keeps the same proportions."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        for s in np.unique(snr):
            idx = rng.permutation(np.where((y == c) & (snr == s))[0])
            a = int(frac[0] * len(idx)); b = a + int(frac[1] * len(idx))
            tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    return tuple(np.sort(np.concatenate(z)) for z in (tr, va, te))
