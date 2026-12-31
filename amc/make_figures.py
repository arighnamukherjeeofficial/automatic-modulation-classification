"""Regenerate every figure in figures from saved results (and the raw data for Fig. 1).

Usage:
  python amc/make_figures.py --run results --out figures [--data RML2016.10a_dict.pkl]

Figures (column width 3.5 in, page width 7.16 in, Times-style serif font):
  fig_examples.png   example I/Q frames at 18 dB          (needs --data)
  fig_arch.png       MCLDNN block diagram
  fig_acc_snr.png    accuracy vs SNR, 95 % Wilson bands
  fig_confusion.png  MCLDNN confusion matrices, high and mid SNR
  fig_perclass.png   MCLDNN per-class accuracy vs SNR
  fig_training.png   validation accuracy and losses per epoch
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402

COL = {"MCLDNN": "#8E3B8E", "CNN-LSTM": "#C1620A", "ResNet1d": "#1F4E9C", "Cumulants+GBT": "#6B6B6B"}
MK = {"MCLDNN": "P", "CNN-LSTM": "s", "ResNet1d": "o", "Cumulants+GBT": "D"}
LBL = {"MCLDNN": "MCLDNN", "CNN-LSTM": "CNN-LSTM", "ResNet1d": "ResNet1d", "Cumulants+GBT": "Cumulants + GBT"}


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def boxed(ax):
    for s in ax.spines.values():
        s.set_visible(True)


def fig_examples(pkl, out):
    from data import load_rml2016, normalize_rms
    if pkl.endswith(".npz"):
        d = np.load(pkl); X, Y, S, mods = d["X"], d["Y"], d["S"], list(d["mods"])
    else:
        X, Y, S, mods = load_rml2016(pkl)
    show = ["BPSK", "QPSK", "QAM16", "GFSK", "AM-DSB", "WBFM"]
    fig, axs = plt.subplots(3, 2, figsize=(3.5, 3.0), layout="constrained", sharex=True, sharey=True)
    for ax, m in zip(axs.ravel(), show):
        idx = np.where((Y == mods.index(m)) & (S == 18))[0]
        Xm = normalize_rms(X[idx])
        f = Xm[np.argsort(np.abs(Xm).max((1, 2)))[len(idx) // 2]]   # median-peak frame
        ax.plot(f[0], color="#1F4E9C", lw=0.7); ax.plot(f[1], color="#C1620A", lw=0.7, ls="--")
        ax.set_title(m, fontsize=8, pad=2); ax.set_ylim(-2.6, 2.6); ax.set_xlim(0, 127)
        ax.set_xticks([0, 64, 127]); ax.set_yticks([-2, 0, 2])
    for ax in axs[-1]: ax.set_xlabel("Sample index")
    for ax in axs[:, 0]: ax.set_ylabel("Amplitude")
    fig.legend([Line2D([], [], color="#1F4E9C", lw=0.9), Line2D([], [], color="#C1620A", lw=0.9, ls="--")],
               ["In-phase (I)", "Quadrature (Q)"], loc="outside lower center", ncols=2)
    fig.savefig(f"{out}/fig_examples.png"); plt.close(fig)


def fig_arch(out):
    fig, ax = plt.subplots(figsize=(3.5, 3.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 12.4); ax.axis("off")

    def box(x, y, w, h, t, fc="#EEF2FA", ec="#1F4E9C"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x, y, t, ha="center", va="center", fontsize=7)

    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=7))
    box(5, 11.8, 5.2, 0.7, "Input frame: I, Q rows (2 × 128)", fc="#F2F2F2", ec="#6B6B6B")
    box(1.7, 10.2, 3.2, 0.9, "Conv2D 50, (2×8)\nI and Q jointly")
    box(5.25, 10.2, 2.7, 0.9, "Conv1D 50, 8\nI only")
    box(8.35, 10.2, 2.7, 0.9, "Conv1D 50, 8\nQ only")
    arr(3.2, 11.45, 1.7, 10.65); arr(5, 11.45, 5.25, 10.65); arr(6.8, 11.45, 8.35, 10.65)
    box(6.75, 8.75, 5.9, 0.7, "Stack I, Q branches (50 × 2 × 128)")
    arr(5.25, 9.75, 5.9, 9.1); arr(8.35, 9.75, 7.7, 9.1)
    box(6.75, 7.55, 4.6, 0.7, "Conv2D 50, (1×8)"); arr(6.75, 8.4, 6.75, 7.9)
    box(5, 6.25, 7.0, 0.7, "Concatenate channels (100 × 2 × 128)")
    arr(1.7, 9.75, 2.9, 6.6); arr(6.75, 7.2, 6.0, 6.6)
    box(5, 5.05, 7.0, 0.7, "Conv2D 100, (2×5) → 100 × 124"); arr(5, 5.9, 5, 5.4)
    box(5, 3.85, 7.0, 0.7, "LSTM 128 → LSTM 128 (last time step)", fc="#F6EEF6", ec="#8E3B8E"); arr(5, 4.7, 5, 4.2)
    box(5, 2.65, 8.6, 0.7, "FC 128, SELU → FC 128, SELU (dropout 0.5)"); arr(5, 3.5, 5, 3.0)
    box(5, 1.45, 5.2, 0.7, "FC 11 → softmax (11 classes)", fc="#F2F2F2", ec="#6B6B6B"); arr(5, 2.3, 5, 1.8)
    ax.text(0.2, 0.45, "All convolutions use ReLU; all but the last pad in time.", fontsize=7, color="#444444")
    fig.savefig(f"{out}/fig_arch.png"); plt.close(fig)


def fig_acc_snr(P, out):
    A = evaluate.acc_by_snr(P)
    fig, ax = plt.subplots(figsize=(3.5, 2.55), layout="constrained")
    for m in ["MCLDNN", "CNN-LSTM", "ResNet1d", "Cumulants+GBT"]:
        a = A[A.model == m].sort_values("snr")
        ax.fill_between(a.snr, a.lo, a.hi, color=COL[m], alpha=0.2, lw=0)
        ax.plot(a.snr, a.acc, color=COL[m], marker=MK[m], ms=3, lw=1.3 if m == "MCLDNN" else 0.9, label=LBL[m])
    ax.axhline(1 / 11, color="#9A9A9A", ls=":", lw=0.8)
    ax.text(18.5, 1 / 11 + 0.02, "chance", fontsize=7, color="#6B6B6B", ha="right", va="bottom")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Classification accuracy"); ax.set_ylim(0, 1); ax.set_xlim(-21, 19)
    ax.set_xticks(range(-20, 19, 4)); ax.grid(color="#E5E5E5", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), handlelength=1.8)
    fig.savefig(f"{out}/fig_acc_snr.png"); plt.close(fig)


def fig_confusion(P, out, model="MCLDNN"):
    mods = list(P[model]["mods"])
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.35), layout="constrained")
    for ax, (lo, hi, t, L) in zip(axs, [(0, None, "SNR 0 to 18 dB", "a"), (-10, -2, "SNR −10 to −2 dB", "b")]):
        Cm = evaluate.confusion(P[model], len(mods), snr_min=lo, snr_max=hi)
        R = Cm / Cm.sum(1, keepdims=True) * 100
        im = ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(mods)):
            for j in range(len(mods)):
                if round(R[i, j]) >= 1:
                    ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if R[i, j] > 55 else "#222222")
        ax.set_xticks(range(len(mods)), mods, rotation=60, ha="right"); ax.set_yticks(range(len(mods)), mods)
        ax.set_xlabel("Predicted class"); ax.set_title(f"({L}) {t}"); boxed(ax)
    axs[0].set_ylabel("True class")
    fig.colorbar(im, ax=axs, shrink=0.85, label="% of true-class frames")
    fig.savefig(f"{out}/fig_confusion.png"); plt.close(fig)


def fig_perclass(P, out, model="MCLDNN"):
    mods = list(P[model]["mods"])
    PC = evaluate.acc_by_class_snr(P[model], mods)
    M = PC.pivot(index="mod", columns="snr", values="acc").loc[mods]
    fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
    im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(mods)), mods); ax.set_xticks(range(0, 20, 2), M.columns[::2])
    ax.set_xlabel("SNR (dB)"); boxed(ax)
    fig.colorbar(im, ax=ax, label="Accuracy", pad=0.02)
    fig.savefig(f"{out}/fig_perclass.png"); plt.close(fig)


def fig_training(run, out):
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.4), layout="constrained", sharex=True)
    for m in ["MCLDNN", "CNN-LSTM", "ResNet1d"]:
        f = os.path.join(run, f"history_{m}.csv")
        if not os.path.exists(f):
            continue
        h = pd.read_csv(f)
        axs[0].plot(h.epoch, h.val_acc, color=COL[m], lw=1.1, label=LBL[m])
        axs[1].plot(h.epoch, h.val_loss, color=COL[m], lw=1.1)
        axs[1].plot(h.epoch, h.train_loss, color=COL[m], lw=0.8, ls=":")
    axs[0].set_ylabel("Val. accuracy"); axs[1].set_ylabel("Loss"); axs[1].set_xlabel("Epoch")
    for ax in axs: ax.grid(color="#E5E5E5", lw=0.5); ax.set_axisbelow(True)
    axs[0].legend(loc="lower right")
    axs[1].legend([Line2D([], [], color="k", lw=1.1), Line2D([], [], color="k", lw=0.8, ls=":")],
                  ["validation", "training"], loc="upper right")
    fig.savefig(f"{out}/fig_training.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results"); ap.add_argument("--out", default="figures")
    ap.add_argument("--data", help="RML2016.10a_dict.pkl (only for fig_examples)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); style()
    P = evaluate.load_preds(a.run)
    fig_arch(a.out); fig_acc_snr(P, a.out); fig_confusion(P, a.out); fig_perclass(P, a.out)
    fig_training(a.run, a.out)
    if a.data:
        fig_examples(a.data, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
