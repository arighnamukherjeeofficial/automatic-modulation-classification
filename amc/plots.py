"""Make the result figures and tables from a run folder written by train.py.

Usage:  python plots.py runs/gpu
Writes into the run folder: accuracy_vs_snr.png, confusion_<best>.png,
per_class_accuracy_<best>.png, training_curves.png, summary_table.csv,
accuracy_by_snr.csv.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate  # noqa: E402

COL = {"ResNet1d": "#1F4E9C", "CNN-LSTM": "#C1620A", "MCLDNN": "#8E3B8E",
       "VT-CNN2-full": "#3A8A3A", "VT-CNN2": "#3A8A3A", "Cumulants+GBT": "#6B6B6B"}
MK = {"ResNet1d": "o", "CNN-LSTM": "s", "MCLDNN": "P", "VT-CNN2-full": "^",
      "VT-CNN2": "^", "Cumulants+GBT": "D"}


def main(run):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight"})
    P = evaluate.load_preds(run)
    A = evaluate.acc_by_snr(P); A.to_csv(f"{run}/accuracy_by_snr.csv", index=False)
    S = evaluate.summary_table(P); S.to_csv(f"{run}/summary_table.csv", index=False)
    print(S.round(4).to_string(index=False))
    best = S.iloc[0]["model"]; mods = list(P[best]["mods"])
    order = list(S.model)

    # accuracy vs SNR, 95 % Wilson bands
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for m in order:
        a = A[A.model == m].sort_values("snr")
        c = COL.get(m, None)
        ax.fill_between(a.snr, a.lo, a.hi, color=c, alpha=0.18, lw=0)
        ax.plot(a.snr, a.acc, color=c, marker=MK.get(m, "o"), ms=4,
                lw=1.7 if m == best else 1.1, label=m)
    ax.axhline(1 / 11, color="#9A9A9A", ls="--", lw=0.8)
    ax.text(18.5, 1 / 11 - 0.015, "chance (1/11)", fontsize=9, color="#6B6B6B", va="top", ha="right")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Test accuracy"); ax.set_ylim(0, 1)
    ax.set_xticks(range(-20, 19, 4)); ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    peak = A[A.model == best].acc.max()
    ax.set_title(f"Accuracy vs SNR; {best} peaks at {peak:.1%}", loc="left")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(f"{run}/accuracy_vs_snr.png"); plt.close(fig)

    # confusion matrices for the best model
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    for ax, (lo, hi, t) in zip(axs, [(0, None, "SNR 0 to 18 dB"), (-10, -2, "SNR -10 to -2 dB")]):
        C = evaluate.confusion(P[best], len(mods), snr_min=lo, snr_max=hi)
        R = C / C.sum(1, keepdims=True) * 100
        im = ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(mods)):
            for j in range(len(mods)):
                if round(R[i, j]) >= 1:
                    ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if R[i, j] > 55 else "#222222")
        ax.set_xticks(range(len(mods)), mods, rotation=60, ha="right")
        ax.set_yticks(range(len(mods)), mods)
        ax.set_xlabel("Predicted modulation"); ax.set_title(f"{best}, {t}", loc="left")
    axs[0].set_ylabel("True modulation")
    fig.colorbar(im, ax=axs, shrink=0.8, label="% of true-class frames")
    fig.savefig(f"{run}/confusion_{best}.png"); plt.close(fig)

    # per-class accuracy heatmap
    PC = evaluate.acc_by_class_snr(P[best], mods)
    PC.to_csv(f"{run}/per_class_accuracy_{best}.csv", index=False)
    M = PC.pivot(index="mod", columns="snr", values="acc").loc[mods]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(mods)), mods); ax.set_xticks(range(0, 20, 2), M.columns[::2])
    ax.set_xlabel("SNR (dB)"); ax.set_title(f"{best}: per-modulation test accuracy", loc="left")
    fig.colorbar(im, ax=ax, label="Test accuracy")
    fig.savefig(f"{run}/per_class_accuracy_{best}.png"); plt.close(fig)

    # training curves
    nets = [m for m in order if os.path.exists(f"{run}/history_{m}.csv")]
    if nets:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        for m in nets:
            h = pd.read_csv(f"{run}/history_{m}.csv")
            axs[0].plot(h.epoch, h.val_acc, color=COL.get(m), label=m)
            axs[1].plot(h.epoch, h.val_loss, color=COL.get(m))
            axs[1].plot(h.epoch, h.train_loss, color=COL.get(m), ls=":", lw=1)
        axs[0].set_ylabel("Validation accuracy"); axs[1].set_ylabel("Loss (solid val, dotted train)")
        for ax in axs: ax.set_xlabel("Epoch")
        fig.legend(loc="outside lower center", ncols=len(nets), frameon=False)
        fig.savefig(f"{run}/training_curves.png"); plt.close(fig)
    print("figures written to", run)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/gpu")
