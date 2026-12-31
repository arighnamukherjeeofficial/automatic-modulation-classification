"""Train and evaluate AMC models on RadioML 2016.10a.

Usage:
  python train.py --data RML2016.10a_dict.pkl --out runs/rml2016a            # CPU defaults
  python train.py --data RML2016.10a_dict.pkl --out runs/gpu --device cuda \
      --epochs 100 --patience 10 --input iqap \
      --models features,ResNet1d,CNN-LSTM,VT-CNN2-full,MCLDNN               # Colab / GPU

Writes, per model: <out>/preds_<model>.npz (test labels, SNR, predicted class,
softmax probabilities), <out>/history_<model>.csv, <out>/model_<model>.pt,
and <out>/summary.json.
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_rml2016, normalize_rms, add_amp_phase, stratified_split  # noqa: E402
from models import MODELS  # noqa: E402
import features  # noqa: E402


def run_features(X, y, tr, va, te):
    from sklearn.ensemble import HistGradientBoostingClassifier
    t = time.time()
    F = features.extract(X[:, :2])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         early_stopping=False, random_state=0)
    clf.fit(F[tr], y[tr])
    va_acc = (clf.predict(F[va]) == y[va]).mean()
    prob = clf.predict_proba(F[te])
    print(f"[Cumulants+GBT] val acc {va_acc:.4f}  ({time.time()-t:.0f}s)", flush=True)
    return prob, {"val_acc": float(va_acc), "train_time_s": time.time() - t,
                  "n_features": int(F.shape[1])}


def run_net(name, X, y, tr, va, te, out, epochs, device, bs=512, lr=1e-3,
            patience=4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    use_amp = str(device).startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    m = MODELS[name](in_ch=X.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                       patience=max(1, patience // 3))
    Xt = torch.from_numpy(X).to(device); yt = torch.from_numpy(y).to(device)

    def evaluate(idx):
        m.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    o = m(Xt[idx[i:i + 1024]])
                P.append(torch.softmax(o.float(), 1).cpu())
        return torch.cat(P).numpy()

    best, best_state, bad, hist, t0 = -1, None, 0, [], time.time()
    for ep in range(1, epochs + 1):
        m.train(); perm = np.random.permutation(tr); tl = 0.0
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs]).to(device)
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                loss = nn.functional.cross_entropy(m(Xt[b]), yt[b])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item() * len(b)
        pv = evaluate(va)
        vl = float(-np.log(pv[np.arange(len(va)), y[va]] + 1e-12).mean())
        acc = float((pv.argmax(1) == y[va]).mean())
        sched.step(vl)
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_loss": vl, "val_acc": acc,
                     "lr": opt.param_groups[0]["lr"], "elapsed_s": time.time() - t0})
        print(f"[{name}] ep {ep:3d} train_loss {tl/len(tr):.4f} val_loss {vl:.4f} "
              f"val_acc {acc:.4f} lr {opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.0f}s)",
              flush=True)
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop at epoch {ep}", flush=True)
                break
    m.load_state_dict(best_state)
    torch.save({k: v.cpu() for k, v in best_state.items()}, os.path.join(out, f"model_{name}.pt"))
    with open(os.path.join(out, f"history_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    return evaluate(te), {"val_acc": best, "epochs_run": len(hist),
                          "train_time_s": time.time() - t0,
                          "n_params": int(sum(p.numel() for p in m.parameters()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to RML2016.10a_dict.pkl")
    ap.add_argument("--npz", help="cached arrays (X, Y, S, mods) instead of --data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--input", choices=["iq", "iqap"], default="iq",
                    help="iq: I/Q only; iqap: I/Q plus amplitude and phase rows")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", default="features,ResNet1d,VT-CNN2,CNN-LSTM")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for weight initialisation and batch order (the split always uses 2016)")
    ap.add_argument("--subset", type=float, default=1.0,
                    help="fraction of training frames to use (for a quick test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.device == "cpu":
        torch.set_num_threads(os.cpu_count())
    print(f"device: {a.device}" + (f" ({torch.cuda.get_device_name(0)})" if a.device.startswith("cuda") else ""), flush=True)
    if a.npz:
        d = np.load(a.npz); X, y, snr, mods = d["X"], d["Y"], d["S"], list(d["mods"])
    else:
        X, y, snr, mods = load_rml2016(a.data)
    X = normalize_rms(X).astype(np.float32)
    if a.input == "iqap":
        X = add_amp_phase(X)
    tr, va, te = stratified_split(y, snr)
    if a.subset < 1:
        rng = np.random.default_rng(0)
        tr = np.sort(rng.choice(tr, int(a.subset * len(tr)), replace=False))
    print(f"input {a.input} {X.shape[1:]}  train {len(tr)}  val {len(va)}  test {len(te)}", flush=True)
    np.savez(os.path.join(a.out, "split.npz"), tr=tr, va=va, te=te)
    summ_path = os.path.join(a.out, "summary.json")
    summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    for name in a.models.split(","):
        if name == "features":
            prob, info = run_features(X, y, tr, va, te); name = "Cumulants+GBT"
        else:
            prob, info = run_net(name, X, y, tr, va, te, a.out, a.epochs, a.device,
                                 bs=a.batch, patience=a.patience, seed=a.seed)
        pred = prob.argmax(1)
        info["test_acc"] = float((pred == y[te]).mean())
        info["input"] = a.input
        info["seed"] = a.seed
        np.savez(os.path.join(a.out, f"preds_{name}.npz"), y=y[te], snr=snr[te],
                 pred=pred, prob=prob.astype(np.float32), mods=np.array(mods))
        summary[name] = info
        json.dump(summary, open(summ_path, "w"), indent=2)
        print(f"== {name}: test acc {info['test_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
