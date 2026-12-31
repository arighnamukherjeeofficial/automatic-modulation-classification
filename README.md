# Automatic Modulation Classification on RadioML 2016.10a

Deep-learning classification of **11 radio modulation types** from raw **128-sample I/Q frames**, across SNRs from **−20 dB to +18 dB**, on the RadioML 2016.10a benchmark.

The modulations are BPSK, QPSK, 8PSK, QAM16, QAM64, CPFSK, GFSK, PAM4, AM-DSB, AM-SSB and WBFM.

| | |
|---|---|
| **Best model** | MCLDNN (multi-channel CNN + LSTM) |
| **Peak accuracy** | **92.0 %** at 12 dB SNR |
| **Accuracy at SNR ≥ 0 dB** | **90.7 %** |
| **Test set** | 44,000 held-out frames (2,200 per SNR) |
| **Hardware** | Google Colab, NVIDIA Tesla T4 GPU |

---

## Contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Preprocessing](#3-preprocessing)
4. [Models](#4-models)
5. [Training](#5-training)
6. [Results](#6-results)
7. [Comparison with published work](#7-comparison-with-published-work)
8. [Discussion](#8-discussion)
9. [Repository layout](#9-repository-layout)
10. [How to run](#10-how-to-run)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [References](#12-references)
13. [License](#13-license)

---

## 1. Overview

Automatic modulation classification (AMC) recognizes how a radio signal is modulated using only its received samples. It is a core function of spectrum monitoring, interference detection and cognitive radio.

This project compares four classifiers under one protocol: the same split, optimizer, early-stopping rule and test set. The inputs differ in one respect. ResNet1d and CNN-LSTM receive I/Q plus amplitude and phase, while MCLDNN uses I/Q only (see [Preprocessing](#3-preprocessing)).

| Model | Type | Idea |
|---|---|---|
| **Cumulants + GBT** | Classical baseline | 18 hand-crafted features (higher-order cumulants, amplitude/phase/frequency statistics) → gradient-boosted trees |
| **ResNet1d** | CNN | 1-D residual convolutional network |
| **CNN-LSTM** | CNN + RNN | Convolutional front end followed by a 2-layer LSTM |
| **MCLDNN** | Multi-channel CNN + RNN | Three parallel convolution branches (joint I/Q, I only, Q only) fused into a 2-layer LSTM |

Results are reported with **95 % confidence intervals** for each SNR, and differences between the trained models are checked with **exact McNemar tests**. Each model was trained once (seed 0), so differences between architectures are not established; see [Limitations](#11-limitations-and-future-work).

---

## 2. Dataset

**RadioML 2016.10a** (O'Shea & West, 2016) consists of synthetic radio frames generated with GNU Radio. The frames include realistic impairments: multipath fading, carrier frequency offset, sample-rate offset and additive noise.

| Parameter | Value |
|---|---|
| Modulations | 11 (8 digital, 3 analog) |
| SNR range | −20 dB to +18 dB, 2 dB steps (20 levels) |
| Frame length | 128 complex samples (I/Q) |
| Frames per modulation and SNR | 1,000 |
| Total frames | 220,000 |
| Train / validation / test | 132,000 / 44,000 / 44,000 (60 / 20 / 20) |
| Test frames per SNR | 2,200 (200 per modulation) |

**Example frames at 18 dB SNR** (after unit-power normalization; solid line = in-phase, dashed line = quadrature):

![Example I/Q frames](figures/fig_examples.png)

The analog signals AM-DSB and WBFM look almost flat over a 128-sample window. At 18 dB, all 1,000 frames of each class have a nearly constant envelope (normalized-envelope standard deviation < 0.05). This becomes important in the error analysis below.

---

## 3. Preprocessing

**1. Unit-power normalization.** Each frame $r[n] = I[n] + jQ[n]$ is scaled so its average power is 1. This removes the dataset's arbitrary gain.

**2. Amplitude and phase channels.** Two rows are appended to I and Q:
- the instantaneous amplitude $A[n] = |r[n]|$, scaled to unit mean;
- the instantaneous phase $\phi[n] = \mathrm{atan2}(Q[n], I[n]) / \pi$, which lies in [−1, 1].

ResNet1d and CNN-LSTM therefore receive a **4 × 128** array `[I; Q; A; φ]`. MCLDNN is passed the same array but uses only the I and Q rows, following its original design, so **its input differs from that of the other two networks**. The cumulant baseline is computed from the normalized complex frame.

**3. Stratified split.** The split is 60 / 20 / 20, stratified by modulation and SNR (seed 2016). Every one of the 220 modulation–SNR cells contributes 600 / 200 / 200 frames. The test set was never used for training or model selection. The baseline was scored on it a second time after the cumulant correction, and the error analysis also uses test-set predictions.

---

## 4. Models

### MCLDNN architecture (best model)

![MCLDNN architecture](figures/fig_arch.png)

The frame passes through three parallel convolution branches:
- a 2-D convolution over the joint 2 × 128 I/Q array;
- a 1-D convolution over I;
- a 1-D convolution over Q.

The I and Q branches are stacked, convolved again and concatenated with the joint branch. A final 2 × 5 convolution produces a 124-step sequence of 100 features. Two LSTM layers of 128 units each and two fully connected SELU layers then lead to an 11-way softmax.

### All models

| Model | Layers | Trainable parameters |
|---|---|---|
| Cumulants + GBT | 7 cumulant magnitudes + 11 signal statistics, log-transformed → histogram gradient boosting (300 iterations) | 18 features |
| ResNet1d | 4 stacks of [1×1 conv → 2 residual blocks (kernel 5, 32 ch, BatchNorm, ReLU) → max-pool ×2] → FC 128 (SELU) → 11 | 121,099 |
| CNN-LSTM | Conv 64 (k=7) → Conv 64 (k=5) → max-pool ×2 → LSTM 64 ×2 → FC 11 | 89,931 |
| MCLDNN | 3-branch conv (50 ch, k=8) → Conv2D 100 (2×5) → LSTM 128 ×2 → FC 128 ×2 (SELU, dropout 0.5) → 11 | 406,199 |

The cumulant baseline uses $|C_{20}|, |C_{40}|, |C_{41}|, |C_{42}|, |C_{60}|, |C_{61}|, |C_{63}|$, each normalized by a power of $|C_{21}|$. With sample moments $M_{pq} = \mathrm{E}[r^{p-q}(r^*)^q]$ of the zero-mean frame, the cumulants are the full moment-to-cumulant expansions, for example:
- $C_{42} = M_{42} - |M_{20}|^2 - 2M_{21}^2$
- $C_{63} = M_{63} - 9M_{21}M_{42} - 3M_{20}M_{41}^* - 3M_{20}^*M_{41} - |M_{30}|^2 - 9|M_{31}|^2 + 18|M_{20}|^2M_{21} + 12M_{21}^3$

The cumulant features do not change with carrier phase. The tests in `tests/test_features.py` check every cumulant against a direct partition-based computation and confirm phase invariance.

---

## 5. Training

| Setting | Value |
|---|---|
| Framework | PyTorch, mixed precision (fp16) with cuDNN autotuning |
| GPU | NVIDIA Tesla T4 (Google Colab) |
| Loss | Cross-entropy |
| Optimizer | Adam, initial learning rate 10⁻³ |
| Learning-rate schedule | Halved when validation loss has not improved for 4 consecutive epochs (`ReduceLROnPlateau`, patience 3) |
| Batch size | 512 |
| Max epochs | 100 |
| Early stopping | After 10 epochs without a gain in validation accuracy; best epoch kept |
| Seed | 0 (one run per model) |

| Model | Best epoch / epochs run | Training time |
|---|---|---|
| Cumulants + GBT | – | 43 s (CPU) |
| ResNet1d | 29 / 39 | 206 s |
| CNN-LSTM | 59 / 69 | 165 s |
| MCLDNN | 34 / 44 | 355 s |

**Training curves** (top: validation accuracy; bottom: solid = validation loss, dotted = training loss):

![Training curves](figures/fig_training.png)

ResNet1d starts to overfit from about epoch 10: its validation loss rises while its training loss keeps falling. Early stopping keeps the best epoch for every model.

---

## 6. Results

### 6.1 Overall accuracy

| Model | All SNRs | SNR ≥ 0 dB | Peak (SNR) | 18 dB | SNR < −10 dB |
|---|---|---|---|---|---|
| **MCLDNN** | **61.42 %** | **90.68 %** | **92.00 % (12 dB)** | **90.68 %** | 11.82 % |
| CNN-LSTM | 60.92 % | 89.96 % | 91.73 % (12 dB) | 89.95 % | 11.83 % |
| ResNet1d | 58.01 % | 85.24 % | 86.09 % (14 dB) | 85.23 % | 11.68 % |
| Cumulants + GBT | 52.96 % | 82.16 % | 85.05 % (10 dB) | 83.59 % | 9.62 % |

Chance level is 9.1 % (1 in 11). The "All SNRs" column averages in the very noisy frames: below −10 dB every classifier is close to chance, and below 0 dB accuracy is well under its high-SNR level. For that reason, peak accuracy and accuracy at SNR ≥ 0 dB are the standard headline figures for this dataset.

### 6.2 Accuracy vs SNR

![Accuracy vs SNR](figures/fig_acc_snr.png)

*Shaded bands: 95 % Wilson confidence intervals (n = 2,200 per point). Dotted line: chance.*

- All models are at chance below −14 dB.
- Accuracy rises steeply between −10 and 0 dB. The three deep networks reach 50 % at −6 dB and 80 % at 0 dB. The cumulant baseline reaches the same levels only at −2 dB and +4 dB.
- From +2 to +18 dB, accuracy levels off, averaging 91.0 % for MCLDNN, 90.3 % for CNN-LSTM, 85.5 % for ResNet1d and 83.4 % for the baseline.

### 6.3 Confusion matrices (MCLDNN)

![Confusion matrices](figures/fig_confusion.png)

*(a) SNR 0 to 18 dB, 2,000 frames per row. (b) SNR −10 to −2 dB, 1,000 frames per row. Each cell gives the percentage of the true class's frames assigned to each prediction.*

- **At high SNR**, 10 of the 11 classes are recognized with at least 89 % accuracy, and 6 with at least 96 %.
- **QAM16 vs QAM64** is mostly resolved: 7.1 % of QAM16 frames are labelled QAM64, and 9.7 % of QAM64 frames are labelled QAM16.
- **The dominant error is WBFM**: 57.9 % of WBFM frames are labelled AM-DSB.
- **At mid SNR**, AM-SSB becomes a default class for uncertain frames. It absorbs 19–30 % of 8PSK, BPSK, CPFSK, GFSK and QPSK frames.
- **Below −10 dB**, every model assigns 77–79 % of all frames to AM-SSB, and per-class accuracy for the other ten classes is only 0.4–13.6 %. The "near chance" overall figure hides this collapse.

### 6.4 Per-class accuracy

![Per-class accuracy vs SNR](figures/fig_perclass.png)

*MCLDNN accuracy per modulation and SNR (200 test frames per cell).*

**Per-class accuracy at SNR ≥ 0 dB** (2,000 frames per class):

| Class | MCLDNN | CNN-LSTM | ResNet1d | Cumulants + GBT |
|---|---|---|---|---|
| 8PSK | 96.3 | 95.2 | 95.9 | 86.4 |
| AM-DSB | 93.9 | 97.8 | 94.7 | 89.7 |
| AM-SSB | 89.1 | 88.6 | 87.6 | 85.0 |
| BPSK | 98.4 | 98.4 | 98.2 | 96.8 |
| CPFSK | 100.0 | 100.0 | 100.0 | 97.8 |
| GFSK | 99.4 | 99.5 | 99.6 | 96.2 |
| PAM4 | 98.8 | 98.9 | 98.8 | 97.4 |
| **QAM16** | **91.7** | 87.8 | 58.1 | 51.9 |
| **QAM64** | **89.4** | 83.6 | 61.9 | 66.6 |
| QPSK | 98.8 | 98.2 | 98.2 | 90.4 |
| WBFM | 41.6 | 41.6 | 44.6 | 45.6 |

The models differ most on the two QAM classes, which our two recurrent models (MCLDNN, CNN-LSTM) recognize far better than our ResNet1d. WBFM stays below 46 % for every model.

### 6.5 Statistical significance

Every model is scored on the **same** 44,000 test frames, so the comparisons below use the exact McNemar test. In the table, *b* is the number of frames only MCLDNN got right, and *c* the number only the other model got right.

| MCLDNN vs | Subset | b | c | p-value |
|---|---|---|---|---|
| CNN-LSTM | all SNRs | 2,176 | 1,957 | 6.9 × 10⁻⁴ |
| CNN-LSTM | SNR ≥ 0 dB | 652 | 495 | 4.0 × 10⁻⁶ |
| ResNet1d | all SNRs | 3,530 | 2,031 | 7.6 × 10⁻⁹¹ |
| ResNet1d | SNR ≥ 0 dB | 1,734 | 538 | 8.0 × 10⁻¹⁴⁶ |
| Cumulants + GBT | all SNRs | 5,622 | 1,898 | 6.7 × 10⁻⁴²¹ |
| Cumulants + GBT | SNR ≥ 0 dB | 2,530 | 656 | 1.4 × 10⁻²⁵⁷ |

On this test set, the trained MCLDNN is significantly more accurate than each of the other trained models. Its lead over CNN-LSTM is small: 0.71 percentage points at SNR ≥ 0 dB, or 157 of 22,000 frames.

McNemar compares two *trained networks* on fixed test data. It does not account for variation between training runs, so with one seed per model the MCLDNN vs CNN-LSTM difference may be training luck rather than architecture.

---

## 7. Comparison with published work

| Source | Model | Classes | Peak accuracy |
|---|---|---|---|
| Zhang et al., 2022 (benchmark) | MCLDNN | 11 | 92.05 % (10 dB) |
| Huang et al., 2020 | ResNet | 11 | ≈ 92 % (18 dB)† |
| Huang et al., 2020 | LSTM | 11 | ≈ 92 % (18 dB)† |
| Tekbıyık et al., 2020 | LSTM | 10* | 92.3 % |
| Tekbıyık et al., 2020 | CNN | 10* | 90.7 % |
| Tekbıyık et al., 2020 | CLDNN | 10* | 88.5 % |
| **This work** | **MCLDNN** | 11 | **92.00 %** |
| **This work** | CNN-LSTM | 11 | 91.73 % |
| **This work** | ResNet1d | 11 | 86.09 % |

\* AM-SSB excluded, so these figures are not directly comparable with 11-class results.

† Trained and tested on 0 to 18 dB frames only (110,000 frames), an easier setting than the −20 to +18 dB used here.

The published studies use different splits, training budgets and input formats, so this comparison is indicative only. This project's MCLDNN is in line with the 92.05 % that the Zhang et al. benchmark reports for the same model. It does not exceed the published values listed here.

---

## 8. Discussion

- **QAM16 / QAM64.** These two constellations share points, and a 128-sample frame holds only a few symbols. Our ResNet1d and the cumulant baseline confuse them heavily (52–67 % accuracy), while our two recurrent models reach 84–92 %. This does **not** show that recurrence is required: our ResNet1d is small and overfits from about epoch 10, and no stronger CNN was tested. Huang et al. report a ResNet at about 92 %, but it was trained only on 0 to 18 dB frames, so it is weak evidence on this point.
- **WBFM / AM-DSB.** At SNR ≥ 0 dB, 50.8–57.9 % of WBFM frames are labelled AM-DSB, depending on the model. This one confusion is 56 % and 52 % of all high-SNR errors for MCLDNN and CNN-LSTM, but only 34 % and 26 % for ResNet1d and the baseline, whose QAM errors are larger.
  - **Envelope:** at 18 dB, every AM-DSB and WBFM frame has a nearly constant envelope (all 1,000 frames of each class). That alone proves nothing, because FM carries its information in phase.
  - **Frequency:** at 18 dB, 35.4 % of WBFM frames vary in instantaneous frequency more than 99 % of AM-DSB frames.
  - **Errors, frame by frame:** splitting the 200 WBFM test frames at that threshold, MCLDNN gets **64 of 65** high-variation frames right (98.5 %) but only **8 of 135** low-variation frames (5.9 %). CNN-LSTM and ResNet1d show the same pattern.
  - **Interpretation:** at 18 dB, the networks' WBFM errors fall on frames with little observable frequency modulation. These frames are not strictly inseparable: the baseline recovers 40 of the 135, but also labels 10 % of AM-DSB frames as WBFM (MCLDNN: 1.5 %).
  - **Scope:** the split is informative only at the highest SNRs. Below 10 dB, noise dominates the measure and at most 2 % of WBFM frames exceed the threshold.
  - **Cost:** WBFM errors cost MCLDNN about 5.3 percentage points at SNR ≥ 0 dB.

  The numbers are in `results/wbfm_error_share.csv`, `results/analog_envelope_freq.csv` and `results/wbfm_frequency_split.csv`.
- **AM-SSB at low SNR.** AM-SSB looks most like noise, so the models predict it when they are unsure. As a result, its apparent accuracy at very low SNR is not genuine recognition.

---

## 9. Repository layout

```
automatic-modulation-classification/
├── amc/
│   ├── data.py         load RadioML 2016.10a (.pkl) and 2018.01A (.hdf5), normalization,
│   │                   amplitude/phase channels, stratified split
│   ├── features.py     cumulant and signal-statistic features (baseline)
│   ├── models.py       VT-CNN2, ResNet1d, CNN-LSTM, MCLDNN (PyTorch)
│   ├── train.py        training and evaluation (GPU, mixed precision, early stopping)
│   ├── evaluate.py     accuracy per SNR, Wilson intervals, confusion matrices
│   ├── analysis.py     every results table: summary, per-class, McNemar, WBFM error
│   │                   share, low-SNR predictions, envelope / frequency check
│   ├── make_figures.py  regenerates all six figures in figures/
│   ├── aggregate_seeds.py  mean / spread over repeated runs
│   └── plots.py        quick figures and tables from a run folder
├── notebooks/
│   ├── AMC_RadioML_Colab.ipynb   end-to-end run on a free Colab GPU
│   └── AMC_seeds_ablation.ipynb  5 seeds × (I/Q vs I/Q + amplitude + phase)
├── figures/            all figures used in this README
├── tests/              cumulants, phase invariance, split, preprocessing, seed summary
├── results/
│   ├── summary.json, summary_table.csv      overall metrics per model
│   ├── accuracy_by_snr.csv                  accuracy and 95 % CI per model and SNR
│   ├── per_class_snr_ge0.csv                per-class accuracy, SNR ≥ 0 dB
│   ├── per_class_accuracy_MCLDNN.csv        per-class accuracy per SNR
│   ├── mcnemar.csv                          significance tests
│   ├── wbfm_error_share.csv                 WBFM→AM-DSB share of errors, SNR ≥ 0 dB
│   ├── low_snr_predictions.csv              predicted-class shares below −10 dB
│   ├── analog_envelope_freq.csv             envelope / frequency spread, AM-DSB vs WBFM
│   ├── wbfm_frequency_split.csv             WBFM accuracy by frequency variation, per SNR
│   ├── history_*.csv                        training curves
│   ├── preds_*.npz                          test-set labels, SNRs, predictions, softmax
│   └── split.npz                            train / validation / test indices
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 10. How to run

The dataset is **not included**. Download **RadioML 2016.10a** (`RML2016.10a_dict.pkl`) from [DeepSig](https://www.deepsig.ai/datasets) or Kaggle.

> The dataset is a Python pickle. Only load a copy from a source you trust.

### Option A: Google Colab (no installation)

1. Open [`notebooks/AMC_RadioML_Colab.ipynb`](notebooks/AMC_RadioML_Colab.ipynb) in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Upload the dataset (`.pkl` or `.zip`) to a Google Drive folder named **`amc`**.
4. Run all cells. Training all four models takes about **15–20 minutes** on a T4. Results are saved to `My Drive/amc/runs/gpu`.

### Repeated runs (seeds and input comparison)

[`notebooks/AMC_seeds_ablation.ipynb`](notebooks/AMC_seeds_ablation.ipynb) trains ResNet1d and CNN-LSTM with both inputs (I/Q only, and I/Q + amplitude + phase) and MCLDNN for seeds 0–4. It then reports the mean, SD and per-seed paired differences with 95 % intervals (`amc/aggregate_seeds.py`). This takes about 1.5 hours on a T4.

### Option B: Local machine

```bash
git clone https://github.com/arighnamukherjeeofficial/automatic-modulation-classification.git
cd automatic-modulation-classification
pip install -r requirements.txt

# train and evaluate (use --device cpu if you have no GPU; this is much slower)
python amc/train.py --data /path/to/RML2016.10a_dict.pkl --out runs/gpu --device cuda \
    --epochs 100 --patience 10 --input iqap --models features,ResNet1d,CNN-LSTM,MCLDNN

# all result tables (add --data … for the envelope / frequency check)
python amc/analysis.py runs/gpu --data /path/to/RML2016.10a_dict.pkl

# all figures
python amc/make_figures.py --run runs/gpu --out figures --data /path/to/RML2016.10a_dict.pkl

# tests
python -m pytest tests
```

To regenerate the tables and figures from the saved predictions in this repository, without retraining, run `python amc/analysis.py results` and `python amc/make_figures.py --run results`.

| `train.py` option | Meaning |
|---|---|
| `--models` | Comma-separated list: `features`, `ResNet1d`, `CNN-LSTM`, `MCLDNN`, `VT-CNN2`, `VT-CNN2-full` |
| `--input` | `iq` (2 rows) or `iqap` (I, Q, amplitude, phase) |
| `--epochs`, `--patience` | Maximum epochs; epochs without improvement before stopping |
| `--batch` | Batch size (default 512) |
| `--seed` | Seed for weight initialisation and batch order (the split always uses 2016) |
| `--subset` | Fraction of the training set to use, for a quick test |

---

## 11. Limitations and future work

- **Single seed.** Each model was trained once, so variability across random seeds was not measured. The small MCLDNN vs CNN-LSTM gap may not be stable across runs.
- **Different inputs.** MCLDNN uses I/Q only, while ResNet1d and CNN-LSTM also receive amplitude and phase. The effect of those two channels has not been isolated.
- **Baseline correction.** An earlier version used an incorrect C63 cumulant that changed with carrier phase. It has been fixed and the baseline retrained on the same split. Test accuracy moved from 53.09 % to 52.96 %.
- **No hyperparameter search.** Architectures and learning rates use standard settings.
- **VT-CNN2.** A full-width VT-CNN2 trained with the same settings did not converge (its loss stayed at ln 11), so it is not reported.
- **Synthetic data.** RadioML 2016.10a is simulated. Performance on over-the-air recordings has not been tested.
- **Future work:** at least five seeds per model with an I/Q-only comparison, a stronger CNN baseline, RadioML 2018.01A (24 classes, 1,024-sample frames), and real recorded signals.

---

## 12. References

1. T. J. O'Shea and N. West, "Radio machine learning dataset generation with GNU Radio," *Proc. GNU Radio Conf.*, 2016.
2. T. J. O'Shea, J. Corgan and T. C. Clancy, "Convolutional radio modulation recognition networks," *EANN*, 2016. doi:10.1007/978-3-319-44188-7_16
3. T. J. O'Shea, T. Roy and T. C. Clancy, "Over-the-air deep learning based radio signal classification," *J. Sel. Topics Signal Process.*, 12(1), 2018. doi:10.1109/JSTSP.2018.2797022
4. J. Xu, C. Luo, G. Parr and Y. Luo, "A spatiotemporal multi-channel learning framework for automatic modulation recognition," *Wireless Commun. Lett.*, 9(10), 2020. doi:10.1109/LWC.2020.2999453
5. F. Zhang, C. Luo, J. Xu, Y. Luo and F. Zheng, "Deep learning based automatic modulation recognition: Models, datasets, and challenges," arXiv:2207.09647, 2022.
6. S. Rajendran et al., "Deep learning models for wireless signal classification with distributed low-cost spectrum sensors," *Trans. Cogn. Commun. Netw.*, 4(3), 2018. doi:10.1109/TCCN.2018.2835460
7. A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," *Trans. Commun.*, 48(3), 2000. doi:10.1109/26.837045
8. N. E. West and T. O'Shea, "Deep architectures for modulation recognition," *DySPAN*, 2017. doi:10.1109/DySPAN.2017.7920754
9. L. Huang et al., "Visualizing deep learning-based radio modulation classifier," arXiv:2005.02175, 2020.
10. K. Tekbıyık et al., "Robust and fast automatic modulation classification with CNN under multipath fading channels," *VTC2020-Spring*, 2020. doi:10.1109/VTC2020-Spring48590.2020.9128408
11. Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, 12(2), 1947. doi:10.1007/BF02295996

---

## 13. License

MIT © 2026 Arighna Mukherjee. See [LICENSE](LICENSE).

**Author:** Arighna Mukherjee · arighnamukherjeeofficial@gmail.com
