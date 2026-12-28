# Cardiac Arrhythmia Classification from Raw ECG Signals

RNN and LSTM sequence models over hand-engineered QRS/RR/ST features, benchmarked on MIT-BIH.

Five-person team project for the **Machine Learning** course, MSc in Health Data Science (URV).

## Overview

Temporal modeling of cardiac electrophysiology: features are engineered from raw ECG signals and used to classify individual heartbeats into clinically meaningful arrhythmia categories via sequence models.

- **Dataset:** MIT-BIH Arrhythmia Database (PhysioNet), accessed via the `wfdb` library
- **Cohort:** 14 patient records, yielding 30,162 labeled beats
- **Target:** AAMI 3-class scheme — Normal (N), Supraventricular ectopic (S), Ventricular ectopic (V)
- **Class imbalance:** ~94% of beats are class N — naïve accuracy is misleading, so Macro F1 and per-class recall (especially on V, where false negatives are clinically dangerous) are the primary evaluation metrics
- **Best model:** LSTM (Macro F1 = 0.944) outperforms a vanilla RNN (Macro F1 = 0.917), driven mainly by better recall on the minority S class (80.0% vs. 72.5%)

## Methodology

1. **Signal loading** — raw ECG records loaded via `wfdb`; ECG segments and class imbalance visualized
2. **Feature engineering** — 8 physiological features computed per heartbeat directly from the raw signal:
   - RR intervals: current, previous, ratio, and 5-beat local moving average
   - R-peak amplitude
   - QRS duration (threshold-crossing at 50% of R-peak amplitude)
   - QRS energy (sum of squared amplitudes in a ±20-sample window)
   - ST-segment mean (+40 to +120 samples post-R)
3. **Label mapping & scaling** — beats mapped to the AAMI 3-class scheme, features scaled
4. **Sliding windows** — 10-beat sequences (T=10) built within each record, so a window never mixes patients. The 80/20 train/test split is stratified **by beat**, so both sets contain beats from the same patients (see Limitations)
5. **RNN** — PyTorch `Dataset`/`DataLoader`, vanilla RNN classifier, trained with Adam, evaluated via classification report and confusion matrix
6. **LSTM** — same training loop adapted for an LSTM architecture, evaluated and compared against the RNN
7. **Comparative discussion** — LSTM's gating mechanism mitigates vanishing gradients, giving more stable validation curves and better minority-class recall than the plain RNN

## Limitations

- **Split by beat, not by patient:** training and test beats come from the same 14 records, and neighbouring windows overlap. The scores describe unseen beats from known patients and are probably optimistic for new patients. Validation on unseen patients is the next step.
- **Very few S beats:** the test set has only 40, so the recall on that class changes a lot with a handful of beats.

## Repository layout

```text
.
├── data/
│   ├── 1_raw/                       # Beat annotations mapped to AAMI classes
│   ├── 2_extracted/                 # Raw per-beat feature matrices
│   ├── 3_processed/                 # Scaled 10x8 sliding-window tensors
│   └── 4_results/                   # RNN weights and metrics from the step-by-step notebook
│
├── figures/
│   ├── evaluation/                  # Loss curves, accuracy plots, confusion matrices
│   └── exploration/                 # ECG signal plots, class imbalance charts
│
├── notebooks/
│   ├── 1_DataExploration.ipynb
│   ├── 2_SignalEngineering.ipynb
│   ├── 3_DataArchitecture.ipynb
│   ├── 4_RNN_Modeling.ipynb
│   ├── 5_LSTM_Modeling.ipynb
│   └── Team11_TimeSeries_Notebook.ipynb   # Final unified, end-to-end notebook
│
├── results/                         # Final evaluation tables: Accuracy, Macro F1, Weighted F1
│
├── environment.yml
└── README.md
```

## Tech stack

`Python` · `PyTorch` · `wfdb` · `NumPy` / `pandas` · `scikit-learn` (preprocessing & metrics) · `matplotlib` / `seaborn`

