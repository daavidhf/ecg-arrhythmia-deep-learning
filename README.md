# Cardiac arrhythmia classification from raw ECG signals

An RNN and an LSTM that classify individual heartbeats from the MIT-BIH Arrhythmia Database, using eight features computed from the raw signal.

| Model | Macro F1 | Recall on class S |
|---|---|---|
| LSTM | **0.944** | 80.0% |
| RNN | 0.917 | 72.5% |

These scores are for new beats from patients the model has already seen, not for new patients (see [Limitations](#limitations)).

Team project with four classmates for the **Machine Learning** course, MSc in Health Data Science (URV).

## Data

We read 14 patient records with the `wfdb` library and got 30,162 labeled beats in the three AAMI classes: normal (N), supraventricular ectopic (S) and ventricular ectopic (V).

About 94% of the beats are N, so a model that always answers "normal" looks accurate. For that reason we judge the models by macro F1 and by the recall of each class, above all V, where a missed beat is dangerous.

## Features

Each beat is described by:

- RR intervals: current, previous, their ratio, and a moving average over 5 beats
- R-peak amplitude
- QRS duration, from the threshold crossing at 50% of the R-peak amplitude
- QRS energy, the sum of squared amplitudes in a ±20-sample window
- mean of the ST segment, from 40 to 120 samples after the R peak

## Models

The scaled features are arranged in sequences of 10 beats (T=10). Each window is built inside one record, so it never mixes patients. The 80/20 train/test split is stratified **by beat**.

Both networks are written in PyTorch, use the same training loop and are trained with Adam. The LSTM had steadier validation curves and recognized the S class better. Its gates reduce the vanishing gradient problem of the plain RNN, which would explain the difference.

## Limitations

Training and test beats come from the same 14 records, and neighbouring windows overlap. The scores are therefore probably optimistic for new patients, and validating on unseen patients is the next step.

The test set has only 40 S beats, so a handful of them can change the recall of that class a lot.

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

Besides PyTorch and `wfdb`, the code uses NumPy, pandas, scikit-learn, matplotlib and seaborn.
