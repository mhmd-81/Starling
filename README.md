<p align="center">
  <img src="https://i.imgur.com/qFzasxC.png" width="160" alt="Starling Logo">
</p>

<h1 align="center">⭐ Starling ⭐</h1>

<p align="center">
  <em>Beyond Static Models: Evaluating Drift-Aware Retraining for Time-Series Anomaly Detection</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/MLflow-tracking-blueviolet.svg" alt="MLflow tracking">
</p>

---

## Overview

**Starling** is a Python package and experimental framework for evaluating **drift-aware retraining strategies** in time-series anomaly detection. It compares a static (never-refit) baseline against periodic and drift-triggered retraining—each with an optional contamination guard that skips a refit when the detector itself flags the recent window as anomalous.

Experiments run on the **SMAP spacecraft telemetry dataset** (82 channels, train/test splits with labeled anomaly intervals), and results are tracked with **MLflow** and analyzed with paired Wilcoxon signed-rank tests (Holm-Bonferroni corrected).

### What it does

- Loads univariate time-series channels (`train/*.npy`, `test/*.npy`) with labeled anomaly intervals from `labeled_anomalies.csv`
- Scores anomalies using either a **rolling-median deviation** detector or a **linear-forecast** error detector
- Sets thresholds from training data via a quantile of fit errors
- Runs three retraining strategies on a sliding test stream:
  - **static** — fit once, never refit
  - **periodic** — refit every K steps
  - **drift** — refit when Kolmogorov–Smirnov drift test exceeds a calibrated threshold
- Optionally applies a **contamination guard** (`max_flag_frac`) that skips a refit when the recent window is already heavily flagged
- Evaluates point-level metrics (precision, recall, F1, FPR), event-level detection/delay, AUC, and false-alarm segments
- Logs every run to MLflow (SQLite backend) and produces paired statistical summaries

---

## Repository Layout

```
Starling/
├── README.md                 # this file
├── LICENSE                   # MIT License
├── pyproject.toml            # package config (setuptools, src layout)
├── .env                      # data directory paths
├── .gitignore
├── dev.log                   # dev-set experiment log
├── heldout.log               # heldout-set experiment log
├── lab.ipynb                 # analysis notebook
├── mlflow.db                 # MLflow tracking database (SQLite)
├── data/                     # SMAP dataset (gitignored)
│   ├── train/*.npy           # training windows per channel
│   ├── test/*.npy            # test windows per channel
│   └── labeled_anomalies.csv # anomaly interval labels per channel
├── results/                  # experiment outputs (gitignored)
│   ├── heldout_summary.csv
│   ├── heldout_paired.csv
│   └── heldout_per_channel.csv
└── src/starling/             # Python package
    ├── __init__.py
    ├── data_load.py          # channel + label loading
    ├── models.py             # LinearForecaster, RollingMedianModel
    ├── detectors.py          # trailing_deviation scorer
    ├── splitter.py           # time_split
    ├── thresholds.py         # fit_threshold, flag
    ├── pipeline.py           # run_channel (static baseline)
    ├── strategies.py         # run_strategy (static / periodic / drift)
    ├── evaluation.py         # point/event/AUC metrics
    ├── train.py              # CLI: baseline experiments
    ├── experiment.py         # CLI: retraining-strategy experiments
    ├── tracking.py           # MLflow run logging
    └── analysis.py           # CLI: paired Wilcoxon analysis
```

---

## Installation

```bash
# clone the repo
git clone <your-repo-url>
cd Starling

# create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# install the package in editable mode
pip install -e .

# install optional dev dependencies
pip install mlflow scikit-learn scipy jupyter
```

The package requires Python >= 3.9 and depends on `numpy`, `pandas`, and `matplotlib`. MLflow, scikit-learn, and scipy are needed for the experiment and analysis entry points.

---

## Quick Start

### 1. Run a single-channel baseline (static model)

```bash
python -m starling.train --channels A-1 B-1 --methods rolling_median linear
```

This fits each detector once on the training portion and evaluates on the test set, logging results to MLflow under experiment `starling-baselines`.

### 2. Run the retraining-strategy experiment

```bash
# dev set (all arms × methods × dev channels)
python -m starling.experiment --channel-set dev

# heldout set (requires --confirm-frozen; see PROTOCOL.md)
python -m starling.experiment --channel-set heldout --confirm-frozen

# explicit channels only
python -m starling.experiment --channels A-1 D-1 --arms static drift --methods rolling_median
```

Common flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--channel-set` | `dev` | `dev`, `heldout`, or `all` |
| `--channels` | (none) | explicit channel IDs instead of a set |
| `--arms` | all six | `static`, `periodic`, `drift`, `periodic_guard`, `drift_guard` |
| `--methods` | both | `rolling_median`, `linear` |
| `--q` | `0.99` | threshold quantile on fit errors |
| `--window` | `101` | rolling median window |
| `--lag` | `32` | linear forecaster lag |
| `--fit-frac` | `0.8` | train/validation split fraction |
| `--W` | `500` | refit window size (points) |
| `--K` | `250` | block size (steps between refit decisions) |
| `--experiment` | `starling-retraining` | MLflow experiment name |

Heldout channels are gated behind `--confirm-frozen` to enforce protocol: the configuration must be frozen before touching the heldout set (see `PROTOCOL.md`).

### 3. Analyze results

```bash
# dev set analysis
python -m starling.analysis --channel-set dev --out results

# heldout set analysis
python -m starling.analysis --channel-set heldout --out results
```

This prints per-method/arm summary statistics and paired F1 differences (Wilcoxon test, Holm-corrected), and writes CSV summaries to `--out`.

---

## Methods

### Detectors / scorers

| Method | Class | Description |
|--------|-------|-------------|
| `rolling_median` | `RollingMedianModel` | Absolute deviation from the median of the past `window` points |
| `linear` | `LinearForecaster` | Absolute one-step-ahead forecast error from a lagged linear regression |

### Retraining strategies

| Strategy | Behavior |
|----------|----------|
| `static` | Fit once on training data; threshold fixed for all of test |
| `periodic` | Refit model + threshold every `K` test steps on the last `W` points |
| `drift` | Refit when a KS test between the reference window and recent window exceeds `delta` (calibrated from stationary training data) |
| `*_guard` | Same as `periodic`/`drift`, but skip a refit if more than `max_flag_frac` of the recent window was already flagged as anomalous (contamination guard) |

### Metrics

- **Point-level:** precision, recall, F1, FPR, TP/FP/FN/TN
- **Event-level:** per-interval detection flag, detection delay, flagged fraction
- **AUC:** pooled ROC AUC over test scores (static strategy only, since scores change after refits)
- **False-alarm segments:** number of contiguous flagged runs outside labeled anomalies

---

## Results

The repository includes pre-computed results from the heldout set in `results/`. Summary of median F1 by method and arm (heldout, 41 channels):

| Method | Arm | Median F1 | Mean F1 | Median FPR | Median Refits |
|--------|-----|-----------|---------|------------|---------------|
| rolling_median | static | 0.040 | 0.150 | 0.000 | 0 |
| rolling_median | drift | 0.101 | 0.167 | 0.009 | 5 |
| rolling_median | drift_guard | 0.094 | 0.172 | 0.009 | 3 |
| rolling_median | periodic | 0.101 | 0.168 | 0.011 | 30 |
| rolling_median | periodic_guard | 0.101 | 0.187 | 0.011 | 28 |
| linear | static | 0.048 | 0.200 | 0.009 | 0 |
| linear | drift | 0.090 | 0.182 | 0.015 | 5 |
| linear | drift_guard | 0.073 | 0.177 | 0.015 | 2 |
| linear | periodic | 0.077 | 0.170 | 0.016 | 30 |
| linear | periodic_guard | 0.065 | 0.163 | 0.017 | 20 |

*(Regenerate with `python -m starling.analysis --channel-set heldout`.)*

The dev-set experiment log is in `dev.log` (400 runs) and the heldout log in `heldout.log` (410 runs).

---

## MLflow Tracking

Every experiment run is logged to MLflow (SQLite at `mlflow.db`):

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("starling-retraining")
```

Runs are tagged with `batch_id`, `channel_set`, `arm`, and `git_commit`. Parameters and metrics (threshold, AUC, F1, precision, recall, FPR, coverage, refits, etc.) are recorded per run. View the UI with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Data

The SMAP dataset lives in `data/` (gitignored). Each channel has `train/<id>.npy` and `test/<id>.npy` files, and `labeled_anomalies.csv` maps channel IDs to anomaly intervals, spacecraft, anomaly class, and value counts. Channels without a label row are excluded from the benchmark.

Channel groups in the data: A, B, C, D, E, F, G, M, P, R, S, T (82 labeled channels total).

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add some feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Please keep experiments reproducible: record the `batch_id` and `git_commit`, and freeze configuration before running heldout evaluations.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Mohammad Amin Alemohammad

---

## Citation

If you use this work, please cite:

```bibtex
@software{starling2026,
  author    = {Mohammad Amin Alemohammad}, 
  title     = {Starling: Beyond Static Models - Evaluating Drift-Aware Retraining for Time-Series Anomaly Detection},
  year      = {2026},
  url       = {<https://github.com/mhmd-81/Starling>}
}
```
