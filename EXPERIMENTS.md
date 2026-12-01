# Experiments

Since 2026-12-01 the labels are onset-based (see CLAUDE.md), and the number to compare is the MAE on degrading rows, next to always predicting the training median. That median is 1.0, which scores about 0.5 on degrading rows. For scale: a model that knew exactly when degradation starts but nothing about how far it has gone would predict 0.5 there and score 0.25.

## Onset labels

Feature model = `train_features.py` (gradient boosting on 18 per-file features: RMS, peak and peak-to-peak in dB, kurtosis, crest factor, 9 octave bands from 25 Hz to 10 kHz, and how far the BPFO, BPFI and BSF lines stand out of the envelope spectrum). Unless the row says otherwise, every feature is measured against its channel's median over files 200–399 and smoothed with a trailing median over 10 files. Leave-one-test-out (LOTO) trains on two tests and evaluates the third, once for each test. Degrading MAE is given per evaluated test, then the mean; the constant scores 0.50 everywhere. Healthy MAE is on bearings that never failed.

| Date | Commit | Model and settings | Evaluated on (trained on) | Degrading MAE | Healthy-phase / healthy MAE | Run | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | fae5808 | feature model | Set_2 / Set_3 (Set_1) | 0.121 / 0.211 | 0.000 / 0.017, 0.018 / 0.047 | `runs/features-v1` | The standard split. On this split Set_3's number moved between 0.09 and 0.21 with the settings below (and `--window 1`), which the LOTO means can't tell apart: one test bearing is too few to choose settings on. |
| 2026-12-01 | fae5808 | feature model | LOTO: Set_1 / Set_2 / Set_3 | 0.269 / 0.157 / 0.172, mean 0.199 | 0.007 / 0.002, 0.000 / 0.004, 0.001 / 0.030 | `runs/features-v1-loto` | Catches every onset within a few dozen files, but plateaus: Set_1 B4 sits at 0.6–0.7 for its last 500 files. Set_1 is hardest because its inner-race and roller failures barely move the envelope lines that mark Set_2's and Set_3's outer-race failures. |
| 2026-12-01 | fae5808 | feature model on raw feature values (`--absolute`) | LOTO | 0.363 / 0.441 / 0.244, mean 0.349 | 0.104 / 0.038, 0.000 / 0.009, 0.001 / 0.039 | `runs/features-v1-loto-absolute` | Same rows and model without the per-channel baseline: the baseline is worth 0.15 of degrading MAE. |
| 2026-12-01 | fae5808 | feature model, `--degrading-weight balanced` | LOTO | 0.293 / 0.171 / 0.155, mean 0.206 | | `runs/sweep-all-rel-balanced` | Degrading rows carry half the training weight. No better. |
| 2026-12-01 | fae5808 | feature model, balanced, `--window 30` | LOTO | 0.283 / 0.157 / 0.162, mean 0.201 | | `runs/sweep-all-rel-bal-window30` | No better. |
| 2026-12-01 | fae5808 | feature model, balanced, `--monotonic` | LOTO | 0.262 / 0.144 / 0.161, mean 0.189 | | `runs/sweep-all-rel-bal-monotonic` | Lowest mean, within noise; more false alarms on Set_3's healthy bearings (healthy MAE 0.056). |

The runs used fae5808 plus a change that only makes training faster (one OpenMP thread); `runs/features-v1` gives the same numbers with and without it.

### Dataset v2: frequencies at 20.48 kHz, new envelope features (RESEARCH.md 1.1–1.3)

v2 reads the files at 20.48 kHz and computes the envelope features from the harmonics that mark each fault (BPFO 2–4, BPFI 1–4, twice the ball spin frequency 1–4, ±2 %) in three bands up to 10 kHz. The model sees each defect's strongest band, so it still gets 18 features. In the degrading phase, Set_1 B3's inner-race feature now rises 2.5 dB (v1: 0.5) and Set_1 B4's ball feature 2.2 dB (v1: 0.5).

| Date | Commit | Model and settings | Evaluated on (trained on) | Degrading MAE | Healthy-phase / healthy MAE | Run | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-02 | 3351c20 | feature model, v2 | Set_2 / Set_3 (Set_1) | 0.117 / 0.166 | 0.001 / 0.025, 0.031 / 0.066 | `runs/features-v2` | v1: 0.121 / 0.211, but more false alarms on Set_3's healthy bearings. |
| 2026-12-02 | 3351c20 | feature model, v2 | LOTO: Set_1 / Set_2 / Set_3 | 0.318 / 0.159 / 0.184, mean 0.220 | 0.005 / 0.003, 0.000 / 0.007, 0.006 / 0.053 | `runs/features-v2-loto` | v1: 0.269 / 0.157 / 0.172, mean 0.199. The recalibration doesn't improve accuracy, and it loses on Set_1. |
| 2026-12-02 | 3351c20 | feature model, v2, `--exclude-sets Set_3` | LOTO without Set_3: Set_1 / Set_2 | 0.218 / 0.117, mean 0.168 | 0.038 / 0.029, 0.001 / 0.025 | `runs/features-v2-loto-no-set3` | Each fold trains on one test. v1 code (142b57f) on v1 data minus Set_3: 0.208 / 0.121, mean 0.165 (`runs/features-v1-no-set3-Set_1`, `-Set_2`). Without Set_3 the two versions tie, and Set_1 gets 0.05–0.10 better than with Set_3 in training. |
| 2026-12-02 | f92ad1d | feature model, v2, `--balance-tests` | LOTO: Set_1 / Set_2 / Set_3 | 0.363 / 0.170 / 0.176, mean 0.236 | 0.012 / 0.002, 0.000 / 0.005, 0.001 / 0.076 | `runs/features-v2-loto-balanced` | Every training test weighted the same. Set_1 gets worse, so Set_3 hurts through what it contains, not through its 10x row count. Likely cause: its three never-failed bearings pick up the failing one's vibration but are labelled healthy (RESEARCH.md 1.5). |
| 2026-12-02 | 2ca69ae | feature model, v2, `--target machine` | LOTO: Set_1 / Set_2 / Set_3 | 0.320 / 0.310 / 0.129, mean 0.253 (failing bearings' channels only: 0.293 / 0.247 / 0.174) | 0.074, 0.006, 0.092 (no healthy rows left) | `runs/features-v2-machine-loto` | Every channel gets the test's RUL. Set_3 improves, Set_2 doubles its error, and there are more false alarms before the onset. Worse overall than per-bearing labels (0.220). |
| 2026-12-02 | 2ca69ae | feature model, v2, `--target machine --exclude-sets Set_3` | LOTO without Set_3: Set_1 / Set_2 | 0.289 / 0.397, mean 0.343 | 0.161, 0.010 | `runs/features-v2-machine-loto-no-set3` | Much worse than per-bearing labels without Set_3 (0.168). The neighbours' labels don't explain why Set_3 hurts. |

From here on, `train_features.py` leaves Set_3 out by default, so its leave-one-test-out mean covers Set_1 and Set_2 (reference: 0.218 / 0.117, mean 0.168, `runs/features-v2-default`).

## Old linear labels (before 2026-12-01)

Test MAE is on the scaled target (RUL capped at 0.7, rescaled to 0–1). The baseline is the MAE of always predicting the training median.

| Date | Commit | Labels | Model and settings | Test MAE | Baseline MAE | Notes |
|---|---|---|---|---|---|---|
| 2026-10-04 | a5accc4 | old linear labels for every channel (`rul_dataset.zip`) | rul_cnn_v2, 224 px, Huber δ=0.1, Adam 1e-3, cap 0.7 | 0.291 (RMSE 0.367) | ≈0.29, estimated from the label distribution | No better than a constant. Numbers from the IMS.ipynb outputs. |
