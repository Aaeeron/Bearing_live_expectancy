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

## Old linear labels (before 2026-12-01)

Test MAE is on the scaled target (RUL capped at 0.7, rescaled to 0–1). The baseline is the MAE of always predicting the training median.

| Date | Commit | Labels | Model and settings | Test MAE | Baseline MAE | Notes |
|---|---|---|---|---|---|---|
| 2026-10-04 | a5accc4 | old linear labels for every channel (`rul_dataset.zip`) | rul_cnn_v2, 224 px, Huber δ=0.1, Adam 1e-3, cap 0.7 | 0.291 (RMSE 0.367) | ≈0.29, estimated from the label distribution | No better than a constant. Numbers from the IMS.ipynb outputs. |
