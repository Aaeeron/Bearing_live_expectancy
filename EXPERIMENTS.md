# Experiments

Test MAE is on the scaled target (RUL capped at 0.7, rescaled to 0–1). The baseline is the MAE of always predicting the training median.

| Date | Commit | Labels | Model and settings | Test MAE | Baseline MAE | Notes |
|---|---|---|---|---|---|---|
| 2026-10-04 | a5accc4 | old linear labels for every channel (`rul_dataset.zip`) | rul_cnn_v2, 224 px, Huber δ=0.1, Adam 1e-3, cap 0.7 | 0.291 (RMSE 0.367) | ≈0.29, estimated from the label distribution | No better than a constant. Numbers from the IMS.ipynb outputs. |
