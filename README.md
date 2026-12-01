# Bearing_live_expectancy
RUL model for rolling bearings, trained on the IMS (NASA) run-to-failure vibration dataset. Vibration snapshots are turned into spectrogram images and a CNN predicts the normalized remaining useful life.

## Quick start
```bash
uv sync                          # .venv with Python 3.12 and TensorFlow
uv run pytest                    # unit tests
uv run python train.py --smoke   # whole pipeline on synthetic data, about a minute
```

On a Colab VM with the data in Google Drive:
```bash
python make_dataset.py           # raw IMS files -> rul_dataset/ (spectrograms + labels.csv)
python train.py --data-dir /content/rul_dataset --run-dir runs/my-run
```

`IMS.ipynb` is the original exploration notebook. `CLAUDE.md` describes the full Colab workflow.
