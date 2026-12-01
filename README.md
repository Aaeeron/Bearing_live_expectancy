# Bearing_live_expectancy
RUL model for rolling bearings, trained on the IMS (NASA) run-to-failure vibration dataset. Two models predict the normalized remaining useful life: a CNN on spectrogram images (`train.py`, needs a GPU) and a gradient-boosting model on per-file features, each measured against the channel's own early life (`train_features.py`, seconds on a laptop).

## Quick start
```bash
uv sync                                   # .venv with Python 3.12, TensorFlow and scikit-learn
uv run pytest                             # unit tests
uv run python train.py --smoke            # CNN pipeline on synthetic data, about a minute
uv run python train_features.py --smoke   # feature-model pipeline on synthetic data, seconds
```

On a Colab VM:
```bash
python scripts/colab_rebuild_dataset.py      # NASA's IMS archive -> /content/rul_dataset_v2 with images, zip saved to Drive
python train.py --run-dir runs/my-run         # trains the CNN on /content/rul_dataset_v2
python make_dataset.py --relabel /content/rul_dataset_v2   # after changing the labelling: seconds, no new images
python scripts/colab_rebuild_dataset.py --name rul_features_v1 --no-images --no-drive   # features only, ~60 MB
```

With the features-only folder downloaded to `data/rul_features_v1`:
```bash
uv run python train_features.py --holdout all --degrading-weight balanced   # leave one test out, three times
```

`IMS.ipynb` is the original exploration notebook. `CLAUDE.md` describes the full Colab workflow.
