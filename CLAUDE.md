# Bearing RUL on the IMS run-to-failure dataset

Predicts the remaining useful life (RUL) of rolling bearings from vibration data. Each 1-second, 20 kHz snapshot of each channel becomes a log-power spectrogram PNG, and a small CNN regresses normalized RUL from it. Splits are by test: Set_1 train, Set_2 valid, Set_3 test.

## Layout
- `bearing_rul/`: the library. `ims.py` reads raw files, `features.py` computes features and spectrograms, `labels.py` does onset detection and RUL labels, `build.py` turns raw folders into PNGs + `labels.csv`, `data.py` is the tf.data loader, `model.py` the CNN, `synthetic.py` fake data for smoke tests.
- `make_dataset.py`, `train.py`: command-line entry points. Run them from the repo root; they import `bearing_rul` from there and nothing is pip-installed.
- `IMS.ipynb`: the original Colab notebook, kept for its EDA plots. Its pipeline cells are superseded by the package.
- `runs/<name>/` (git-ignored): one folder per training run with `model.keras`, `history.csv`, `test_predictions.csv`, `metrics.json`.
- `EXPERIMENTS.md`: one row per run worth remembering.

## Local checks (this Mac, CPU only)
- `uv sync` sets up `.venv` (Python 3.12, TensorFlow).
- `uv run pytest` runs the unit tests.
- `uv run python train.py --smoke` runs the whole pipeline on synthetic data in about a minute. Run it after any change to `bearing_rul/`, `make_dataset.py` or `train.py`.
- The real data isn't on this Mac. Don't run full dataset builds or training here.

## Running on Colab with the `colab` CLI
The colab-operator skill documents the CLI. Project specifics:
- The CLI uses the default oauth2 sign-in, with the token in the macOS keychain (`security find-generic-password -s google-colab-cli` exits 0 when it exists). Don't pass `--auth=adc`; gcloud isn't installed.
- If a `colab` command prints a Google URL and asks for an authorization code, the user isn't signed in. Start `~/.local/bin/colab sessions` in a terminal tab for them and tell them to approve in the browser, then paste the code Google shows into that tab. Never handle the code yourself.
- The data is in the user's Google Drive, under `/content/drive/MyDrive/Colab Notebooks/` once mounted: raw folders `1st_test/`, `2nd_test/`, `3rd_test/` and the built `rul_dataset/rul_dataset.zip`. `colab drivemount` needs the user at a terminal, so ask them to run it.
- This account gets a T4 through the CLI (checked 2026-12-01). If `colab new --gpu ...` fails with a 400, that GPU isn't available to the account: fall back to `--gpu T4`, or to the Colab MCP server (`.mcp.json`) with a GPU runtime picked in the browser.
- Colab VMs run Python 3.13 and TensorFlow 2.21 (December 2026). The code works there and in the local 3.12 venv.
- Tested on 2026-12-01: steps 1, 3, 6 and 7 below, plus `echo '!cd /content/proj && python train.py --smoke' | colab exec -s gpu` (about 40 s on a T4, a good check before a long run). Steps 2, 4 and a full step 5 haven't been run yet.

A training run:
1. `colab new -s gpu --gpu T4`
2. Ask the user to run `colab drivemount -s gpu`.
3. `scripts/colab.sh sync gpu` copies the code to `/content/proj`.
4. `echo '!unzip -q -o "/content/drive/MyDrive/Colab Notebooks/rul_dataset/rul_dataset.zip" -d /content' | colab exec -s gpu`
5. `echo '!cd /content/proj && python train.py --run-dir runs/NAME' | colab exec -s gpu`. About 2 minutes per epoch on a T4 and up to 40 epochs, so run it in the background.
6. `scripts/colab.sh fetch gpu NAME` downloads the run to `runs/NAME/`.
7. `colab stop -s gpu`, every time. An idle VM still uses compute units.

`!` lines don't pass exit codes back: check the output for a traceback and confirm `metrics.json` exists. The VM's disk is wiped when the session ends, so fetch results (or copy them to Drive) before stopping.

A `colab exec` can lose its connection before anything runs: it prints `RuntimeError: Connection was lost.` and then hangs locally instead of exiting. Kill the local process and rerun; `colab status -s gpu` shows the last command that actually ran. macOS has no `timeout` command, so rely on the Bash tool's timeout.

## Judging results
- Read `metrics.json` and compare `test_mae` with `baseline_mae_constant_median`, the MAE of always predicting the training median. A model that doesn't clearly beat it has learned nothing.
- Commit before each experiment and add a row to `EXPERIMENTS.md`.

## Known problems (December 2026)
- `rul_dataset.zip` on Drive was built by an older labeling: RUL fell linearly from 1 to 0 over the whole test for every channel, including bearings that never failed. The model trained on it in October 2026 reached test MAE 0.291, about what a constant prediction gets (≈0.29).
- The current labeling (detected onset, non-failing bearings stay at 1.0) has never run on the real data. The notebook version had a bug that skipped every bearing; it's fixed in `labels.find_onsets` and covered by `tests/test_labels.py`.
- With the new labels most rows will be 1.0, so the median baseline gets very low and overall MAE says little. Error on the `degrading` rows matters more; `train.py` doesn't report it yet.
