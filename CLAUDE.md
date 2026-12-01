# Bearing RUL on the IMS run-to-failure dataset

Predicts the remaining useful life (RUL) of rolling bearings from vibration data. Each 1-second, 20 kHz snapshot of each channel (one row per file x channel) gets two models: a small CNN on its log-power spectrogram PNG, and a gradient-boosting model on per-file features (levels, octave bands, envelope defect tones) measured against the channel's own early life. Splits are by test: Set_1 train, Set_2 valid, Set_3 test.

## Layout
- `bearing_rul/`: the library. `ims.py` reads raw files, `features.py` computes features, spectra and spectrograms, `labels.py` does onset detection and RUL labels, `build.py` writes the per-row features, `psd_db.npy` and (optionally) the PNGs and then labels them, `data.py` loads `labels.csv` (and is the CNN's tf.data loader), `tabular.py` turns the per-row features into baseline-relative features for the feature model, `metrics.py` the shared evaluation, `model.py` the CNN, `synthetic.py` fake data for smoke tests.
- `make_dataset.py`, `train.py` (CNN), `train_features.py` (gradient boosting): command-line entry points. Run them from the repo root; they import `bearing_rul` from there and nothing is pip-installed.
- `scripts/colab.sh`: copy code to a Colab VM (`sync`) and download runs (`fetch`). `scripts/colab_rebuild_dataset.py`: rebuild the whole dataset on a VM.
- `IMS.ipynb`: the original Colab notebook, kept for its EDA plots. Its pipeline cells are superseded by the package.
- `runs/<name>/` (git-ignored): one folder per training run. CNN runs hold `model.keras`, `history.csv`, `test_predictions.csv`, `metrics.json`; feature-model runs hold `metrics.json`, `predictions.csv` and `predictions.png` (true vs. predicted RUL of each failing bearing).
- `data/` (git-ignored): `data/rul_features_v1/` is the features-only dataset (`labels.csv` + `psd_db.npy`, 60 MB) for the feature model.
- `EXPERIMENTS.md`: one row per run worth remembering.

## Labels
- A failing bearing is labelled 1.0 until the detected onset, then linearly down to 0.0 at its last file. Bearings that never failed stay at 1.0 (`health_state` healthy). Pre-onset rows of failing bearings are `healthy_phase`, post-onset rows `degrading`.
- Onset = first file where the bearing's RMS (9-file rolling median, max over its channels) stays for 10 files above baseline median + max(3 robust σ from the MAD, 10 %). The baseline is the first 20 % of the run. Mean/std was wrong here: Set_1 steps up in level around file 150 and B4 has spike bursts, while Set_3's baseline is so quiet that μ+3σ flagged a 3 % drift.
- Onsets on the real data (checked against the RMS plots, 2026-12-01): Set_1 B3 2008/2156 (93 %), Set_1 B4 1603/2156 (74 %), Set_2 B1 545/984 (55 %), Set_3 B3 5966/6324 (94 %). Degrading rows: train 1,402, valid 439, test 358. Check `onset_overview.png` after any change to the detector.
- Rows with RMS below 10 % of their bearing's baseline (the last file or two of Set_2 and Set_3, sensor silent at failure) get `sensor_dropout` and are left out of training and evaluation.
- Labels are computed from the per-row features in `labels.csv` (rms, file_index, ...), never from the images. `load_labels` recomputes them at training time with the current `labels.py`, and `python make_dataset.py --relabel DATA_DIR` rewrites `labels.csv` and `onset_overview.png` in seconds. Never rebuild the images just to change labels.
- The target is `normalized_rul` unless `--rul-cap` is below 1. That cap was for the notebook's old labels, which fell linearly from the first file; on onset labels it would flatten the start of every degradation phase.

## Local checks (this Mac, CPU only)
- `uv sync` sets up `.venv` (Python 3.12, TensorFlow).
- `uv run pytest` runs the unit tests.
- `uv run python train.py --smoke` runs the whole CNN pipeline on synthetic data in about a minute, `uv run python train_features.py --smoke` the feature model's in seconds. Run both after any change to `bearing_rul/`, `make_dataset.py`, `train.py` or `train_features.py`.
- Only the features-only dataset is on this Mac (`data/rul_features_v1`), and the feature model trains on it here in seconds: `uv run python train_features.py ...`. Don't build datasets or train the CNN here; that's what the Colab VMs are for.

## Running on Colab with the `colab` CLI
The colab-operator skill documents the CLI. Project specifics:
- Sign-in: default oauth2, token in the macOS keychain (`security find-generic-password -s google-colab-cli` exits 0 when it exists). Don't pass `--auth=adc`; gcloud isn't installed. If a `colab` command prints a Google URL and asks for an authorization code, the user isn't signed in: start `~/.local/bin/colab sessions` in a terminal tab and tell them to approve in the browser (ticking every permission box) and paste the code Google shows into that tab. Never handle the code yourself.
- This free-tier account (0 compute units) gets a T4 through the CLI (checked 2026-12-01). Use a CPU VM (`colab new -s NAME`, no `--gpu`) for anything that doesn't train.
- Colab VMs run Python 3.13 and TensorFlow 2.21 (December 2026). The code works there and in the local 3.12 venv.
- `colab exec` fails if the VM prints nothing for 30 s; pass `--timeout SECONDS`. For anything longer than a few minutes, start it detached from Python and poll a log: `printf '%s\n' "import subprocess, sys" "p = subprocess.Popen([sys.executable, 'SCRIPT', 'ARGS'], cwd='/content/proj', stdout=open('/content/job.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)" "print(p.pid)" | colab exec -s NAME`, then `echo 'print(open("/content/job.log").read()[-2000:])' | colab exec -s NAME --timeout 120`. Don't use `!cd /content/proj && setsid nohup ... &`: the backgrounded `cd && ...` subshell keeps the cell's terminal open, so the kernel stays busy until the job ends and every later `colab exec` hangs (seen 2026-12-01). `colab ls -s NAME PATH` still works then, because it doesn't go through the kernel.
- A `colab exec` can lose its connection before anything runs (`RuntimeError: Connection was lost.`) and then hang locally. Kill it and rerun; `colab status -s NAME` shows the last command that actually ran. macOS has no `timeout` command.
- `!` lines don't pass exit codes back: check the output for a traceback and confirm the expected files exist.
- The VM's disk is wiped when the session ends. Fetch results (or copy them to Drive) before stopping, and always `colab stop -s NAME` at the end.

### Data
- The user's Drive no longer has the raw IMS folders or the old `rul_dataset.zip` (checked 2026-12-01). `scripts/colab_rebuild_dataset.py` downloads NASA's archive (`4. Bearings.zip`, 1.08 GB, from phm-datasets.s3.amazonaws.com) to the VM, unpacks it with `7z` and `unrar` (both preinstalled; about 6 min with the download), builds the dataset and saves `Colab Notebooks/rul_dataset/rul_dataset_v2.zip` to Drive. It never overwrites a zip, and it stops if Drive isn't mounted.
- The features-only dataset needs no Drive: on a CPU VM run `scripts/colab_rebuild_dataset.py --name rul_features_v1 --no-images --no-drive` detached (about 10 min after the download), then `colab download -s NAME /content/rul_features_v1.zip data/rul_features_v1.zip` and unzip it into `data/`.
- Mounting Drive needs the user: start `~/.local/bin/colab drivemount -s NAME` in a terminal tab. It opens a Google consent page; the user ticks every box, then presses Enter in the tab. A stale link or an early Enter ends in `Error propagating: 400` / `mount failed`, and rerunning the command with a fresh link works.

### A training run
1. `colab new -s gpu --gpu T4`, then have the user mount Drive (above).
2. `scripts/colab.sh sync gpu` copies the code to `/content/proj`.
3. `echo '!unzip -q -o "/content/drive/MyDrive/Colab Notebooks/rul_dataset/rul_dataset_v2.zip" -d /content' | colab exec -s gpu --timeout 600`
4. Check the setup in about 40 s: `echo '!cd /content/proj && python train.py --smoke' | colab exec -s gpu --timeout 300`.
5. Train detached as described above (`python train.py --run-dir runs/NAME`, defaults to `--data-dir /content/rul_dataset_v2`). About 2 minutes per epoch at 224 px on a T4, up to 40 epochs.
6. `scripts/colab.sh fetch gpu NAME` downloads the run to `runs/NAME/`, then `colab stop -s gpu`.

## Judging results
- Most test rows come from bearings that never failed, so `test_mae` mostly measures how well the model says "healthy". The headline number is `degrading_mae` compared with `degrading_mae_constant_median` in `metrics.json` (full breakdown in `errors_by_health_state`). A model that doesn't clearly beat the constant on degrading rows hasn't learned to predict remaining life.
- Commit before each experiment and add a row to `EXPERIMENTS.md`.

## Known problems and open questions (December 2026)
- The October 2026 model (notebook) was trained on the old linear labels and reached test MAE 0.291, about what a constant prediction gets (≈0.29).
- Only one failing bearing each in valid (Set_2 B1) and test (Set_3 B3), both outer-race failures, while training sees inner-race and rolling-element failures (Set_1 B3, B4). Leave-one-test-out evaluation would say more than this single split.
- Spectrograms are 52 x 79 pixels; resizing them to 224 x 224 adds no information and costs ~10x the compute of 64 px. Worth comparing.
- Degrading rows are a small minority, so training is dominated by "healthy" targets. Sample weighting is a candidate fix.
- RUL is linear in file index. Set_1's 2,156 files span about 34 days of wall-clock time, so recordings aren't evenly spaced in time; whether the rig ran during the gaps is unknown.
