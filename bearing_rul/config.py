"""Constants for the IMS dataset and the RUL pipeline (values taken from IMS.ipynb)."""

FS = 20_000  # sampling rate, Hz
NPERSEG = 512  # spectrogram window length
MAX_FREQUENCY = 2_000  # Hz kept in the spectrogram images

# Per-file spectrum and envelope features (features.py, tabular.py)
PSD_NPERSEG = 1024  # Welch segment length of the stored PSD: 513 bins, 19.5 Hz apart, 0-10 kHz
BAND_EDGES = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 10_000)  # Hz, octave bands taken from the PSD
ENVELOPE_BAND = (1_000, 8_000)  # Hz, band-pass before the Hilbert envelope (impacts excite resonances up here)
# Defect frequencies of the Rexnord ZA-2115 bearings at 2000 rpm (Qiu et al. 2006), Hz
DEFECT_FREQUENCIES = {"bpfo": 236.4, "bpfi": 296.9, "bsf": 139.9}
DEFECT_HARMONICS = 3  # harmonics averaged per defect frequency
DEFECT_TOLERANCE = 0.04  # search +-4 % around each harmonic: real bearings slip a few percent

# Causal per-channel baseline for the feature model (tabular.py). Each channel is compared with its
# own level over files [BASELINE_START, BASELINE_START + BASELINE_FILES), which are healthy in every test.
BASELINE_START = 200  # Set_1's vibration level steps up by ~1.4 dB on all channels around file 170
BASELINE_FILES = 200

# Degradation-onset detection on a bearing's RMS trajectory
BASELINE_FRACTION = 0.20  # first 20 % of the run defines the healthy baseline
ONSET_K = 3.0  # threshold = baseline median + K * robust std (1.4826 * MAD) ...
MIN_RELATIVE_RISE = 0.10  # ... but at least this far above the baseline median
SMOOTH_WINDOW = 9  # rolling-median window on RMS, in files (a median ignores bursts of spikes)
PERSISTENCE = 10  # RMS must stay above the threshold this many files
DROPOUT_FRACTION = 0.10  # a row with RMS below this fraction of its bearing's baseline is a dead sensor
FALLBACK_FRACTION = 0.70  # onset used when none is detected

# Raw folder for each test set, and the train/valid/test split
SET_FOLDERS = {"Set_1": "1st_test", "Set_2": "2nd_test", "Set_3": "3rd_test"}
SPLITS = {"Set_1": "train", "Set_2": "valid", "Set_3": "test"}

# Channel index -> bearing number
BEARING_MAP = {
    "Set_1": {0: 1, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4},
    "Set_2": {0: 1, 1: 2, 2: 3, 3: 4},
    "Set_3": {0: 1, 1: 2, 2: 3, 3: 4},
}

# Bearings that reached end of life in each test
FAILING_BEARINGS = {
    "Set_1": {3, 4},  # B3 inner race, B4 rolling element
    "Set_2": {1},  # B1 outer race
    "Set_3": {3},  # B3 outer race
}

# Where the notebook kept the data, as seen from a Colab VM with Drive mounted
DRIVE_ROOT = "/content/drive/MyDrive/Colab Notebooks"
