"""Constants for the IMS dataset and the RUL pipeline (values taken from IMS.ipynb)."""

# Sampling rate, Hz. The IMS readme says 20 kHz; Gousseau et al. (2016) argue for 20.48 kHz (20,480 samples per
# one-second file). scripts/check_sampling_rate.py: at 20.48 kHz every clear fault line of the four failures lands
# within 1.5 % of the geometry's prediction, at 20 kHz the outer-race lines sit 2.1-2.5 % low. (A shaft running
# 1.3 % slow at 20 kHz would fit as well; no mains hum line settles it. The features only need the lines in place.)
FS = 20_480
NPERSEG = 512  # spectrogram window length
MAX_FREQUENCY = 2_000  # Hz kept in the spectrogram images

# Shaft speed and bearing geometry: Rexnord ZA-2115 double-row bearings (IMS readme)
SHAFT_HZ = 2_000 / 60
ROLLERS_PER_ROW = 16
PITCH_DIAMETER = 2.815  # inch
ROLLER_DIAMETER = 0.331  # inch
CONTACT_ANGLE_DEG = 15.17

# Per-file spectrum and envelope features (features.py, tabular.py)
PSD_NPERSEG = 1024  # Welch segment length of the stored PSD: 513 bins, 20 Hz apart, 0-10.24 kHz
BAND_EDGES = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 10_240)  # Hz, octave bands taken from the PSD
# Bands demodulated for the envelope spectrum. Defect impacts ring structural resonances; for Set_2 the
# kurtogram picks 6.8-10.2 kHz (Gousseau et al. 2016), so the bands reach up to the Nyquist frequency.
ENVELOPE_BANDS = ((1_000, 4_000), (4_000, 7_000), (7_000, 10_000))
# Harmonics of each defect frequency (features.defect_orders) averaged in the envelope spectrum
DEFECT_HARMONICS = {
    "bpfo": (2, 3, 4),  # not the fundamental: it is in every Set_2 file from the start (balls passing the sensor)
    "bpfi": (1, 2, 3, 4),
    "ball": (1, 2, 3, 4),  # multiples of twice the ball spin frequency: a ball defect hits both races per spin
}
DEFECT_TOLERANCE = 0.02  # search +-2 % around each harmonic: slip puts Set_1 B3's inner-race lines 1.5 % high

# Causal per-channel baseline for the feature model (tabular.py). Each channel is compared with its
# own level over files [BASELINE_START, BASELINE_START + BASELINE_FILES), which are healthy in every test.
BASELINE_START = 200  # Set_1's level steps up 1.2-1.6 dB at file 156, after a 148-hour recording gap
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
# Tests the feature model leaves out unless told otherwise. Set_3 doesn't match its documentation (4,448 files
# documented, 6,324 in the archive; no fault signature in the documented part), and training on it made the
# Set_1 predictions 0.06-0.10 worse in leave-one-test-out (EXPERIMENTS.md, 2026-12-02).
EXCLUDED_SETS = ("Set_3",)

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
