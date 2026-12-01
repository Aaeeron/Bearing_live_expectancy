"""Constants for the IMS dataset and the RUL pipeline (values taken from IMS.ipynb)."""

FS = 20_000  # sampling rate, Hz
NPERSEG = 512  # spectrogram window length
MAX_FREQUENCY = 2_000  # Hz kept in the spectrogram images

# Degradation-onset detection on a bearing's RMS trajectory
BASELINE_FRACTION = 0.20  # first 20 % of the run defines the healthy baseline
ONSET_K = 3.0  # threshold = baseline mean + K * baseline std
SMOOTH_WINDOW = 5  # moving-average window on RMS, in files
PERSISTENCE = 5  # RMS must stay above the threshold this many files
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
