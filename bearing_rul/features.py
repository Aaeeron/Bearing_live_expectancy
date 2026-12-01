"""Condition-monitoring features and spectrograms for one vibration snapshot."""

import numpy as np
from scipy.signal import spectrogram
from scipy.stats import kurtosis

from .config import FS, MAX_FREQUENCY, NPERSEG


def calculate_features(signal):
    """Scalar features of one channel's snapshot."""
    signal = np.asarray(signal, dtype=np.float32)
    rms = np.sqrt(np.mean(np.square(signal)))
    peak = np.max(np.abs(signal))
    return {
        "rms": float(rms),
        "std": float(np.std(signal)),
        "peak": float(peak),
        "peak_to_peak": float(np.ptp(signal)),
        "crest_factor": float(peak / (rms + 1e-8)),
        "kurtosis": float(kurtosis(signal, fisher=False, bias=False)),
    }


def create_spectrogram(signal):
    """Log-power spectrogram in dB, frequencies up to MAX_FREQUENCY.

    Returns an array of shape (frequency_bins, time_frames): (52, 79) for a
    20,480-point snapshot.
    """
    signal = np.asarray(signal, dtype=np.float32)
    frequencies, _, power = spectrogram(
        signal - np.mean(signal),
        fs=FS,
        nperseg=NPERSEG,
        noverlap=NPERSEG // 2,
        scaling="density",
        mode="psd",
    )
    power_db = 10.0 * np.log10(power + 1e-12)
    return power_db[frequencies <= MAX_FREQUENCY, :]
