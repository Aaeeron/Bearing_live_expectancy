"""Condition-monitoring features, spectra and spectrograms for one vibration snapshot."""

import numpy as np
from scipy.signal import spectrogram, welch
from scipy.stats import kurtosis

from .config import (
    CONTACT_ANGLE_DEG,
    DEFECT_HARMONICS,
    DEFECT_TOLERANCE,
    ENVELOPE_BANDS,
    FS,
    MAX_FREQUENCY,
    NPERSEG,
    PITCH_DIAMETER,
    PSD_NPERSEG,
    ROLLER_DIAMETER,
    ROLLERS_PER_ROW,
    SHAFT_HZ,
)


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


def psd_frequencies():
    """Frequencies (Hz) of the values welch_psd_db returns."""
    return np.fft.rfftfreq(PSD_NPERSEG, 1.0 / FS)


def welch_psd_db(signal):
    """Power spectral density in dB over 0-10 kHz (Welch, PSD_NPERSEG // 2 + 1 values).

    A snapshot is one second at constant speed, so the spectrogram's 79 time
    frames are 79 noisy estimates of the same spectrum; Welch averages them.
    """
    _, power = welch(np.asarray(signal, dtype=np.float64), fs=FS, nperseg=PSD_NPERSEG,
                     noverlap=PSD_NPERSEG // 2, scaling="density")
    return 10.0 * np.log10(power + 1e-20)


def defect_orders():
    """Defect frequencies of the IMS bearings in shaft orders (multiples of the shaft frequency).

    bpfo and bpfi are the rates at which rollers pass a point on the outer and
    inner race; ball is twice the ball spin frequency, the rate at which a ball
    defect strikes a race. At 2000 rpm: 236.4, 296.9 and 279.8 Hz.
    """
    ratio = ROLLER_DIAMETER / PITCH_DIAMETER * np.cos(np.radians(CONTACT_ANGLE_DEG))
    return {
        "bpfo": ROLLERS_PER_ROW / 2 * (1 - ratio),
        "bpfi": ROLLERS_PER_ROW / 2 * (1 + ratio),
        "ball": PITCH_DIAMETER / ROLLER_DIAMETER * (1 - ratio**2),
    }


def envelope_spectra(signal, bands=ENVELOPE_BANDS):
    """{band: (frequencies, amplitudes)}: amplitude spectrum of the envelope of each frequency band.

    A local defect makes the rollers hit it at a fixed rate, and each impact
    rings the structure at kHz frequencies. The envelope of that band repeats
    at the impact rate, so the defect shows up as a line at its defect
    frequency, even while it is far too weak to change the RMS.

    Band-pass and Hilbert transform are done in one step: keeping only the
    band's positive frequencies (doubled) of the FFT gives the analytic signal
    of the band-passed snapshot, whose magnitude is the envelope.
    """
    signal = np.asarray(signal, dtype=np.float64)
    spectrum = np.fft.fft(signal - signal.mean())
    frequencies = np.fft.fftfreq(len(signal), 1.0 / FS)
    window = np.hanning(len(signal))
    envelope_frequencies = np.fft.rfftfreq(len(signal), 1.0 / FS)
    spectra = {}
    for low, high in bands:
        in_band = (frequencies >= low) & (frequencies <= high)
        envelope = np.abs(np.fft.ifft(np.where(in_band, 2.0 * spectrum, 0.0)))
        envelope -= envelope.mean()
        spectra[(low, high)] = (envelope_frequencies, np.abs(np.fft.rfft(envelope * window)))
    return spectra


def envelope_column(defect, band):
    """Column name of one defect's envelope feature in one band, e.g. env_bpfo_7_10k_db."""
    return f"env_{defect}_{band[0] // 1000}_{band[1] // 1000}k_db"


def envelope_features(signal):
    """How far each defect's harmonics stand out of each band's envelope spectrum, in dB.

    The value is the mean of the largest amplitude near each harmonic in
    DEFECT_HARMONICS, relative to the median amplitude between 10 Hz and
    1.5 kHz. Noise alone gives about 6-9 dB; a defect line adds to that.
    """
    orders = defect_orders()
    features = {}
    for band, (frequencies, amplitudes) in envelope_spectra(signal).items():
        floor = np.median(amplitudes[(frequencies >= 10) & (frequencies <= 1_500)]) + 1e-20
        for defect, harmonics in DEFECT_HARMONICS.items():
            peaks = []
            for k in harmonics:
                target = k * orders[defect] * SHAFT_HZ
                near = np.abs(frequencies - target) <= DEFECT_TOLERANCE * target
                peaks.append(amplitudes[near].max() if near.any() else floor)
            features[envelope_column(defect, band)] = float(20.0 * np.log10(np.mean(peaks) / floor))
    return features
