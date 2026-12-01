import numpy as np

from bearing_rul.features import calculate_features, create_spectrogram, envelope_features, psd_frequencies, welch_psd_db


def test_spectrogram_shape_for_a_full_snapshot():
    # 20,480 points at 20 kHz: 52 frequency bins up to 2 kHz, 79 time frames
    spec = create_spectrogram(np.random.default_rng(0).standard_normal(20_480))
    assert spec.shape == (52, 79)


def test_features_of_a_sine():
    t = np.arange(20_000) / 20_000
    features = calculate_features(np.sin(2 * np.pi * 50 * t))
    assert abs(features["rms"] - 1 / np.sqrt(2)) < 1e-3
    assert abs(features["crest_factor"] - np.sqrt(2)) < 1e-3
    assert abs(features["kurtosis"] - 1.5) < 1e-2


def _impacts(rate_hz, n=20_480, fs=20_000, resonance_hz=3_000):
    """Decaying 3 kHz bursts at a fixed rate: what a local bearing defect does to the signal."""
    x = np.zeros(n)
    ring = np.exp(-np.arange(200) / 20) * np.sin(2 * np.pi * resonance_hz * np.arange(200) / fs)
    for start in (np.arange(0, n / fs, 1 / rate_hz) * fs).astype(int):
        m = min(n - start, len(ring))
        x[start:start + m] += ring[:m]
    return x / x.std()


def test_envelope_finds_an_outer_race_defect_before_the_rms_moves():
    noise = np.random.default_rng(0).standard_normal(20_480)
    quiet = envelope_features(noise)
    assert all(value < 10 for value in quiet.values())

    signal = noise + 0.3 * _impacts(236.4)  # BPFO; raises the RMS by only 4 %
    assert np.sqrt(np.mean(signal**2)) / np.sqrt(np.mean(noise**2)) < 1.05
    defect = envelope_features(signal)
    assert defect["env_bpfo_db"] > quiet["env_bpfo_db"] + 5
    assert defect["env_bpfo_db"] > max(defect["env_bpfi_db"], defect["env_bsf_db"]) + 5


def test_welch_psd_puts_a_sine_at_its_frequency():
    t = np.arange(20_480) / 20_000
    psd = welch_psd_db(np.sin(2 * np.pi * 1_000 * t))
    assert psd.shape == (513,)
    assert abs(psd_frequencies()[np.argmax(psd)] - 1_000) < 20
