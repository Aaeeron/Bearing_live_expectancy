import numpy as np
import pytest

from bearing_rul.config import FS, MAX_FREQUENCY, NPERSEG, SHAFT_HZ
from bearing_rul.features import (
    calculate_features,
    create_spectrogram,
    defect_orders,
    envelope_features,
    psd_frequencies,
    welch_psd_db,
)


def test_spectrogram_shape_for_a_full_snapshot():
    # 20,480 points: one bin per FS / NPERSEG Hz up to MAX_FREQUENCY, 79 half-overlapping time frames
    spec = create_spectrogram(np.random.default_rng(0).standard_normal(20_480))
    assert spec.shape == (int(MAX_FREQUENCY // (FS / NPERSEG)) + 1, 79)


def test_features_of_a_sine():
    t = np.arange(20_000) / 20_000
    features = calculate_features(np.sin(2 * np.pi * 50 * t))
    assert abs(features["rms"] - 1 / np.sqrt(2)) < 1e-3
    assert abs(features["crest_factor"] - np.sqrt(2)) < 1e-3
    assert abs(features["kurtosis"] - 1.5) < 1e-2


def test_defect_frequencies_match_the_published_values():
    # Rexnord ZA-2115 at 2000 rpm: BPFO 236.4 Hz, BPFI 296.9 Hz, 2 x BSF 279.8 Hz
    hz = {defect: order * SHAFT_HZ for defect, order in defect_orders().items()}
    assert hz == pytest.approx({"bpfo": 236.4, "bpfi": 296.9, "ball": 279.8}, abs=0.1)


def _impacts(rate_hz, resonance_hz=3_000, n=20_480):
    """Decaying bursts at a fixed rate ringing a resonance: what a local bearing defect does to the signal."""
    x = np.zeros(n)
    ring = np.exp(-np.arange(200) / 20) * np.sin(2 * np.pi * resonance_hz * np.arange(200) / FS)
    for start in (np.arange(0, n / FS, 1 / rate_hz) * FS).astype(int):
        m = min(n - start, len(ring))
        x[start:start + m] += ring[:m]
    return x / x.std()


def _strongest_band(features):
    """Each defect's value in its strongest envelope band."""
    return {defect: max(v for k, v in features.items() if k.startswith(f"env_{defect}_")) for defect in defect_orders()}


@pytest.mark.parametrize("defect", ["bpfo", "bpfi", "ball"])
@pytest.mark.parametrize("resonance_hz", [3_000, 8_500])
def test_envelope_names_the_defect_before_the_rms_moves(defect, resonance_hz):
    noise = np.random.default_rng(0).standard_normal(20_480)
    quiet = _strongest_band(envelope_features(noise))
    assert all(value < 10 for value in quiet.values())

    signal = noise + 0.3 * _impacts(defect_orders()[defect] * SHAFT_HZ, resonance_hz)  # RMS up only ~4 %
    assert np.sqrt(np.mean(signal**2)) / np.sqrt(np.mean(noise**2)) < 1.05
    found = _strongest_band(envelope_features(signal))
    assert found[defect] > quiet[defect] + 5
    assert found[defect] > max(value for other, value in found.items() if other != defect) + 5


def test_welch_psd_puts_a_sine_at_its_frequency():
    t = np.arange(20_480) / FS
    psd = welch_psd_db(np.sin(2 * np.pi * 1_000 * t))
    assert psd.shape == (513,)
    assert abs(psd_frequencies()[np.argmax(psd)] - 1_000) < 20
