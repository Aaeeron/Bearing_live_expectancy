import numpy as np

from bearing_rul.features import calculate_features, create_spectrogram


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
