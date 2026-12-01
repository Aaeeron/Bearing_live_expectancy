import numpy as np
import pandas as pd

from bearing_rul.config import FS
from bearing_rul.features import psd_frequencies, welch_psd_db
from bearing_rul.tabular import ENVELOPE_COLUMNS, band_names, band_powers_db, relative_features


def test_band_powers_put_a_sine_in_its_band():
    t = np.arange(20_480) / FS
    bands = band_powers_db(welch_psd_db(2.0 * np.sin(2 * np.pi * 1_000 * t))[None, :])[0]
    loudest = band_names()[int(np.argmax(bands))]
    assert loudest == "band_800_1600"
    assert abs(bands.max() - 10 * np.log10(2.0)) < 0.5  # power of a sine with amplitude 2 is 2


def _two_channels(n=60, step_at=40, step_db=6.0):
    """Two channels of different loudness; channel 0 gets louder by step_db at step_at."""
    rows, spectra = [], []
    flat_spectrum = np.full(len(psd_frequencies()), -60.0)
    for dataset, level_db in (("Set_1", 0.0), ("Set_2", -10.0)):
        for i in range(n):
            db = level_db + (step_db if dataset == "Set_1" and i >= step_at else 0.0)
            spectra.append(flat_spectrum + db)
            rows.append({"dataset": dataset, "bearing_id": 1, "channel": 0, "file_index": i,
                         "psd_row": len(spectra) - 1, "rms": 10 ** (db / 20), "peak": 3 * 10 ** (db / 20),
                         "peak_to_peak": 6 * 10 ** (db / 20), "kurtosis": 3.0, "crest_factor": 3.0,
                         **{column: 7.0 for column in ENVELOPE_COLUMNS}})
    return pd.DataFrame(rows), np.array(spectra)


def test_features_are_relative_to_each_channels_baseline():
    table, psd = _two_channels()
    rows, features = relative_features(table, psd, baseline_start=5, baseline_files=10, window=1)

    assert rows["file_index"].min() == 15  # no baseline yet before file 15
    quiet = features[(rows["dataset"] == "Set_2") | (rows["file_index"] < 40)]
    assert np.allclose(quiet.to_numpy(), 0.0, atol=1e-6)  # the 10 dB between the channels is gone
    louder = features[(rows["dataset"] == "Set_1") & (rows["file_index"] >= 40)]
    assert np.allclose(louder[["rms_db", "band_400_800", "band_6400_10240"]], 6.0, atol=1e-6)
    assert np.allclose(features[["env_bpfo_db", "env_max_db"]], 0.0)  # flat envelope features stay at 0
    assert not set(ENVELOPE_COLUMNS) & set(features.columns)  # the model sees each defect's strongest band


def test_smoothing_only_looks_back():
    table, psd = _two_channels()
    rows, features = relative_features(table, psd, baseline_start=5, baseline_files=10, window=5)
    rms = features.loc[rows["dataset"] == "Set_1", "rms_db"].to_numpy()
    files = rows.loc[rows["dataset"] == "Set_1", "file_index"].to_numpy()
    assert np.allclose(rms[files < 42], 0.0)  # a centred window would show the step from file 38
    assert np.allclose(rms[files >= 42], 6.0)  # three of the last five files are past the step


def test_balanced_tests_carry_equal_weight():
    from train_features import sample_weights

    rows = pd.DataFrame({"dataset": ["Set_1"] * 2 + ["Set_3"] * 8,
                         "health_state": ["degrading", "healthy"] + ["healthy"] * 7 + ["degrading"]})
    weights = sample_weights(rows, "2", balance_tests=True)
    per_test = pd.Series(weights).groupby(rows["dataset"]).sum()
    assert np.allclose(per_test, per_test.mean()) and np.isclose(weights.sum(), 2 + 1 + 7 + 2)
    assert np.isclose(weights[0], 2 * weights[1])  # the degrading weight still applies within a test
