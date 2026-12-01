"""Per-row features for the gradient-boosting model, relative to each channel's own early life.

The raw features differ between the three test rigs by more than degradation
changes them: healthy RMS is about 0.15 in Set_1 and 0.07 in Set_3 (7 dB),
while the degradation onset is a rise of 10 % (0.8 dB). Comparing every
channel with its own baseline takes the rig and the sensor out of the picture.

The baseline is causal: the median over files [start, start + n_files), early
in every run and before any onset. Rows before the end of that window have no
baseline yet and are dropped. Then each feature is smoothed with a trailing
median over the last `window` files of its channel, which only looks back.
"""

import numpy as np
import pandas as pd

from .config import BAND_EDGES, BASELINE_FILES, BASELINE_START, DEFECT_FREQUENCIES
from .features import psd_frequencies

CHANNEL_KEY = ["dataset", "bearing_id", "channel"]
LEVEL_COLUMNS = ("rms", "peak", "peak_to_peak")  # amplitudes, compared in dB
SHAPE_COLUMNS = ("kurtosis", "crest_factor")  # dimensionless, compared as differences
ENVELOPE_COLUMNS = tuple(f"env_{name}_db" for name in DEFECT_FREQUENCIES)  # already in dB


def band_names(edges=BAND_EDGES):
    return [f"band_{lo}_{hi}" for lo, hi in zip(edges[:-1], edges[1:])]


def band_powers_db(psd_db, edges=BAND_EDGES):
    """Power (dB) in each frequency band, from rows of welch_psd_db spectra."""
    frequencies = psd_frequencies()
    power = 10.0 ** (np.asarray(psd_db, dtype=np.float64) / 10.0)
    bin_width = frequencies[1] - frequencies[0]
    bands = np.empty((len(power), len(edges) - 1))
    for j, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        in_band = (frequencies >= low) & (frequencies < high)
        bands[:, j] = 10.0 * np.log10(power[:, in_band].sum(axis=1) * bin_width + 1e-30)
    return bands


def raw_features(table, psd_db):
    """Per-row features on comparable scales (dB or dimensionless), before the baseline is removed."""
    raw = pd.DataFrame(index=table.index)
    for column in LEVEL_COLUMNS:
        raw[f"{column}_db"] = 20.0 * np.log10(table[column].to_numpy(dtype=np.float64) + 1e-12)
    for column in SHAPE_COLUMNS + ENVELOPE_COLUMNS:
        raw[column] = table[column].to_numpy(dtype=np.float64)
    bands = band_powers_db(np.asarray(psd_db)[table["psd_row"].to_numpy()])
    for j, name in enumerate(band_names()):
        raw[name] = bands[:, j]
    return raw


def relative_features(table, psd_db, baseline_start=BASELINE_START, baseline_files=BASELINE_FILES, window=10,
                      relative=True):
    """(rows, features): every raw feature minus its channel's baseline median, smoothed over `window` files.

    rows is the part of table after the baseline window; features has one
    column per feature on the same index, plus env_max_db (the strongest of
    the defect frequencies, whatever the type of defect). relative=False keeps
    the raw values (same rows and smoothing), to measure what the baseline buys.
    """
    raw = raw_features(table, psd_db)
    channel = pd.MultiIndex.from_frame(table[CHANNEL_KEY])
    file_index = table["file_index"].to_numpy()
    in_window = (file_index >= baseline_start) & (file_index < baseline_start + baseline_files)

    relative_to = 0.0
    if relative:
        reference = raw[in_window].groupby(channel[in_window]).median().reindex(channel)
        if reference.isna().any().any():
            raise ValueError(f"Some channels have no rows in files [{baseline_start}, {baseline_start + baseline_files})")
        relative_to = reference.to_numpy()
    relative = raw - relative_to

    if window > 1:
        order = np.lexsort((file_index, *[table[key].to_numpy() for key in reversed(CHANNEL_KEY)]))
        ordered = relative.iloc[order]
        smoothed = ordered.groupby(channel[order], sort=False).transform(
            lambda series: series.rolling(window, min_periods=1).median()
        )
        relative = smoothed.reindex(relative.index)

    relative["env_max_db"] = relative[list(ENVELOPE_COLUMNS)].max(axis=1)
    keep = file_index >= baseline_start + baseline_files
    return table.loc[keep], relative.loc[keep]


def monotonic_constraints(feature_names):
    """-1 (predicted RUL may only fall as the feature rises) for level, band and envelope features, else 0."""
    return [0 if name in SHAPE_COLUMNS else -1 for name in feature_names]
