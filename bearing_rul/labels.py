"""Degradation-onset detection and RUL labels.

A failing bearing is labelled 1.0 until its detected onset, then declines
linearly to 0.0 at the last file. Bearings that never failed keep 1.0 (their
true RUL is censored).
"""

import numpy as np
import pandas as pd

from .config import (
    BASELINE_FRACTION,
    FAILING_BEARINGS,
    FALLBACK_FRACTION,
    ONSET_K,
    PERSISTENCE,
    SMOOTH_WINDOW,
)


def smooth(rms):
    """Moving average over SMOOTH_WINDOW files, to suppress isolated spikes."""
    rms = np.asarray(rms, dtype=np.float64)
    if SMOOTH_WINDOW <= 1:
        return rms
    kernel = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW
    return np.convolve(rms, kernel, mode="same")


def onset_threshold(rms_smooth):
    """Length of the healthy-baseline window and the alarm threshold."""
    n_base = max(5, int(len(rms_smooth) * BASELINE_FRACTION))
    baseline = rms_smooth[:n_base]
    sigma = float(np.std(baseline)) + 1e-12
    return n_base, float(np.mean(baseline)) + ONSET_K * sigma


def detect_onset(rms_series):
    """First file index after the baseline window where the smoothed RMS stays
    above the threshold for PERSISTENCE consecutive files, or None."""
    rms_smooth = smooth(rms_series)
    n = len(rms_smooth)
    if n < PERSISTENCE + 5:
        return None

    n_base, threshold = onset_threshold(rms_smooth)
    above = rms_smooth > threshold
    for i in range(n_base, n - PERSISTENCE + 1):
        if np.all(above[i : i + PERSISTENCE]):
            return i
    return None


def rul_from_onset(number_of_files, onset_idx):
    """1.0 before the onset, then linear from 1.0 down to 0.0 at the last file."""
    rul = np.ones(number_of_files, dtype=np.float64)
    total_degrading = number_of_files - 1 - onset_idx
    if total_degrading <= 0:
        return rul
    idx = np.arange(onset_idx, number_of_files)
    rul[onset_idx:] = (number_of_files - 1 - idx) / total_degrading
    return rul


def bearing_trajectory(per_file_rms):
    """Bearing-level RMS per file: max over the bearing's channels, gaps interpolated.

    per_file_rms maps file_index -> list of RMS values (one per channel).
    """
    traj = np.full(max(per_file_rms) + 1, np.nan)
    for file_index, values in per_file_rms.items():
        traj[file_index] = np.max(values)
    return pd.Series(traj).interpolate(limit_direction="both").to_numpy()


def find_onsets(rms_trajectories, log=print):
    """Onset file index for every failing (dataset, bearing_id) key."""
    onsets = {}
    for (dataset, bearing_id), per_file in sorted(rms_trajectories.items()):
        if bearing_id not in FAILING_BEARINGS.get(dataset, set()):
            continue
        traj = bearing_trajectory(per_file)
        n_files = len(traj)
        onset = detect_onset(traj)
        if onset is None:
            onset = int(n_files * FALLBACK_FRACTION)
            log(f"{dataset} B{bearing_id}: no onset detected, fallback index {onset}/{n_files}")
        else:
            log(f"{dataset} B{bearing_id}: onset at file {onset}/{n_files} ({onset / n_files:.0%} of life)")
        onsets[(dataset, bearing_id)] = onset
    return onsets


def assign_labels(records, rms_trajectories, onsets):
    """Add normalized_rul, rul_measurements and health_state to each record, in place."""
    curves = {
        key: rul_from_onset(max(rms_trajectories[key]) + 1, onset) for key, onset in onsets.items()
    }
    for rec in records:
        key = (rec["dataset"], rec["bearing_id"])
        if rec["is_failing"] and key in curves:
            fi = rec["file_index"]
            rec["normalized_rul"] = float(curves[key][fi])
            rec["rul_measurements"] = int(rec["number_of_files"] - 1 - fi)
            rec["health_state"] = "degrading" if fi >= onsets[key] else "healthy_phase"
        else:
            rec["normalized_rul"] = 1.0
            rec["rul_measurements"] = np.nan
            rec["health_state"] = "healthy"
    return records
