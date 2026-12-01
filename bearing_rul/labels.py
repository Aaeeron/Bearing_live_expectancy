"""Degradation-onset detection and RUL labels.

A failing bearing is labelled 1.0 until its detected onset, then declines
linearly to 0.0 at the last file. Bearings that never failed keep 1.0 (their
true RUL is censored).
"""

import numpy as np
import pandas as pd

from .config import (
    BASELINE_FRACTION,
    DROPOUT_FRACTION,
    FAILING_BEARINGS,
    FALLBACK_FRACTION,
    MIN_RELATIVE_RISE,
    ONSET_K,
    PERSISTENCE,
    SMOOTH_WINDOW,
)


def smooth(rms):
    """Centered rolling median over SMOOTH_WINDOW files.

    A median ignores bursts of spikes (Set_1 B4 has a cluster around file 955
    that a mean turned into a false onset). The ends use only the values that
    exist; np.convolve(mode="same") used to pad with zeros, dragging the first
    and last values toward 0.
    """
    rms = np.asarray(rms, dtype=np.float64)
    if SMOOTH_WINDOW <= 1:
        return rms
    return pd.Series(rms).rolling(SMOOTH_WINDOW, center=True, min_periods=1).median().to_numpy()


def onset_threshold(rms_smooth):
    """Length of the healthy-baseline window and the alarm threshold.

    The baseline uses the median and MAD instead of mean and std: Set_1 has a
    step in vibration level around file 150 and Set_1 B4 has isolated spikes,
    and both inflated the std enough to hide B3's degradation until 98% of
    life. The minimum relative rise keeps a very quiet baseline (Set_3) from
    flagging a tiny drift as degradation, which put Set_3 B3's onset at 56%
    although its RMS only starts rising at about 94%.
    """
    n_base = max(5, int(len(rms_smooth) * BASELINE_FRACTION))
    baseline = rms_smooth[:n_base]
    median = float(np.median(baseline))
    robust_sigma = 1.4826 * float(np.median(np.abs(baseline - median))) + 1e-12
    return n_base, max(median + ONSET_K * robust_sigma, median * (1 + MIN_RELATIVE_RISE))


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
        key = (rec["dataset"], int(rec["bearing_id"]))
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


# Per-row columns that labelling needs; build_dataset writes all of them to labels.csv.
FEATURE_COLUMNS = ("dataset", "bearing_id", "file_index", "rms", "is_failing", "number_of_files")


def rms_trajectories_from_frame(frame):
    """{(dataset, bearing_id): {file_index: [rms per channel]}} from one-row-per-file-x-channel data."""
    trajectories = {}
    for (dataset, bearing_id, file_index), rms in frame.groupby(["dataset", "bearing_id", "file_index"])["rms"]:
        trajectories.setdefault((dataset, int(bearing_id)), {})[int(file_index)] = rms.tolist()
    return trajectories


def label_records(frame, log=print):
    """Recompute the labels of a features frame with the current labelling code.

    Labels depend only on per-row features (RMS etc.), never on the images,
    so changing the labelling doesn't require regenerating any spectrogram.
    Returns (labelled copy of frame, {(dataset, bearing_id): onset file index}).
    """
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Can't relabel: missing columns {sorted(missing)}")
    trajectories = rms_trajectories_from_frame(frame)
    onsets = find_onsets(trajectories, log=log)
    labelled = pd.DataFrame(assign_labels(frame.to_dict("records"), trajectories, onsets))

    # The last file or two of Set_2 and Set_3 are near-silent (sensor or rig stopped at
    # failure). Flag them so they aren't used as "RUL 0 looks like silence" examples.
    baseline = {}
    for key, per_file in trajectories.items():
        traj = bearing_trajectory(per_file)
        baseline[key] = float(np.median(traj[: max(5, int(len(traj) * BASELINE_FRACTION))]))
    reference = np.array([baseline[(d, int(b))] for d, b in zip(labelled["dataset"], labelled["bearing_id"])])
    labelled["sensor_dropout"] = labelled["rms"].to_numpy() < DROPOUT_FRACTION * reference
    return labelled, onsets


def machine_level_labels(frame):
    """Give every channel of a test the test's RUL instead of its own bearing's.

    The sensors can't tell which bearing is failing: near the end of each test
    the neighbours pick up the failing bearing's vibration (Gousseau et al.
    2016), yet bearing-level labels call them healthy. Here the test's onset is
    its first failing bearing's onset, and every channel's RUL is 1.0 until
    then and falls linearly to 0.0 at the test's last file. The bearing-level
    columns are kept as bearing_rul and bearing_health_state.
    """
    frame = frame.copy()
    frame["bearing_rul"] = frame["normalized_rul"]
    frame["bearing_health_state"] = frame["health_state"]
    onsets = frame.loc[frame["health_state"] == "degrading"].groupby("dataset")["file_index"].min()
    for dataset, rows in frame.groupby("dataset"):
        n_files = int(rows["number_of_files"].iloc[0])
        if dataset not in onsets:
            continue
        curve = rul_from_onset(n_files, int(onsets[dataset]))
        frame.loc[rows.index, "normalized_rul"] = curve[rows["file_index"].to_numpy()]
        frame.loc[rows.index, "health_state"] = np.where(rows["file_index"] >= onsets[dataset], "degrading",
                                                         "healthy_phase")
    return frame
