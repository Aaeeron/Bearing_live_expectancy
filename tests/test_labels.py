import numpy as np
import pandas as pd

from bearing_rul.labels import assign_labels, detect_onset, find_onsets, label_records, rul_from_onset, smooth


def test_smoothing_does_not_drag_the_ends_down():
    # np.convolve(mode="same") used to zero-pad, giving 0.6 and 0.8 at each end
    assert np.allclose(smooth(np.ones(20)), 1.0)


def _failing_and_healthy_frame(n=60, onset_at=40):
    """Set_2 rows: bearing 1 (failed) ramps up after onset_at, bearing 2 stays flat."""
    rng = np.random.default_rng(3)
    rows = []
    for bearing in (1, 2):
        rms = 1.0 + 0.01 * rng.standard_normal(n)
        if bearing == 1:
            rms[onset_at:] += np.linspace(0.5, 3.0, n - onset_at)
        rows += [
            {"dataset": "Set_2", "bearing_id": bearing, "file_index": i, "rms": r,
             "is_failing": bearing == 1, "number_of_files": n, "normalized_rul": 0.5}
            for i, r in enumerate(rms)
        ]
    return pd.DataFrame(rows)


def test_label_records_survives_a_csv_round_trip(tmp_path):
    frame = _failing_and_healthy_frame()
    last_failing = frame.index[frame["bearing_id"] == 1][-1]
    frame.loc[last_failing, "rms"] = 0.001  # sensor went silent at failure
    frame.to_csv(tmp_path / "labels.csv", index=False)
    labelled, onsets = label_records(pd.read_csv(tmp_path / "labels.csv"), log=lambda *_: None)

    assert set(onsets) == {("Set_2", 1)} and 38 <= onsets[("Set_2", 1)] <= 42
    failing = labelled[labelled["bearing_id"] == 1].sort_values("file_index")
    assert failing["normalized_rul"].iloc[0] == 1.0 and failing["normalized_rul"].iloc[-1] == 0.0
    assert (labelled.loc[labelled["bearing_id"] == 2, "health_state"] == "healthy").all()
    assert labelled["sensor_dropout"].sum() == 1 and labelled.loc[last_failing, "sensor_dropout"]


def test_onset_ignores_a_short_burst_of_spikes_and_a_tiny_drift():
    rms = 1.0 + 0.005 * np.random.default_rng(5).standard_normal(300)
    rms[100:104] += 0.5  # burst of spikes, like Set_1 B4 around file 955
    rms[150:] += 0.03  # 3 % drift, like Set_3 B3 around file 3500
    rms[260:] += np.linspace(0.3, 2.0, 40)  # real degradation
    assert 258 <= detect_onset(rms) <= 262


def test_rul_is_flat_until_onset_then_linear():
    rul = rul_from_onset(11, onset_idx=5)
    assert np.allclose(rul[:6], 1.0)
    assert np.allclose(rul[5:], np.linspace(1.0, 0.0, 6))


def test_detect_onset_finds_a_step():
    rms = 1.0 + 0.01 * np.random.default_rng(0).standard_normal(100)
    rms[60:] += 1.0
    assert 55 <= detect_onset(rms) <= 62


def test_detect_onset_returns_none_for_a_flat_run():
    rms = 1.0 + 0.01 * np.random.default_rng(1).standard_normal(100)
    assert detect_onset(rms) is None


def test_only_failing_bearings_get_declining_labels():
    # Regression test: the notebook checked bearing_id against the *keys* of
    # FAILING_BEARINGS (dataset names), so no bearing was ever labelled as failing.
    n = 50
    rng = np.random.default_rng(2)
    failing = 1.0 + 0.01 * rng.standard_normal(n)
    failing[30:] += np.linspace(0.5, 3.0, n - 30)
    healthy = 1.0 + 0.01 * rng.standard_normal(n)
    trajectories = {
        ("Set_2", 1): {i: [v] for i, v in enumerate(failing)},  # Set_2 B1 failed
        ("Set_2", 2): {i: [v] for i, v in enumerate(healthy)},
    }

    onsets = find_onsets(trajectories, log=lambda *_: None)
    assert set(onsets) == {("Set_2", 1)}

    records = [
        {"dataset": "Set_2", "bearing_id": b, "is_failing": b == 1, "file_index": i, "number_of_files": n}
        for b in (1, 2)
        for i in range(n)
    ]
    assign_labels(records, trajectories, onsets)
    failing_rul = [r["normalized_rul"] for r in records if r["bearing_id"] == 1]
    assert failing_rul[0] == 1.0 and failing_rul[-1] == 0.0
    assert all(r["normalized_rul"] == 1.0 for r in records if r["bearing_id"] == 2)


def test_machine_level_labels_give_every_channel_the_tests_rul():
    from bearing_rul.labels import machine_level_labels

    labelled, _ = label_records(_failing_and_healthy_frame(), log=lambda *_: None)
    machine = machine_level_labels(labelled)
    by_bearing = machine.pivot(index="file_index", columns="bearing_id", values="normalized_rul")
    assert np.allclose(by_bearing[1], by_bearing[2])  # the healthy neighbour now shares the test's RUL
    assert by_bearing[2].iloc[-1] == 0.0 and (machine["bearing_rul"][machine["bearing_id"] == 2] == 1.0).all()
