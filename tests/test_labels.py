import numpy as np

from bearing_rul.labels import assign_labels, detect_onset, find_onsets, rul_from_onset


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
