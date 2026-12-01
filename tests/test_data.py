import numpy as np
import pandas as pd

from bearing_rul.data import load_labels, resolve_image_path


def test_old_absolute_drive_paths_map_into_data_dir(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"x")
    local = str(tmp_path / "images" / "a.png")

    old_drive_path = "/content/drive/MyDrive/Colab Notebooks/rul_dataset/images/a.png"
    assert resolve_image_path(old_drive_path, tmp_path) == local
    assert resolve_image_path("images/a.png", tmp_path) == local


def _write_dataset(tmp_path, rows):
    (tmp_path / "images").mkdir()
    for i, row in enumerate(rows):
        (tmp_path / "images" / f"{i}.png").write_bytes(b"x")
        row["image_path"] = f"images/{i}.png"
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)


def test_rul_cap_rescales_the_target(tmp_path):
    rows = [{"dataset": d, "normalized_rul": r} for d, r in [("Set_1", 1.0), ("Set_1", 0.35), ("Set_2", 0.0), ("Set_3", 0.7)]]
    _write_dataset(tmp_path, rows)

    train, valid, test = load_labels(tmp_path, rul_cap=0.7)
    assert train["target"].tolist() == [1.0, 0.5]
    assert valid["target"].tolist() == [0.0]
    assert test["target"].tolist() == [1.0]

    train, _, _ = load_labels(tmp_path)  # default: no cap, target == label
    assert train["target"].tolist() == [1.0, 0.35]


def test_stale_labels_are_recomputed_from_features(tmp_path):
    # labels.csv says 0.5 everywhere; the features say bearing 1 of Set_2 fails late
    n = 60
    rms = 1.0 + 0.01 * np.random.default_rng(4).standard_normal(n)
    rms[40:] += np.linspace(0.5, 3.0, n - 40)
    rows = []
    for dataset in ("Set_1", "Set_2", "Set_3"):
        rows += [
            {"dataset": dataset, "bearing_id": 1 if dataset == "Set_2" else 2, "file_index": i, "rms": r,
             "is_failing": dataset == "Set_2", "number_of_files": n, "normalized_rul": 0.5}
            for i, r in enumerate(rms)
        ]
    _write_dataset(tmp_path, rows)

    train, valid, _ = load_labels(tmp_path)
    assert (train["target"] == 1.0).all()  # Set_1 bearing 2 never failed
    assert valid["target"].iloc[0] == 1.0 and valid["target"].iloc[-1] == 0.0
    assert set(valid["health_state"]) == {"healthy_phase", "degrading"}
