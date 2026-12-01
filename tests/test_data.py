import pandas as pd

from bearing_rul.data import load_labels, resolve_image_path


def test_old_absolute_drive_paths_map_into_data_dir(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"x")
    local = str(tmp_path / "images" / "a.png")

    old_drive_path = "/content/drive/MyDrive/Colab Notebooks/rul_dataset/images/a.png"
    assert resolve_image_path(old_drive_path, tmp_path) == local
    assert resolve_image_path("images/a.png", tmp_path) == local


def test_load_labels_caps_and_rescales_the_target(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i, (dataset, rul) in enumerate([("Set_1", 1.0), ("Set_1", 0.35), ("Set_2", 0.0), ("Set_3", 0.7)]):
        (tmp_path / "images" / f"{i}.png").write_bytes(b"x")
        rows.append({"image_path": f"images/{i}.png", "dataset": dataset, "normalized_rul": rul})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)

    train, valid, test = load_labels(tmp_path, rul_cap=0.7)
    assert train["target"].tolist() == [1.0, 0.5]
    assert valid["target"].tolist() == [0.0]
    assert test["target"].tolist() == [1.0]
