"""labels.csv + spectrogram PNGs -> tf.data datasets."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DRIVE_ROOT, SPLITS
from .labels import FEATURE_COLUMNS, label_records

# Prefixes found in labels.csv files written by the notebook (absolute paths)
OLD_PREFIXES = ("/content/rul_dataset", f"{DRIVE_ROOT}/rul_dataset")


def resolve_image_path(image_path, data_dir):
    """Map a labels.csv image_path (relative, or an old absolute Colab path) into data_dir.

    A copy inside data_dir wins over the original absolute path, so a dataset
    unzipped to the VM's disk isn't read over the much slower Drive mount.
    """
    path = str(image_path).strip()
    if not Path(path).is_absolute():
        return str(Path(data_dir) / path)
    for prefix in OLD_PREFIXES:
        if path.startswith(prefix):
            local = Path(data_dir) / path[len(prefix) :].lstrip("/")
            if local.exists():
                return str(local)
    return path


def load_table(data_dir, relabel=True):
    """data_dir/labels.csv with current labels and a split column, minus the sensor-dropout rows.

    With relabel (the default) the labels are recomputed from the per-row
    features using the current labels.py, so a dataset zip built with older
    labelling code can't silently train on stale labels. A labels.csv without
    those features (the notebook's old format) keeps its stored labels.
    """
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "labels.csv")
    if relabel and set(FEATURE_COLUMNS) <= set(df.columns):
        df, _ = label_records(df)
        print("Labels recomputed from the stored features with the current bearing_rul/labels.py")
    if "sensor_dropout" in df.columns and df["sensor_dropout"].astype(bool).any():
        dropout = df["sensor_dropout"].astype(bool)
        print(f"Dropping {int(dropout.sum())} rows recorded after the sensor went silent")
        df = df.loc[~dropout].reset_index(drop=True)

    missing = {"dataset", "normalized_rul"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in labels.csv: {sorted(missing)}")

    df["split"] = df["dataset"].map(SPLITS)
    if df["split"].isna().any():
        raise ValueError(f"No split for datasets: {df.loc[df['split'].isna(), 'dataset'].unique().tolist()}")

    df["normalized_rul"] = pd.to_numeric(df["normalized_rul"], errors="coerce")
    if df["normalized_rul"].isna().any() or not df["normalized_rul"].between(0.0, 1.0).all():
        raise ValueError("normalized_rul must be numeric and inside [0, 1].")
    return df


def load_labels(data_dir, rul_cap=1.0, relabel=True):
    """The CNN's rows: load_table plus image paths and a target; returns (train_df, valid_df, test_df).

    The training target ("target" column) is normalized_rul capped at rul_cap
    and rescaled to [0, 1]. The onset labels already stay at 1.0 until
    degradation starts, so the default cap of 1.0 leaves them as they are. A
    lower cap only makes sense for the old labels that fall linearly from the
    first file; on onset labels it would also flatten the start of every
    degradation phase.
    """
    df = load_table(data_dir, relabel=relabel)
    if "image_path" not in df.columns:
        raise ValueError(f"{data_dir}/labels.csv has no image_path column: built with --no-images?")
    df["target"] = np.minimum(df["normalized_rul"], rul_cap) / rul_cap

    df["image_path"] = [resolve_image_path(p, data_dir) for p in df["image_path"]]
    exists = df["image_path"].map(lambda p: Path(p).is_file() and Path(p).stat().st_size > 0)
    if not exists.all():
        print(f"WARNING: dropping {int((~exists).sum())} rows with missing or empty images, "
              f"e.g. {df.loc[~exists, 'image_path'].iloc[0]}")
        df = df.loc[exists].reset_index(drop=True)

    splits = tuple(df.loc[df["split"] == name].reset_index(drop=True) for name in ("train", "valid", "test"))
    if any(part.empty for part in splits):
        raise ValueError("At least one of train/valid/test is empty.")
    return splits


def make_rul_dataset(frame, img_size=(224, 224), batch_size=32, training=False, cache=True, seed=42,
                     shuffle_buffer=2048, augment=False):
    """Batched (image, target) pairs with images scaled to [0, 1].

    augment adds random brightness and contrast to training images. It is off
    by default: on a colour-mapped spectrogram those shifts mimic a change in
    vibration energy of roughly 10-15 dB, about the size of the change that
    degradation itself causes, so they blur the signal the model needs.
    """
    import tensorflow as tf  # imported here so load_labels works (and tests run) without TensorFlow

    ds = tf.data.Dataset.from_tensor_slices(
        (frame["image_path"].to_numpy(), frame["target"].to_numpy(dtype=np.float32))
    )

    def decode_and_resize(path, target):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, img_size, method="lanczos3", antialias=True)
        image = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
        image.set_shape([img_size[0], img_size[1], 3])
        return image, tf.reshape(tf.cast(target, tf.float32), (1,))

    def normalize(image, target):
        image = tf.cast(image, tf.float32) / 255.0
        if training and augment:
            image = tf.image.random_brightness(image, max_delta=0.1)
            image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
            image = tf.clip_by_value(image, 0.0, 1.0)
        return image, target

    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(frame), shuffle_buffer), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
