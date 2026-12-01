"""Raw IMS folders -> labels.csv (one row per file x channel), psd_db.npy and spectrogram PNGs.

Images and labels are separate steps: build_dataset writes the per-row
features (and the images), and write_labels derives the labels from those
features. A change to the labelling only needs relabel_dataset (seconds), not
a rebuild.

labels.csv holds the raw per-row features: time-domain statistics and the
envelope defect features. psd_db.npy holds each row's power spectrum (row
psd_row of the array). Anything derived from those, like band powers or the
level relative to a channel's baseline, is computed at load time, so it can
change without a rebuild too.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from . import config  # noqa: E402
from .features import calculate_features, create_spectrogram, envelope_features, welch_psd_db  # noqa: E402
from .ims import get_clean_folder_path, list_measurement_files, read_measurement  # noqa: E402
from .labels import (  # noqa: E402
    bearing_trajectory,
    detect_onset,
    label_records,
    onset_threshold,
    rms_trajectories_from_frame,
    smooth,
)


def build_dataset(raw_dir, out_dir, images=True):
    """Write out_dir/labels.csv, psd_db.npy, onset_overview.png and (with images) images/*.png.

    image_path in labels.csv is relative to out_dir, so the folder can be
    zipped and moved (Drive -> Colab VM -> laptop) without rewriting paths.
    Without images the build takes a fraction of the time and the folder is
    small enough to copy to a laptop for the feature model.
    """
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    (image_dir if images else out_dir).mkdir(parents=True, exist_ok=True)
    records, spectra = [], []

    for dataset, folder in config.SET_FOLDERS.items():
        folder_path = get_clean_folder_path(os.path.join(str(raw_dir), folder))
        if not os.path.isdir(folder_path):
            print(f"Skipping {dataset}: folder not found: {folder_path}")
            continue

        file_names = list_measurement_files(folder_path)
        number_of_files = len(file_names)
        if number_of_files == 0:
            print(f"Skipping {dataset}: no files found.")
            continue

        channel_to_bearing = config.BEARING_MAP[dataset]
        failing_bearings = config.FAILING_BEARINGS[dataset]
        print(f"{dataset}: {number_of_files} chronological measurements")

        for file_index, filename in enumerate(tqdm(file_names, desc=dataset)):
            filepath = os.path.join(folder_path, filename)
            try:
                data = read_measurement(filepath)
            except Exception as error:
                print(f"Could not read {filepath}: {error}")
                continue

            for channel in range(data.shape[1]):
                signal = data.iloc[:, channel].to_numpy(dtype=np.float32)
                if not np.all(np.isfinite(signal)):
                    continue

                bearing_id = channel_to_bearing.get(channel, -1)
                record = {}
                if images:
                    image_name = f"{dataset}_b{bearing_id}_ch{channel:02d}_measurement{file_index:06d}.png"
                    plt.imsave(
                        image_dir / image_name,
                        create_spectrogram(signal),
                        cmap="magma",
                        origin="lower",
                        vmin=-120,
                        vmax=20,
                    )
                    record = {"image_path": f"images/{image_name}", "image_name": image_name}
                spectra.append(welch_psd_db(signal).astype(np.float16))
                records.append(
                    {
                        **record,
                        "dataset": dataset,
                        "source_file": filename,
                        "file_index": file_index,
                        "channel": channel,
                        "bearing_id": bearing_id,
                        "is_failing": bearing_id in failing_bearings,
                        "number_of_files": number_of_files,
                        "psd_row": len(spectra) - 1,
                        **calculate_features(signal),
                        **envelope_features(signal),
                    }
                )

    if not records:
        raise RuntimeError(f"No rows were generated. Check that {raw_dir} contains 1st_test/, 2nd_test/, 3rd_test/.")
    np.save(out_dir / "psd_db.npy", np.stack(spectra))
    print(f"\nWrote {len(records):,} rows{f' and images to {image_dir}' if images else ''}")
    return write_labels(pd.DataFrame(records), out_dir)


def write_labels(frame, out_dir):
    """Label a features frame with the current code; write labels.csv and onset_overview.png."""
    out_dir = Path(out_dir)
    labels, onsets = label_records(frame)
    labels["split"] = labels["dataset"].map(config.SPLITS)
    labels.to_csv(out_dir / "labels.csv", index=False)
    plot_onsets(rms_trajectories_from_frame(labels), onsets, out_dir / "onset_overview.png")
    print(f"Labels written to {out_dir / 'labels.csv'}")
    print(labels.groupby(["split", "health_state"]).size().to_string())
    print(f"sensor dropout rows (excluded from training): {int(labels['sensor_dropout'].sum())}")
    return labels


def relabel_dataset(data_dir):
    """Recompute data_dir/labels.csv (and the onset plot) from the features it already holds."""
    return write_labels(pd.read_csv(Path(data_dir) / "labels.csv"), data_dir)


def plot_onsets(rms_trajectories, onsets, path):
    """One panel per failing bearing: RMS trajectory, threshold and detected onset."""
    keys = sorted(onsets)
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 1, figsize=(13, 3.2 * len(keys)), squeeze=False)

    for ax, key in zip(axes[:, 0], keys):
        traj = bearing_trajectory(rms_trajectories[key])
        traj_smooth = smooth(traj)
        n_base, threshold = onset_threshold(traj_smooth)
        onset, n_files = onsets[key], len(traj)
        detected = detect_onset(traj) is not None

        ax.plot(traj, color="tab:blue", alpha=0.35, lw=1.0, label="RMS (raw)")
        ax.plot(traj_smooth, color="tab:blue", lw=1.8, label="RMS (smoothed)")
        ax.axvspan(0, n_base, color="tab:green", alpha=0.08, label="baseline window")
        ax.axhline(threshold, color="tab:orange", ls="--", lw=1.4,
                   label=f"threshold (median + max({config.ONSET_K:g} MAD-σ, {config.MIN_RELATIVE_RISE:.0%}))")
        ax.axvline(
            onset,
            color="tab:red" if detected else "dimgray",
            lw=2.0,
            label="onset (detected)" if detected else "onset (fallback)",
        )
        ax.axvspan(onset, n_files, color="tab:red", alpha=0.06, label="degrading phase")
        ax.set_title(
            f"{key[0]}  B{key[1]}  -  onset @ file {onset}/{n_files} ({onset / n_files:.0%} of life)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_ylabel("RMS")
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8, ncol=2)

    axes[-1, 0].set_xlabel("File index (chronological time)")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
