"""Raw IMS folders -> spectrogram PNGs + labels.csv (one row per file x channel)."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from . import config  # noqa: E402
from .features import calculate_features, create_spectrogram  # noqa: E402
from .ims import get_clean_folder_path, list_measurement_files, read_measurement  # noqa: E402
from .labels import (  # noqa: E402
    assign_labels,
    bearing_trajectory,
    detect_onset,
    find_onsets,
    onset_threshold,
    smooth,
)


def build_dataset(raw_dir, out_dir):
    """Write out_dir/images/*.png, out_dir/labels.csv and out_dir/onset_overview.png.

    image_path in labels.csv is relative to out_dir, so the folder can be
    zipped and moved (Drive -> Colab VM -> laptop) without rewriting paths.
    """
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    rms_trajectories = {}  # (dataset, bearing_id) -> {file_index: [rms per channel]}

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
                features = calculate_features(signal)
                image_name = f"{dataset}_b{bearing_id}_ch{channel:02d}_measurement{file_index:06d}.png"
                plt.imsave(
                    image_dir / image_name,
                    create_spectrogram(signal),
                    cmap="magma",
                    origin="lower",
                    vmin=-120,
                    vmax=20,
                )

                rms_trajectories.setdefault((dataset, bearing_id), {}).setdefault(file_index, []).append(
                    features["rms"]
                )
                records.append(
                    {
                        "image_path": f"images/{image_name}",
                        "image_name": image_name,
                        "dataset": dataset,
                        "source_file": filename,
                        "file_index": file_index,
                        "channel": channel,
                        "bearing_id": bearing_id,
                        "is_failing": bearing_id in failing_bearings,
                        "number_of_files": number_of_files,
                        **features,
                    }
                )

    if not records:
        raise RuntimeError(f"No images were generated. Check that {raw_dir} contains 1st_test/, 2nd_test/, 3rd_test/.")

    onsets = find_onsets(rms_trajectories)
    assign_labels(records, rms_trajectories, onsets)

    labels = pd.DataFrame(records)
    labels["split"] = labels["dataset"].map(config.SPLITS)
    labels.to_csv(out_dir / "labels.csv", index=False)
    plot_onsets(rms_trajectories, onsets, out_dir / "onset_overview.png")

    print(f"\nWrote {len(labels):,} images and labels to {out_dir}")
    print(labels.groupby(["split", "health_state"]).size().to_string())
    return labels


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
        ax.axhline(threshold, color="tab:orange", ls="--", lw=1.4, label=f"threshold (µ+{config.ONSET_K:g}σ)")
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
