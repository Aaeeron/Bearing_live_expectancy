"""A tiny fake IMS dataset, so the whole pipeline can be smoke-tested without the real data."""

from pathlib import Path

import numpy as np

from .config import BEARING_MAP, FAILING_BEARINGS, FS, SET_FOLDERS


def write_synthetic_ims(root, n_files=40, n_points=4096, seed=0):
    """Write raw folders laid out like the real archives (one tab-separated
    file per snapshot, one column per channel) and return the root path.

    Failing bearings get extra broadband vibration that grows over the second
    half of the run, so onset detection and the labels have something to find.
    """
    rng = np.random.default_rng(seed)
    root = Path(root)
    t = np.arange(n_points) / FS

    for dataset, folder in SET_FOLDERS.items():
        out = root / folder
        out.mkdir(parents=True, exist_ok=True)
        channel_map = BEARING_MAP[dataset]

        for i in range(n_files):
            life = i / (n_files - 1)
            columns = []
            for channel in sorted(channel_map):
                x = 0.05 * rng.standard_normal(n_points) + 0.02 * np.sin(2 * np.pi * 33.3 * t)
                if channel_map[channel] in FAILING_BEARINGS[dataset] and life > 0.5:
                    x += (life - 0.5) * 0.6 * rng.standard_normal(n_points)
                columns.append(x)
            np.savetxt(out / f"2004.02.{i:04d}", np.column_stack(columns), fmt="%.3f", delimiter="\t")

    return root
