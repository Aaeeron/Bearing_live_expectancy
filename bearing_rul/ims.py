"""Finding and reading the raw IMS measurement files."""

import os
import re

import pandas as pd


def get_clean_folder_path(folder_path):
    """Resolve the extra nesting some extracted IMS archives have."""
    if "3rd_test" in folder_path:
        for candidate in (
            os.path.join(folder_path, "4th_test", "txt"),
            os.path.join(folder_path, "4th_test"),
            os.path.join(folder_path, "txt"),
        ):
            if os.path.isdir(candidate):
                return candidate

    nested = os.path.join(folder_path, os.path.basename(folder_path))
    if os.path.isdir(nested):
        return nested
    return folder_path


def natural_key(text):
    """Sort key that puts file_2 before file_10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def list_measurement_files(folder_path):
    """Measurement file names in a test folder, in chronological order."""
    names = [
        name
        for name in os.listdir(folder_path)
        if not name.startswith(".") and os.path.isfile(os.path.join(folder_path, name))
    ]
    return sorted(names, key=natural_key)


def read_measurement(filepath):
    """Read one snapshot file (tab- or whitespace-separated, one column per channel)."""
    try:
        data = pd.read_csv(filepath, sep="\t", header=None)
    except Exception:
        data = pd.read_csv(filepath, sep=r"\s+", header=None)

    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.dropna(axis=1, how="all")
    return data.interpolate(axis=0, limit_direction="both")
