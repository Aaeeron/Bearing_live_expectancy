"""Build the training dataset: raw IMS files -> spectrogram PNGs + labels.csv.

On a Colab VM with Drive mounted (defaults point at the notebook's Drive folders):
    python make_dataset.py
Somewhere else:
    python make_dataset.py --raw-dir /content/ims_raw --out-dir /content/rul_dataset
Smoke test on a tiny synthetic dataset (a few seconds, no real data needed):
    python make_dataset.py --smoke
"""

import argparse
import os
import tempfile
from pathlib import Path

from bearing_rul import config
from bearing_rul.build import build_dataset
from bearing_rul.synthetic import write_synthetic_ims


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=config.DRIVE_ROOT,
                        help="folder that contains 1st_test/, 2nd_test/ and 3rd_test/")
    parser.add_argument("--out-dir", default=os.path.join(config.DRIVE_ROOT, "rul_dataset"),
                        help="where images/, labels.csv and onset_overview.png are written")
    parser.add_argument("--smoke", action="store_true",
                        help="use a synthetic dataset in a temp folder instead of --raw-dir/--out-dir")
    args = parser.parse_args(argv)

    if args.smoke:
        tmp = Path(tempfile.mkdtemp(prefix="bearing_smoke_"))
        args.raw_dir = write_synthetic_ims(tmp / "raw")
        args.out_dir = tmp / "rul_dataset"

    build_dataset(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
