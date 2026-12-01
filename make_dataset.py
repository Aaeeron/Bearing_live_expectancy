"""Build the training dataset: raw IMS files -> labels.csv, psd_db.npy and spectrogram PNGs.

On a Colab VM (scripts/colab_rebuild_dataset.py downloads and unpacks the raw
data to /content/ims_raw, then calls the same code):
    python make_dataset.py --raw-dir /content/ims_raw --out-dir /content/rul_dataset_v2
Features only, for train_features.py (no PNGs; a few minutes, about 60 MB):
    python make_dataset.py --raw-dir /content/ims_raw --out-dir /content/rul_features_v1 --no-images
Recompute only the labels of an existing dataset, e.g. after changing
bearing_rul/labels.py (seconds; the images are left alone):
    python make_dataset.py --relabel /content/rul_dataset_v2
Smoke test on a tiny synthetic dataset (a few seconds, no real data needed):
    python make_dataset.py --smoke
"""

import argparse
import tempfile
from pathlib import Path

from bearing_rul.build import build_dataset, relabel_dataset
from bearing_rul.synthetic import write_synthetic_ims


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="/content/ims_raw",
                        help="folder that contains 1st_test/, 2nd_test/ and 3rd_test/")
    parser.add_argument("--out-dir", default="/content/rul_dataset_v2",
                        help="where labels.csv, psd_db.npy, onset_overview.png and images/ are written")
    parser.add_argument("--no-images", action="store_true", help="skip the spectrogram PNGs (the CNN needs them)")
    parser.add_argument("--relabel", metavar="DATA_DIR",
                        help="only recompute DATA_DIR/labels.csv and its onset plot from the stored features")
    parser.add_argument("--smoke", action="store_true",
                        help="use a synthetic dataset in a temp folder instead of --raw-dir/--out-dir")
    args = parser.parse_args(argv)

    if args.relabel:
        relabel_dataset(args.relabel)
        return
    if args.smoke:
        tmp = Path(tempfile.mkdtemp(prefix="bearing_smoke_"))
        args.raw_dir = write_synthetic_ims(tmp / "raw")
        args.out_dir = tmp / "rul_dataset"
    build_dataset(args.raw_dir, args.out_dir, images=not args.no_images)


if __name__ == "__main__":
    main()
