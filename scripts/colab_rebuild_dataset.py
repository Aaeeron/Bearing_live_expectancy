"""Rebuild the training dataset on a Colab VM.

1. Get the raw IMS measurement files onto the VM's disk, either by
   downloading NASA's public archive (--source nasa, the default) or by
   copying them from Drive (--source drive; reading thousands of small files
   straight from the Drive mount is very slow).
2. Build labels.csv, psd_db.npy and (unless --no-images) the spectrogram PNGs.
3. Zip the result to /content/<name>.zip and save a copy to Drive under
   rul_dataset/, which needs Drive mounted. An existing zip on Drive is never
   overwritten. With --no-drive the zip stays on the VM for `colab download`.

    cd /content/proj && python scripts/colab_rebuild_dataset.py --name rul_dataset_v2
    cd /content/proj && python scripts/colab_rebuild_dataset.py --name rul_features_v1 --no-images --no-drive
"""

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for bearing_rul

from bearing_rul import config  # noqa: E402
from bearing_rul.build import build_dataset  # noqa: E402
from bearing_rul.ims import get_clean_folder_path, list_measurement_files  # noqa: E402

ARCHIVE_SUFFIXES = (".rar", ".zip", ".7z", ".tar", ".gz")

# NASA Prognostics Center of Excellence data repository: IMS bearing dataset
# (4. Bearings/IMS.7z -> 1st_test.rar, 2nd_test.rar, 3rd_test.rar)
NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip"


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def download_from_nasa(local_root, download_dir):
    """Download and unpack NASA's archive into local_root/<test folder>/ (needs curl, unzip, 7z, unrar).

    Steps whose output already exists are skipped, so a rerun picks up where it stopped.
    """
    download_dir.mkdir(parents=True, exist_ok=True)
    zip_path = download_dir / "bearings.zip"
    if not zip_path.exists():
        print(f"  downloading {NASA_URL}", flush=True)
        run(["curl", "-sSfL", "-o", str(zip_path), NASA_URL])
    archive_7z = download_dir / "4. Bearings" / "IMS.7z"
    if not archive_7z.exists():
        run(["unzip", "-q", "-o", str(zip_path), "-d", str(download_dir)])
    rar_dir = download_dir / "ims"
    if not all((rar_dir / f"{folder}.rar").exists() for folder in config.SET_FOLDERS.values()):
        run(["7z", "x", "-y", str(archive_7z), f"-o{rar_dir}"])
    for dataset, folder in config.SET_FOLDERS.items():
        target = Path(local_root) / folder
        if target.exists() and any(target.iterdir()):
            continue
        target.mkdir(parents=True, exist_ok=True)
        start = time.time()
        run(["unrar", "x", "-o+", "-inul", str(rar_dir / f"{folder}.rar"), f"{target}/"])
        n_files = len(list_measurement_files(get_clean_folder_path(str(target))))
        print(f"{dataset}: unpacked {n_files} files in {time.time() - start:.0f}s", flush=True)


def copy_raw(drive_root, local_root, workers=16):
    """Copy each test's measurement files (not archives) to local_root/<test folder>/."""
    for dataset, folder in config.SET_FOLDERS.items():
        src = Path(get_clean_folder_path(str(Path(drive_root) / folder)))
        dst = Path(local_root) / folder
        dst.mkdir(parents=True, exist_ok=True)
        names = [n for n in list_measurement_files(src) if not n.lower().endswith(ARCHIVE_SUFFIXES)]
        start = time.time()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda name: shutil.copyfile(src / name, dst / name), names))
        print(f"{dataset}: copied {len(names)} files from {src} in {time.time() - start:.0f}s", flush=True)


def zip_folder(folder, zip_path):
    """Zip folder with its name as the top-level directory. PNGs are already compressed, so store them."""
    folder = Path(folder)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                method = zipfile.ZIP_STORED if path.suffix == ".png" else zipfile.ZIP_DEFLATED
                zf.write(path, Path(folder.name) / path.relative_to(folder), compress_type=method)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="rul_dataset_v2", help="name of the dataset folder and zip")
    parser.add_argument("--source", choices=["nasa", "drive"], default="nasa", help="where the raw data comes from")
    parser.add_argument("--drive-root", default=config.DRIVE_ROOT,
                        help="Drive folder that receives rul_dataset/<name>.zip (and holds 1st_test/ etc. for --source drive)")
    parser.add_argument("--work-dir", default="/content", help="local disk folder for raw files and output")
    parser.add_argument("--no-images", action="store_true", help="features and PSDs only, no spectrogram PNGs")
    parser.add_argument("--no-drive", action="store_true", help="leave the zip on the VM instead of copying it to Drive")
    args = parser.parse_args()

    work = Path(args.work_dir)
    drive_zip = Path(args.drive_root) / "rul_dataset" / f"{args.name}.zip"
    needs_drive = args.source == "drive" or not args.no_drive
    if needs_drive and not Path(args.drive_root).is_dir():
        # Without this check the copy below would create the folder on the VM's own disk,
        # which looks like a save to Drive but is wiped when the session ends.
        sys.exit(f"{args.drive_root} not found: mount Drive first (colab drivemount), or pass --no-drive")
    if not args.no_drive and drive_zip.exists():
        sys.exit(f"{drive_zip} already exists; choose another --name")

    t0 = time.time()
    if args.source == "nasa":
        print("[1/3] downloading and unpacking the raw data from NASA", flush=True)
        download_from_nasa(work / "ims_raw", work / "ims_download")
    else:
        print("[1/3] copying raw data from Drive", flush=True)
        copy_raw(args.drive_root, work / "ims_raw")

    print("[2/3] building features and labels" + ("" if args.no_images else " and spectrograms"), flush=True)
    build_dataset(work / "ims_raw", work / args.name, images=not args.no_images)

    print("[3/3] zipping" + ("" if args.no_drive else " and saving to Drive"), flush=True)
    local_zip = work / f"{args.name}.zip"
    zip_folder(work / args.name, local_zip)
    size_mb = local_zip.stat().st_size / 1e6
    if not args.no_drive:
        drive_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_zip, drive_zip)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min: {local_zip if args.no_drive else drive_zip} ({size_mb:.0f} MB)",
          flush=True)


if __name__ == "__main__":
    main()
