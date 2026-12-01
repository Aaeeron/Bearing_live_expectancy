"""Measure the shaft frequency and look for mains hum in each IMS test, to pin down the sampling rate.

The IMS readme says 20 kHz, but every file holds 20,480 samples and is
described as one second long; Gousseau et al. (2016) argue the true rate is
20.48 kHz. All frequencies scale with the assumed rate, so this script reports
them as "Hz at 20 kHz":

- The shaft runs at 2000 rpm, 33.33 Hz. It shows at 33.33 Hz if the rate is
  20 kHz, at 32.55 Hz if it is 20.48 kHz. A 2.4 % slow shaft would look the
  same, so the shaft alone can't decide.
- Mains hum (60 Hz in the US) doesn't depend on the shaft: it shows at
  60.00 Hz if the rate is 20 kHz and at 58.59 Hz if it is 20.48 kHz.
- The fault lines of the four failing bearings, in the envelope spectrum of
  their last files: where they sit relative to the geometry's prediction is
  what the envelope features depend on, whatever the cause of the shift.

    python scripts/check_sampling_rate.py --raw-dir /content/ims_raw
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for bearing_rul

from bearing_rul import config  # noqa: E402
from bearing_rul.features import defect_orders  # noqa: E402
from bearing_rul.ims import get_clean_folder_path, list_measurement_files, read_measurement  # noqa: E402

DOCUMENTED_FS = 20_000
PAD = 4  # zero-padding factor: FFT bins 0.24 Hz apart
SHAFT_HZ = 2_000 / 60


def mean_spectrum(paths, channel):
    """Average amplitude spectrum of one channel over several files, frequencies in Hz at 20 kHz."""
    total, n = None, None
    for path in paths:
        x = read_measurement(path).iloc[:, channel].to_numpy(dtype=np.float64)
        n = PAD * len(x)
        amplitude = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n=n))
        total = amplitude if total is None else total + amplitude
    return np.fft.rfftfreq(n, 1.0 / DOCUMENTED_FS), total / len(paths)


def shaft_frequency(frequencies, amplitude, harmonics=40):
    """Fundamental whose first `harmonics` multiples carry the most log-amplitude (a harmonic comb)."""
    log_amplitude = np.log(amplitude + 1e-20)
    step = frequencies[1]
    best, best_score = None, -np.inf
    for f0 in np.arange(31.5, 34.5, 0.002):
        idx = np.rint(f0 * np.arange(1, harmonics + 1) / step).astype(int)
        score = np.maximum(np.maximum(log_amplitude[idx - 1], log_amplitude[idx]), log_amplitude[idx + 1]).sum()
        if score > best_score:
            best, best_score = f0, score
    return best


# Failing bearing -> (test, channel, defect): Set_1 B3 inner race, B4 ball; Set_2 B1 and Set_3 B3 outer race
FAILURES = {"Set_1 B3": ("Set_1", 4, "bpfi"), "Set_1 B4": ("Set_1", 6, "ball"),
            "Set_2 B1": ("Set_2", 0, "bpfo"), "Set_3 B3": ("Set_3", 2, "bpfo")}


def mean_envelope_spectrum(paths, channel, band=(1_000, 9_500)):
    """Average amplitude spectrum of the envelope of one band, frequencies in Hz at 20 kHz."""
    total, n = None, None
    for path in paths:
        x = read_measurement(path).iloc[:, channel].to_numpy(dtype=np.float64)
        spectrum = np.fft.fft(x - x.mean())
        frequencies = np.fft.fftfreq(len(x), 1.0 / DOCUMENTED_FS)
        envelope = np.abs(np.fft.ifft(np.where((frequencies >= band[0]) & (frequencies <= band[1]), 2 * spectrum, 0)))
        n = PAD * len(x)
        amplitude = np.abs(np.fft.rfft((envelope - envelope.mean()) * np.hanning(len(x)), n=n))
        total = amplitude if total is None else total + amplitude
    return np.fft.rfftfreq(n, 1.0 / DOCUMENTED_FS), total / len(paths)


def strongest_peak(frequencies, amplitude, low, high):
    """(frequency, prominence in dB over the window's median) of the largest peak in [low, high] Hz."""
    window = (frequencies >= low) & (frequencies <= high)
    i = np.flatnonzero(window)[np.argmax(amplitude[window])]
    return frequencies[i], 20 * np.log10(amplitude[i] / np.median(amplitude[window]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="/content/ims_raw")
    parser.add_argument("--files", type=int, default=60, help="files averaged per test, from its early healthy part")
    args = parser.parse_args()

    for dataset, folder in config.SET_FOLDERS.items():
        folder_path = Path(get_clean_folder_path(str(Path(args.raw_dir) / folder)))
        names = list_measurement_files(folder_path)[200:200 + 4 * args.files:4]  # after Set_1's restart at file 156
        frequencies, amplitude = mean_spectrum([folder_path / name for name in names], channel=0)

        print(f"\n{dataset} ({len(names)} files, channel 0)")
        peak, prominence = strongest_peak(frequencies, amplitude, 31.0, 35.5)
        print(f"  shaft, strongest line near 33 Hz: {peak:.2f} Hz ({prominence:+.1f} dB)")
        for harmonics in (10, 40):
            shaft = shaft_frequency(frequencies, amplitude, harmonics)
            print(f"  shaft, comb over {harmonics} harmonics: {shaft:.3f} Hz at 20 kHz -> "
                  f"{DOCUMENTED_FS * SHAFT_HZ / shaft:,.0f} Hz sampling rate if the shaft runs at 2000 rpm")
        for h in (1, 2, 3):
            peak, prominence = strongest_peak(frequencies, amplitude, 57.0 * h, 61.5 * h)
            print(f"  mains x{h}: strongest line {peak:.2f} Hz ({prominence:+.1f} dB over its window); "
                  f"expect {60.0 * h:.2f} (20 kHz) or {60.0 * h * DOCUMENTED_FS / 20_480:.2f} (20.48 kHz)")
    check_fault_lines(args.raw_dir)


def check_fault_lines(raw_dir, files=100):
    """Where each failing bearing's fault harmonics sit, as a fraction of 'geometry at 2000 rpm and 20 kHz'."""
    orders = defect_orders()
    print("\nFault lines in the envelope spectrum of each failing bearing's last files (Hz at 20 kHz)")
    ratios = []
    for name, (dataset, channel, defect) in FAILURES.items():
        folder_path = Path(get_clean_folder_path(str(Path(raw_dir) / config.SET_FOLDERS[dataset])))
        names = list_measurement_files(folder_path)[-files - 5:-5]  # skip the last files: sensors go silent
        frequencies, amplitude = mean_envelope_spectrum([folder_path / n for n in names], channel)
        cells = []
        for k in range(1, 7):
            nominal = k * orders[defect] * SHAFT_HZ
            peak, prominence = strongest_peak(frequencies, amplitude, 0.95 * nominal, 1.03 * nominal)
            cells.append(f"{k}x {peak:7.1f} ({peak / nominal:.3f}, {prominence:+.0f} dB)")
            if prominence > 10:
                ratios.append(peak / nominal)
        print(f"  {name} {defect}: " + "  ".join(cells))
    if ratios:
        ratio = float(np.median(ratios))
        print(f"  median ratio of the clear lines (> 10 dB): {ratio:.4f} -> frequencies line up with the geometry "
              f"at a sampling rate of {DOCUMENTED_FS / ratio:,.0f} Hz (or at 20 kHz with the shaft at "
              f"{2000 * ratio:.0f} rpm)")


if __name__ == "__main__":
    main()
