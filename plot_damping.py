"""
Damping Analysis — Plot full displacement signal from tracking CSVs.

Usage:
    python plot_damping.py --results results/EQE_01_y.csv results/Passat_01_y.csv
    python plot_damping.py --results results/EQE_01_y.csv --window 2.5 6.0
    python plot_damping.py --results results/EQE_01_y.csv --detrend

--window  start end   Highlight a region on the signal (e.g. --window 2.5 6.0)
--detrend             Subtract a linear trend to remove ramp slope
"""

import argparse
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

COLORS = ["#1D9E75", "#378ADD", "#D85A30", "#9B59B6", "#E67E22"]


def load_csv(path):
    times, disp_norm = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["time_s"]))
            disp_norm.append(float(row["displacement_norm"]) * 100)
    return np.array(times), np.array(disp_norm)


def apply_detrend(times, signal):
    if len(times) < 2:
        return signal
    coeffs = np.polyfit(times, signal, 1)
    signal = signal - np.polyval(coeffs, times)
    return signal - signal[0]


def plot(csv_paths, window=None, do_detrend=False):
    fig, ax = plt.subplots(figsize=(13, 5))

    parts = ["Suspension displacement — full signal"]
    if window:
        parts.append(f"window {window[0]}–{window[1]} s highlighted")
    if do_detrend:
        parts.append("detrended")
    ax.set_title("  |  ".join(parts), fontsize=12)

    for i, path in enumerate(csv_paths):
        color = COLORS[i % len(COLORS)]
        label = os.path.splitext(os.path.basename(path))[0]
        times, signal = load_csv(path)

        if do_detrend:
            signal = apply_detrend(times, signal)

        ax.plot(times, signal, label=label, color=color, linewidth=1.5)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    # Highlight window if given
    if window:
        ax.axvspan(window[0], window[1], color="gold", alpha=0.18, zorder=0)
        ax.axvline(window[0], color="goldenrod", linewidth=1.2,
                   linestyle="--", alpha=0.8)
        ax.axvline(window[1], color="goldenrod", linewidth=1.2,
                   linestyle="--", alpha=0.8)
        patch = mpatches.Patch(color="gold", alpha=0.4, label="selected window")
        handles, lbls = ax.get_legend_handles_labels()
        ax.legend(handles + [patch], lbls + ["selected window"], fontsize=9)
    else:
        ax.legend(fontsize=9)

    ax.set_ylabel("Displacement (% of wheel diameter)")
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot damping curves from tracking CSVs."
    )
    parser.add_argument("--results", nargs="+", required=True,
                        help="CSV files from track_y.py or extract_and_track.py")
    parser.add_argument("--window", nargs=2, type=float, metavar=("START", "END"),
                        default=None,
                        help="Highlight a time window in seconds (e.g. --window 2.5 6.0)")
    parser.add_argument("--detrend", action="store_true",
                        help="Subtract linear trend to remove ramp slope")
    args = parser.parse_args()

    plot(args.results, window=args.window, do_detrend=args.detrend)
