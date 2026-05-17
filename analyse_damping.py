"""
analyse_damping.py — Extract damping ratio from wheel displacement CSVs.

Loads output from track_y.py, isolates the post-bump oscillation, detects
peaks, and fits an exponential decay to extract the damping ratio (zeta).

Usage:
    python analyse_damping.py --results results/EQE_01_y.csv --window 2.0 5.0
    python analyse_damping.py --results results/EQE_01_y.csv --window 2.0 5.0 --detrend
    python analyse_damping.py --results results/EQE_01_y.csv results/Passat_01_y.csv --window 2.0 5.0 --detrend
    python analyse_damping.py --results results/EQE_01_y.csv --window 2.0 5.0 --min-prominence 10.0

--window          start end   Time window in seconds to isolate the bump event (required)
--detrend                     Subtract a linear trend to remove ramp slope before analysis.
                              Use this if the signal drifts up/down instead of oscillating
                              around a flat zero line.
--min-prominence  float       Minimum peak prominence as % of signal range (default: 5.0)
                              Increase if noise peaks are being detected.
                              Decrease if real peaks are being missed.
"""

import argparse
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Colours — one per car / run
# ---------------------------------------------------------------------------
COLORS = ["#1D9E75", "#378ADD", "#D85A30", "#7F77DD", "#BA7517"]


# ---------------------------------------------------------------------------
# Data loading + preparation
# ---------------------------------------------------------------------------

def load_csv(path):
    times, disp_norm = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["time_s"]))
            disp_norm.append(float(row["displacement_norm"]) * 100)
    return np.array(times), np.array(disp_norm)


def apply_window(times, signal, window):
    t0, t1 = window
    mask = (times >= t0) & (times <= t1)
    if not np.any(mask):
        raise ValueError(f"Window [{t0}, {t1}]s contains no data.")
    return times[mask], signal[mask]


def detrend(times, signal):
    """Subtract a linear fit so the ramp slope is removed, then re-zero."""
    coeffs = np.polyfit(times, signal, 1)
    signal = signal - np.polyval(coeffs, times)
    signal = signal - signal[0]
    return signal


# ---------------------------------------------------------------------------
# Peak detection
# ---------------------------------------------------------------------------

def detect_peaks(times, signal, min_prominence_pct=5.0):
    sig_range  = np.max(np.abs(signal))
    prominence = (min_prominence_pct / 100.0) * sig_range
    abs_signal = np.abs(signal)

    peak_indices, props = find_peaks(
        abs_signal,
        prominence=prominence,
        distance=3,
    )

    if len(peak_indices) >= 2:
        order        = np.argsort(times[peak_indices])
        peak_indices = peak_indices[order]

    return peak_indices, props


# ---------------------------------------------------------------------------
# Logarithmic decrement
# ---------------------------------------------------------------------------

def log_decrement(peak_values):
    if len(peak_values) < 2:
        return None, None
    x1, x2 = np.abs(peak_values[0]), np.abs(peak_values[1])
    if x2 <= 0 or x1 <= 0:
        return None, None
    delta = np.log(x1 / x2)
    zeta  = delta / np.sqrt(4 * np.pi ** 2 + delta ** 2)
    return zeta, delta


# ---------------------------------------------------------------------------
# Exponential envelope fit
# ---------------------------------------------------------------------------

def exp_envelope(t, A, decay):
    return A * np.exp(-decay * t)


def fit_envelope(peak_times, peak_values):
    if len(peak_times) < 2:
        return None, None, None
    abs_vals = np.abs(peak_values)
    t0       = peak_times[0]
    t_rel    = peak_times - t0
    try:
        popt, _ = curve_fit(
            exp_envelope, t_rel, abs_vals,
            p0=[abs_vals[0], 1.0],
            bounds=([0, 0], [np.inf, np.inf]),
            maxfev=5000,
        )
        A, decay = popt
        return A, decay, t0
    except (RuntimeError, ValueError):
        return None, None, None


# ---------------------------------------------------------------------------
# Natural frequency + settling time
# ---------------------------------------------------------------------------

def estimate_frequency(peak_times):
    if len(peak_times) < 2:
        return None
    spacings = np.diff(peak_times)
    period   = 2.0 * np.mean(spacings)
    return 1.0 / period if period > 0 else None


def settling_time(times, signal, threshold_pct=5.0):
    peak_amp  = np.max(np.abs(signal))
    threshold = (threshold_pct / 100.0) * peak_amp
    exceeded  = np.where(np.abs(signal) > threshold)[0]
    if len(exceeded) == 0:
        return times[0]
    return times[exceeded[-1]]


# ---------------------------------------------------------------------------
# Full analysis for one run
# ---------------------------------------------------------------------------

def analyse_run(path, window, min_prominence_pct, do_detrend,
                color, ax_signal, ax_bar, run_index):
    label = os.path.splitext(os.path.basename(path))[0]
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")

    # Load + window
    times, signal = load_csv(path)
    times, signal = apply_window(times, signal, window)

    # Optionally detrend
    if do_detrend:
        signal = detrend(times, signal)
        print("  Detrend: ON  (linear trend removed)")
    else:
        # still re-zero to start at 0 so all runs are comparable
        signal = signal - signal[0]
        print("  Detrend: OFF  (signal re-zeroed to window start only)")

    # Detect peaks
    peak_idx, _ = detect_peaks(times, signal, min_prominence_pct)
    peak_times  = times[peak_idx]
    peak_vals   = signal[peak_idx]

    print(f"  Peaks detected : {len(peak_idx)}")
    for i, (t, v) in enumerate(zip(peak_times, peak_vals)):
        print(f"    peak {i+1}: t={t:.3f}s  amp={v:+.2f}%")

    # Logarithmic decrement
    zeta_ld, delta = log_decrement(peak_vals)
    if zeta_ld is not None:
        print(f"\n  Logarithmic decrement")
        print(f"    δ     = {delta:.4f}")
        print(f"    ζ     = {zeta_ld:.4f}")
    else:
        print("\n  Logarithmic decrement: not enough peaks (need >= 2)")

    # Envelope fit
    A_fit, decay_fit, t0_fit = fit_envelope(peak_times, peak_vals)
    freq_hz  = estimate_frequency(peak_times)
    zeta_env = None
    omega_n  = None

    if decay_fit is not None and freq_hz is not None:
        omega_d  = 2.0 * np.pi * freq_hz
        zeta_env = decay_fit / np.sqrt(decay_fit ** 2 + omega_d ** 2)
        omega_n  = decay_fit / zeta_env if zeta_env > 0 else None
        print(f"\n  Envelope fit")
        print(f"    Frequency    = {freq_hz:.2f} Hz")
        print(f"    Decay const  = {decay_fit:.4f}")
        print(f"    ζ            = {zeta_env:.4f}")
        if omega_n:
            print(f"    ωn           = {omega_n:.2f} rad/s")
    else:
        print("\n  Envelope fit: not enough peaks or fit failed")

    # Settling time
    t_settle = settling_time(times, signal)
    print(f"\n  Settling time (5% threshold): {t_settle - times[0]:.2f}s")

    zeta_best = zeta_env if zeta_env is not None else zeta_ld

    # --- Plot signal ---
    detrend_label = " (detrended)" if do_detrend else ""
    ax_signal.plot(times, signal, color=color, linewidth=1.5,
                   label=f"{label}{detrend_label}")
    ax_signal.axhline(0, color="gray", linewidth=0.7, linestyle="--")

    if len(peak_idx) > 0:
        ax_signal.scatter(peak_times, peak_vals, color=color, s=60, zorder=5,
                          edgecolors="white", linewidths=0.8)

    if A_fit is not None and t0_fit is not None:
        t_env    = np.linspace(peak_times[0], times[-1], 300)
        env_vals = exp_envelope(t_env - t0_fit, A_fit, decay_fit)
        ax_signal.plot(t_env,  env_vals, color=color, linewidth=1.0,
                       linestyle=":", alpha=0.7)
        ax_signal.plot(t_env, -env_vals, color=color, linewidth=1.0,
                       linestyle=":", alpha=0.7)

    ax_signal.axvline(t_settle, color=color, linewidth=0.8,
                      linestyle="--", alpha=0.5)

    if zeta_best is not None and len(peak_times) > 0:
        ax_signal.annotate(
            f"ζ={zeta_best:.3f}",
            xy=(peak_times[0], 0),
            xytext=(8, 12), textcoords="offset points",
            color=color, fontsize=9,
            xycoords=("data", "axes fraction"),
        )

    # --- Bar chart ---
    if zeta_best is not None:
        ax_bar.bar(run_index, zeta_best, color=color, width=0.5, label=label)
        ax_bar.text(run_index, zeta_best + 0.01, f"{zeta_best:.3f}",
                    ha="center", va="bottom", fontsize=9, color=color)

    return {
        "label"     : label,
        "zeta_ld"   : zeta_ld,
        "zeta_env"  : zeta_env,
        "freq_hz"   : freq_hz,
        "settling_s": t_settle - times[0],
        "n_peaks"   : len(peak_idx),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(csv_paths, window, min_prominence_pct, do_detrend):
    fig = plt.figure(figsize=(14, 8))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[2.5, 1], hspace=0.4)

    ax_signal = fig.add_subplot(gs[0])
    ax_bar    = fig.add_subplot(gs[1])

    detrend_str = " — detrended" if do_detrend else ""
    ax_signal.set_title(
        f"Displacement with detected peaks and exponential envelope{detrend_str}"
    )
    ax_signal.set_ylabel("Displacement (% of wheel diameter)")
    ax_signal.set_xlabel("Time (s)")
    ax_signal.grid(True, alpha=0.3)

    ax_bar.set_title("Damping ratio ζ per run  (higher = better damped)")
    ax_bar.set_ylabel("Damping ratio ζ")
    ax_bar.set_ylim(0, 1.2)
    ax_bar.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
    ax_bar.text(len(csv_paths) - 0.5, 1.02, "critical damping",
                fontsize=8, color="gray", ha="right")
    ax_bar.grid(True, alpha=0.2, axis="y")

    results = []
    for i, path in enumerate(csv_paths):
        r = analyse_run(
            path, window, min_prominence_pct, do_detrend,
            COLORS[i % len(COLORS)], ax_signal, ax_bar, i,
        )
        results.append(r)

    ax_signal.legend(loc="upper right")
    ax_bar.set_xticks(range(len(results)))
    ax_bar.set_xticklabels([r["label"] for r in results],
                           rotation=15, ha="right")

    # Summary table
    print(f"\n{'='*50}")
    print(f"  Summary  (detrend={'ON' if do_detrend else 'OFF'})")
    print(f"{'='*50}")
    print(f"  {'Run':<20} {'ζ (log dec)':>12} {'ζ (envelope)':>13} "
          f"{'Freq (Hz)':>10} {'Settle (s)':>11} {'Peaks':>6}")
    print(f"  {'-'*74}")
    for r in results:
        zld  = f"{r['zeta_ld']:.3f}"  if r["zeta_ld"]  is not None else "  n/a"
        zenv = f"{r['zeta_env']:.3f}" if r["zeta_env"] is not None else "  n/a"
        freq = f"{r['freq_hz']:.2f}"  if r["freq_hz"]  is not None else " n/a"
        print(f"  {r['label']:<20} {zld:>12} {zenv:>13} "
              f"{freq:>10} {r['settling_s']:>10.2f}s {r['n_peaks']:>6}")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract damping ratio from wheel displacement CSVs."
    )
    parser.add_argument("--results", nargs="+", required=True,
                        help="One or more CSV files from track_y.py")
    parser.add_argument("--window", nargs=2, type=float, metavar=("START", "END"),
                        required=True,
                        help="Time window in seconds, e.g. --window 2.0 5.0")
    parser.add_argument("--detrend", action="store_true",
                        help="Remove linear ramp trend before analysis. "
                             "Use when the signal drifts instead of oscillating around zero.")
    parser.add_argument("--min-prominence", type=float, default=5.0,
                        dest="min_prominence",
                        help="Min peak prominence as %% of signal range (default: 5.0)")
    args = parser.parse_args()
    main(args.results, tuple(args.window), args.min_prominence, args.detrend)
