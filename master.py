"""
master.py — Auto-detect the bump event window and run damping analysis."

Loads a displacement CSV from track_y.py, automatically finds:
  1. The trough (global minimum within search_fraction)
  2. The first local maximum after the trough = window start
  3. The equilibrium point = window end

Signal is re-zeroed to its local equilibrium level so oscillations
decay toward zero from a positive first peak. Comparable across all cars.

Usage:
    python master.py --results results/EQE_01_y.csv
    python master.py --results results/EQE_01_y.csv results/Passat_01_y.csv results/Skoda_01_y.csv
    python master.py --results results/EQE_01_y.csv --detrend
    python master.py --results results/EQE_01_y.csv --debug

--detrend             Remove linear trend within the detected window before analysis
--min-prominence      Min peak prominence % for damping peak detection (default: 5.0)
--settle-std          Flatness threshold in % of wheel diam (default: 1.2)
--settle-frames       Consecutive flat frames to confirm equilibrium (default: 25)
--min-delay           Seconds after window start before searching for equilibrium (default: 0.3)
--smooth              Smoothing window (default: 7)
--search-fraction     Only search for trough in first N fraction of the signal (default: 0.75)
--debug               Show the auto-detection plot alongside the main plot (non-blocking)
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_damping import (
    load_csv, detrend, detect_peaks, log_decrement,
    fit_envelope, exp_envelope, estimate_frequency,
    settling_time, COLORS,
)

# ---------------------------------------------------------------------------
# Window auto-detection
# ---------------------------------------------------------------------------

def find_window_start(times, signal, smooth_window=7, search_fraction=0.75):
    kernel   = np.ones(smooth_window) / smooth_window
    smoothed = np.convolve(signal, kernel, mode="same")

    search_end  = max(10, int(len(smoothed) * search_fraction))
    trough_idx  = int(np.argmin(smoothed[:search_end]))

    after_trough = smoothed[trough_idx:]
    peaks, _     = find_peaks(after_trough, distance=max(3, smooth_window))

    if len(peaks) > 0:
        window_start_idx = trough_idx + int(peaks[0])
    else:
        fps_est = 1.0 / np.mean(np.diff(times)) if len(times) > 1 else 30.0
        window_start_idx = min(trough_idx + int(0.1 * fps_est), len(signal) - 1)

    return trough_idx, window_start_idx


def find_equilibrium(times, signal, drop_idx,
                     settle_std_threshold=1.2,
                     settle_frames=25,
                     min_delay_s=0.3):
    fps_estimate = 1.0 / np.mean(np.diff(times)) if len(times) > 1 else 30.0
    search_start = drop_idx + max(1, int(min_delay_s * fps_estimate))

    if search_start >= len(signal) - settle_frames:
        return len(signal) - 1

    for i in range(search_start, len(signal) - settle_frames):
        if np.std(signal[i: i + settle_frames]) < settle_std_threshold:
            return i

    return len(signal) - 1


def auto_detect_window(times, signal, settle_std=1.2, settle_frames=25,
                       min_delay_s=0.3, smooth_window=7, search_fraction=0.75):
    trough_idx, drop_idx = find_window_start(times, signal,
                                             smooth_window=smooth_window,
                                             search_fraction=search_fraction)
    equil_idx = find_equilibrium(times, signal, drop_idx,
                                 settle_std_threshold=settle_std,
                                 settle_frames=settle_frames,
                                 min_delay_s=min_delay_s)
    return times[drop_idx], times[equil_idx], trough_idx, drop_idx, equil_idx


# ---------------------------------------------------------------------------
# Debug plot
# ---------------------------------------------------------------------------

def debug_plot(times, signal, trough_idx, drop_idx, equil_idx, label, color):
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.canvas.manager.set_window_title(f"Debug — {label}")

    ax.plot(times, signal, color=color, linewidth=1.3, label=label)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")

    ax.scatter([times[trough_idx]], [signal[trough_idx]],
               color="#9B59B6", s=80, zorder=7,
               label=f"Trough  t={times[trough_idx]:.2f}s")
    ax.axvline(times[drop_idx], color="#E24B4A", linewidth=1.5, linestyle="--",
               label=f"Window start  t={times[drop_idx]:.2f}s")
    ax.scatter([times[drop_idx]], [signal[drop_idx]],
               color="#E24B4A", s=80, zorder=6)
    ax.axvline(times[equil_idx], color="#1D9E75", linewidth=1.5, linestyle="--",
               label=f"Equilibrium   t={times[equil_idx]:.2f}s")
    ax.scatter([times[equil_idx]], [signal[equil_idx]],
               color="#1D9E75", s=80, zorder=6)
    ax.axvspan(times[drop_idx], times[equil_idx],
               alpha=0.08, color=color, label="Analysis window")

    ax.set_title(f"Auto-detected window — {label}\n"
                 f"Window: {times[drop_idx]:.2f}s → {times[equil_idx]:.2f}s  "
                 f"(duration: {times[equil_idx]-times[drop_idx]:.2f}s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (% of wheel diameter)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)


# ---------------------------------------------------------------------------
# Pass 1 — compute everything
# ---------------------------------------------------------------------------

def compute_run(path, settle_std, settle_frames, min_delay_s, smooth_window,
                search_fraction, min_prominence_pct, do_detrend, debug, color):
    label = os.path.splitext(os.path.basename(path))[0]
    print(f"{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")

    times, signal = load_csv(path)
    signal        = signal - signal[0]

    t_drop, t_equil, trough_idx, drop_idx, equil_idx = auto_detect_window(
        times, signal,
        settle_std=settle_std,
        settle_frames=settle_frames,
        min_delay_s=min_delay_s,
        smooth_window=smooth_window,
        search_fraction=search_fraction,
    )

    print(f"  Trough         : t={times[trough_idx]:.3f}s  y={signal[trough_idx]:+.2f}%")
    print(f"  Window start   : t={t_drop:.3f}s  y={signal[drop_idx]:+.2f}%")
    print(f"  Equilibrium    : t={t_equil:.3f}s  y={signal[equil_idx]:+.2f}%")
    print(f"  Window duration: {t_equil - t_drop:.2f}s")

    if debug:
        debug_plot(times, signal, trough_idx, drop_idx, equil_idx, label, color)

    mask    = (times >= t_drop) & (times <= t_equil)
    w_times = times[mask]
    w_sig   = signal[mask]

    if len(w_times) < 4:
        print("  WARNING: window too short — skipping")
        return None

    if do_detrend:
        w_sig = detrend(w_times, w_sig)
    else:
        # Re-zero to the local equilibrium level (mean of last settle_frames).
        # The wheel settles at a different Y than baseline because the car
        # has moved along the ramp. Subtracting equilibrium means oscillations
        # decay toward zero, making the damping analysis physically correct
        # and comparable across all cars regardless of ramp offset.
        equil_level = np.mean(w_sig[-settle_frames:])
        w_sig       = w_sig - equil_level
        print(f"  Equil level    : {equil_level:+.2f}% (subtracted)")

    print(f"  Detrend: {'ON' if do_detrend else 'OFF'}")

    p_idx, _ = detect_peaks(w_times, w_sig, min_prominence_pct)
    p_times  = w_times[p_idx]
    p_vals   = w_sig[p_idx]

    print(f"  Peaks detected : {len(p_idx)}")
    for i, (t, v) in enumerate(zip(p_times, p_vals)):
        print(f"    peak {i+1}: t={t:.3f}s  amp={v:+.2f}%")

    zeta_ld, delta = log_decrement(p_vals)
    if zeta_ld is not None:
        print(f" Log decrement  δ={delta:.4f}  ζ={zeta_ld:.4f}")
    else:
        print(f" Log decrement: need >= 2 peaks")

    A_fit, decay_fit, t0_fit = fit_envelope(p_times, p_vals)
    freq_hz  = estimate_frequency(p_times)
    zeta_env = None

    if decay_fit is not None and freq_hz is not None:
        omega_d  = 2.0 * np.pi * freq_hz
        zeta_env = decay_fit / np.sqrt(decay_fit ** 2 + omega_d ** 2)
        print(f"  Envelope fit   freq={freq_hz:.2f}Hz  "
              f"decay={decay_fit:.4f}  ζ={zeta_env:.4f}")
    else:
        print("  Envelope fit: not enough peaks or fit failed")

    t_settle  = settling_time(w_times, w_sig)
    zeta_best = zeta_env if zeta_env is not None else zeta_ld
    print(f"  Settling time  : {t_settle - w_times[0]:.2f}s")

    return {
        "label"     : label,
        "color"     : color,
        "t_drop"    : t_drop,
        "t_equil"   : t_equil,
        "w_times"   : w_times,
        "w_sig"     : w_sig,
        "p_times"   : p_times,
        "p_vals"    : p_vals,
        "A_fit"     : A_fit,
        "decay_fit" : decay_fit,
        "t0_fit"    : t0_fit,
        "t_settle"  : t_settle,
        "zeta_ld"   : zeta_ld,
        "zeta_env"  : zeta_env,
        "zeta_best" : zeta_best,
        "freq_hz"   : freq_hz,
        "settling_s": t_settle - w_times[0],
        "n_peaks"   : len(p_idx),
        "do_detrend": do_detrend,
    }


# ---------------------------------------------------------------------------
# Pass 2 — draw onto main figure
# ---------------------------------------------------------------------------

def draw_run(r, ax_signal, ax_bar, run_index):
    color   = r["color"]
    label   = r["label"]
    w_times = r["w_times"]
    w_sig   = r["w_sig"]
    p_times = r["p_times"]
    p_vals  = r["p_vals"]

    ax_signal.plot(w_times, w_sig, color=color, linewidth=1.5,
                   label=label + (" (detrended)" if r["do_detrend"] else ""))
    ax_signal.axhline(0, color="gray", linewidth=0.7, linestyle="--")

    if len(p_times) > 0:
        ax_signal.scatter(p_times, p_vals, color=color, s=60, zorder=5,
                          edgecolors="white", linewidths=0.8)

    if r["A_fit"] is not None and r["t0_fit"] is not None and len(p_times) > 0:
        t_env    = np.linspace(p_times[0], w_times[-1], 300)
        env_vals = exp_envelope(t_env - r["t0_fit"], r["A_fit"], r["decay_fit"])
        ax_signal.plot(t_env,  env_vals, color=color, linewidth=1.0,
                       linestyle=":", alpha=0.7)
        ax_signal.plot(t_env, -env_vals, color=color, linewidth=1.0,
                       linestyle=":", alpha=0.7)

    ax_signal.axvline(r["t_settle"], color=color, linewidth=0.8,
                      linestyle="--", alpha=0.5)

    if r["zeta_best"] is not None and len(p_times) > 0:
        ax_signal.annotate(
            f"ζ={r['zeta_best']:.3f}",
            xy=(p_times[0], 0),
            xytext=(8, 12), textcoords="offset points",
            color=color, fontsize=9,
            xycoords=("data", "axes fraction"),
        )

    if r["zeta_best"] is not None:
        ax_bar.bar(run_index, r["zeta_best"], color=color, width=0.5, label=label)
        ax_bar.text(run_index, r["zeta_best"] + 0.01, f"{r['zeta_best']:.3f}",
                    ha="center", va="bottom", fontsize=9, color=color)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(csv_paths, settle_std, settle_frames, min_delay_s, smooth_window,
         search_fraction, min_prominence_pct, do_detrend, debug):

    computed = []
    for i, path in enumerate(csv_paths):
        r = compute_run(path, settle_std, settle_frames, min_delay_s,
                        smooth_window, search_fraction, min_prominence_pct,
                        do_detrend, debug, COLORS[i % len(COLORS)])
        if r:
            computed.append(r)

    if not computed:
        print(f" No results to display.")
        return

    fig = plt.figure(figsize=(14, 8))
    fig.canvas.manager.set_window_title("Damping analysis — results")
    gs  = gridspec.GridSpec(2, 1, height_ratios=[2.5, 1], hspace=0.4)
    ax_signal = fig.add_subplot(gs[0])
    ax_bar    = fig.add_subplot(gs[1])

    ax_signal.set_title(
        "Auto-windowed displacement — peaks + envelope"
        + (" (detrended)" if do_detrend else "")
    )
    ax_signal.set_ylabel("Displacement (% of wheel diameter)")
    ax_signal.set_xlabel("Time (s)")
    ax_signal.grid(True, alpha=0.3)

    ax_bar.set_title("Damping ratio ζ per run  (higher = better damped)")
    ax_bar.set_ylabel("Damping ratio ζ")
    ax_bar.set_ylim(0, 1.2)
    ax_bar.axhline(1.0, color="gray", linewidth=0.8, linestyle="--")
    ax_bar.text(len(computed) - 0.5, 1.02, "critical damping",
                fontsize=8, color="gray", ha="right")
    ax_bar.grid(True, alpha=0.2, axis="y")

    for i, r in enumerate(computed):
        draw_run(r, ax_signal, ax_bar, i)

    ax_signal.legend(loc="upper right")
    ax_bar.set_xticks(range(len(computed)))
    ax_bar.set_xticklabels([r["label"] for r in computed], rotation=15, ha="right")

    print(f"{'='*55}")
    print(f"  Summary  (detrend={'ON' if do_detrend else 'OFF'})")
    print(f"{'='*55}")
    print(f"  {'Run':<20} {'Window':>14} {'ζ (log)':>8} "
          f"{'ζ (env)':>8} {'Hz':>6} {'Settle':>8} {'Peaks':>6}")
    print(f"  {'-'*72}")
    for r in computed:
        win  = f"{r['t_drop']:.2f}–{r['t_equil']:.2f}s"
        zld  = f"{r['zeta_ld']:.3f}"  if r["zeta_ld"]  is not None else "  n/a"
        zenv = f"{r['zeta_env']:.3f}" if r["zeta_env"] is not None else "  n/a"
        freq = f"{r['freq_hz']:.2f}"  if r["freq_hz"]  is not None else " n/a"
        print(f"  {r['label']:<20} {win:>14} {zld:>8} "
              f"{zenv:>8} {freq:>6} {r['settling_s']:>7.2f}s {r['n_peaks']:>6}")

    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Auto-detect bump window and extract damping ratio."
    )
    parser.add_argument("--results", nargs="+", required=True,
                        help="One or more CSV files from track_y.py")
    parser.add_argument("--detrend", action="store_true",
                        help="Remove linear trend within the detected window")
    parser.add_argument("--min-prominence", type=float, default=5.0,
                        dest="min_prominence",
                        help="Min peak prominence %% (default: 5.0)")
    parser.add_argument("--settle-std", type=float, default=1.2,
                        dest="settle_std",
                        help="Flatness threshold in %% of wheel diam (default: 1.2).")
    parser.add_argument("--settle-frames", type=int, default=25,
                        dest="settle_frames",
                        help="Consecutive flat frames to confirm equilibrium (default: 25).")
    parser.add_argument("--min-delay", type=float, default=0.3,
                        dest="min_delay_s",
                        help="Seconds after window start before searching for "
                             "equilibrium (default: 0.3).")
    parser.add_argument("--smooth", type=int, default=7,
                        dest="smooth_window",
                        help="Smoothing window (default: 7).")
    parser.add_argument("--search-fraction", type=float, default=0.75,
                        dest="search_fraction",
                        help="Search for trough in first N fraction of signal (default: 0.75).")
    parser.add_argument("--debug", action="store_true",
                        help="Show auto-detection plots alongside the main plot")
    args = parser.parse_args()

    main(
        args.results,
        settle_std=args.settle_std,
        settle_frames=args.settle_frames,
        min_delay_s=args.min_delay_s,
        smooth_window=args.smooth_window,
        search_fraction=args.search_fraction,
        min_prominence_pct=args.min_prominence,
        do_detrend=args.detrend,
        debug=args.debug,
    )