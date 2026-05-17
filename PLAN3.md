# GDG Hackathon — Plan 3: Damping Factor Extraction

## Goal
Extract a single damping ratio (ζ) number from each run that quantifies
how well the suspension absorbs the bump. Lower ζ = more oscillation (worse damping).
Higher ζ = faster return to rest (better damping). Critical damping = ζ = 1.0.

---

## Method: Logarithmic Decrement + Exponential Envelope Fit

### Step 1 — Load and prepare the signal
- Load displacement_norm column from a track_y.py CSV
- Apply time window (--window) to isolate just the post-bump oscillation
- Apply detrend to remove the ramp slope

### Step 2 — Detect peaks
- Use scipy.signal.find_peaks on the detrended signal
- Filter out noise peaks using a minimum prominence threshold
- Need at least 2 peaks to compute anything meaningful

### Step 3 — Logarithmic decrement (fast estimate)
- Take the first two prominent peaks: x1, x2
- delta = ln(x1 / x2)
- zeta  = delta / sqrt(4*pi^2 + delta^2)
- This gives a quick single number per run

### Step 4 — Exponential envelope fit (more robust)
- Collect all peak values and their timestamps
- Fit: A * exp(-zeta * omega * t) using scipy.optimize.curve_fit
- Uses all peaks, not just the first two — more stable result
- Also gives natural frequency omega and amplitude A

### Step 5 — Overlay fitted curve on the plot
- Plot the raw detrended signal
- Overlay the fitted damped sinusoid: A * exp(-zeta*omega*t) * cos(omega_d*t + phi)
- Show detected peaks as scatter points
- Print damping ratio, natural frequency, and settling time per car

---

## Output per run
- ζ  (damping ratio)         — 0 = no damping, 1 = critical damping
- ωn (natural frequency, Hz) — how fast the suspension oscillates
- Ts (settling time, s)      — time to decay within 5% of amplitude
- A  (initial amplitude, px) — size of the bump response

## Interpretation guide
| ζ range      | Behaviour                        | Typical suspension |
|--------------|----------------------------------|--------------------|
| 0.0 – 0.2    | Underdamped, lots of bouncing    | Worn shocks        |
| 0.2 – 0.5    | Underdamped, some oscillation    | Sporty setup       |
| 0.5 – 0.8    | Well damped, quick recovery      | Comfort setup      |
| 0.8 – 1.0    | Heavily damped, sluggish         | Very stiff setup   |
| > 1.0        | Overdamped, no oscillation       | Race / off-road    |

---

## Files
- analyse_damping.py   — loads CSV, detects peaks, fits curve, prints results, plots
- PLAN3.md             — this file

## Usage
    python analyse_damping.py --results results/EQE_01_y.csv --window 2.0 5.0
    python analyse_damping.py --results results/EQE_01_y.csv results/Passat_01_y.csv results/Skoda_01_y.csv --window 2.0 5.0

## Dependencies
- scipy (pip install scipy) — for find_peaks and curve_fit
- numpy, matplotlib       — already installed
