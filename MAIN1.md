# GDG Hackathon — Pipeline Usage Guide

## Overview
Video → undistort → track wheel → analyse damping → results

---

## Step 0 — Setup (once)

```powershell
cd C:\Users\Galileo\Documents\GDGHackathon
python -m venv venv
venv\Scripts\activate
pip install opencv-python matplotlib numpy scipy
```

---

## Step 1 — Undistort video (`undistort_video.py`)

Removes GoPro Hero 12 fisheye distortion before tracking.

```powershell
# Preview first — check it looks right
python undistort_video.py --video test_data\EQE_01_short.mp4 --output test_data\EQE_01_flat.mp4 --preview

# Process
python undistort_video.py --video test_data\EQE_01_short.mp4 --output test_data\EQE_01_flat.mp4
```

Key flags:
- `--alpha 0` — tight crop, no black corners (recommended)
- `--alpha 1` — keep all pixels, black corners visible
- `--calibration calib.json` — override with your own calibration file

---

## Step 2 — Track wheel center (`track_y.py`)

Click the wheel center pin and both tyre edges on the start frame.
Tracks the wheel center Y position across all frames and saves a CSV.

```powershell
python track_y.py --video test_data\EQE_01_flat.mp4 --output results\EQE_01_y.csv --start-frame 10
```

Key flags:
- `--start-frame 10` — skip to frame 10 for point selection and use as baseline
  (use this when tracking the back tyre which only appears after a few frames)

Selection order (3 clicks on the start frame):
1. Wheel center pin
2. Left edge of tyre
3. Right edge of tyre

Then press **ENTER** to start tracking. Press **Q** to quit early.

---

## Step 3 — Auto-detect window + extract damping (`master.py`)

Automatically finds the drop point and equilibrium, then computes the damping ratio.

```powershell
# Single run with debug view
python master.py --results results\EQE_01_y.csv --debug

# All 3 cars
python master.py --results results\EQE_01_y.csv results\Passat_01_y.csv results\Skoda_01_y.csv
```

Key flags:
- `--debug` — shows the auto-detected window before the main plot (both open simultaneously)
- `--detrend` — removes linear ramp trend from the signal before analysis
- `--settle-std 1.2` — flatness threshold for equilibrium detection (higher = looser)
- `--settle-frames 20` — consecutive flat frames required to confirm equilibrium
- `--min-delay 0.2` — seconds after drop before starting to look for equilibrium

If the equilibrium is detected too early → raise `--settle-std` or `--settle-frames`
If the equilibrium is detected too late → lower `--settle-std` or `--settle-frames`

---

## Step 4 — Plot only (`plot_damping.py`)

If you just want to plot the raw displacement without damping analysis.

```powershell
python plot_damping.py --results results\EQE_01_y.csv results\Passat_01_y.csv results\Skoda_01_y.csv
python plot_damping.py --results results\EQE_01_y.csv --window 2.0 5.0 --detrend
```

---

## Full example — one car end to end

```powershell
python undistort_video.py --video test_data\EQE_01_short.mp4 --output test_data\EQE_01_flat.mp4
python track_y.py --video test_data\EQE_01_flat.mp4 --output results\EQE_01_y.csv --start-frame 10
python master.py --results results\EQE_01_y.csv --debug
```

## Full example — all 3 cars compared

```powershell
# Undistort
python undistort_video.py --video test_data\EQE_01_short.mp4    --output test_data\EQE_01_flat.mp4
python undistort_video.py --video test_data\Passat_01_short.mp4 --output test_data\Passat_01_flat.mp4
python undistort_video.py --video test_data\Skoda_01_short.mp4  --output test_data\Skoda_01_flat.mp4

# Track
python track_y.py --video test_data\EQE_01_flat.mp4    --output results\EQE_01_y.csv    --start-frame 10
python track_y.py --video test_data\Passat_01_flat.mp4 --output results\Passat_01_y.csv --start-frame 10
python track_y.py --video test_data\Skoda_01_flat.mp4  --output results\Skoda_01_y.csv  --start-frame 10

# Analyse
python master.py --results results\EQE_01_y.csv results\Passat_01_y.csv results\Skoda_01_y.csv
```

---

## Output

Each run produces a CSV in `results/` with columns:
- `frame`, `time_s` — frame index and timestamp
- `cx`, `cy` — tracked wheel center coordinates in pixels
- `displacement_px` — vertical movement from baseline in pixels
- `displacement_norm` — displacement as fraction of wheel diameter (fisheye compensated)
- `wheel_diam_px` — measured wheel diameter in pixels

`master.py` prints a summary table with damping ratio (ζ), frequency (Hz), and settling time per run.

---

## Files

| File | Purpose |
|------|---------|
| `undistort_video.py` | Remove GoPro fisheye distortion |
| `track_y.py` | Track wheel center Y, export CSV |
| `master.py` | Auto-detect window, compute damping ratio |
| `plot_damping.py` | Plot raw displacement curves |
| `analyse_damping.py` | Damping analysis functions (imported by master.py) |
| `PLAN1.md` | Plan for two-point tracking approach |
| `PLAN2.md` | Plan for absolute Y deviation approach (current) |
| `PLAN3.md` | Plan for damping factor extraction |
| `MAIN1.md` | This file |
