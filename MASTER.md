# GDG Hackathon — Master Workflow Guide

## Overview

The pipeline takes a raw GoPro video of a car driving over a bump and outputs
a damping ratio (ζ) that quantifies how well the suspension absorbs the impact.

```
Raw GoPro MP4
     ↓
undistort_video.py   — remove fisheye lens distortion
     ↓
track_y.py           — track wheel center Y position across frames → CSV
     ↓
master.py            — auto-detect bump window, compute damping ratio → plot
```

---

## Step 1 — Undistort the video (`undistort_video.py`)

### Why
The GoPro Hero 12 has a wide-angle fisheye lens. This means pixel distances
are not uniform across the frame — the same physical movement appears as fewer
pixels at the edges than at the centre. Undistorting the video first makes
pixel measurements physically consistent everywhere in the frame.

### How it works
Uses pre-measured intrinsic calibration coefficients for the GoPro Hero 9/10/11/12
(they share the same lens module). OpenCV's `cv2.undistort()` remaps every pixel
in every frame using these coefficients, effectively "flattening" the image.
The remap is pre-computed once and then applied to each frame efficiently.

### Usage
```powershell
# Preview first — check it looks right without writing a file
python undistort_video.py --video data\EQE_01_short.mp4 --output data\EQE_01_flat.mp4 --preview

# Process the full clip
python undistort_video.py --video data\EQE_01_short.mp4 --output data\EQE_01_flat.mp4
```

### Key flags
| Flag | Default | Effect |
|------|---------|--------|
| `--alpha` | 0.5 | 0 = tight crop (no black corners), 1 = keep all pixels |
| `--preview` | off | Show side-by-side comparison of frame 1 then exit |
| `--calibration` | built-in | Path to a custom JSON calibration file |

---

## Step 2 — Track the wheel center (`track_y.py`)

### Why
Instead of detecting the tire automatically (which is unreliable with road
texture and lighting variation), the user manually clicks the wheel center pin
once on the start frame. OpenCV's Lucas-Kanade optical flow then tracks that
point through every subsequent frame automatically.

### What is measured
The script tracks the **absolute Y coordinate** (vertical pixel position) of
the wheel center pin in the frame. Since the camera is fixed to the car body,
any vertical movement of the wheel center in the frame = suspension travel.

`displacement_norm = (cy - baseline_cy) / wheel_diameter_px`

This gives displacement as a fraction of the wheel diameter, which compensates
for any residual fisheye distortion (the wheel diameter in pixels serves as a
local scale reference).

### How the tracking works
1. User clicks 3 points on the start frame:
   - **Wheel center pin** — the fixed bolt at the hub center (tracked)
   - **Left tyre edge** — for measuring wheel diameter
   - **Right tyre edge** — for measuring wheel diameter
2. Each click is snapped to the nearest strong corner feature within 15px
   using `cv2.goodFeaturesToTrack()`, improving tracking stability
3. Lucas-Kanade pyramid optical flow (`cv2.calcOpticalFlowPyrLK`) tracks
   the center pin frame by frame at full resolution
4. A forward-backward consistency check runs every frame: track forward,
   then track backward and check if the point returns to where it started.
   If the error is above 2px, the last known position is held instead.
5. Results saved to CSV: frame, time_s, cx, cy, displacement_px,
   displacement_norm, wheel_diam_px

### Usage
```powershell
python track_y.py --video data\EQE_01_flat.mp4 --output results\EQE_01_y.csv --start-frame 10
```

### Key flags
| Flag | Default | Effect |
|------|---------|--------|
| `--start-frame` | 0 | Skip to this frame for point selection and use as baseline. Use when the back tyre only appears after a few frames, or the front tyre is already on the bump at frame 0. |

### Live preview controls
- **Q** — quit tracking early
- **R** — reset point selection

---

## Step 3 — Damping analysis (`master.py`)

### Why
The raw displacement signal from track_y.py contains the full clip — the car
approaching, the ramp, the bump impact, and the settling. Only the oscillation
after the bump is physically meaningful for damping analysis. master.py
automatically finds the relevant window and extracts the damping ratio.

### How the window detection works

#### Finding the trough
The script smooths the signal with a moving average (default 7 frames) and
finds the **global minimum** within the first 75% of the signal. This minimum
is always the bottom of the bump — the point of maximum suspension compression
— and is consistent across all car shapes regardless of ramp angle or approach.

#### Finding the equilibrium
After the trough, the script scans forward and looks for the first window of
frames (default 25 frames) where the rolling standard deviation drops below a
flatness threshold (default 1.2% of wheel diameter). This is the point where
the suspension has settled back to its new resting position.

The window for damping analysis is: **trough → equilibrium**

#### Signal preparation
Within the detected window:
1. The local equilibrium level is computed as the mean of the last 25 frames
2. This equilibrium level is subtracted so oscillations decay toward zero
3. The signal is negated (flipped) so the trough becomes a positive peak —
   this matches what log decrement and envelope fitting expect

#### Damping ratio computation
Two methods are used and both reported:

**Logarithmic decrement** — uses the first two detected peaks:
```
δ = ln(peak1 / peak2)
ζ = δ / sqrt(4π² + δ²)
```
Fast but sensitive to noise on the first two peaks.

**Exponential envelope fit** — fits `A · e^(-decay·t)` through all detected
peaks using scipy curve_fit, then derives ζ from the decay constant and the
oscillation frequency. More robust because it uses all available peaks.

The envelope fit result is preferred when available; log decrement is the
fallback.

#### Interpretation
| ζ range | Suspension behaviour |
|---------|---------------------|
| 0.0 – 0.2 | Heavily underdamped — bounces many times |
| 0.2 – 0.5 | Underdamped — some oscillation (sporty) |
| 0.5 – 0.8 | Well damped — quick recovery (comfort) |
| 0.8 – 1.0 | Heavily damped — sluggish response |
| > 1.0 | Overdamped — no oscillation |

### Usage
```powershell
# Single run with debug view
python master.py --results results\EQE_01_y.csv --debug

# All 3 cars compared
python master.py --results results\EQE_01_y.csv results\Passat_01_y.csv results\Skoda_01_y.csv

# With linear detrend (removes slow drift within window)
python master.py --results results\EQE_01_y.csv --detrend
```

### Key flags
| Flag | Default | Effect |
|------|---------|--------|
| `--debug` | off | Shows the auto-detected trough and equilibrium on the raw signal (non-blocking, opens alongside main plot) |
| `--detrend` | off | Removes linear trend within the window before peak detection. Use if the signal drifts rather than oscillating cleanly around zero. |
| `--settle-std` | 1.2 | Flatness threshold for equilibrium detection in % of wheel diameter. Higher = looser (equilibrium found later). Lower = tighter (found sooner). |
| `--settle-frames` | 25 | Consecutive flat frames required to confirm equilibrium. |
| `--min-delay` | 0.3 | Seconds after trough before starting to search for equilibrium. Prevents triggering on the trough itself. |
| `--smooth` | 7 | Moving average window for trough detection. Higher = less sensitive to noise. |
| `--search-fraction` | 0.75 | Only look for the trough in the first 75% of the signal. Prevents picking up a second bump at the end of the clip. |
| `--min-prominence` | 5.0 | Minimum peak prominence as % of signal range. Raise if noise peaks are detected; lower if real peaks are missed. |

### Output
- **Top panel** — windowed displacement signal with detected peaks (dots),
  exponential decay envelope (dotted lines), and settling time marker
- **Bottom panel** — bar chart of damping ratio ζ per run
- **Console** — summary table with window times, ζ (log dec), ζ (envelope),
  frequency (Hz), settling time, and peak count per run

---

## Full pipeline example — all 3 cars

```powershell
venv\Scripts\activate

# 1. Undistort
python undistort_video.py --video data\EQE_01_short.mp4    --output data\EQE_01_flat.mp4
python undistort_video.py --video data\Passat_01_short.mp4 --output data\Passat_01_flat.mp4
python undistort_video.py --video data\Skoda_01_short.mp4  --output data\Skoda_01_flat.mp4

# 2. Track (adjust --start-frame per clip as needed)
python track_y.py --video data\EQE_01_flat.mp4    --output results\EQE_01_y.csv    --start-frame 10
python track_y.py --video data\Passat_01_flat.mp4 --output results\Passat_01_y.csv --start-frame 10
python track_y.py --video data\Skoda_01_flat.mp4  --output results\Skoda_01_y.csv  --start-frame 10

# 3. Check window detection looks right (one car at a time)
python master.py --results results\EQE_01_y.csv --debug

# 4. Run full comparison
python master.py --results results\EQE_01_y.csv results\Passat_01_y.csv results\Skoda_01_y.csv
```

---

## Troubleshooting

**Equilibrium detected too early** — raise `--settle-std` or `--settle-frames`

**Equilibrium detected too late** — lower `--settle-std` or `--settle-frames`

**Wrong bump detected (second bump grabbed)** — lower `--search-fraction`
(e.g. `--search-fraction 0.5` to only look in the first half)

**Damping ratio is 0 or n/a** — not enough peaks detected. Try:
- Lowering `--min-prominence` (e.g. `--min-prominence 2.0`)
- Using `--detrend` to remove drift within the window
- Checking the window with `--debug` to see if the oscillation is captured

**Tracking drifts during video** — the forward-backward check should catch this.
If it does not, try re-tracking from a later `--start-frame` where the tyre is
more clearly visible, or use the undistorted video as input.
