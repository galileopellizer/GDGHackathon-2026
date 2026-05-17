# GDG FAMNIT 2026 — Suspension Damping Analysis

## Problem Statement

Measuring suspension damping quality traditionally requires expensive sensor equipment.
This project explores whether the same measurement can be extracted purely from
smartphone or action camera footage, by analysing how a car's wheel moves after
driving over a standardised bump.

## Solution

A computer vision pipeline that tracks the wheel center across video frames and
extracts the damping ratio (ζ) from the resulting displacement signal.

1. **Undistort** the GoPro footage to remove fisheye lens distortion
2. **Track** the wheel center pin using Lucas-Kanade optical flow — user clicks
   the wheel center and tyre edges once on the first frame, tracking runs automatically
3. **Analyse** the displacement signal — auto-detect the bump event (trough → equilibrium),
   compute damping ratio via logarithmic decrement and exponential envelope fitting
4. **Compare** damping curves across multiple cars on a single plot

Tested on three cars (EQE, Passat, Skoda) with 3 runs each.

## Technologies Used

- **Python 3**
- **OpenCV** — video processing, Lucas-Kanade optical flow, lens undistortion
- **NumPy** — signal processing and array operations
- **SciPy** — peak detection (`find_peaks`) and curve fitting (`curve_fit`)
- **Matplotlib** — displacement plots and damping ratio bar charts

## Setup Instructions

```powershell
# Clone the repo and enter the project folder
cd GDGHackathon

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install opencv-python matplotlib numpy scipy

# Run the pipeline
python undistort_video.py --video clip.mp4 --output clip_flat.mp4
python track_y.py --video clip_flat.mp4 --output results/run.csv --start-frame 10
python master.py --results results/run.csv --debug
```

See `MASTER.md` for full pipeline documentation and parameter reference.
