# GDG Hackathon — Damping Analysis Plan

## Goal
Measure how much the suspension travels on each car (EQE, Passat, Skoda) as it drives over a bump,
by tracking two physical points on the wheel across video frames and plotting the resulting damping curve.

---

## Data
- 3 cars x 3 runs each = 9 short MP4 clips (use the `*_short.mp4` files)
- Each run also has a HUA accelerometer xlsx for optional validation later

---

## Pipeline

### Step 1 — Load video and extract frames
- Open the short MP4 with OpenCV
- Extract frames as grayscale images
- Keep the original colour frame only for the initial point selection UI

### Step 2 — User selects the two tracking points
- Show frame 1 in colour
- User clicks two points:
  - Point A — the wheel center pin (fixed point on the hub)
  - Point B — the top of the wheel arch (fixed point on the chassis)
- Snap each click to the nearest strong corner using goodFeaturesToTrack within a small radius (~15px)

### Step 3 — Track both points through all frames
- Use cv2.calcOpticalFlowPyrLK() to track Point A and Point B frame by frame
- Run a forward-backward consistency check each frame — if drift is too large, re-detect the point
- Record the (x, y) pixel coordinates of each point per frame

### Step 4 — Compute displacement
- Suspension travel = vertical distance (delta y) between Point A and Point B each frame
- Subtract the baseline (frame 1 value) so the curve starts at zero
- Result: one displacement-vs-frame array per run

### Step 5 — Plot the damping curve
- Use matplotlib to plot displacement over time (frames or seconds)
- Overlay all 3 cars on one figure for comparison
- Add a horizontal zero line and label each car

---

## Output
- One matplotlib figure showing the damping oscillation for EQE, Passat, and Skoda
- Optional: overlay the HUA AccZ signal on the same time axis for validation

---

## Files to create
- extract_and_track.py — main script (frame extraction + click UI + LK tracking)
- plot_damping.py — loads results and produces the final figure
- results/ — folder for per-run displacement CSVs

---

## Notes
- Start with one run (e.g. EQE_01_short.mp4) to validate before batch processing all 9 runs
- LK optical flow works on grayscale intensity — keep original frames for tracking, not edge images
- Canny edge images can be generated as a visual sanity check if needed
