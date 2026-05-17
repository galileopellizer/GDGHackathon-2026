# GDG Hackathon — Plan 2: Absolute Y Deviation Method

## Concept
Track only the wheel center pin and measure its vertical position (Y coordinate)
relative to the frame. Displacement is the change in Y from the baseline frame.

No reference line, no second tracked point, no baseline drift.
Simpler, fewer clicks, less that can go wrong.

---

## Why this works
The camera is fixed relative to the car body. So if the suspension moves,
the wheel center moves vertically in the frame. We don't need a second point
to subtract — the frame itself is the reference.

displacement = wheel_center_y(frame N) - wheel_center_y(start frame)

- Positive = wheel dropped (suspension extended, e.g. coming off a bump)
- Negative = wheel rose (suspension compressed, hitting the bump)

Normalised by wheel diameter to compensate for fisheye distortion.

---

## Selection (3 clicks on the start frame)

| Click | Point       | Description                                      |
|-------|-------------|--------------------------------------------------|
| 1     | Center pin  | Fixed bolt/pin at the hub center — tracked       |
| 2     | Tyre left   | Left edge of the tyre — for diameter measurement |
| 3     | Tyre right  | Right edge of the tyre — for diameter measurement|

Wheel diameter = distance between click 2 and click 3 (in pixels).

---

## Pipeline

### Step 1 — Load video, seek to start frame
- Use --start-frame to skip to a frame where the back tire is visible and at rest
- That frame's wheel center Y becomes the zero baseline

### Step 2 — User selects 3 points
- Show the start frame in colour at 720p display height
- Click: center pin, tyre left edge, tyre right edge
- Press ENTER to confirm

### Step 3 — Track wheel center through all frames
- Use cv2.calcOpticalFlowPyrLK() to track the center pin frame by frame
- Forward-backward consistency check to catch drift
- Record Y coordinate of center pin per frame

### Step 4 — Compute displacement
- displacement_px   = center_y(frame) - center_y(start)
- displacement_norm = displacement_px / wheel_diameter_px
- Both saved to CSV

### Step 5 — Plot
- Same plot_damping.py as Plan 1 — just load the new CSVs
- Y axis = displacement in % of wheel diameter
- One line per car, all on the same figure

---

## Output
- CSV per run: frame, time_s, cx, cy, displacement_px, displacement_norm, wheel_diam_px
- One matplotlib figure comparing EQE, Passat, Skoda

---

## Files
- track_y.py        — main script (seek + click UI + LK tracking)
- plot_damping.py   — unchanged from Plan 1, works with both CSV formats

---

## Notes
- Use the undistorted video from undistort_video.py as input
- Use --start-frame 10 (or similar) to skip to when the back tire is visible
- If the wheel leaves the frame mid-clip, the tracker will hold its last position
  and the displacement will flatline — this is expected and safe
