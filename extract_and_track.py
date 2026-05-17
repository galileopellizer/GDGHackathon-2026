"""
Damping Analysis — Extract frames and track two points using Lucas-Kanade optical flow.
Displacement is normalised by wheel diameter (px) to compensate for fisheye distortion.

Usage:
    python extract_and_track.py --video path/to/clip.mp4 --output results/run_name.csv
    python extract_and_track.py --video path/to/clip.mp4 --output results/run_name.csv --start-frame 10

--start-frame N  Skip to frame N for point selection and use that as the baseline (default: 0).
                 Useful when the tire you want to track only appears after a few frames,
                 or when frame 0 is already mid-bump (e.g. tracking the back tire).

Selection order on the chosen start frame:
    Click 1 — Point A: wheel center pin
    Click 2 — Point B: wheel arch top (on chassis)
    Click 3 — left edge of tyre
    Click 4 — right edge of tyre
    Then press ENTER to start tracking.

Controls:
    R  = reset all selections and start over
    Q  = quit without saving
"""

import cv2
import numpy as np
import argparse
import csv
import os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SNAP_RADIUS   = 15      # px — snap click to nearest strong corner within this radius
FB_THRESHOLD  = 2.0     # px — max forward-backward error before holding last position
DISPLAY_H     = 720     # px — height to resize the display window to (fixes zoom issue)

LK_PARAMS = dict(
    winSize  = (21, 21),
    maxLevel = 3,
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
FEATURE_PARAMS = dict(
    maxCorners   = 200,
    qualityLevel = 0.01,
    minDistance  = 5,
    blockSize    = 7,
)

# Labels shown in order of clicking
POINT_LABELS = [
    "A: wheel center pin",
    "B: wheel arch top (chassis)",
    "C: left edge of tyre",
    "D: right edge of tyre",
]
POINT_COLORS = [
    (0,   255,   0),    # green  — center pin
    (0,   100, 255),    # orange — arch top
    (255, 200,   0),    # cyan   — tyre left
    (255, 200,   0),    # cyan   — tyre right
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fit_window(frame, target_h=DISPLAY_H):
    """Return a resized copy of frame that fits within target_h, keeping aspect ratio."""
    h, w = frame.shape[:2]
    scale = target_h / h
    return cv2.resize(frame, (int(w * scale), target_h)), scale


def snap_to_corner(frame_gray, click_xy, radius=SNAP_RADIUS):
    """Snap a click to the nearest strong corner within radius px; fall back to exact click."""
    corners = cv2.goodFeaturesToTrack(frame_gray, **FEATURE_PARAMS)
    if corners is None:
        return np.array([[click_xy]], dtype=np.float32)
    cx, cy = click_xy
    best, best_dist = None, float("inf")
    for c in corners:
        px, py = c[0]
        d = (px - cx) ** 2 + (py - cy) ** 2
        if d < best_dist and d < radius ** 2:
            best_dist = d
            best = (px, py)
    pt = best if best else click_xy
    return np.array([[pt]], dtype=np.float32)


def draw_instructions(img, n_selected, start_frame):
    """Overlay current instruction text on the display image."""
    if n_selected < 4:
        msg = f"Click {POINT_LABELS[n_selected]}  ({n_selected}/4)"
    else:
        msg = "All 4 points selected — press ENTER to start  |  R to reset"
    cv2.putText(img, msg, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"Baseline frame: {start_frame}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    for i, label in enumerate(POINT_LABELS):
        cv2.putText(img, label, (10, 85 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, POINT_COLORS[i], 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Point selection UI  (4 clicks: A, B, tyre-left, tyre-right)
# ---------------------------------------------------------------------------

_sel_pts   = []
_sel_disp  = None
_sel_scale = 1.0


def _on_mouse(event, x, y, flags, param):
    global _sel_pts, _sel_disp, _sel_scale
    if event != cv2.EVENT_LBUTTONDOWN or len(_sel_pts) >= 4:
        return
    frame_gray = param["gray"]
    ox, oy = x / _sel_scale, y / _sel_scale
    snapped = snap_to_corner(frame_gray, (ox, oy))
    _sel_pts.append(snapped)
    sx = int(snapped[0][0][0] * _sel_scale)
    sy = int(snapped[0][0][1] * _sel_scale)
    idx = len(_sel_pts) - 1
    cv2.circle(_sel_disp, (sx, sy), 7, POINT_COLORS[idx], -1)
    cv2.putText(_sel_disp, f"{chr(65+idx)}", (sx + 9, sy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, POINT_COLORS[idx], 2, cv2.LINE_AA)
    print(f"  [{chr(65+idx)}] {POINT_LABELS[idx]}  →  orig ({ox:.0f}, {oy:.0f})")


def select_points(frame_color, frame_gray, start_frame):
    """Show the start frame and collect 4 clicks. Returns list of four np (1,1,2) float32 arrays."""
    global _sel_pts, _sel_disp, _sel_scale

    disp, scale = fit_window(frame_color)
    _sel_disp  = disp
    _sel_scale = scale
    _sel_pts   = []

    cv2.namedWindow("Select points", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Select points", _on_mouse, {"gray": frame_gray})

    print(f"\n=== Point selection (frame {start_frame}) ===")
    print("Click in order: A (center pin)  B (arch top)  C (tyre left)  D (tyre right)")
    print("R = reset,  Q = quit\n")

    while True:
        overlay = _sel_disp.copy()
        draw_instructions(overlay, len(_sel_pts), start_frame)

        if len(_sel_pts) == 4:
            cx = int(_sel_pts[2][0][0][0] * scale)
            cy = int(_sel_pts[2][0][0][1] * scale)
            dx = int(_sel_pts[3][0][0][0] * scale)
            dy = int(_sel_pts[3][0][0][1] * scale)
            cv2.line(overlay, (cx, cy), (dx, dy), (255, 200, 0), 2)
            diam_px = np.linalg.norm(_sel_pts[3][0][0] - _sel_pts[2][0][0])
            cv2.putText(overlay, f"diameter = {diam_px:.0f} px", (cx, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1, cv2.LINE_AA)

        cv2.imshow("Select points", overlay)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            _sel_pts  = []
            disp, scale = fit_window(frame_color)
            _sel_disp  = disp
            _sel_scale = scale
            print("Reset — click A again")

        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Quit by user.")

        elif key in (13, 10) and len(_sel_pts) == 4:
            break

    cv2.destroyAllWindows()
    return _sel_pts   # [A, B, tyre_left, tyre_right]


# ---------------------------------------------------------------------------
# Main tracking loop
# ---------------------------------------------------------------------------

def track_video(video_path, output_csv, start_frame=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nVideo : {video_path}")
    print(f"Frames: {total}  |  FPS: {fps:.1f}")
    print(f"Start frame (baseline): {start_frame}")

    # --- seek to start_frame ---
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        print(f"Skipped to frame {start_frame}  ({start_frame/fps:.2f}s into video)")

    ret, frame0_bgr = cap.read()
    if not ret:
        raise RuntimeError(f"Could not read frame {start_frame}.")
    frame0_gray = cv2.cvtColor(frame0_bgr, cv2.COLOR_BGR2GRAY)

    # --- point selection on start_frame ---
    pts = select_points(frame0_bgr, frame0_gray, start_frame)
    pt_a, pt_b, pt_tl, pt_tr = pts

    wheel_diam_px = float(np.linalg.norm(pt_tr[0][0] - pt_tl[0][0]))
    print(f"\nWheel diameter: {wheel_diam_px:.1f} px")
    if wheel_diam_px < 10:
        print("WARNING: diameter looks too small — check tyre edge clicks")

    ay0 = float(pt_a[0][0][1])
    by0 = float(pt_b[0][0][1])
    baseline_px = by0 - ay0

    records = []
    prev_gray = frame0_gray.copy()
    curr_a, curr_b = pt_a.copy(), pt_b.copy()
    frame_idx = start_frame

    records.append({
        "frame"            : frame_idx,
        "time_s"           : frame_idx / fps,
        "ax"               : float(pt_a[0][0][0]), "ay": ay0,
        "bx"               : float(pt_b[0][0][0]), "by": by0,
        "displacement_px"  : 0.0,
        "displacement_norm": 0.0,
        "wheel_diam_px"    : wheel_diam_px,
    })

    cv2.namedWindow("Tracking", cv2.WINDOW_AUTOSIZE)

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_idx += 1
        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # --- track A ---
        new_a, st_a, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, curr_a, None, **LK_PARAMS)
        if st_a[0][0] == 0:
            new_a = curr_a
        else:
            bwd_a, _, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, new_a, None, **LK_PARAMS)
            if np.linalg.norm(bwd_a[0][0] - curr_a[0][0]) > FB_THRESHOLD:
                new_a = curr_a

        # --- track B ---
        new_b, st_b, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, curr_b, None, **LK_PARAMS)
        if st_b[0][0] == 0:
            new_b = curr_b
        else:
            bwd_b, _, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, new_b, None, **LK_PARAMS)
            if np.linalg.norm(bwd_b[0][0] - curr_b[0][0]) > FB_THRESHOLD:
                new_b = curr_b

        ax, ay = float(new_a[0][0][0]), float(new_a[0][0][1])
        bx, by = float(new_b[0][0][0]), float(new_b[0][0][1])
        disp_px   = (by - ay) - baseline_px
        disp_norm = disp_px / wheel_diam_px

        records.append({
            "frame"            : frame_idx,
            "time_s"           : frame_idx / fps,
            "ax": ax, "ay": ay,
            "bx": bx, "by": by,
            "displacement_px"  : disp_px,
            "displacement_norm": disp_norm,
            "wheel_diam_px"    : wheel_diam_px,
        })

        curr_a, curr_b = new_a, new_b
        prev_gray = curr_gray

        # --- live preview ---
        vis, vscale = fit_window(frame_bgr)
        cv2.circle(vis, (int(ax * vscale), int(ay * vscale)), 6, (0, 255, 0), -1)
        cv2.circle(vis, (int(bx * vscale), int(by * vscale)), 6, (0, 100, 255), -1)
        cv2.line(vis,
                 (int(ax * vscale), int(ay * vscale)),
                 (int(bx * vscale), int(by * vscale)),
                 (200, 200, 200), 1)
        cv2.putText(vis,
                    f"frame {frame_idx}/{total}  |  disp = {disp_px:.1f} px  "
                    f"({disp_norm*100:.1f}% of wheel)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Tracking", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # --- save CSV ---
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved {len(records)} frames → {output_csv}")
    print(f"Peak displacement: {max(r['displacement_norm'] for r in records)*100:.1f}% of wheel diameter")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Track wheel points and export normalised displacement CSV."
    )
    parser.add_argument("--video",       required=True,  help="Path to input MP4")
    parser.add_argument("--output",      required=True,  help="Path to output CSV")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="Frame to use for point selection and as displacement baseline (default: 0)")
    args = parser.parse_args()
    track_video(args.video, args.output, start_frame=args.start_frame)
