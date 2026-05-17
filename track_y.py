"""
Damping Analysis — Track wheel center Y position (absolute frame deviation method).

Measures vertical displacement of the wheel center pin relative to its position
on the start frame. No reference line needed — the frame itself is the reference.

Usage:
    python track_y.py --video path/to/clip.mp4 --output results/run_name.csv
    python track_y.py --video path/to/clip.mp4 --output results/run_name.csv --start-frame 10

Selection order on the start frame (3 clicks):
    Click 1 — wheel center pin  (tracked across all frames)
    Click 2 — left edge of tyre (for diameter normalisation)
    Click 3 — right edge of tyre

Then press ENTER to start tracking.

Controls:
    R = reset selections
    Q = quit without saving
"""

import cv2
import numpy as np
import argparse
import csv
import os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SNAP_RADIUS  = 15
FB_THRESHOLD = 2.0
DISPLAY_H    = 720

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

POINT_LABELS = [
    "1: wheel center pin",
    "2: left edge of tyre",
    "3: right edge of tyre",
]
POINT_COLORS = [
    (0,   255,   0),   # green  — center pin
    (255, 200,   0),   # cyan   — tyre left
    (255, 200,   0),   # cyan   — tyre right
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fit_window(frame, target_h=DISPLAY_H):
    h, w = frame.shape[:2]
    scale = target_h / h
    return cv2.resize(frame, (int(w * scale), target_h)), scale


def snap_to_corner(frame_gray, click_xy, radius=SNAP_RADIUS):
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


# ---------------------------------------------------------------------------
# Point selection UI — 3 clicks
# ---------------------------------------------------------------------------

_sel_pts   = []
_sel_disp  = None
_sel_scale = 1.0


def _on_mouse(event, x, y, flags, param):
    global _sel_pts, _sel_disp, _sel_scale
    if event != cv2.EVENT_LBUTTONDOWN or len(_sel_pts) >= 3:
        return
    frame_gray = param["gray"]
    ox, oy = x / _sel_scale, y / _sel_scale
    snapped = snap_to_corner(frame_gray, (ox, oy))
    _sel_pts.append(snapped)
    sx = int(snapped[0][0][0] * _sel_scale)
    sy = int(snapped[0][0][1] * _sel_scale)
    idx = len(_sel_pts) - 1
    cv2.circle(_sel_disp, (sx, sy), 7, POINT_COLORS[idx], -1)
    cv2.putText(_sel_disp, str(idx + 1), (sx + 9, sy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, POINT_COLORS[idx], 2, cv2.LINE_AA)
    print(f"  [{idx+1}] {POINT_LABELS[idx]}  →  orig ({ox:.0f}, {oy:.0f})")


def select_points(frame_color, frame_gray, start_frame):
    global _sel_pts, _sel_disp, _sel_scale

    disp, scale = fit_window(frame_color)
    _sel_disp  = disp
    _sel_scale = scale
    _sel_pts   = []

    cv2.namedWindow("Select points", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Select points", _on_mouse, {"gray": frame_gray})

    print(f"\n=== Point selection (frame {start_frame}) ===")
    print("Click: 1=center pin  2=tyre left  3=tyre right")
    print("R = reset,  Q = quit\n")

    while True:
        overlay = _sel_disp.copy()

        # Instruction text
        if len(_sel_pts) < 3:
            msg = f"Click {POINT_LABELS[len(_sel_pts)]}  ({len(_sel_pts)}/3)"
        else:
            msg = "All 3 points selected — press ENTER to start  |  R to reset"
        cv2.putText(overlay, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Baseline frame: {start_frame}", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        for i, label in enumerate(POINT_LABELS):
            cv2.putText(overlay, label, (10, 85 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, POINT_COLORS[i], 1, cv2.LINE_AA)

        # Draw tyre diameter line once both edges clicked
        if len(_sel_pts) == 3:
            lx = int(_sel_pts[1][0][0][0] * scale)
            ly = int(_sel_pts[1][0][0][1] * scale)
            rx = int(_sel_pts[2][0][0][0] * scale)
            ry = int(_sel_pts[2][0][0][1] * scale)
            cv2.line(overlay, (lx, ly), (rx, ry), (255, 200, 0), 2)
            diam_px = np.linalg.norm(_sel_pts[2][0][0] - _sel_pts[1][0][0])
            cv2.putText(overlay, f"diameter = {diam_px:.0f} px",
                        (lx, ly - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 200, 0), 1, cv2.LINE_AA)

            # Draw horizontal guide line through center pin
            cy_disp = int(_sel_pts[0][0][0][1] * scale)
            cv2.line(overlay, (0, cy_disp), (overlay.shape[1], cy_disp),
                     (0, 255, 0), 1, cv2.LINE_AA)

        cv2.imshow("Select points", overlay)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            _sel_pts  = []
            disp, scale = fit_window(frame_color)
            _sel_disp  = disp
            _sel_scale = scale
            print("Reset — click 1 again")

        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Quit by user.")

        elif key in (13, 10) and len(_sel_pts) == 3:
            break

    cv2.destroyAllWindows()
    return _sel_pts   # [center_pin, tyre_left, tyre_right]


# ---------------------------------------------------------------------------
# Main tracking loop
# ---------------------------------------------------------------------------

def track_video(video_path, output_csv, start_frame=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nVideo : {video_path}")
    print(f"Frames: {total}  |  FPS: {fps:.1f}  |  Height: {frame_h}px")
    print(f"Baseline frame: {start_frame}")

    # Seek to start frame
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        print(f"Seeked to frame {start_frame}  ({start_frame/fps:.2f}s)")

    ret, frame0_bgr = cap.read()
    if not ret:
        raise RuntimeError(f"Could not read frame {start_frame}.")
    frame0_gray = cv2.cvtColor(frame0_bgr, cv2.COLOR_BGR2GRAY)

    # Point selection
    pts = select_points(frame0_bgr, frame0_gray, start_frame)
    pt_center, pt_tl, pt_tr = pts

    wheel_diam_px = float(np.linalg.norm(pt_tr[0][0] - pt_tl[0][0]))
    baseline_y    = float(pt_center[0][0][1])

    print(f"\nBaseline Y    : {baseline_y:.1f} px  (from top of frame)")
    print(f"Wheel diameter: {wheel_diam_px:.1f} px")
    if wheel_diam_px < 10:
        print("WARNING: wheel diameter looks too small — check tyre edge clicks")

    records = []
    prev_gray = frame0_gray.copy()
    curr_pt   = pt_center.copy()
    frame_idx = start_frame

    records.append({
        "frame"            : frame_idx,
        "time_s"           : frame_idx / fps,
        "cx"               : float(pt_center[0][0][0]),
        "cy"               : baseline_y,
        "dist_from_top_px" : baseline_y,
        "dist_from_bot_px" : frame_h - baseline_y,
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

        # Track center pin
        new_pt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, curr_pt, None, **LK_PARAMS)
        if st[0][0] == 0:
            new_pt = curr_pt   # lost — hold last position
        else:
            bwd, _, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, new_pt, None, **LK_PARAMS)
            if np.linalg.norm(bwd[0][0] - curr_pt[0][0]) > FB_THRESHOLD:
                new_pt = curr_pt   # drift too large — hold

        cx = float(new_pt[0][0][0])
        cy = float(new_pt[0][0][1])
        disp_px   = cy - baseline_y
        disp_norm = disp_px / wheel_diam_px

        records.append({
            "frame"            : frame_idx,
            "time_s"           : frame_idx / fps,
            "cx"               : cx,
            "cy"               : cy,
            "dist_from_top_px" : cy,
            "dist_from_bot_px" : frame_h - cy,
            "displacement_px"  : disp_px,
            "displacement_norm": disp_norm,
            "wheel_diam_px"    : wheel_diam_px,
        })

        curr_pt   = new_pt
        prev_gray = curr_gray

        # Live preview
        vis, vscale = fit_window(frame_bgr)
        px, py = int(cx * vscale), int(cy * vscale)
        base_y_disp = int(baseline_y * vscale)

        # Horizontal baseline guide line
        cv2.line(vis, (0, base_y_disp), (vis.shape[1], base_y_disp),
                 (80, 80, 80), 1, cv2.LINE_AA)

        # Vertical deviation line from baseline to current point
        cv2.line(vis, (px, base_y_disp), (px, py), (0, 200, 255), 2)

        # Center pin dot
        cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)

        cv2.putText(vis,
                    f"frame {frame_idx}/{total}  |  "
                    f"y={cy:.0f}px  disp={disp_px:+.1f}px  "
                    f"({disp_norm*100:+.1f}% of wheel)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Tracking", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save CSV
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved {len(records)} frames → {output_csv}")
    disps = [r["displacement_norm"] for r in records]
    print(f"Peak displacement: {max(disps)*100:+.1f}% / {min(disps)*100:+.1f}% of wheel diameter")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Track wheel center Y and export displacement CSV."
    )
    parser.add_argument("--video",       required=True, help="Path to input MP4")
    parser.add_argument("--output",      required=True, help="Path to output CSV")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="Frame to use as baseline (default: 0)")
    args = parser.parse_args()
    track_video(args.video, args.output, start_frame=args.start_frame)
