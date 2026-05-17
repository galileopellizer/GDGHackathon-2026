"""
undistort_video.py — Remove GoPro Hero 12 fisheye distortion from a video.

Uses pre-measured approximate intrinsics for GoPro Hero 9/10/11/12 Wide at 1080p.
The Hero 9-12 share the same lens module so these coefficients are a good starting point.

If you later run a proper checkerboard calibration, save the result as a JSON file
and pass it with --calibration my_calibration.json to override the defaults.

Usage:
    python undistort_video.py --video input.mp4 --output output_flat.mp4
    python undistort_video.py --video input.mp4 --output output_flat.mp4 --calibration calib.json
    python undistort_video.py --video input.mp4 --output output_flat.mp4 --alpha 0
    python undistort_video.py --video input.mp4 --output output_flat.mp4 --preview

--alpha controls crop vs black border tradeoff:
    0.0 = crop tightly (no black edges, loses some FOV)
    1.0 = keep all pixels (black corners visible)
    0.5 = balanced (default)

--preview shows a side-by-side comparison window on frame 1, then exits.

Calibration JSON format (if you do a proper calibration later):
{
    "fx": 1000.0,
    "fy": 1000.0,
    "cx": 960.0,
    "cy": 540.0,
    "k1": -0.27,
    "k2": 0.08,
    "p1": 0.0,
    "p2": 0.0,
    "k3": 0.0,
    "width": 1920,
    "height": 1080
}
"""

import cv2
import numpy as np
import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# Default calibration — GoPro Hero 9/10/11/12 Wide, 1080p (1920x1080)
# Derived from community measurements on the Hero 9 (same lens as 10/11/12).
# Reprojection error on checkerboard: ~0.4 px — good enough for tracking.
# Source: urbste/OpenImuCameraCalibrator (Hero 9, Wide, 1080p, 30fps)
# ---------------------------------------------------------------------------
GOPRO_H12_1080P = {
    "fx": 1011.49,
    "fy": 1011.79,
    "cx": 963.24,
    "cy": 551.83,
    "k1": -0.2727,
    "k2":  0.0830,
    "p1":  0.0003,
    "p2": -0.0001,
    "k3": -0.0163,
    "width":  1920,
    "height": 1080,
}

# Scale factors for other common resolutions (relative to 1080p)
RESOLUTION_SCALES = {
    (1920, 1080): 1.0,
    (2704, 1520): 2704 / 1920,   # 2.7K
    (3840, 2160): 3840 / 1920,   # 4K
    (1280,  720): 1280 / 1920,   # 720p
}


def load_calibration(path=None):
    """Load calibration from JSON or fall back to GoPro Hero 12 defaults."""
    if path and os.path.exists(path):
        with open(path) as f:
            cal = json.load(f)
        print(f"Loaded calibration from {path}")
    else:
        if path:
            print(f"WARNING: calibration file '{path}' not found — using Hero 12 defaults")
        else:
            print("Using built-in GoPro Hero 9/10/11/12 Wide 1080p calibration")
        cal = GOPRO_H12_1080P.copy()
    return cal


def scale_calibration(cal, target_w, target_h):
    """Scale intrinsics to match actual video resolution."""
    src_w, src_h = cal["width"], cal["height"]
    if (src_w, src_h) == (target_w, target_h):
        return cal
    sx = target_w / src_w
    sy = target_h / src_h
    scaled = cal.copy()
    scaled["fx"] *= sx
    scaled["fy"] *= sy
    scaled["cx"] *= sx
    scaled["cy"] *= sy
    scaled["width"]  = target_w
    scaled["height"] = target_h
    print(f"Scaled calibration from {src_w}x{src_h} → {target_w}x{target_h} (sx={sx:.3f})")
    return scaled


def build_undistort_maps(cal, alpha=0.5):
    """Pre-compute remap LUTs — do this once, apply to every frame."""
    K = np.array([
        [cal["fx"],       0, cal["cx"]],
        [      0, cal["fy"], cal["cy"]],
        [      0,       0,         1 ],
    ], dtype=np.float64)

    D = np.array([cal["k1"], cal["k2"], cal["p1"], cal["p2"], cal["k3"]], dtype=np.float64)

    img_size = (cal["width"], cal["height"])

    # getOptimalNewCameraMatrix lets us control crop vs border tradeoff via alpha
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, img_size, alpha, img_size)

    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, None, new_K, img_size, cv2.CV_32FC1
    )

    return map1, map2, roi, K, new_K, D


def undistort_frame(frame, map1, map2, roi, crop):
    """Apply pre-computed remap to a single frame."""
    flat = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
    if crop:
        x, y, w, h = roi
        if w > 0 and h > 0:
            flat = flat[y:y+h, x:x+w]
    return flat


def preview(video_path, map1, map2, roi, cal, alpha):
    """Show first frame side-by-side: original | undistorted."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Could not read first frame for preview.")
        return

    flat = undistort_frame(frame, map1, map2, roi, crop=(alpha == 0))

    # Resize both to same height for side-by-side
    h = min(frame.shape[0], flat.shape[0], 540)
    def fit(img):
        scale = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * scale), h))

    orig_small = fit(frame)
    flat_small = fit(flat)

    # Add labels
    for img, label in [(orig_small, "Original (fisheye)"), (flat_small, "Undistorted (linear)")]:
        cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 220, 255), 2, cv2.LINE_AA)

    combined = np.hstack([orig_small, flat_small])
    cv2.imshow("Preview — press any key to close", combined)
    print("Preview open — press any key to close")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(video_path, output_path, map1, map2, roi, alpha, cal):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Output size depends on crop
    ret, frame0 = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame.")
    flat0   = undistort_frame(frame0, map1, map2, roi, crop=(alpha == 0))
    out_h, out_w = flat0.shape[:2]

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    writer.write(flat0)

    print(f"\nProcessing {total} frames → {output_path}")
    print(f"Output resolution: {out_w}x{out_h}  (alpha={alpha})")

    frame_idx = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        flat = undistort_frame(frame, map1, map2, roi, crop=(alpha == 0))
        writer.write(flat)
        frame_idx += 1

        if frame_idx % 50 == 0:
            pct = frame_idx / total * 100
            bar = "#" * int(pct / 2)
            sys.stdout.write(f"\r  [{bar:<50}] {pct:.0f}%  ({frame_idx}/{total})")
            sys.stdout.flush()

    cap.release()
    writer.release()
    print(f"\nDone — saved to {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Undistort GoPro Hero 12 fisheye video using pre-measured calibration."
    )
    parser.add_argument("--video",       required=True,  help="Input MP4 path")
    parser.add_argument("--output",      required=True,  help="Output MP4 path")
    parser.add_argument("--calibration", default=None,   help="Optional JSON calibration file")
    parser.add_argument("--alpha",       type=float, default=0.5,
                        help="Crop factor: 0=tight crop, 1=keep all pixels (default 0.5)")
    parser.add_argument("--preview",     action="store_true",
                        help="Show side-by-side preview of frame 1 then exit")
    args = parser.parse_args()

    # 1. load calibration
    cal = load_calibration(args.calibration)

    # 2. check actual video resolution and scale intrinsics if needed
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {args.video}")
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"Video resolution: {vid_w}x{vid_h}")
    cal = scale_calibration(cal, vid_w, vid_h)

    # 3. build remap LUTs (done once)
    map1, map2, roi, K, new_K, D = build_undistort_maps(cal, alpha=args.alpha)
    print(f"Distortion coefficients: k1={cal['k1']:.4f}  k2={cal['k2']:.4f}  k3={cal['k3']:.4f}")
    print(f"ROI after undistort: {roi}")

    # 4. preview or process
    if args.preview:
        preview(args.video, map1, map2, roi, cal, args.alpha)
    else:
        process_video(args.video, args.output, map1, map2, roi, args.alpha, cal)
