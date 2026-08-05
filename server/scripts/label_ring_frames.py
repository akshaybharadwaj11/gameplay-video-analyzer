"""Extract frames from given (start,end) time windows of a video, find the
player wearing the control ring (blue OR white) via person detection +
per-player feet-color check, and write YOLO-format image+label pairs
matching the existing bc_dataset convention (class 0 = ball_carrier, box =
full player).

Usage:
    python scripts/label_ring_frames.py --video data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
        --windows "432-437,448-450,464-467,479-483,573-578" \
        --out-images /tmp/new_labels/images --out-labels /tmp/new_labels/labels \
        --yolo-weights ./models/yolo11m.pt --every 0.2
"""
import argparse
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BLUE_RANGE = ((95, 80, 60), (140, 255, 255))
WHITE_RANGE = ((0, 0, 175), (179, 45, 255))


def feet_ring_score(hsv, box, frame_w, frame_h):
    """Check a band just below the person box for ring-colored pixels."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    pad = max(6, int(w * 0.3))
    fx1 = max(0, int(x1 - pad))
    fx2 = min(frame_w, int(x2 + pad))
    fy1 = max(0, int(y2 - h_frac(y2 - y1)))
    fy2 = min(frame_h, int(y2 + pad))
    if fx2 <= fx1 or fy2 <= fy1:
        return 0.0, None
    patch = hsv[fy1:fy2, fx1:fx2]
    blue = cv2.inRange(patch, BLUE_RANGE[0], BLUE_RANGE[1])
    white = cv2.inRange(patch, WHITE_RANGE[0], WHITE_RANGE[1])
    blue_frac = blue.mean() / 255
    white_frac = white.mean() / 255
    if blue_frac > white_frac:
        return blue_frac, "blue"
    return white_frac, "white"


def h_frac(box_h):
    return max(8, int(box_h * 0.25))


def parse_windows(spec):
    out = []
    for part in spec.split(","):
        s, e = part.split("-")
        out.append((float(s), float(e)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--windows", required=True, help="comma-separated start-end pairs in seconds")
    ap.add_argument("--out-images", required=True)
    ap.add_argument("--out-labels", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--every", type=float, default=0.2)
    ap.add_argument("--min-score", type=float, default=0.12)
    ap.add_argument("--prefix", default="ring")
    args = ap.parse_args()

    os.makedirs(args.out_images, exist_ok=True)
    os.makedirs(args.out_labels, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.yolo_weights)
    model.to(device)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    windows = parse_windows(args.windows)
    saved = 0
    skipped = 0
    for wi, (start, end) in enumerate(windows):
        t = start
        while t <= end:
            frame_idx = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                t += args.every
                continue
            res = model.predict(frame, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            best_score, best_box, best_color = 0.0, None, None
            for b in boxes:
                x1, y1, x2, y2 = b
                # Skip the HUD/scoreboard corner and implausibly small/odd-shaped boxes.
                if x1 < 340 and y1 < 140:
                    continue
                bw, bh = x2 - x1, y2 - y1
                if bw < 12 or bh < 24 or bh / max(bw, 1) < 1.1:
                    continue
                score, color = feet_ring_score(hsv, b, frame_w, frame_h)
                if score > best_score:
                    best_score, best_box, best_color = score, b, color

            if best_box is not None and best_score >= args.min_score:
                x1, y1, x2, y2 = best_box
                cx = (x1 + x2) / 2 / frame_w
                cy = (y1 + y2) / 2 / frame_h
                bw = (x2 - x1) / frame_w
                bh = (y2 - y1) / frame_h
                name = f"{args.prefix}_w{wi}_t{t:.2f}".replace(".", "_")
                cv2.imwrite(os.path.join(args.out_images, f"{name}.jpg"), frame)
                with open(os.path.join(args.out_labels, f"{name}.txt"), "w") as f:
                    f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                print(f"[label] t={t:.2f}s color={best_color} score={best_score:.3f} -> {name}")
                saved += 1
            else:
                skipped += 1
            t += args.every
    cap.release()
    print(f"[label] done: saved={saved} skipped={skipped}")


if __name__ == "__main__":
    main()
