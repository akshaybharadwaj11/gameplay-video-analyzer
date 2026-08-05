"""Ball labeling v2: unlike Day 7 (fixed-HSV color search, ~7% usable),
use the pretrained COCO `sports ball` class (yolo11m.pt, class 32) as a
free first pass, restricted to the region around the already-known
carrier box (from the annotation-driven dataset) to cut down on the
helmet/HUD-ring false positives found in Day 12's full-frame test.
Anything not confidently resolved here is left for manual review.

Usage:
    python scripts/ball_autolabel_v2.py --images-dir /tmp/annot_v7/images \
        --labels-dir /tmp/annot_v7/labels --out results/ball_autolabel_v2.json
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BALL_RANGE = ((5, 60, 60), (25, 255, 255))


def ball_color_frac(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    patch = img[max(0, y1):y2, max(0, x1):x2]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_RANGE[0], BALL_RANGE[1])
    return float(mask.mean() / 255)


def carrier_box_px(label_path, w, h):
    with open(label_path) as f:
        _, cx, cy, bw, bh = map(float, f.read().split())
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def box_center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def in_head_zone(ball_box, carrier_box):
    """Top ~22% of the carrier box -- helmet false-positive zone (Day 12)."""
    cx, cy = box_center(ball_box)
    x1, y1, x2, y2 = carrier_box
    head_bottom = y1 + 0.22 * (y2 - y1)
    return y1 - 0.1 * (y2 - y1) <= cy <= head_bottom and x1 <= cx <= x2


def near_reticle_zone(ball_box, carrier_box, frame_h):
    """Reticle icon sits a bit below the carrier's feet -- Day 12's other
    false-positive mode. Reject anything centered below the carrier box."""
    cx, cy = box_center(ball_box)
    x1, y1, x2, y2 = carrier_box
    return cy > y2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--pad-mult", type=float, default=1.8,
                     help="crop region = carrier box padded by this factor on each side")
    ap.add_argument("--min-color-frac", type=float, default=0.05,
                     help="reject candidates with less than this fraction of ball-colored pixels")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.yolo_weights)
    model.to(device)

    results = []
    img_paths = sorted(glob.glob(os.path.join(args.images_dir, "*.jpg")))
    for img_path in img_paths:
        name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(args.labels_dir, f"{name}.txt")
        if not os.path.exists(label_path):
            continue
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        carrier_box = carrier_box_px(label_path, w, h)
        cx1, cy1, cx2, cy2 = carrier_box
        bw, bh = cx2 - cx1, cy2 - cy1
        rx1 = max(0, int(cx1 - args.pad_mult * bw))
        ry1 = max(0, int(cy1 - args.pad_mult * bh))
        rx2 = min(w, int(cx2 + args.pad_mult * bw))
        ry2 = min(h, int(cy2 + args.pad_mult * bh))

        res = model.predict(img, classes=[32], conf=args.conf, imgsz=960, verbose=False, device=device)[0]
        candidates = []
        for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            bx1, by1, bx2, by2 = b
            bcx, bcy = box_center(b)
            if not (rx1 <= bcx <= rx2 and ry1 <= bcy <= ry2):
                continue  # outside the crop region around this carrier
            if in_head_zone(b, carrier_box):
                continue
            if near_reticle_zone(b, carrier_box, h):
                continue
            if ball_color_frac(img, b) < args.min_color_frac:
                continue
            candidates.append((float(c), [float(v) for v in b]))

        candidates.sort(reverse=True)
        status = "auto" if candidates else "manual"
        results.append({
            "name": name, "status": status,
            "crop_region": [rx1, ry1, rx2, ry2],
            "carrier_box": carrier_box,
            "auto_box": candidates[0][1] if candidates else None,
            "auto_conf": candidates[0][0] if candidates else None,
            "frame_w": w, "frame_h": h,
        })

    n_auto = sum(r["status"] == "auto" for r in results)
    print(f"auto: {n_auto}/{len(results)}  manual: {len(results) - n_auto}/{len(results)}")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
