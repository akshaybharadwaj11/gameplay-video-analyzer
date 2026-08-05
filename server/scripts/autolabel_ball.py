"""Auto-label football bounding boxes by searching within/around each
already-known ball-carrier box for a blob matching the ball's color
signature (HSV ~10-25 hue, sampled off a visible in-hand ball -- see
extract_training_features.ball_score, which only needed a score; this
needs the actual blob's bounding box for a detector label).

Filters candidate blobs by area (relative to the carrier box, a ball is a
small fraction of it) and aspect ratio (roughly round/oval, not a long
sliver) to reject skin-tone/jersey-trim false positives. Frames where no
blob passes are skipped entirely -- better a smaller, cleaner dataset than
a noisy one, consistent with every other labeling pass in this project.

Usage:
    python scripts/autolabel_ball.py --images-dir /tmp/annot_v2/images \
        --carrier-labels-dir /tmp/annot_v2/labels \
        --out-images /tmp/ball_dataset/images --out-labels /tmp/ball_dataset/labels
"""
import argparse
import os

import cv2
import numpy as np

BALL_RANGE = ((5, 60, 60), (25, 255, 255))


def find_ball_box(hsv, carrier_box, frame_w, frame_h, min_area_frac=0.004,
                   max_area_frac=0.09, min_aspect=0.55, max_aspect=1.8):
    x1, y1, x2, y2 = carrier_box
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = max(4, int(w * 0.2)), max(4, int(h * 0.12))
    fx1, fx2 = max(0, int(x1 - pad_x)), min(frame_w, int(x2 + pad_x))
    fy1, fy2 = max(0, int(y1 - pad_y)), min(frame_h, int(y2 + pad_y))
    if fx2 <= fx1 or fy2 <= fy1:
        return None
    box_area = (fx2 - fx1) * (fy2 - fy1)

    patch = hsv[fy1:fy2, fx1:fx2]
    mask = cv2.inRange(patch, BALL_RANGE[0], BALL_RANGE[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None

    best = None
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        area_frac = area / box_area
        if area_frac < min_area_frac or area_frac > max_area_frac:
            continue
        aspect = bw / max(bh, 1)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        if best is None or area > best[4]:
            best = (bx, by, bw, bh, area)
    if best is None:
        return None
    bx, by, bw, bh, _ = best
    return [fx1 + bx, fy1 + by, fx1 + bx + bw, fy1 + by + bh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--carrier-labels-dir", required=True)
    ap.add_argument("--out-images", required=True)
    ap.add_argument("--out-labels", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_images, exist_ok=True)
    os.makedirs(args.out_labels, exist_ok=True)

    names = sorted(os.path.splitext(f)[0] for f in os.listdir(args.images_dir) if f.lower().endswith(".jpg"))
    saved = skipped = 0
    for name in names:
        img = cv2.imread(os.path.join(args.images_dir, f"{name}.jpg"))
        h, w = img.shape[:2]
        lbl_path = os.path.join(args.carrier_labels_dir, f"{name}.txt")
        if not os.path.exists(lbl_path):
            skipped += 1
            continue
        with open(lbl_path) as f:
            _, cx, cy, bw, bh = map(float, f.read().split())
        carrier_box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        ball_box = find_ball_box(hsv, carrier_box, w, h)
        if ball_box is None:
            skipped += 1
            continue

        x1, y1, x2, y2 = ball_box
        bcx, bcy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bbw, bbh = (x2 - x1) / w, (y2 - y1) / h
        cv2.imwrite(os.path.join(args.out_images, f"{name}.jpg"), img)
        with open(os.path.join(args.out_labels, f"{name}.txt"), "w") as f:
            f.write(f"0 {bcx:.6f} {bcy:.6f} {bbw:.6f} {bbh:.6f}\n")
        saved += 1

    print(f"ball autolabel: saved={saved} skipped={skipped} -> {args.out_images}")


if __name__ == "__main__":
    main()
