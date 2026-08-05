"""Generate a gridded, indexed vertical-stack montage of candidate crops for
manual ball bounding-box estimation. Crops are padded around the already-known
carrier box (large enough that the ball -- tucked, cradled, or just
released -- is very likely inside), resized to a fixed WIDTH (preserving
aspect ratio, no letterboxing) with faint 25/50/75% gridlines so fractional
coordinate estimation-by-eye maps directly onto true image content. Pairs
with ball_manual_apply.py, which converts fractional per-image estimates
back to absolute image coordinates and writes YOLO label files.

Usage:
    python scripts/ball_manual_batch.py --names-file /tmp/batch_names.txt \
        --images-dir /tmp/annot_v7/images --labels-dir /tmp/annot_v7/labels \
        --out-grid /tmp/batch_grid.jpg --out-meta /tmp/batch_meta.json
"""
import argparse
import json
import os

import cv2
import numpy as np


def carrier_box_px(label_path, w, h):
    with open(label_path) as f:
        _, cx, cy, bw, bh = map(float, f.read().split())
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names-file", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--out-grid", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--pad-mult", type=float, default=0.6)
    ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--torso-focus", action="store_true",
                     help="crop top ~30%% above to ~85%% of carrier box height "
                          "(torso/arms, excludes legs) with wide horizontal pad, "
                          "instead of the full body -- more effective resolution "
                          "on the region the ball actually appears in")
    args = ap.parse_args()

    with open(args.names_file) as f:
        names = [l.strip() for l in f if l.strip()]

    disp_w = args.width
    tiles = []
    meta = []

    for idx, name in enumerate(names):
        img_path = os.path.join(args.images_dir, f"{name}.jpg")
        label_path = os.path.join(args.labels_dir, f"{name}.txt")
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        cb = carrier_box_px(label_path, w, h)
        x1, y1, x2, y2 = cb
        bw, bh = x2 - x1, y2 - y1
        if args.torso_focus:
            rx1 = max(0, int(x1 - 0.7 * bw))
            rx2 = min(w, int(x2 + 0.7 * bw))
            ry1 = max(0, int(y1 - 0.3 * bh))
            ry2 = min(h, int(y1 + 0.85 * bh))
        else:
            rx1 = max(0, int(x1 - args.pad_mult * bw))
            ry1 = max(0, int(y1 - args.pad_mult * bh))
            rx2 = min(w, int(x2 + args.pad_mult * bw))
            ry2 = min(h, int(y2 + args.pad_mult * bh))
        crop = img[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape[:2]
        scale = disp_w / cw
        disp_h = max(1, int(ch * scale))
        disp = cv2.resize(crop, (disp_w, disp_h))

        for frac in (0.25, 0.5, 0.75):
            cv2.line(disp, (int(disp_w * frac), 0), (int(disp_w * frac), disp_h), (0, 220, 0), 1)
            cv2.line(disp, (0, int(disp_h * frac)), (disp_w, int(disp_h * frac)), (0, 220, 0), 1)
        label_h = 22
        tile = np.zeros((disp_h + label_h, disp_w, 3), dtype=np.uint8)
        cv2.putText(tile, f"{idx}  {name}", (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tile[label_h:, :] = disp
        tiles.append(tile)
        meta.append({
            "idx": idx, "name": name,
            "crop_region": [rx1, ry1, rx2, ry2],
            "disp_wh": [disp_w, disp_h], "label_h": label_h,
            "frame_w": w, "frame_h": h,
        })

    total_h = sum(t.shape[0] for t in tiles) + args.gap * (len(tiles) - 1)
    grid = np.zeros((total_h, disp_w, 3), dtype=np.uint8)
    y = 0
    for t in tiles:
        grid[y:y + t.shape[0], :] = t
        y += t.shape[0] + args.gap

    cv2.imwrite(args.out_grid, grid)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out_grid} ({len(names)} tiles, {total_h}px tall) and {args.out_meta}")


if __name__ == "__main__":
    main()
