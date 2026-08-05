"""Apply manually-estimated fractional ball boxes (from viewing the montage
produced by ball_manual_batch.py) back to absolute image coordinates, write
YOLO label files, and render a verification montage (same vertical-stack
layout) to check before committing.

Estimates file: JSON dict {"<idx>": [x1_frac, y1_frac, x2_frac, y2_frac]}
(fractions of that image's own crop_region, 0-1) or {"<idx>": null} to skip
(ball not confidently locatable).

Usage:
    python scripts/ball_manual_apply.py --meta /tmp/batch_meta.json \
        --estimates /tmp/batch_estimates.json --images-dir /tmp/annot_v7/images \
        --out-labels-dir /tmp/ball_dataset/labels --out-verify /tmp/batch_verify.jpg
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--estimates", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-labels-dir", required=True)
    ap.add_argument("--out-verify", required=True)
    ap.add_argument("--gap", type=int, default=6)
    args = ap.parse_args()

    with open(args.meta) as f:
        meta = json.load(f)
    with open(args.estimates) as f:
        estimates = json.load(f)

    os.makedirs(args.out_labels_dir, exist_ok=True)
    disp_w = meta[0]["disp_wh"][0]
    tiles = []
    written = skipped = 0

    for m in meta:
        idx, name = m["idx"], m["name"]
        est = estimates.get(str(idx))
        img_path = os.path.join(args.images_dir, f"{name}.jpg")
        img = cv2.imread(img_path)
        rx1, ry1, rx2, ry2 = m["crop_region"]
        crop = img[ry1:ry2, rx1:rx2].copy()
        dw, dh = m["disp_wh"]
        label_h = m["label_h"]
        disp = cv2.resize(crop, (dw, dh))

        if est is None:
            skipped += 1
            color, text = (0, 0, 255), f"{idx} SKIP"
        else:
            fx1, fy1, fx2, fy2 = est
            cw, ch = rx2 - rx1, ry2 - ry1
            bx1, by1, bx2, by2 = fx1 * cw, fy1 * ch, fx2 * cw, fy2 * ch
            abs_x1, abs_y1, abs_x2, abs_y2 = rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2
            fw, fh = m["frame_w"], m["frame_h"]
            cx, cy = (abs_x1 + abs_x2) / 2 / fw, (abs_y1 + abs_y2) / 2 / fh
            bw, bh = (abs_x2 - abs_x1) / fw, (abs_y2 - abs_y1) / fh
            with open(os.path.join(args.out_labels_dir, f"{name}.txt"), "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            written += 1
            scale = dw / cw
            dbx1, dby1, dbx2, dby2 = int(bx1 * scale), int(by1 * scale), int(bx2 * scale), int(by2 * scale)
            cv2.rectangle(disp, (dbx1, dby1), (dbx2, dby2), (0, 0, 255), 2)
            color, text = (0, 255, 255), f"{idx}  {name}"

        tile = np.zeros((dh + label_h, dw, 3), dtype=np.uint8)
        cv2.putText(tile, text, (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tile[label_h:, :] = disp
        tiles.append(tile)

    total_h = sum(t.shape[0] for t in tiles) + args.gap * (len(tiles) - 1)
    grid = np.zeros((total_h, disp_w, 3), dtype=np.uint8)
    y = 0
    for t in tiles:
        grid[y:y + t.shape[0], :] = t
        y += t.shape[0] + args.gap
    cv2.imwrite(args.out_verify, grid)

    print(f"written={written} skipped={skipped} -> {args.out_verify}")


if __name__ == "__main__":
    main()
