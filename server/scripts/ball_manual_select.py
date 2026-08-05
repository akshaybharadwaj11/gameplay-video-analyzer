"""Interactive replacement for the batch_grid.jpg + hand-edited estimates.json
workflow (ball_manual_batch.py + ball_manual_apply.py): for each candidate,
pops an OpenCV window showing the torso-focused crop (same crop_region logic
as ball_manual_batch.py) scaled up for easier clicking. Drag a box over the
ball with the mouse, press SPACE/ENTER to confirm, or press Esc/'c' with no
drag to skip a frame where the ball isn't confidently locatable. Writes the
YOLO label file for that frame immediately -- no intermediate JSON, no
coordinate math by hand.

Resumable: frames that already have a label file in --out-labels-dir are
skipped on a re-run unless --overwrite is passed, so you can stop mid-batch
with Ctrl+C in the terminal and pick up later.

Usage:
    python scripts/ball_manual_select.py --names-file results/ball_manual_review/batch_01_names.txt \
        --images-dir data/ball_labeling/images --labels-dir data/ball_labeling/labels \
        --out-labels-dir data/ball_labeling/ball_labels
"""
import argparse
import os

import cv2


def carrier_box_px(label_path, w, h):
    with open(label_path) as f:
        _, cx, cy, bw, bh = map(float, f.read().split())
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def crop_region(box, w, h, torso_focus, pad_mult):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if torso_focus:
        rx1 = max(0, int(x1 - 0.7 * bw))
        rx2 = min(w, int(x2 + 0.7 * bw))
        ry1 = max(0, int(y1 - 0.3 * bh))
        ry2 = min(h, int(y1 + 0.85 * bh))
    else:
        rx1 = max(0, int(x1 - pad_mult * bw))
        ry1 = max(0, int(y1 - pad_mult * bh))
        rx2 = min(w, int(x2 + pad_mult * bw))
        ry2 = min(h, int(y2 + pad_mult * bh))
    return rx1, ry1, rx2, ry2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names-file", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--out-labels-dir", required=True)
    ap.add_argument("--display-width", type=int, default=640)
    ap.add_argument("--pad-mult", type=float, default=0.6)
    ap.add_argument("--torso-focus", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.names_file) as f:
        names = [l.strip() for l in f if l.strip()]
    os.makedirs(args.out_labels_dir, exist_ok=True)

    window = "ball_manual_select  [drag box over ball, SPACE/ENTER=confirm, Esc/c=skip frame]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    written = skipped = already_done = 0
    for i, name in enumerate(names):
        out_label = os.path.join(args.out_labels_dir, f"{name}.txt")
        if os.path.exists(out_label) and not args.overwrite:
            already_done += 1
            continue

        img = cv2.imread(os.path.join(args.images_dir, f"{name}.jpg"))
        h, w = img.shape[:2]
        cb = carrier_box_px(os.path.join(args.labels_dir, f"{name}.txt"), w, h)
        rx1, ry1, rx2, ry2 = crop_region(cb, w, h, args.torso_focus, args.pad_mult)
        crop = img[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape[:2]
        scale = args.display_width / cw
        dh = max(1, int(ch * scale))
        disp = cv2.resize(crop, (args.display_width, dh), interpolation=cv2.INTER_CUBIC)
        for frac in (0.25, 0.5, 0.75):
            cv2.line(disp, (int(args.display_width * frac), 0), (int(args.display_width * frac), dh), (0, 220, 0), 1)
            cv2.line(disp, (0, int(dh * frac)), (args.display_width, int(dh * frac)), (0, 220, 0), 1)
        banner = f"[{i + 1}/{len(names)}] {name}"
        cv2.putText(disp, banner, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow(window, disp)
        bx, by, bw_, bh_ = cv2.selectROI(window, disp, showCrosshair=True, fromCenter=False)

        if bw_ < 3 or bh_ < 3:
            skipped += 1
            print(f"[skip] {name}")
        else:
            # display -> crop-region px -> absolute frame px
            abs_x1 = rx1 + bx / scale
            abs_y1 = ry1 + by / scale
            abs_x2 = rx1 + (bx + bw_) / scale
            abs_y2 = ry1 + (by + bh_) / scale
            cx, cy = (abs_x1 + abs_x2) / 2 / w, (abs_y1 + abs_y2) / 2 / h
            bw_n, bh_n = (abs_x2 - abs_x1) / w, (abs_y2 - abs_y1) / h
            with open(out_label, "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}\n")
            written += 1
            print(f"[label] {name} -> box=({abs_x1:.0f},{abs_y1:.0f},{abs_x2:.0f},{abs_y2:.0f})")

    cv2.destroyAllWindows()
    print(f"\nwritten={written} skipped={skipped} already_done={already_done} -> {args.out_labels_dir}")


if __name__ == "__main__":
    main()
