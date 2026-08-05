"""Quick interactive review tool for the auto-labeled ball_carrier frames.

Walks through image/label pairs (by default, only files matching --prefix,
i.e. the newly auto-labeled "ring_*" white-marker frames — the pre-existing
blue-marker frames are left alone), shows the current box, and lets you
accept, fix, or delete each one. Progress is saved so you can quit and
resume later.

Controls (shown on-screen too):
    a / space / enter  accept as-is, next
    f                   fix the box (drag a new rectangle, then press
                        ENTER/SPACE to confirm it, or 'c' to cancel the redraw)
    x                   delete this image+label pair from the dataset
    p                   go back to the previous frame
    q                   quit (progress is saved to .review_progress.json)

Usage:
    python scripts/review_labels.py --dataset-dir /tmp/bc_merge --split train
    python scripts/review_labels.py --dataset-dir /tmp/bc_merge --split val
"""
import argparse
import json
import os

import cv2

WINDOW = "review"


def load_label(path):
    with open(path) as f:
        parts = f.read().split()
    cls, cx, cy, bw, bh = parts[0], *map(float, parts[1:])
    return cls, cx, cy, bw, bh


def save_label(path, cls, cx, cy, bw, bh):
    with open(path, "w") as f:
        f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def to_pixels(cx, cy, bw, bh, w, h):
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return x1, y1, x2, y2


def to_yolo(x1, y1, x2, y2, w, h):
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return cx, cy, bw, bh


def draw_overlay(img, box, name, idx, total):
    disp = img.copy()
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 0, 255), 3)
    h = disp.shape[0]
    bar = disp.copy()
    cv2.rectangle(bar, (0, h - 60), (disp.shape[1], h), (0, 0, 0), -1)
    disp = cv2.addWeighted(bar, 0.6, disp, 0.4, 0)
    cv2.putText(disp, f"[{idx+1}/{total}] {name}", (10, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(disp, "a=accept  f=fix box  x=delete  p=prev  q=quit",
                (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return disp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True, help="dir containing images/<split> and labels/<split>")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--prefix", default="ring_", help="only review files starting with this prefix")
    ap.add_argument("--progress-file", default=None)
    args = ap.parse_args()

    images_dir = os.path.join(args.dataset_dir, "images", args.split)
    labels_dir = os.path.join(args.dataset_dir, "labels", args.split)
    progress_file = args.progress_file or os.path.join(args.dataset_dir, f".review_progress_{args.split}.json")

    names = sorted(
        os.path.splitext(f)[0] for f in os.listdir(images_dir)
        if f.startswith(args.prefix) and f.lower().endswith(".jpg")
    )
    if not names:
        print(f"No files matching prefix {args.prefix!r} in {images_dir}")
        return

    start_idx = 0
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            saved = json.load(f)
        start_idx = saved.get("idx", 0)
        print(f"Resuming from frame {start_idx+1}/{len(names)}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    accepted = fixed = deleted = 0
    i = start_idx
    while 0 <= i < len(names):
        name = names[i]
        img_path = os.path.join(images_dir, f"{name}.jpg")
        lbl_path = os.path.join(labels_dir, f"{name}.txt")
        if not os.path.exists(img_path) or not os.path.exists(lbl_path):
            i += 1
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        cls, cx, cy, bw, bh = load_label(lbl_path)
        box = to_pixels(cx, cy, bw, bh, w, h)

        cv2.imshow(WINDOW, draw_overlay(img, box, name, i, len(names)))
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("a"), 32, 13):  # accept / space / enter
            accepted += 1
            i += 1
        elif key == ord("f"):  # fix box
            roi = cv2.selectROI(WINDOW, img, showCrosshair=True, fromCenter=False)
            x, y, rw, rh = roi
            if rw > 0 and rh > 0:
                new_cx, new_cy, new_bw, new_bh = to_yolo(x, y, x + rw, y + rh, w, h)
                save_label(lbl_path, cls, new_cx, new_cy, new_bw, new_bh)
                fixed += 1
                print(f"[fixed] {name}")
            else:
                print(f"[fix cancelled] {name}")
            i += 1
        elif key == ord("x"):  # delete
            os.remove(img_path)
            os.remove(lbl_path)
            deleted += 1
            print(f"[deleted] {name}")
            i += 1
        elif key == ord("p"):  # previous
            i = max(0, i - 1)
        elif key == ord("q"):
            break
        # any other key: redisplay same frame without advancing

        with open(progress_file, "w") as f:
            json.dump({"idx": i}, f)

    cv2.destroyAllWindows()
    print(f"\nSession summary: accepted={accepted} fixed={fixed} deleted={deleted}")
    print(f"Progress saved to {progress_file} (re-run the same command to resume)")


if __name__ == "__main__":
    main()
