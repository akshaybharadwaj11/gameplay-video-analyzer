"""Resolve hand-picked (event, frame, box index) answers into YOLO-format
ground-truth boxes, then re-extract the full-resolution frame from source
video.

Usage:
    python scripts/build_golden_dataset.py --candidates /tmp/golden/candidates \
        --answers /tmp/golden/answers_v2.json --videos-dir data/videos/NFL_Blitz \
        --out results/golden_dataset
"""
import argparse
import json
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.candidates, "meta.json")) as f:
        meta = {m["name"]: m for m in json.load(f)}
    with open(args.answers) as f:
        answers = json.load(f)

    out_images = os.path.join(args.out, "images")
    out_labels = os.path.join(args.out, "labels")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    caps = {}
    n_saved = n_skipped = 0
    for name, ans in answers.items():
        m = meta[name]
        fb = m["frame_boxes"][ans["frame"]]
        if ans["idx"] >= len(fb["boxes"]):
            print(f"[warn] {name}: idx {ans['idx']} out of range, skipping")
            n_skipped += 1
            continue
        box = fb["boxes"][ans["idx"]]

        video_id = m["video_id"]
        if video_id not in caps:
            for ext in (".mp4", ".mkv", ".webm"):
                p = os.path.join(args.videos_dir, video_id + ext)
                if os.path.exists(p):
                    caps[video_id] = cv2.VideoCapture(p)
                    break
        cap = caps[video_id]
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_idx = int(fb["t"] * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            print(f"[warn] {name}: could not re-read frame, skipping")
            n_skipped += 1
            continue

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h

        cv2.imwrite(os.path.join(out_images, f"{name}.jpg"), frame)
        with open(os.path.join(out_labels, f"{name}.txt"), "w") as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        meta_out = {"video_id": video_id, "tag": m["tag"], "modifier": m["modifier"],
                    "start_s": m["start_s"], "t": fb["t"]}
        with open(os.path.join(out_labels, f"{name}.json"), "w") as f:
            json.dump(meta_out, f)
        n_saved += 1

    for cap in caps.values():
        cap.release()
    print(f"golden dataset: saved={n_saved} skipped={n_skipped} -> {args.out}")


if __name__ == "__main__":
    main()
