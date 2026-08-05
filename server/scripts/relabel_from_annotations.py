"""v2 of the annotation-driven labeling pipeline: re-processes ALL events
from data/Annotations/actions/ using the fixed detection filters (crowd
detections, aspect ratio, HUD/turbo-zone ring contamination -- see
extract_training_features.plausible_player_box / in_hud_zone) and the
trained logistic-regression combiner instead of the original naive
"highest ring score wins" heuristic from label_from_annotations.py.

Expected to both recover events the original pipeline skipped (bugs
rejected valid candidates) and fix some it got wrong (naive heuristic
picked the wrong candidate the combiner wouldn't).

Usage:
    python scripts/relabel_from_annotations.py --model models/carrier_combiner_v4.json \
        --out-images /tmp/annot_v2/images --out-labels /tmp/annot_v2/labels
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from extract_training_features import (ball_score, box_iou, extract_row_features,  # noqa: E402
                                        feet_ring_score, plausible_player_box, tag_onehot)
from label_from_annotations import candidate_times, find_video  # noqa: E402
from parse_annotations import load_all_events  # noqa: E402


def score_row(model, row):
    z = model["intercept"] + sum(c * row[f] for c, f in zip(model["coef"], model["features"]))
    return 1.0 / (1.0 + math.exp(-z))


def candidates_in_frame(frame, w, h, tag, yolo_model, huddle_model, device, model):
    """All (box, prob) candidates in this single frame -- unlike the old
    best_in_frame, doesn't collapse to a single winner here, so temporal
    voting across frames can consider every candidate, not just each
    frame's local best (the true carrier isn't always the single-frame
    argmax in every sampled frame, only needs to win on average)."""
    res = yolo_model.predict(frame, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
    boxes = [b for b in boxes if plausible_player_box(b, w, h)]
    if not boxes:
        return []

    hres = huddle_model.predict(frame, conf=0.3, imgsz=960, verbose=False, device=device)[0]
    hboxes = hres.boxes.xyxy.cpu().numpy() if len(hres.boxes) else np.empty((0, 4))
    hcls = hres.boxes.cls.cpu().numpy() if len(hres.boxes) else np.empty((0,))

    boxes_meta = []
    for b in boxes:
        best_iou, best_cls = 0.0, None
        for hb, hc in zip(hboxes, hcls):
            v = box_iou(hb, b)
            if v > best_iou:
                best_iou, best_cls = v, int(hc)
        side = ("attacker" if best_cls == 0 else "defender") if best_iou >= 0.3 else None
        boxes_meta.append({"box": b, "side": side})

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    out = []
    for m in boxes_meta:
        b = m["box"]
        ring = feet_ring_score(hsv, b, w, h)
        ball = ball_score(hsv, b, w, h)
        extra = extract_row_features(b, boxes_meta, w, h)
        row = {"ring_score": ring, "ball_score": ball, **extra, **tag_onehot(tag)}
        prob = score_row(model, row)
        out.append((b, prob))
    return out


def process_video(video_id, events, videos_dir, yolo_model, huddle_model, device, model,
                   out_images, out_labels, min_prob):
    video_path = find_video(videos_dir, video_id)
    if video_path is None:
        print(f"[skip video] {video_id}: no local file")
        return 0, 0

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    saved = skipped = 0
    for ev in events:
        # Simple single-best-frame selection (max prob across all candidate
        # frames' candidates) -- this, NOT temporal voting, is what produced
        # the dataset validated at 66.7% on golden (Day 5). Temporal voting
        # (Day 8) measurably regressed accuracy and must not be used here.
        best = (-1.0, None, None, None)  # prob, box, frame, frame_idx
        for t in candidate_times(ev["tag"], ev["modifier"], ev["start_s"], ev["end_s"]):
            frame_idx = min(int(t * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            cands = candidates_in_frame(frame, frame_w, frame_h, ev["tag"], yolo_model, huddle_model, device, model)
            for box, prob in cands:
                if prob > best[0]:
                    best = (prob, box, frame, frame_idx)

        prob, box, frame, frame_idx = best
        if box is not None and prob >= min_prob:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h
            bw, bh = (x2 - x1) / frame_w, (y2 - y1) / frame_h
            name = f"annot3_{video_id}_{ev['tag']}_{ev['start_s']:.2f}".replace(".", "_")
            cv2.imwrite(os.path.join(out_images, f"{name}.jpg"), frame)
            with open(os.path.join(out_labels, f"{name}.txt"), "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            with open(os.path.join(out_labels, f"{name}.json"), "w") as f:
                json.dump({"video_id": video_id, "tag": ev["tag"], "frame_idx": frame_idx,
                            "t": round(frame_idx / fps, 3)}, f)
            print(f"[label] {video_id} {ev['tag']:<14} t={ev['start_s']:7.2f}s prob={prob:.3f} -> {name}")
            saved += 1
        else:
            skipped += 1
            print(f"[skip] {video_id} {ev['tag']:<14} t={ev['start_s']:7.2f}s best_prob={prob:.3f}")
    cap.release()
    return saved, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--annotations-dir", default="data/Annotations/actions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-images", required=True)
    ap.add_argument("--out-labels", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--min-prob", type=float, default=0.5)
    ap.add_argument("--video-id", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_images, exist_ok=True)
    os.makedirs(args.out_labels, exist_ok=True)

    with open(args.model) as f:
        model = json.load(f)

    by_video = load_all_events(args.annotations_dir)
    if args.video_id:
        by_video = {args.video_id: by_video[args.video_id]}

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[relabel] device={device}")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)
    huddle_model = YOLO(args.huddle_weights)
    huddle_model.to(device)

    total_saved = total_skipped = 0
    for video_id, events in by_video.items():
        print(f"\n=== {video_id}: {len(events)} events ===")
        saved, skipped = process_video(video_id, events, args.videos_dir, yolo_model, huddle_model,
                                        device, model, args.out_images, args.out_labels, args.min_prob)
        total_saved += saved
        total_skipped += skipped
        print(f"--- {video_id}: saved={saved} skipped={skipped} ---")

    print(f"\n[relabel] TOTAL: saved={total_saved} skipped={total_skipped}")


if __name__ == "__main__":
    main()
