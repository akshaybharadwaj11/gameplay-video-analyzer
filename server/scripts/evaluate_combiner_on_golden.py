"""Evaluate the learned logistic-regression combiner on the golden dataset
(held out entirely from training). Single-frame features, same computation
as extract_training_features.py, no tracking.

Usage:
    python scripts/evaluate_combiner_on_golden.py --model models/carrier_combiner.json \
        --out results/eval_combiner.json
"""
import argparse
import glob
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
                                        feet_ring_score, jersey_score, motion_features,
                                        plausible_player_box, precompute_preceding_boxes, tag_onehot)
from label_from_annotations import find_video  # noqa: E402
from pick_carrier_sidetag import box_iou as iou2  # noqa: E402


def score_row(model, row):
    z = model["intercept"] + sum(c * row[f] for c, f in zip(model["coef"], model["features"]))
    return 1.0 / (1.0 + math.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.model) as f:
        model = json.load(f)
    use_motion = "motion_speed" in model["features"]
    use_jersey = "jersey_score" in model["features"]

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)
    huddle_model = YOLO(args.huddle_weights)
    huddle_model.to(device)

    results = []
    for lbl_path in sorted(glob.glob(os.path.join(args.golden_dir, "labels", "*.txt"))):
        name = os.path.splitext(os.path.basename(lbl_path))[0]
        with open(lbl_path) as f:
            _, cx, cy, bw, bh = map(float, f.read().split())
        with open(os.path.join(args.golden_dir, "labels", f"{name}.json")) as f:
            meta = json.load(f)
        img = cv2.imread(os.path.join(args.golden_dir, "images", f"{name}.jpg"))
        h, w = img.shape[:2]
        gt_box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]

        res = yolo_model.predict(img, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        boxes = [b for b in boxes if plausible_player_box(b, w, h)]

        hres = huddle_model.predict(img, conf=0.3, imgsz=960, verbose=False, device=device)[0]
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

        preceding_boxes = []
        if use_motion:
            video_path = find_video(args.videos_dir, meta["video_id"])
            if video_path is not None:
                cap2 = cv2.VideoCapture(video_path)
                fps = cap2.get(cv2.CAP_PROP_FPS)
                cap2.release()
                frame_idx = round(meta["t"] * fps)
                preceding_boxes = precompute_preceding_boxes(video_path, frame_idx, yolo_model, device, w, h)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        best_prob, best_box = -1.0, None
        for m in boxes_meta:
            b = m["box"]
            ring = feet_ring_score(hsv, b, w, h)
            ball = ball_score(hsv, b, w, h)
            extra = extract_row_features(b, boxes_meta, w, h)
            row = {"ring_score": ring, "ball_score": ball, **extra, **tag_onehot(meta["tag"])}
            if use_motion:
                speed, _ = motion_features(b, preceding_boxes)
                row["motion_speed"] = speed
            if use_jersey:
                jersey, _ = jersey_score(img, b, w, h)
                row["jersey_score"] = jersey
            prob = score_row(model, row)
            if prob > best_prob:
                best_prob, best_box = prob, b

        iou = float(iou2([float(v) for v in best_box], gt_box)) if best_box is not None else 0.0
        correct = bool(iou >= args.iou_thresh)
        results.append({"name": name, "tag": meta["tag"], "iou": round(iou, 3),
                         "correct": correct, "prob": round(float(best_prob), 3)})
        print(f"{'OK ' if correct else 'XX '}{name:<45} iou={iou:.2f} prob={best_prob:.3f}")

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}

    summary = {"method": "learned_combiner", "n": n, "n_correct": n_correct,
               "precision": round(n_correct / n, 3), "by_tag": tag_summary, "results": results}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== learned_combiner: {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")


if __name__ == "__main__":
    main()
