"""Extract per-candidate features from already-labeled frames, for training
a learned combiner (logistic regression) instead of hand-tuned weights.

Deliberately single-frame, no tracking: side-tagging and convergence are
computed by running the huddle attacker/defender classifier directly on
the SAME target frame the ring score comes from (IoU-matched to detected
person boxes), rather than tracking from the pre-snap huddle. Day 1-3
found ByteTrack ID persistence unreliable over multi-second gaps and the
huddle classifier unreliable when re-run mid-play -- a learned model can
decide how much to trust a noisier single-frame side signal; a hard-coded
weight can't. This also removes the tracker-reset/ID-churn fragility
entirely, and makes both training and inference use identical, cheap
(two-model-call) feature computation.

Usage:
    python scripts/extract_training_features.py --dataset-dir /tmp/annot_merge \
        --split train --out results/features_train.csv
"""
import argparse
import csv
import json
import os
import re
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from label_from_annotations import find_video  # noqa: E402
from utils.carrier_scoring import (  # noqa: E402
    ball_score, box_iou, defender_proximity, feet_ring_score, in_hud_zone,
    jersey_score, plausible_player_box,
)

VIDEO_IDS = ["U_91sJB-hwk", "kVoeOjOrGa0", "8OwDdko5tgk", "05BEfW52TCU", "WSFIpXwWAyg"]
TAGS = ["PASS_THROW", "PASS_CATCH", "TACKLE_BIG_HIT", "TACKLE_DIVE", "TACKLE_WRAP",
        "TACKLE", "STIFF_ARM", "HURDLE", "WALL_MOVE", "JUKE", "SPIN"]


def parse_name(name):
    """'annot_U_91sJB-hwk_PASS_THROW_240_50' -> ('U_91sJB-hwk', 'PASS_THROW')."""
    for prefix in ("ring_", "annot3_", "annot2_", "annot_"):
        if name.startswith(prefix):
            rest = name[len(prefix):]
            break
    else:
        rest = name
    video_id = next((v for v in sorted(VIDEO_IDS, key=len, reverse=True) if rest.startswith(v)), None)
    tag = None
    if video_id:
        after = rest[len(video_id) + 1:]
        tag = next((t for t in sorted(TAGS, key=len, reverse=True) if after.startswith(t)), None)
    return video_id, tag


def precompute_preceding_boxes(video_path, frame_idx, yolo_model, device, frame_w, frame_h,
                                n_back=3, step=2):
    """Detect person boxes in a few frames immediately before frame_idx --
    ONCE per image, not once per candidate. Deliberately short-range (a
    few frames, tens of milliseconds apart), unlike the multi-second
    persistent tracking Day 9 found catastrophically unreliable: a player
    can't move far in 1-2 frame steps, so simple nearest-neighbor
    frame-to-frame matching (done later, per-candidate) is a much easier,
    lower-risk problem than maintaining identity across a whole play.
    Returns a list of box-lists, nearest frame first."""
    cap = cv2.VideoCapture(video_path)
    out = []
    for i in range(1, n_back + 1):
        prev_idx = frame_idx - i * step
        if prev_idx < 0:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
        ok, frame = cap.read()
        if not ok:
            break
        res = yolo_model.predict(frame, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        out.append([b for b in boxes if plausible_player_box(b, frame_w, frame_h)])
    cap.release()
    return out


def motion_features(box, preceding_boxes_list, search_radius_heights=1.5):
    """Greedy nearest-centroid match of `box` back through
    preceding_boxes_list (nearest frame first), stopping at the first gap.
    Returns (speed, n_matched): speed is total displacement from the
    farthest matched frame back to `box`, normalized by box height and by
    number of steps matched (so it's a per-step speed, comparable across
    candidates); n_matched is how many consecutive preceding frames found
    a match (0 if even the nearest frame had nothing within range --
    common for a frame the player wasn't clearly visible in, not
    necessarily meaningful)."""
    x1, y1, x2, y2 = box
    h0 = max(y2 - y1, 1.0)
    cur_cx, cur_cy = (x1 + x2) / 2, (y1 + y2) / 2
    positions = [(cur_cx, cur_cy)]

    for boxes in preceding_boxes_list:
        best_b, best_d = None, None
        for b in boxes:
            bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            d = ((bcx - cur_cx) ** 2 + (bcy - cur_cy) ** 2) ** 0.5
            if d < search_radius_heights * h0 and (best_d is None or d < best_d):
                best_b, best_d = b, d
        if best_b is None:
            break
        cur_cx, cur_cy = (best_b[0] + best_b[2]) / 2, (best_b[1] + best_b[3]) / 2
        positions.append((cur_cx, cur_cy))

    n_matched = len(positions) - 1
    if n_matched == 0:
        return 0.0, 0
    dx = positions[0][0] - positions[-1][0]
    dy = positions[0][1] - positions[-1][1]
    dist = (dx ** 2 + dy ** 2) ** 0.5
    speed = dist / h0 / n_matched
    return speed, n_matched


def tag_onehot(tag):
    tag = (tag or "").upper()
    return {
        "tag_pass_throw": int(tag == "PASS_THROW"),
        "tag_pass_catch": int(tag == "PASS_CATCH"),
        "tag_tackle": int(tag.startswith("TACKLE")),
        "tag_move": int(tag in ("JUKE", "SPIN", "STIFF_ARM", "HURDLE", "WALL_MOVE")),
    }


def extract_row_features(box, boxes_meta, frame_w, frame_h):
    """boxes_meta: list of dicts with 'box' and 'side' for every candidate
    in this frame (side in {'attacker','defender',None})."""
    side = next((m["side"] for m in boxes_meta if m["box"] is box), None)
    defender_boxes = [m["box"] for m in boxes_meta if m["side"] == "defender" and m["box"] is not box]

    return {
        "is_attacker": int(side == "attacker"),
        "is_defender": int(side == "defender"),
        "defender_proximity": round(defender_proximity(box, defender_boxes), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--with-motion", action="store_true",
                     help="compute short-range motion features (needs a {name}.json sidecar "
                          "with frame_idx per image, and the source video)")
    ap.add_argument("--with-jersey", action="store_true",
                     help="add a jersey-number OCR feature, gated by --min-jersey-conf")
    ap.add_argument("--min-jersey-conf", type=float, default=0.5,
                     help="OCR confidence (0-1) below which jersey_score is reported as 0 "
                          "(no usable read) instead of a shaky guess")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)
    huddle_model = YOLO(args.huddle_weights)
    huddle_model.to(device)

    images_dir = os.path.join(args.dataset_dir, "images", args.split)
    labels_dir = os.path.join(args.dataset_dir, "labels", args.split)
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.lower().endswith(".jpg"))

    rows = []
    for i, name in enumerate(names):
        video_id, tag = parse_name(name)
        img = cv2.imread(os.path.join(images_dir, f"{name}.jpg"))
        h, w = img.shape[:2]
        with open(os.path.join(labels_dir, f"{name}.txt")) as f:
            _, cx, cy, bw, bh = map(float, f.read().split())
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
        if args.with_motion:
            json_path = os.path.join(labels_dir, f"{name}.json")
            if os.path.exists(json_path):
                with open(json_path) as f:
                    img_meta = json.load(f)
                video_path = find_video(args.videos_dir, img_meta["video_id"])
                if video_path is not None:
                    preceding_boxes = precompute_preceding_boxes(
                        video_path, img_meta["frame_idx"], yolo_model, device, w, h)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for m in boxes_meta:
            b = m["box"]
            ring = feet_ring_score(hsv, b, w, h)
            ball = ball_score(hsv, b, w, h)
            extra = extract_row_features(b, boxes_meta, w, h)
            label = int(box_iou(list(b), gt_box) >= 0.5)
            row = {
                "name": name, "video_id": video_id, "tag": tag,
                "ring_score": round(float(ring), 4), "ball_score": round(float(ball), 4),
                **extra, **tag_onehot(tag), "label": label,
            }
            if args.with_motion:
                speed, n_matched = motion_features(b, preceding_boxes)
                row["motion_speed"] = round(float(speed), 4)
                row["motion_matched"] = n_matched
            if args.with_jersey:
                jersey, digits = jersey_score(img, b, w, h, min_conf=args.min_jersey_conf)
                row["jersey_score"] = round(float(jersey), 4)
                row["jersey_digits"] = digits
            rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{len(names)}] {name}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    n_pos = sum(r["label"] for r in rows)
    print(f"wrote {len(rows)} rows ({n_pos} positive) -> {args.out}")


if __name__ == "__main__":
    main()
