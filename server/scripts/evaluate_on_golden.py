"""Evaluate a carrier-picking method against the hand-verified golden dataset.

Methods:
  baseline  - ring-color-wins-across-everyone (the original label_from_annotations.py logic)
  sidetag   - Day-1 fix: restrict to attacking side via huddle-frame tagging + tracking

Usage:
    python scripts/evaluate_on_golden.py --method baseline --out results/eval_baseline.json
    python scripts/evaluate_on_golden.py --method sidetag --out results/eval_sidetag.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from label_from_annotations import best_box_in_frame, find_video  # noqa: E402
from parse_annotations import load_all_huddle_starts, huddle_start_for  # noqa: E402
from pick_carrier_sidetag import pick_carrier_sidetag, box_iou  # noqa: E402


def load_golden(golden_dir):
    items = []
    for lbl_path in sorted(glob.glob(os.path.join(golden_dir, "labels", "*.txt"))):
        name = os.path.splitext(os.path.basename(lbl_path))[0]
        with open(lbl_path) as f:
            _, cx, cy, bw, bh = map(float, f.read().split())
        with open(os.path.join(golden_dir, "labels", f"{name}.json")) as f:
            meta = json.load(f)
        img_path = os.path.join(golden_dir, "images", f"{name}.jpg")
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        gt_box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        items.append({"name": name, "gt_box": gt_box, "img": img, "w": w, "h": h, **meta})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "sidetag", "sidetag+convergence"], required=True)
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--start-times-dir", default="data/Annotations/start_times")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] method={args.method} device={device}")

    golden = load_golden(args.golden_dir)
    huddle_starts = load_all_huddle_starts(args.start_times_dir) if args.method != "baseline" else None

    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)
    huddle_model = YOLO(args.huddle_weights) if args.method != "baseline" else None
    if huddle_model:
        huddle_model.to(device)

    results = []
    for item in golden:
        if args.method == "baseline":
            score, box, color = best_box_in_frame(yolo_model, item["img"], device, item["w"], item["h"])
            side_used = "n/a"
        else:
            video_path = find_video(args.videos_dir, item["video_id"])
            hstart = huddle_start_for(item["start_s"], huddle_starts.get(item["video_id"], []))
            tag = item["tag"] if args.method == "sidetag+convergence" else None
            box, score, color, side_used = pick_carrier_sidetag(
                video_path, hstart, item["t"], yolo_model, huddle_model, device, tag=tag)

        if box is None:
            iou = 0.0
            correct = False
        else:
            iou = float(box_iou([float(v) for v in box], item["gt_box"]))
            correct = bool(iou >= args.iou_thresh)

        results.append({
            "name": item["name"], "video_id": item["video_id"], "tag": item["tag"],
            "iou": round(float(iou), 3), "correct": correct, "score": round(float(score), 3),
            "color": color, "side_used": side_used,
        })
        mark = "OK " if correct else "XX "
        print(f"{mark}{item['name']:<45} iou={iou:.2f} score={score:.3f} side={side_used}")

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {tag: f"{sum(v)}/{len(v)}" for tag, v in sorted(by_tag.items())}

    summary = {
        "method": args.method, "n": n, "n_correct": n_correct,
        "precision": round(n_correct / n, 3) if n else 0.0,
        "by_tag": tag_summary, "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {args.method}: {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
