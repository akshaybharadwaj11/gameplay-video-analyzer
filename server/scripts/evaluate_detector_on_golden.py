"""Evaluate the actual deployed ball-carrier detector (best_ballCarrier_detection.pt)
directly against the golden dataset -- single forward pass per image, no
combiner/side-tagging/ring heuristics involved. This is the real production
model, distinct from everything in the labeling pipeline.

Usage:
    python scripts/evaluate_detector_on_golden.py --weights models/best_ballCarrier_detection.pt \
        --out results/eval_detector.json
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.weights)
    model.to(device)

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

        res = model.predict(img, conf=args.conf, imgsz=960, verbose=False, device=device)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))

        if len(boxes) == 0:
            iou, det_conf, n_dets = 0.0, 0.0, 0
        else:
            best_i = int(np.argmax(confs))
            iou = float(box_iou(boxes[best_i], gt_box))
            det_conf = float(confs[best_i])
            n_dets = len(boxes)

        correct = bool(iou >= args.iou_thresh)
        results.append({"name": name, "tag": meta["tag"], "iou": round(iou, 3),
                         "correct": correct, "conf": round(det_conf, 3), "n_dets": n_dets})
        print(f"{'OK ' if correct else 'XX '}{name:<45} iou={iou:.2f} conf={det_conf:.3f} n_dets={n_dets}")

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}

    summary = {"weights": args.weights, "n": n, "n_correct": n_correct,
               "precision": round(n_correct / n, 3), "by_tag": tag_summary, "results": results}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {args.weights}: {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")


if __name__ == "__main__":
    main()
