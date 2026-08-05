"""Ring + ball only (no jersey, no learned combiner) ball-carrier scorer,
evaluated on the golden dataset, with an animated GIF of the predicted box
(green=correct, red=wrong) vs. ground truth (yellow) on every golden frame.

Candidates come from the deployed ball-carrier detector
(models/best_ballCarrier_detection.pt) at a low confidence threshold, falling
back to the generic person detector if it finds nothing; each candidate is
scored as det_conf + w_ring*ring_score + w_ball*ball_score and the top-scoring
box is drawn.

Usage:
    python scripts/visualize_ring_ball_on_golden.py --out-gif results/ring_ball_golden.gif \
        --out-json results/eval_ring_ball.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from extract_training_features import ball_score, box_iou, feet_ring_score, plausible_player_box  # noqa: E402


def best_candidate(img, w, h, carrier_model, yolo_model, device, weights):
    res = carrier_model.predict(img, conf=0.10, imgsz=960, verbose=False, device=device)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
    det_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
    source = "carrier_model"

    if len(boxes) == 0:
        res = yolo_model.predict(img, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
        raw_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        keep = [i for i, b in enumerate(raw_boxes) if plausible_player_box(b, w, h)]
        boxes = raw_boxes[keep] if keep else np.empty((0, 4))
        det_confs = np.full(len(boxes), 0.4)
        source = "fallback_yolo11m" if len(boxes) else "none"

    if len(boxes) == 0:
        return None, {}

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best_score, best_box, best_detail = -1.0, None, None
    for b, det_conf in zip(boxes, det_confs):
        ring = feet_ring_score(hsv, b, w, h)
        ball = ball_score(hsv, b, w, h)
        score = weights["det"] * float(det_conf) + weights["ring"] * ring + weights["ball"] * ball
        if score > best_score:
            best_score = score
            best_box = b
            best_detail = {"det_conf": round(float(det_conf), 3), "ring": round(ring, 3),
                            "ball": round(ball, 3), "score": round(score, 3), "source": source}
    return best_box, best_detail


def draw_frame(img, pred_box, gt_box, name, tag, iou, correct, canvas_wh=None):
    """No resizing of the source frame -- drawn at its native captured
    resolution (1280x720 or 1920x1080 depending on source video). If
    canvas_wh is given (needed so every GIF frame has matching dimensions
    when the golden set mixes resolutions), the native frame is placed
    top-left on a black canvas of that size rather than being scaled."""
    frame = img.copy()
    gx1, gy1, gx2, gy2 = [int(v) for v in gt_box]
    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (0, 230, 255), 3)
    if pred_box is not None:
        px1, py1, px2, py2 = [int(v) for v in pred_box]
        color = (0, 200, 0) if correct else (0, 0, 230)
        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 4)
    label = f"{'OK' if correct else 'XX'}  {tag}  iou={iou:.2f}  {name}"
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 900), 34), (0, 0, 0), -1)
    cv2.putText(frame, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    if canvas_wh is not None:
        cw, ch = canvas_wh
        h, w = frame.shape[:2]
        if (w, h) != (cw, ch):
            canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
            canvas[:h, :w] = frame
            frame = canvas
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier-weights", default="models/best_ballCarrier_detection.pt")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--w-det", type=float, default=1.0)
    ap.add_argument("--w-ring", type=float, default=5.0)
    ap.add_argument("--w-ball", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=0.8)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-gif", required=True)
    args = ap.parse_args()
    weights = {"det": args.w_det, "ring": args.w_ring, "ball": args.w_ball}

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    carrier_model = YOLO(args.carrier_weights)
    carrier_model.to(device)
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)

    lbl_paths = sorted(glob.glob(os.path.join(args.golden_dir, "labels", "*.txt")))

    # GIF frames must all share one size; scan native resolutions first so no
    # frame gets scaled down from its captured resolution to fit.
    canvas_w = canvas_h = 0
    for lbl_path in lbl_paths:
        name = os.path.splitext(os.path.basename(lbl_path))[0]
        img = cv2.imread(os.path.join(args.golden_dir, "images", f"{name}.jpg"))
        h, w = img.shape[:2]
        canvas_w, canvas_h = max(canvas_w, w), max(canvas_h, h)
    print(f"[gif] native resolutions found, canvas={canvas_w}x{canvas_h}")

    results = []
    frames = []
    for lbl_path in lbl_paths:
        name = os.path.splitext(os.path.basename(lbl_path))[0]
        with open(lbl_path) as f:
            _, cx, cy, bw, bh = map(float, f.read().split())
        with open(os.path.join(args.golden_dir, "labels", f"{name}.json")) as f:
            meta = json.load(f)
        img = cv2.imread(os.path.join(args.golden_dir, "images", f"{name}.jpg"))
        h, w = img.shape[:2]
        gt_box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]

        box, detail = best_candidate(img, w, h, carrier_model, yolo_model, device, weights)
        iou = float(box_iou([float(v) for v in box], gt_box)) if box is not None else 0.0
        correct = bool(iou >= args.iou_thresh)
        results.append({"name": name, "tag": meta["tag"], "iou": round(iou, 3),
                         "correct": correct, **detail})
        print(f"{'OK ' if correct else 'XX '}{name:<45} iou={iou:.2f} {detail}")
        frames.append(draw_frame(img, box, gt_box, name, meta["tag"], iou, correct,
                                  canvas_wh=(canvas_w, canvas_h)))

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}

    summary = {"method": "ring_ball_handtuned", "weights": weights, "n": n, "n_correct": n_correct,
               "precision": round(n_correct / n, 3), "by_tag": tag_summary, "results": results}
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    pil_frames = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
    pil_frames[0].save(args.out_gif, save_all=True, append_images=pil_frames[1:],
                        duration=int(1000 / args.fps), loop=0, optimize=True)

    print(f"\n=== ring+ball ({weights}): {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")
    print(f"wrote {args.out_json} and {args.out_gif}")


if __name__ == "__main__":
    main()
