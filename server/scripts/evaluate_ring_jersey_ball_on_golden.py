"""Hand-tuned (not learned) ball-carrier scorer combining three signals, tested
on the golden dataset:

  1. ring_score   -- the existing blue/white control-ring color match at the
                      candidate's feet (extract_training_features.feet_ring_score).
  2. jersey_score -- NEW: OCR (pytesseract, digit-only) on the candidate's torso
                      region. A cleanly-read jersey number is evidence this is a
                      sharp, camera-focused, unoccluded player crop -- exactly the
                      profile of "the player the camera/game is emphasizing",
                      which correlates with being the carrier.
  3. ball_score   -- the existing HSV-blob football-color heuristic
                      (extract_training_features.ball_score), included when
                      the ball happens to be visible; many frames it isn't (see
                      results/day6_ball_heuristic.md, day7_ball_autolabel_failed.md).

Candidates come from the DEPLOYED ball-carrier detector
(models/best_ballCarrier_detection.pt) at a low confidence threshold, so it
supplies several candidates per frame instead of collapsing to one -- ring +
jersey + ball then re-rank among those. Falls back to the generic person
detector (yolo11m) if the ball-carrier detector finds nothing in a frame.

Usage:
    python scripts/evaluate_ring_jersey_ball_on_golden.py \
        --carrier-weights models/best_ballCarrier_detection.pt \
        --out results/eval_ring_jersey_ball.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import pytesseract
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from extract_training_features import ball_score, box_iou, feet_ring_score, plausible_player_box  # noqa: E402


def jersey_score(bgr, box, frame_w, frame_h):
    """OCR the torso band (below the helmet, above the waist) for a digit
    string. Tries both raw grayscale and an Otsu-thresholded binary version
    (jersey numbers are high-contrast but jersey color varies team to team,
    so no single fixed color mask generalizes) and keeps whichever pytesseract
    call returns the higher mean confidence on digit characters."""
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return 0.0, ""
    ty1 = int(y1 + 0.18 * bh)
    ty2 = int(y1 + 0.55 * bh)
    tx1 = max(0, int(x1 - 0.05 * bw))
    tx2 = min(frame_w, int(x2 + 0.05 * bw))
    ty1, ty2 = max(0, ty1), min(frame_h, ty2)
    if tx2 <= tx1 or ty2 <= ty1:
        return 0.0, ""
    crop = bgr[ty1:ty2, tx1:tx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = 128 / max(1, gray.shape[0])
    up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_conf, best_text = 0.0, ""
    for variant in (up, otsu, 255 - otsu):
        data = pytesseract.image_to_data(
            variant, config="--psm 7 -c tessedit_char_whitelist=0123456789",
            output_type=pytesseract.Output.DICT)
        for text, conf in zip(data["text"], data["conf"]):
            text = text.strip()
            conf = float(conf)
            if text.isdigit() and 1 <= len(text) <= 2 and conf > best_conf:
                best_conf, best_text = conf, text
    return max(0.0, best_conf) / 100.0, best_text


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
        jersey, digits = jersey_score(img, b, w, h)
        score = (weights["det"] * float(det_conf) + weights["ring"] * ring
                  + weights["jersey"] * jersey + weights["ball"] * ball)
        if score > best_score:
            best_score = score
            best_box = b
            best_detail = {"det_conf": round(float(det_conf), 3), "ring": round(ring, 3),
                            "jersey": round(jersey, 3), "jersey_digits": digits,
                            "ball": round(ball, 3), "score": round(score, 3), "source": source}
    return best_box, best_detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier-weights", default="models/best_ballCarrier_detection.pt")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--w-det", type=float, default=1.0)
    ap.add_argument("--w-ring", type=float, default=5.0)
    ap.add_argument("--w-jersey", type=float, default=2.0)
    ap.add_argument("--w-ball", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    weights = {"det": args.w_det, "ring": args.w_ring, "jersey": args.w_jersey, "ball": args.w_ball}

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    carrier_model = YOLO(args.carrier_weights)
    carrier_model.to(device)
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)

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

        box, detail = best_candidate(img, w, h, carrier_model, yolo_model, device, weights)
        iou = float(box_iou([float(v) for v in box], gt_box)) if box is not None else 0.0
        correct = bool(iou >= args.iou_thresh)
        results.append({"name": name, "tag": meta["tag"], "iou": round(iou, 3),
                         "correct": correct, **detail})
        print(f"{'OK ' if correct else 'XX '}{name:<45} iou={iou:.2f} {detail}")

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}

    summary = {"method": "ring_jersey_ball_handtuned", "weights": weights, "n": n, "n_correct": n_correct,
               "precision": round(n_correct / n, 3), "by_tag": tag_summary, "results": results}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== ring+jersey+ball ({weights}): {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")


if __name__ == "__main__":
    main()
