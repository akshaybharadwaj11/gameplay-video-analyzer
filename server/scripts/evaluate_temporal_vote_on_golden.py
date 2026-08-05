"""Evaluate temporal voting on the golden dataset: re-samples nearby
candidate frames around each golden event's timestamp (same
tag-aware offsets as the labeling pipeline) and applies voting, instead
of scoring only the single frame the golden label was built from.

Usage:
    python scripts/evaluate_temporal_vote_on_golden.py --model models/carrier_combiner_v6.json \
        --out results/eval_temporal_vote.json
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
from label_from_annotations import find_video  # noqa: E402
from pick_carrier_sidetag import box_iou as iou2  # noqa: E402
from relabel_from_annotations import candidates_in_frame  # noqa: E402
from temporal_vote import vote as temporal_vote  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden-dir", default="results/golden_dataset")
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.model) as f:
        model = json.load(f)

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

        gt_img = cv2.imread(os.path.join(args.golden_dir, "images", f"{name}.jpg"))
        h, w = gt_img.shape[:2]
        gt_box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]

        video_path = find_video(args.videos_dir, meta["video_id"])
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # golden json doesn't retain the original end_s, and candidate_times uses
        # end_s directly for some tags (e.g. PASS_CATCH IN_AIR offsets are relative
        # to it) -- reconstructing a wrong end_s would sample an entirely wrong
        # window. Sample symmetrically around the known-good frame `t` instead.
        offsets = [-0.1, -0.05, 0.0, 0.05, 0.1]
        frame_candidates = []
        for t in sorted({round(max(0.0, meta["t"] + o), 2) for o in offsets}):
            frame_idx = min(int(t * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            cands = candidates_in_frame(frame, w, h, meta["tag"], yolo_model, huddle_model, device, model)
            frame_candidates.append((frame, cands))
        cap.release()

        _, box, avg_prob, raw_prob = temporal_vote(frame_candidates)
        if box is None:
            iou, correct = 0.0, False
        else:
            iou = float(iou2([float(v) for v in box], gt_box))
            correct = bool(iou >= args.iou_thresh)

        results.append({"name": name, "tag": meta["tag"], "iou": round(iou, 3), "correct": correct,
                         "avg_prob": round(float(avg_prob), 3), "raw_prob": round(float(raw_prob), 3)})
        print(f"{'OK ' if correct else 'XX '}{name:<45} iou={iou:.2f} avg_prob={avg_prob:.3f}")

    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r["correct"])
    tag_summary = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_tag.items())}

    summary = {"method": "temporal_vote", "n": n, "n_correct": n_correct,
               "precision": round(n_correct / n, 3), "by_tag": tag_summary, "results": results}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== temporal_vote: {n_correct}/{n} = {summary['precision']:.1%} ===")
    for tag, s in tag_summary.items():
        print(f"  {tag}: {s}")


if __name__ == "__main__":
    main()
