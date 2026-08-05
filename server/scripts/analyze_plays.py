"""Sample a raw game video with the person detector and record, per sample,
how many players are visible and how spread out they are across the frame.

Huddle formations cluster players into a small region; live plays spread
them across much of the frame. This dumps the raw per-sample signal to JSON
so segmentation thresholds (build_highlight.py) can be tuned without
re-running detection each time.

Usage:
    python scripts/analyze_plays.py --video data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
        --out results/U_91sJB-hwk_samples.json
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def analyze(video_path, yolo_weights, sample_interval_s, conf, img_size):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, round(fps * sample_interval_s))

    model = YOLO(yolo_weights)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[analyze] using device={device}")

    samples = []
    frame_idx = 0
    t0 = time.time()
    while True:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            res = model.predict(frame, classes=[0], conf=conf, imgsz=img_size, verbose=False, device=device)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
            n = int(len(boxes))
            if n > 0:
                cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
                cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
                w_spread = float((cx.max() - cx.min()) / width)
                h_spread = float((cy.max() - cy.min()) / height)
            else:
                w_spread = h_spread = 0.0
            samples.append({
                "t": round(frame_idx / fps, 3),
                "frame": frame_idx,
                "n": n,
                "w": round(w_spread, 4),
                "h": round(h_spread, 4),
            })
            if len(samples) % 100 == 0:
                elapsed = time.time() - t0
                print(f"[analyze] {len(samples)} samples, t={samples[-1]['t']:.1f}s/"
                      f"{frame_count/fps:.1f}s, elapsed={elapsed:.0f}s")
        frame_idx += 1
    cap.release()

    return {
        "video_path": video_path,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "sample_interval_s": sample_interval_s,
        "samples": samples,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--sample-interval-s", type=float, default=0.25)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--img-size", type=int, default=960)
    args = ap.parse_args()

    result = analyze(args.video, args.yolo_weights, args.sample_interval_s, args.conf, args.img_size)
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(f"Wrote {len(result['samples'])} samples to {args.out}")
