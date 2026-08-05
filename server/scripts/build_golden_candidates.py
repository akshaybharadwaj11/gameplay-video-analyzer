"""For each selected event, extract a few candidate frames (reusing the same
tag-aware offsets as label_from_annotations.py), run the person detector on
each, and draw all detected boxes with index numbers -- so a human reviewer
can pick (a) the clearest frame and (b) which numbered box is the true ball
carrier, without having to hand-draw anything.

Usage:
    python scripts/build_golden_candidates.py --selection /tmp/golden/selection.json \
        --videos-dir data/videos/NFL_Blitz --out /tmp/golden/candidates
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from label_from_annotations import candidate_times, find_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.selection) as f:
        events = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.yolo_weights)
    model.to(device)

    meta = []
    for i, ev in enumerate(events):
        video_path = find_video(args.videos_dir, ev["video_id"])
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        times = candidate_times(ev["tag"], ev["modifier"], ev["start_s"], ev["end_s"])
        # thin down to at most 3 spread-out candidates to keep the contact sheet small
        times = [times[0], times[len(times) // 2], times[-1]] if len(times) >= 3 else times

        panels = []
        frame_boxes = []  # per-panel list of boxes
        for t in times:
            frame_idx = min(int(t * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            res = model.predict(frame, classes=[0], conf=0.35, imgsz=960, verbose=False, device=device)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
            panel = frame.copy()
            this_frame_boxes = []
            for j, b in enumerate(boxes):
                x1, y1, x2, y2 = map(int, b)
                bw, bh = x2 - x1, y2 - y1
                if bw < 0.008 * frame.shape[1] or bh < 0.03 * frame.shape[0]:
                    continue
                idx = len(this_frame_boxes)
                cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(panel, str(idx), (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                this_frame_boxes.append([float(v) for v in b])
            cv2.putText(panel, f"t={t:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            panels.append(panel)
            frame_boxes.append({"t": t, "boxes": this_frame_boxes})
        cap.release()

        if not panels:
            continue
        h, w = panels[0].shape[:2]
        scale = 640 / w
        panels_small = [cv2.resize(p, (640, int(h * scale))) for p in panels]
        sheet = np.hstack(panels_small)
        name = f"g{i:03d}_{ev['video_id']}_{ev['tag']}_{ev['start_s']:.2f}".replace(".", "_")
        cv2.imwrite(os.path.join(args.out, f"{name}.jpg"), sheet)

        meta.append({
            "name": name, "video_id": ev["video_id"], "tag": ev["tag"],
            "modifier": ev["modifier"], "start_s": ev["start_s"], "end_s": ev["end_s"],
            "frame_boxes": frame_boxes, "frame_w": w, "frame_h": h,
        })
        print(f"[{i+1}/{len(events)}] {name}")

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {len(meta)} candidate sheets -> {args.out}")


if __name__ == "__main__":
    main()
