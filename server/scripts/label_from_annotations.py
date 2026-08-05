"""Turn the manually-annotated move events (data/Annotations/actions/) into
YOLO-format ball_carrier training frames.

Each event gives a precise, human-verified *when* (a PASS_THROW/PASS_CATCH/
TACKLE_*/JUKE/SPIN/STIFF_ARM moment -- by definition a moment a specific
player, the ball carrier, is doing or receiving something) but no *where*.
For each event this samples a small set of candidate frames (offset from the
tag's start/end time based on tag semantics -- e.g. a bit before a TACKLE's
contact frame, a bit after an IN_AIR catch's landing), runs the person
detector, and picks whichever detected player has the strongest
control-ring color match at their feet (reusing label_ring_frames.py's
heuristic). The single best-scoring candidate frame per event is kept.

Usage:
    python scripts/label_from_annotations.py \
        --videos-dir data/videos/NFL_Blitz \
        --annotations-dir data/Annotations/actions \
        --out-images /tmp/annot_labels/images --out-labels /tmp/annot_labels/labels
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from label_ring_frames import feet_ring_score  # noqa: E402
from parse_annotations import load_all_events  # noqa: E402


def candidate_times(tag, modifier, start_s, end_s):
    """Tag-semantics-aware offsets (seconds) from the event's own start/end,
    biased toward whichever moment is likeliest to show a clean, unobstructed
    ball carrier with their feet on the ground."""
    tag = tag.upper()
    modifier = (modifier or "").upper()
    if tag.startswith("TACKLE"):
        base, offsets = start_s, [-0.5, -0.35, -0.2, -0.1, 0.0]
    elif tag == "PASS_CATCH" and modifier == "IN_AIR":
        base, offsets = end_s, [0.3, 0.5, 0.7, 1.0, 1.3]
    elif tag == "PASS_THROW":
        base, offsets = start_s, [-0.2, -0.1, 0.0, 0.1]
    else:  # PASS_CATCH (ON_GROUND/ON_SIDELINE/blank), JUKE, SPIN, STIFF_ARM, HURDLE, WALL_MOVE
        base, offsets = (start_s + end_s) / 2, [-0.1, 0.0, 0.1, 0.2, 0.3]
    return sorted({round(max(0.0, base + o), 2) for o in offsets})


def find_video(videos_dir, video_id):
    for ext in (".mp4", ".mkv", ".webm"):
        p = os.path.join(videos_dir, video_id + ext)
        if os.path.exists(p):
            return p
    return None


def best_box_in_frame(model, frame, device, frame_w, frame_h):
    res = model.predict(frame, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    best_score, best_box, best_color = 0.0, None, None
    for b in boxes:
        x1, y1, x2, y2 = b
        # Skip the HUD/scoreboard corner (relative to frame size, so this
        # generalizes across the 1280x720 and 1920x1080 source videos) and
        # implausibly small/odd-shaped boxes.
        if x1 < 0.27 * frame_w and y1 < 0.20 * frame_h:
            continue
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.008 * frame_w or bh < 0.03 * frame_h or bh / max(bw, 1) < 1.1:
            continue
        score, color = feet_ring_score(hsv, b, frame_w, frame_h)
        if score > best_score:
            best_score, best_box, best_color = score, b, color
    return best_score, best_box, best_color


def process_video(video_id, events, videos_dir, model, device, out_images, out_labels, min_score):
    video_path = find_video(videos_dir, video_id)
    if video_path is None:
        print(f"[skip video] {video_id}: no local file in {videos_dir}")
        return 0, 0

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    saved = skipped = 0
    for ev in events:
        best = (0.0, None, None, None)  # score, box, color, frame_bgr
        for t in candidate_times(ev["tag"], ev["modifier"], ev["start_s"], ev["end_s"]):
            frame_idx = min(int(t * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            score, box, color = best_box_in_frame(model, frame, device, frame_w, frame_h)
            if score > best[0]:
                best = (score, box, color, frame)

        score, box, color, frame = best
        if box is not None and score >= min_score:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h
            bw, bh = (x2 - x1) / frame_w, (y2 - y1) / frame_h
            name = f"annot_{video_id}_{ev['tag']}_{ev['start_s']:.2f}".replace(".", "_")
            cv2.imwrite(os.path.join(out_images, f"{name}.jpg"), frame)
            with open(os.path.join(out_labels, f"{name}.txt"), "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            print(f"[label] {video_id} {ev['tag']:<14} t={ev['start_s']:7.2f}s "
                  f"color={color:<5} score={score:.3f} -> {name}")
            saved += 1
        else:
            skipped += 1
            print(f"[skip] {video_id} {ev['tag']:<14} t={ev['start_s']:7.2f}s "
                  f"best_score={score:.3f} (< {min_score})")
    cap.release()
    return saved, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--annotations-dir", default="data/Annotations/actions")
    ap.add_argument("--out-images", required=True)
    ap.add_argument("--out-labels", required=True)
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--min-score", type=float, default=0.15)
    ap.add_argument("--video-id", default=None, help="only process this one video_id (for a quick dry run)")
    args = ap.parse_args()

    os.makedirs(args.out_images, exist_ok=True)
    os.makedirs(args.out_labels, exist_ok=True)

    by_video = load_all_events(args.annotations_dir)
    if args.video_id:
        by_video = {args.video_id: by_video[args.video_id]}

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[label] using device={device}")
    model = YOLO(args.yolo_weights)
    model.to(device)

    total_saved = total_skipped = 0
    for video_id, events in by_video.items():
        print(f"\n=== {video_id}: {len(events)} events ===")
        saved, skipped = process_video(
            video_id, events, args.videos_dir, model, device,
            args.out_images, args.out_labels, args.min_score,
        )
        total_saved += saved
        total_skipped += skipped
        print(f"--- {video_id}: saved={saved} skipped={skipped} ---")

    print(f"\n[label] TOTAL: saved={total_saved} skipped={total_skipped}")


if __name__ == "__main__":
    main()
