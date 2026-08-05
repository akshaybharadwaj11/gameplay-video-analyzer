"""Build human-verification material for the tracking-feasibility Phase 1
recheck: for a sample of consecutive same-play, non-handoff event pairs,
render both frames with every detected candidate box numbered (same
method used to build the golden dataset), run continuous tracking between
them, and mark where the tracked box ended up -- so a human can determine
the TRUE carrier at both ends independently of the combiner, then check
whether tracking actually followed them.

Also prints each event's Down/Modifier from the annotation CSV as
corroborating context (a down number resetting without an intervening
whistle is a red flag for an unmarked turnover, though not conclusive on
its own since a first-down gain also doesn't change the down-within-play).

Usage:
    python scripts/build_pair_candidates.py --out /tmp/pair_verify --n-per-video 6
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import sys
sys.path.insert(0, os.path.dirname(__file__))
from extract_training_features import plausible_player_box  # noqa: E402
from label_from_annotations import find_video  # noqa: E402
from parse_annotations import huddle_start_for, load_all_events, load_all_huddle_starts  # noqa: E402
from pick_carrier_sidetag import BYTETRACK_YAML, box_iou, reset_tracker  # noqa: E402

HANDOFF_PAIR = ("PASS_THROW", "PASS_CATCH")


def detect_boxes(frame, w, h, yolo_model, device):
    res = yolo_model.predict(frame, classes=[0], conf=0.35, imgsz=960, verbose=False, device=device)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
    return [b for b in boxes if plausible_player_box(b, w, h)]


def track_between(video_path, start_s, end_s, seed_box, yolo_model, device):
    reset_tracker(yolo_model)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(start_s * fps))
    end_frame = min(int(end_s * fps), frame_count - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    seed_tid = None
    last_box_for_tid = {}
    frame_idx = start_frame
    while frame_idx <= end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        res = yolo_model.track(frame, persist=True, tracker=BYTETRACK_YAML, classes=[0],
                                conf=0.25, imgsz=960, verbose=False, device=device)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        tids = (res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None else np.array([], dtype=int))
        if seed_tid is None:
            best_iou, best_tid = 0.0, None
            for b, t in zip(boxes, tids):
                v = box_iou(b, seed_box)
                if v > best_iou:
                    best_iou, best_tid = v, int(t)
            if best_iou >= 0.3:
                seed_tid = best_tid
        for b, t in zip(boxes, tids):
            last_box_for_tid[int(t)] = b
        frame_idx += 1
    cap.release()
    if seed_tid is None or seed_tid not in last_box_for_tid:
        return None
    return last_box_for_tid[seed_tid]


def render_indexed(frame, boxes, label):
    disp = frame.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(disp, str(i), (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    h, w = disp.shape[:2]
    cv2.putText(disp, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return cv2.resize(disp, (1280, int(h * 1280 / w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--annotations-dir", default="data/Annotations/actions")
    ap.add_argument("--start-times-dir", default="data/Annotations/start_times")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--n-per-video", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)

    by_video = load_all_events(args.annotations_dir)
    huddle_starts = load_all_huddle_starts(args.start_times_dir)

    meta_out = []
    for video_id, events in by_video.items():
        if video_id == "kVoeOjOrGa0":
            continue
        video_path = find_video(args.videos_dir, video_id)
        if video_path is None:
            continue

        plays = {}
        for ev in sorted(events, key=lambda e: e["start_s"]):
            h_start = huddle_start_for(ev["start_s"], huddle_starts.get(video_id, []))
            plays.setdefault(h_start, []).append(ev)

        candidates = []
        for h_start, play_events in plays.items():
            play_events.sort(key=lambda e: e["start_s"])
            for i in range(len(play_events) - 1):
                a, b = play_events[i], play_events[i + 1]
                if (a["tag"], b["tag"]) == HANDOFF_PAIR:
                    continue
                gap = b["start_s"] - a["start_s"]
                if gap <= 0 or gap > 6.0:
                    continue
                candidates.append((a, b))

        random.shuffle(candidates)
        chosen = candidates[:args.n_per_video]

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        for idx, (a, b) in enumerate(chosen):
            fa_idx = min(int(a["start_s"] * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fa_idx)
            ok, frame_a = cap.read()
            if not ok:
                continue
            fb_idx = min(int(b["start_s"] * fps), frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fb_idx)
            ok, frame_b = cap.read()
            if not ok:
                continue

            boxes_a = detect_boxes(frame_a, w, h, yolo_model, device)
            boxes_b = detect_boxes(frame_b, w, h, yolo_model, device)
            if not boxes_a or not boxes_b:
                continue

            name = f"{video_id}_{idx}_{a['tag']}_{b['tag']}".replace(".", "_")
            img_a = render_indexed(frame_a, boxes_a,
                                    f"A: {a['tag']} down={a['down']} mod={a['modifier']} t={a['start_s']:.2f}s")
            img_b_pre = render_indexed(frame_b, boxes_b,
                                        f"B: {b['tag']} down={b['down']} mod={b['modifier']} t={b['start_s']:.2f}s "
                                        f"gap={b['start_s']-a['start_s']:.2f}s")
            cv2.imwrite(os.path.join(args.out, f"{name}_A.jpg"), img_a)
            cv2.imwrite(os.path.join(args.out, f"{name}_B.jpg"), img_b_pre)

            meta_out.append({
                "name": name, "video_id": video_id,
                "a_tag": a["tag"], "a_down": a["down"], "a_modifier": a["modifier"], "a_t": a["start_s"],
                "b_tag": b["tag"], "b_down": b["down"], "b_modifier": b["modifier"], "b_t": b["start_s"],
                # Cache the EXACT boxes from this detection pass -- detection order/count
                # isn't guaranteed stable across separate invocations (found this the hard
                # way: re-running detection later and looking up "index 13" silently pointed
                # at a different box than the one actually verified against this image).
                "boxes_a": [b.tolist() for b in boxes_a],
                "boxes_b": [b.tolist() for b in boxes_b],
            })
            print(f"{name}: A has {len(boxes_a)} boxes, B has {len(boxes_b)} boxes, "
                  f"down {a['down']}->{b['down']}")
        cap.release()

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"\nwrote {len(meta_out)} pairs -> {args.out}")


if __name__ == "__main__":
    main()
