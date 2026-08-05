"""Phase 1 feasibility check for whole-play temporal reasoning: does a
single tracked ID survive continuous frame-by-frame tracking (no gaps,
unlike Days 1-3's huddle-to-event tracking across multi-second jumps)
through a play, correctly following the same physical carrier?

Test design: within a play (all events sharing the same preceding huddle
start), take consecutive event pairs where no handoff is known to occur
between them -- i.e. every pair EXCEPT (PASS_THROW -> PASS_CATCH), the one
transition our tag vocabulary marks as a change of carrier (QB to
receiver). For a non-handoff pair, the carrier at event i and event i+1
should be the same physical player.

For each such pair:
  1. Find the independently-best candidate box at event i's frame and at
     event i+1's frame using the existing single-frame combiner (this is
     the same "ground truth proxy" used throughout -- not a hand-labeled
     truth, but a consistent, already-validated judgment).
  2. Seed a track at event i on whichever detected box matches that
     candidate, then track forward continuously (every frame, no
     skipping) to event i+1 using the existing ByteTrack config.
  3. Check whether the tracked box at event i+1 matches (via IoU) the
     independently-identified candidate there.

A high match rate means track IDs survive well enough within a play to
build sequence features/reasoning on top (Phase 3). A low rate means
tracking itself needs a different foundation before anything downstream
is worth building.

Usage:
    python scripts/tracking_feasibility.py --model models/carrier_combiner_v6.json \
        --out results/tracking_feasibility.json
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from extract_training_features import ball_score, box_iou, extract_row_features  # noqa: E402
from extract_training_features import feet_ring_score, plausible_player_box, tag_onehot  # noqa: E402
from label_from_annotations import find_video  # noqa: E402
from parse_annotations import huddle_start_for, load_all_events, load_all_huddle_starts  # noqa: E402
from pick_carrier_sidetag import BYTETRACK_YAML, reset_tracker  # noqa: E402

HANDOFF_PAIR = ("PASS_THROW", "PASS_CATCH")


def score_row(model, row):
    z = model["intercept"] + sum(c * row[f] for c, f in zip(model["coef"], model["features"]))
    return 1.0 / (1.0 + math.exp(-z))


def best_box_in_frame(frame, w, h, tag, yolo_model, huddle_model, device, model):
    """Same single-frame combiner logic used throughout -- the 'ground
    truth proxy' for this feasibility test."""
    res = yolo_model.predict(frame, classes=[0], conf=0.4, imgsz=960, verbose=False, device=device)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
    boxes = [b for b in boxes if plausible_player_box(b, w, h)]
    if not boxes:
        return None, 0.0

    hres = huddle_model.predict(frame, conf=0.3, imgsz=960, verbose=False, device=device)[0]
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

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    best_prob, best_box = -1.0, None
    for m in boxes_meta:
        b = m["box"]
        ring = feet_ring_score(hsv, b, w, h)
        ball = ball_score(hsv, b, w, h)
        extra = extract_row_features(b, boxes_meta, w, h)
        row = {"ring_score": ring, "ball_score": ball, **extra, **tag_onehot(tag)}
        prob = score_row(model, row)
        if prob > best_prob:
            best_prob, best_box = prob, b
    return best_box, best_prob


def track_between(video_path, start_s, end_s, seed_box, yolo_model, device, max_seconds=6.0):
    """Continuous frame-by-frame tracking (no gaps) from start_s to end_s.
    Returns the tracked box at end_s for whichever track ID best matched
    seed_box at start_s, or None if that track was lost before end_s."""
    if end_s - start_s > max_seconds or end_s <= start_s:
        return None, None  # not a same-play non-handoff pair worth testing

    reset_tracker(yolo_model)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(start_s * fps))
    end_frame = min(int(end_s * fps), frame_count - 1)
    if end_frame <= start_frame:
        cap.release()
        return None, None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    seed_tid = None
    last_box_for_tid = {}
    n_id_switches_proxy = None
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

    if seed_tid is None:
        return None, "no_seed_match"
    if seed_tid not in last_box_for_tid:
        return None, "track_lost"
    return last_box_for_tid[seed_tid], "tracked"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--videos-dir", default="data/videos/NFL_Blitz")
    ap.add_argument("--annotations-dir", default="data/Annotations/actions")
    ap.add_argument("--start-times-dir", default="data/Annotations/start_times")
    ap.add_argument("--yolo-weights", default="./models/yolo11m.pt")
    ap.add_argument("--huddle-weights", default="./models/best_huddle_detection.pt")
    ap.add_argument("--max-pairs-per-video", type=int, default=40)
    ap.add_argument("--iou-thresh", type=float, default=0.4)
    ap.add_argument("--min-prob", type=float, default=0.5,
                     help="confidence bar for trusting the combiner's ground-truth-proxy pick at "
                          "both ends of a pair -- too low lets wrong/uncertain picks contaminate "
                          "the tracking-reliability measurement itself")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.model) as f:
        model = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[feasibility] device={device}")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.to(device)
    huddle_model = YOLO(args.huddle_weights)
    huddle_model.to(device)

    by_video = load_all_events(args.annotations_dir)
    huddle_starts = load_all_huddle_starts(args.start_times_dir)

    results = []
    for video_id, events in by_video.items():
        if video_id == "kVoeOjOrGa0":
            continue
        video_path = find_video(args.videos_dir, video_id)
        if video_path is None:
            continue
        cap = cv2.VideoCapture(video_path)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # group events by play (same preceding huddle start)
        plays = {}
        for ev in sorted(events, key=lambda e: e["start_s"]):
            h_start = huddle_start_for(ev["start_s"], huddle_starts.get(video_id, []))
            plays.setdefault(h_start, []).append(ev)

        n_pairs_this_video = 0
        for h_start, play_events in plays.items():
            if n_pairs_this_video >= args.max_pairs_per_video:
                break
            play_events.sort(key=lambda e: e["start_s"])
            for i in range(len(play_events) - 1):
                if n_pairs_this_video >= args.max_pairs_per_video:
                    break
                a, b = play_events[i], play_events[i + 1]
                if (a["tag"], b["tag"]) == HANDOFF_PAIR:
                    continue  # known handoff, not a same-carrier test case
                if b["start_s"] - a["start_s"] > 6.0 or b["start_s"] <= a["start_s"]:
                    continue

                frame_idx_a = min(int(a["start_s"] * fps), frame_count - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_a)
                ok, frame_a = cap.read()
                if not ok:
                    continue
                box_a, prob_a = best_box_in_frame(frame_a, frame_w, frame_h, a["tag"],
                                                   yolo_model, huddle_model, device, model)
                if box_a is None or prob_a < args.min_prob:
                    continue

                frame_idx_b = min(int(b["start_s"] * fps), frame_count - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_b)
                ok, frame_b = cap.read()
                if not ok:
                    continue
                box_b, prob_b = best_box_in_frame(frame_b, frame_w, frame_h, b["tag"],
                                                   yolo_model, huddle_model, device, model)
                if box_b is None or prob_b < args.min_prob:
                    continue

                tracked_box, status = track_between(video_path, a["start_s"], b["start_s"], box_a,
                                                     yolo_model, device)
                if tracked_box is None:
                    match = False
                else:
                    match = box_iou(list(tracked_box), list(box_b)) >= args.iou_thresh

                n_pairs_this_video += 1
                results.append({
                    "video_id": video_id, "pair": f"{a['tag']}->{b['tag']}",
                    "gap_s": round(b["start_s"] - a["start_s"], 2),
                    "status": status, "match": bool(match),
                })
                print(f"{'OK ' if match else 'XX '}{video_id:<15} {a['tag']:<14}->{b['tag']:<14} "
                      f"gap={b['start_s']-a['start_s']:5.2f}s status={status}")
        cap.release()

    n = len(results)
    n_match = sum(r["match"] for r in results)
    by_gap = {"<1s": [], "1-2s": [], "2-4s": [], ">4s": []}
    for r in results:
        g = r["gap_s"]
        bucket = "<1s" if g < 1 else ("1-2s" if g < 2 else ("2-4s" if g < 4 else ">4s"))
        by_gap[bucket].append(r["match"])

    summary = {
        "n_pairs": n, "n_match": n_match,
        "match_rate": round(n_match / n, 3) if n else 0.0,
        "by_gap_bucket": {k: f"{sum(v)}/{len(v)}" for k, v in by_gap.items() if v},
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== tracking feasibility: {n_match}/{n} = {summary['match_rate']:.1%} same-carrier match rate ===")
    for bucket, s in summary["by_gap_bucket"].items():
        print(f"  gap {bucket}: {s}")


if __name__ == "__main__":
    main()
