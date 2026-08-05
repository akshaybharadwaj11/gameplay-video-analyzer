"""Day-1 fix: pick the ball carrier by restricting the ring search to the
attacking side, determined once at the play's pre-snap huddle frame via
best_huddle_detection.pt (attacker/defender classifier) and carried forward
to the target frame via ByteTrack ID persistence -- instead of letting
whichever ring scores highest across BOTH teams win (the bug that caused
the wrong-team mislabels found earlier).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from label_ring_frames import feet_ring_score  # noqa: E402

BYTETRACK_YAML = os.path.join(os.path.dirname(__file__), "..", "models", "my_bytetrack.yaml")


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


def reset_tracker(yolo_model):
    """model.track(persist=True) carries ByteTrack state ACROSS calls on the
    same model instance. Must be reset between unrelated plays/events, or
    track IDs (and the attacker/defender tags keyed on them) leak from one
    event into the next -- this was silently corrupting every eval run
    until diagnosed against a fresh single-event process."""
    if getattr(yolo_model, "predictor", None) is not None:
        for tracker in getattr(yolo_model.predictor, "trackers", []):
            tracker.reset()


def convergence_bonus(box, defender_boxes, max_boost=1.5, reach=2.5):
    """Day-2 signal for TACKLE_* tags: a carrier being tackled has a
    defender right on top of them, by definition. Boost candidates with a
    nearby defender-tagged box; taper to no boost past `reach` box-heights
    (so it can't just pick whoever happens to be standing near a defender
    pre-snap)."""
    if not defender_boxes:
        return 1.0
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = max(y2 - y1, 1.0)
    min_dist = min(
        (((db[0] + db[2]) / 2 - cx) ** 2 + ((db[1] + db[3]) / 2 - cy) ** 2) ** 0.5
        for db in defender_boxes
    )
    norm_dist = min_dist / h
    return 1.0 + max_boost * max(0.0, 1.0 - norm_dist / reach)


def deceleration_bonus(speed_history, max_boost=1.0, ref_speed=6.0):
    """Day-3 signal for TACKLE_* tags, orthogonal to color/ring entirely: a
    carrier being tackled decelerates sharply on impact; bystanders don't.
    speed_history is this tid's last few per-frame displacement magnitudes
    (px/frame, box-height-normalized). Compares the most recent speed to
    the max speed seen recently -- a big drop = boost."""
    if len(speed_history) < 2:
        return 1.0
    recent_max = max(speed_history[:-1])
    now = speed_history[-1]
    if recent_max < 0.15 * ref_speed:  # wasn't really moving anyway -- not informative
        return 1.0
    drop = max(0.0, recent_max - now) / recent_max
    return 1.0 + max_boost * drop


def pick_carrier_sidetag(video_path, huddle_start_s, target_s, yolo_model, huddle_model,
                          device, min_score=0.10, huddle_iou_thresh=0.3, tag=None,
                          retag_interval=999999, speed_window=5):
    # retag_interval defaults to "never": tested periodic re-tagging (every
    # 10 frames) and it made results WORSE on the golden set (58.3% -> 52.8%)
    # -- the huddle model is reliable at the clean pre-snap formation but
    # produces bad attacker/defender labels once re-run mid-play against
    # scattered, moving players, and those bad labels get the FULL side
    # weight since they're "newly tagged" rather than "unknown". Left the
    # parameter in for experimentation but disabled by default.
    """Returns (box[x1,y1,x2,y2] or None, score, color, side_used)."""
    reset_tracker(yolo_model)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, int(huddle_start_s * fps))
    target_frame = min(int(target_s * fps), frame_count - 1)
    if target_frame < start_frame:
        start_frame = target_frame

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    tid_side = {}
    centroid_hist = {}  # tid -> [(cx, cy), ...] most recent last
    last = None
    frame_idx = start_frame
    step = 0
    while frame_idx <= target_frame:
        ok, frame = cap.read()
        if not ok:
            break
        res = yolo_model.track(frame, persist=True, tracker=BYTETRACK_YAML, classes=[0],
                                conf=0.25, imgsz=960, verbose=False, device=device)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        tids = (res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None else np.array([], dtype=int))

        # Re-tag periodically, not just once: over multi-second gaps ByteTrack
        # IDs churn heavily, so new/never-seen tids keep appearing. Only ever
        # FILL IN untagged tids -- never overwrite an existing tag, since the
        # huddle model is most reliable right at the snap and progressively
        # more out-of-distribution as the play develops (chaotic motion no
        # longer resembles a formation).
        new_tids = [t for t in tids if int(t) not in tid_side]
        if new_tids and step % retag_interval == 0:
            hres = huddle_model.predict(frame, conf=0.3, imgsz=960, verbose=False, device=device)[0]
            hboxes = hres.boxes.xyxy.cpu().numpy() if len(hres.boxes) else np.empty((0, 4))
            hcls = hres.boxes.cls.cpu().numpy() if len(hres.boxes) else np.empty((0,))
            for hb, hc in zip(hboxes, hcls):
                best_iou, best_tid = 0.0, None
                for b, t in zip(boxes, tids):
                    if int(t) not in new_tids:
                        continue
                    v = box_iou(hb, b)
                    if v > best_iou:
                        best_iou, best_tid = v, int(t)
                if best_iou >= huddle_iou_thresh and best_tid is not None:
                    tid_side[best_tid] = "attacker" if int(hc) == 0 else "defender"

        for b, t in zip(boxes, tids):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            centroid_hist.setdefault(int(t), []).append((cx, cy))
            if len(centroid_hist[int(t)]) > speed_window + 1:
                centroid_hist[int(t)].pop(0)

        if frame_idx == target_frame:
            last = (tids, boxes, frame)
        frame_idx += 1
        step += 1
    cap.release()

    if last is None:
        return None, 0.0, None, "none"
    tids, boxes, frame = last
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Soft preference, not a hard filter: even with periodic re-tagging, some
    # tids may still end up untagged. Hard-excluding them let a weak
    # confirmed-attacker outscore the actual (untagged) carrier before.
    # Suppress confirmed defenders hard (the actual bug this targets); leave
    # attackers and unknowns to compete on ring score.
    SIDE_WEIGHT = {"attacker": 1.0, None: 0.85, "defender": 0.2}
    is_tackle = bool(tag) and tag.upper().startswith("TACKLE")
    defender_boxes = [b for b, t in zip(boxes, tids) if tid_side.get(int(t)) == "defender"] if is_tackle else []

    best_score, best_box, best_color, best_side = 0.0, None, None, None
    for b, t in zip(boxes, tids):
        side = tid_side.get(int(t))
        raw_score, color = feet_ring_score(hsv, b, frame_w, frame_h)
        score = raw_score * SIDE_WEIGHT.get(side, 0.85)
        if is_tackle:
            score *= convergence_bonus(b, defender_boxes)
            h = max(b[3] - b[1], 1.0)
            hist = centroid_hist.get(int(t), [])
            speeds = [
                (((hist[i][0] - hist[i - 1][0]) ** 2 + (hist[i][1] - hist[i - 1][1]) ** 2) ** 0.5) / h
                for i in range(1, len(hist))
            ]
            score *= deceleration_bonus(speeds)
        if score > best_score:
            best_score, best_box, best_color, best_side = score, b, color, side
    side_used = best_side or "unknown"

    if best_box is None or best_score < min_score:
        return None, best_score, best_color, side_used
    return best_box, best_score, best_color, side_used
