"""Lightweight temporal voting across the few candidate frames already
sampled per event (typically 3-5 frames spanning under ~1.5s -- see
label_from_annotations.candidate_times), as opposed to persistent
multi-second tracking (ByteTrack), which Days 1-3 found unreliable for
this purpose.

Since candidate frames are close together in time, the same real player
should appear at a similar position across them. Matching boxes by
spatial proximity (IoU OR center-distance, to tolerate fast motion where
IoU can drop to zero between adjacent samples) and averaging their
combiner probability rewards a candidate the model consistently likes
across frames over one that only scored well due to a single noisy
frame (motion blur, momentary occlusion) -- exactly the failure mode
behind most of the remaining wrong picks.
"""
import math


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


def boxes_match(a, b, iou_thresh=0.2, center_dist_frac=1.2):
    if box_iou(a, b) >= iou_thresh:
        return True
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    dist = math.hypot(ax - bx, ay - by)
    ref = max(a[3] - a[1], b[3] - b[1], 1.0)
    return dist <= center_dist_frac * ref


def vote(frame_candidates, consistency_bonus=0.05):
    """frame_candidates: list of (frame_img, [(box, prob), ...]), one entry
    per sampled candidate frame (some may have an empty candidate list).

    Returns (frame_img, box, final_prob, raw_prob) for the winning
    candidate, or (None, None, 0.0, 0.0) if there's nothing to pick from.

    An earlier averaging-based version of this (mean over matched frames)
    actively hurt accuracy on the golden set (66.7% -> 47.2%): it let a
    candidate seen consistently-but-mediocrely across frames outscore one
    the single-frame combiner was already highly confident about in its
    best frame, effectively diluting a strong signal with weaker
    neighbors. Fixed by making cross-frame consistency a small additive
    bonus on top of the candidate's own best single-frame score, never a
    replacement for it -- a confident single-frame read is never
    penalized for not repeating elsewhere (occlusion/motion blur in
    neighboring frames is common and not evidence the read was wrong).
    """
    if not frame_candidates:
        return None, None, 0.0, 0.0

    best = None  # (final_prob, frame_img, box, raw_prob)
    for i, (frame_i, boxes_i) in enumerate(frame_candidates):
        for box, prob in boxes_i:
            n_matches = 0
            for j, (_, boxes_j) in enumerate(frame_candidates):
                if j == i:
                    continue
                if any(boxes_match(box, box2) for box2, _ in boxes_j):
                    n_matches += 1
            final_prob = min(1.0, prob + consistency_bonus * n_matches)
            if best is None or final_prob > best[0]:
                best = (final_prob, frame_i, box, prob)

    if best is None:
        return None, None, 0.0, 0.0
    final_prob, frame_img, box, raw_prob = best
    return frame_img, box, final_prob, raw_prob
