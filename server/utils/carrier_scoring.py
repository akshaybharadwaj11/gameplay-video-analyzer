"""Shared ball-carrier candidate-scoring primitives.

Single source of truth for the hand-crafted features (`ring_score`,
`ball_score`, `jersey_score`, `defender_proximity`) and the learned-combiner
scoring function, used by both the offline training/eval pipeline
(scripts/extract_training_features.py and friends, which import these names
from here) and the live runtime observer (utils/observers/ball_carrier.py).
Keeping this in one place is what lets training and inference compute
identical features -- see extract_training_features.py's module docstring
for why that property matters.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytesseract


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


def plausible_player_box(box, frame_w, frame_h):
    """Reject the HUD/scoreboard corner and implausibly small detections.
    Found via disagreement analysis: a background crowd/stands figure was
    scoring conf=0.43 at bh/frame_h=0.066 and slipping through a 0.03
    threshold -- every real on-field player box in a spot-check was
    0.15-0.24. 0.08 clears the false positive with margin while keeping
    real players, including ones farther from camera than that sample."""
    x1, y1, x2, y2 = box
    if x1 < 0.27 * frame_w and y1 < 0.20 * frame_h:
        return False
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.008 * frame_w or bh < 0.08 * frame_h or bh / max(bw, 1) < 0.5:
        return False
    return True


def in_hud_zone(x, y, frame_w, frame_h):
    """Scoreboard (top-left) and turbo-meter (bottom-left) HUD elements.
    Found via disagreement analysis: a real player standing near the blue
    TURBO bar had it bleed into his feet-region ring score, producing a
    confident false match. Both HUD zones render fixed graphics in
    saturated colors (blue meter, dark scoreboard) that can look like a
    control ring to the color heuristic -- exclude them from the sample
    rather than rejecting the (real) player entirely."""
    if x < 0.27 * frame_w and y < 0.20 * frame_h:
        return True
    if x < 0.20 * frame_w and y > 0.88 * frame_h:
        return True
    return False


def feet_ring_score(hsv, box, frame_w, frame_h):
    BLUE = ((95, 80, 60), (140, 255, 255))
    WHITE = ((0, 0, 175), (179, 45, 255))
    x1, y1, x2, y2 = box
    w = x2 - x1
    pad = max(6, int(w * 0.3))
    fx1, fx2 = max(0, int(x1 - pad)), min(frame_w, int(x2 + pad))
    fy1 = max(0, int(y2 - max(8, int((y2 - y1) * 0.25))))
    fy2 = min(frame_h, int(y2 + pad))
    if fx2 <= fx1 or fy2 <= fy1:
        return 0.0
    patch = hsv[fy1:fy2, fx1:fx2].copy()
    if in_hud_zone(fx1, fy2, frame_w, frame_h) or in_hud_zone(fx2, fy2, frame_w, frame_h):
        return 0.0
    blue = cv2.inRange(patch, BLUE[0], BLUE[1]).mean() / 255
    white = cv2.inRange(patch, WHITE[0], WHITE[1]).mean() / 255
    return max(blue, white)


BALL_RANGE = ((5, 60, 60), (25, 255, 255))


def ball_score(hsv, box, frame_w, frame_h):
    """Classical-CV proxy for 'is this player holding the football': the
    ball renders as a fairly consistent orange-brown (sampled directly off
    a visible in-hand ball: HSV ~10-25 hue, sat/val 60-255). Unlike the
    control ring, the ball can be anywhere on the player's silhouette
    (tucked at the side, held overhead, cradled), so this searches the
    whole box plus a small margin, not just the feet region. Cheap
    stand-in for a trained detector -- meant to test whether a
    ball-proximity signal helps at all before investing in one."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = max(4, int(w * 0.15)), max(4, int(h * 0.1))
    fx1, fx2 = max(0, int(x1 - pad_x)), min(frame_w, int(x2 + pad_x))
    fy1, fy2 = max(0, int(y1 - pad_y)), min(frame_h, int(y2 + pad_y))
    if fx2 <= fx1 or fy2 <= fy1:
        return 0.0
    if in_hud_zone(fx1, fy1, frame_w, frame_h) or in_hud_zone(fx2, fy2, frame_w, frame_h):
        return 0.0
    patch = hsv[fy1:fy2, fx1:fx2]
    mask = cv2.inRange(patch, BALL_RANGE[0], BALL_RANGE[1])
    # A real ball is a compact blob, not scattered pixels (skin tone and
    # some jersey trim can drift into this hue range) -- require enough
    # contiguous area, not just raw pixel fraction.
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    box_area = max((fx2 - fx1) * (fy2 - fy1), 1)
    return float(areas.max()) / box_area


def jersey_score(bgr, box, frame_w, frame_h, min_conf=0.5):
    """OCR (pytesseract, digits only) the torso band for a jersey number.
    Gated by min_conf: a low-confidence OCR guess on this small, compressed,
    game-rendered text is more likely noise than signal (see
    results/day12_ball_detector_pretrained_check.md's false-positive
    discussion for the same small-object problem), so anything below the
    threshold is reported as 0.0 -- "no usable read" -- rather than passing
    a shaky number through to the model. Returns (score, digits) where score
    is the OCR confidence (0-1) only when it clears min_conf, else 0.0."""
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return 0.0, ""
    ty1 = max(0, int(y1 + 0.18 * bh))
    ty2 = min(frame_h, int(y1 + 0.55 * bh))
    tx1 = max(0, int(x1 - 0.05 * bw))
    tx2 = min(frame_w, int(x2 + 0.05 * bw))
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

    score = best_conf / 100.0
    if score < min_conf:
        return 0.0, ""
    return score, best_text


def defender_proximity(box, defender_boxes):
    """1 / (1 + nearest-defender-distance / box-height), 0 if no defenders.
    Same normalization extract_row_features uses in training so this means
    the same thing at inference time."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = max(y2 - y1, 1.0)
    if not len(defender_boxes):
        return 0.0
    min_dist = min(
        (((db[0] + db[2]) / 2 - cx) ** 2 + ((db[1] + db[3]) / 2 - cy) ** 2) ** 0.5
        for db in defender_boxes
    )
    return 1.0 / (1.0 + min_dist / h)


def score_row(model, row):
    """Sigmoid(intercept + coef . features) for a trained carrier_combiner
    model dict ({"features": [...], "coef": [...], "intercept": ...})."""
    z = model["intercept"] + sum(c * row[f] for c, f in zip(model["coef"], model["features"]))
    return 1.0 / (1.0 + np.exp(-z))
