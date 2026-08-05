"""Scan a video for the game's circular player-control-ring HUD overlay
(blue and/or white variants), to empirically determine which color(s)
actually appear and where -- instead of guessing from individual frames.

Color-blob approach: threshold for the ring's saturated-blue or
near-white color, keep connected components that are roughly
ring-sized/square (not a long yard-line stripe or thin sock), and require
the surrounding area to be mostly green field (rules out scoreboard/HUD
graphics elsewhere on screen).

Usage:
    python scripts/find_control_ring.py --video data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
        --start 0 --end 600 --every 0.5 --out /tmp/ring_hits.json
"""
import argparse
import json

import cv2
import numpy as np

BLUE_RANGE = ((95, 80, 60), (140, 255, 255))
WHITE_RANGE = ((0, 0, 175), (179, 45, 255))
GREEN_RANGE = ((35, 40, 40), (85, 255, 255))


def green_surround_frac(hsv, x, y, w, h, pad):
    H, W = hsv.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    outer = hsv[y0:y1, x0:x1]
    if outer.size == 0:
        return 0.0
    green = cv2.inRange(outer, GREEN_RANGE[0], GREEN_RANGE[1])
    # Subtract the inner (component) box so we only look at the surround.
    inner_mask = np.zeros(outer.shape[:2], np.uint8)
    ix0, iy0 = x - x0, y - y0
    inner_mask[max(0, iy0):iy0 + h, max(0, ix0):ix0 + w] = 255
    surround = cv2.bitwise_and(green, cv2.bitwise_not(inner_mask))
    surround_area = (outer.shape[0] * outer.shape[1]) - (w * h)
    if surround_area <= 0:
        return 0.0
    return float(surround.sum() / 255) / surround_area


def find_blobs(hsv, color_range, min_area, max_area):
    mask = cv2.inRange(hsv, color_range[0], color_range[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area:
            continue
        aspect = w / h if h else 0
        if aspect < 0.5 or aspect > 2.0:
            continue
        fill = area / (w * h)
        gfrac = green_surround_frac(hsv, x, y, w, h, pad=max(w, h) // 2)
        if gfrac < 0.25:
            continue
        cx, cy = centroids[i]
        out.append({"cx": float(cx), "cy": float(cy), "w": int(w), "h": int(h),
                     "area": int(area), "fill": round(fill, 3), "green_surround": round(gfrac, 3)})
    return out


def scan(video_path, start, end, every, min_area, max_area):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps * every))
    start_frame = int(start * fps)
    end_frame = int(end * fps) if end else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    hits = []
    frame_idx = start_frame
    while frame_idx < end_frame:
        ok = cap.grab()
        if not ok:
            break
        if (frame_idx - start_frame) % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            t = frame_idx / fps
            for color, rng in (("blue", BLUE_RANGE), ("white", WHITE_RANGE)):
                for b in find_blobs(hsv, rng, min_area, max_area):
                    hits.append({"t": round(t, 2), "frame": frame_idx, "color": color, **b})
            if (frame_idx - start_frame) % (stride * 200) == 0:
                print(f"[scan] t={t:.1f}s, hits so far={len(hits)}")
        frame_idx += 1
    cap.release()
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=250)
    ap.add_argument("--max-area", type=int, default=9000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hits = scan(args.video, args.start, args.end, args.every, args.min_area, args.max_area)
    with open(args.out, "w") as f:
        json.dump(hits, f)
    n_blue = sum(1 for h in hits if h["color"] == "blue")
    n_white = sum(1 for h in hits if h["color"] == "white")
    print(f"[scan] done: {len(hits)} hits ({n_blue} blue, {n_white} white) -> {args.out}")
