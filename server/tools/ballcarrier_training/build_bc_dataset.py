"""Auto-label the ball carrier across a gameplay video via the blue
control-indicator ring, producing a YOLO detection dataset + a review video.

Heuristic (validated): the vivid-blue selection ring marks the controlled
player = the ball carrier. For each sampled frame we detect players, and the
carrier is the one whose feet overlap the ring most. Frames are gated to live
gameplay (green-field ratio) to reject field-goal/replay/cutscene scenes, and
tiny/distant boxes are dropped. Ring frames become POSITIVES (one `ball_carrier`
box); a bounded number of ring-free frames become NEGATIVES (empty labels) to
curb false positives.

Outputs (--out):
  images/{train,val}/*.jpg, labels/{train,val}/*.txt  (YOLO format, class 0)
  data.yaml
  review_raw.mp4  — every positive frame with its auto-box drawn, for human review
                    (convert to browser-playable H.264 with ffmpeg)

Usage (from repo root, env: gameplayanalyzer):
  python server/tools/ballcarrier_training/build_bc_dataset.py \
      --video server/data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
      --out   server/results/bc_training/bc_dataset
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# repo layout: server/tools/ballcarrier_training/<this file>  ->  server/ is 2 up
SERVER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEO = SERVER_ROOT / "data" / "videos" / "NFL_Blitz" / "U_91sJB-hwk.mp4"
DEFAULT_MODEL = SERVER_ROOT / "models" / "yolo11m.pt"
DEFAULT_OUT = SERVER_ROOT / "results" / "bc_training" / "bc_dataset"

FOOT_BLUE_MIN = 20     # min blue pixels at a player's feet to call it the carrier
MIN_GREEN = 0.20       # min green-field fraction to accept a frame as gameplay
MIN_BOX_H, MIN_BOX_W = 55, 22   # reject tiny/distant figures


def blue_mask(bgr):
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (104, 150, 150), (122, 255, 255))
    m[0:150, 0:360] = 0        # scoreboard (top-left)
    m[h - 90:h, 0:260] = 0     # TURBO button (bottom-left)
    return m


def is_gameplay(bgr):
    """Reject non-gameplay scenes (field goals, replays, crowd/cutscenes) that
    trip the blue detector: real gameplay frames are dominated by green field."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 40, 40), (90, 255, 255))
    return (green > 0).mean() >= MIN_GREEN


def carrier_box(bgr, model):
    if not is_gameplay(bgr):
        return None
    mask = blue_mask(bgr)
    if int((mask > 0).sum()) < FOOT_BLUE_MIN:
        return None
    r = model(bgr, classes=[0], conf=0.25, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None
    best, best_cnt = None, 0
    for (x1, y1, x2, y2) in r.boxes.xyxy.cpu().numpy():
        if (y2 - y1) < MIN_BOX_H or (x2 - x1) < MIN_BOX_W:
            continue
        roi = mask[max(0, int(y2 - 45)):int(y2 + 30), max(0, int(x1 - 8)):int(x2 + 8)]
        cnt = int((roi > 0).sum())
        if cnt > best_cnt:
            best_cnt, best = cnt, (float(x1), float(y1), float(x2), float(y2))
    return best if best_cnt >= FOOT_BLUE_MIN else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="player detector weights")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stride", type=int, default=20, help="sample every Nth frame")
    ap.add_argument("--val-every", type=int, default=6, help="every Nth positive -> val")
    ap.add_argument("--neg-per-pos", type=float, default=0.2, help="negatives kept per positive")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out / "review_raw.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))

    n = -1; pos = 0; neg = 0; sampled = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % args.stride != 0:
            continue
        sampled += 1
        box = carrier_box(frame, model)
        split = "val" if (box is not None and pos % args.val_every == 0) else "train"
        stem = f"f{n:06d}"
        if box is not None:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            cv2.imwrite(str(out / f"images/{split}/{stem}.jpg"), frame)
            with open(out / f"labels/{split}/{stem}.txt", "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            pos += 1
            vis = frame.copy()
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
            cv2.putText(vis, f"BALL CARRIER  f{n}", (int(x1), int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            writer.write(vis)
        elif neg < pos * args.neg_per_pos:
            cv2.imwrite(str(out / f"images/train/{stem}.jpg"), frame)
            open(out / f"labels/train/{stem}.txt", "w").close()
            neg += 1

    cap.release(); writer.release()
    with open(out / "data.yaml", "w") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [ball_carrier]\n")
    print(f"sampled={sampled} positives={pos} negatives={neg}")
    print(f"train={len(list((out/'images/train').glob('*.jpg')))} "
          f"val={len(list((out/'images/val').glob('*.jpg')))} -> {out}")


if __name__ == "__main__":
    main()
