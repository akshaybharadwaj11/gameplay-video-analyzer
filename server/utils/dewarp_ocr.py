"""
PROTOTYPE: de-warp (perspective-rectify) the field with the calibration
homography, THEN run OCR on the top-down strip.

Rationale: generic OCR failed on the raw frames because the painted numbers are
~90 deg rotated and strongly perspective-foreshortened. Warping the ground
plane to a top-down view (via `compute_calibration`) makes the numbers a
consistent size, undistorted, and in a single orientation, so an OCR engine
(EasyOCR, the benchmark winner) has a fair shot. Reading is then just a couple
of fixed rotations.

Scored against the SAME hand-labelled GT as benchmark_yard_ocr so we can compare
directly with the M5 baseline (raw EasyOCR: P=0.67 R=0.17 F1=0.27).

Run:  cd server && OCR_OUT=/path python -m experiments.dewarp_ocr
Writes, per frame: <idx>_warp.png (rectified strip) and <idx>_warp_ocr.png
(with detected numbers overlaid, green=correct field number / red=wrong).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from utils.perspective import compute_calibration

FIELD_NUMS = {10, 20, 30, 40, 50}
GT: Dict[int, set] = {
    5500: {20, 30, 40, 50},
    15000: {10, 20, 30},
    21000: {10},
    27000: {20, 30, 40, 50},
}
VIDEO = "data/videos/NFL_Blitz/U_91sJB-hwk.mp4"
PX_PER_YD = 26        # output resolution of the rectified strip
LAT_YARDS = 160.0 / 3.0   # 53.33; homography's lateral destination scale


def _parse(text) -> Optional[int]:
    digits = "".join(ch for ch in (text or "") if ch.isdigit())
    return int(digits) if digits else None


def dewarp(frame: np.ndarray, calib, margin_yd: float = 8.0) -> Optional[np.ndarray]:
    """Rectify the field band to a top-down strip image. The band spans the
    detected-line range [y_min_yards, y_max_yards] extended by `margin_yd` on
    each side, so numbers just beyond the outermost detected lines (a common
    cause of missed reads) are still included. The margin is modest because it
    relies on extrapolating the homography past the fitted lines."""
    lon0, lon1 = calib.y_min_yards - margin_yd, calib.y_max_yards + margin_yd
    if lon1 - lon0 < 1:
        return None
    s = PX_PER_YD
    w_out = int(LAT_YARDS * s)
    h_out = int((lon1 - lon0) * s)
    if not (0 < w_out <= 4000 and 0 < h_out <= 4000):
        return None
    # S: (lat_yd, lon_yd) -> (out_x, out_y); far (large lon) at top.
    S = np.array([[s, 0.0, 0.0],
                  [0.0, -s, lon1 * s],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    H2 = S @ calib.H
    return cv2.warpPerspective(frame, H2, (w_out, h_out))


def ocr_reads(reader, warp: np.ndarray):
    """The painted numbers survive de-warp but are still 90 deg rotated (they
    read from the sideline), and the two sidelines' numbers face opposite ways.
    So OCR the strip rotated BOTH 90 deg CCW and CW and union the reads. Returns
    (reads, {rot_name: (rotated_img, reads_for_that_rot)})."""
    rots = {"ccw": cv2.rotate(warp, cv2.ROTATE_90_COUNTERCLOCKWISE),
            "cw": cv2.rotate(warp, cv2.ROTATE_90_CLOCKWISE)}
    all_reads, per_rot = [], {}
    for name, rimg in rots.items():
        res = reader.readtext(rimg, allowlist="0123456789")
        rr = []
        for box, text, prob in res:
            v = _parse(text)
            if v is None or prob < 0.3:
                continue
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            d = {"value": v, "conf": round(prob * 100, 1), "rot": name,
                 "box": (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))}
            rr.append(d); all_reads.append(d)
        per_rot[name] = (rimg, rr)
    return all_reads, per_rot


def main():
    out = os.environ.get("OCR_OUT", "ocr_out")
    os.makedirs(out, exist_ok=True)
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    cap = cv2.VideoCapture(VIDEO)
    agg = {"tp": 0, "fp": 0, "fn": 0, "noise": 0}
    for idx, gt in GT.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            print(f"[{idx}] read failed"); continue
        calib = compute_calibration(frame)
        if calib is None:
            print(f"[{idx}] calibration FAILED (no de-warp possible)"); continue
        warp = dewarp(frame, calib)
        if warp is None:
            print(f"[{idx}] de-warp failed"); continue
        cv2.imwrite(os.path.join(out, f"{idx}_warp.png"), warp)

        reads, per_rot = ocr_reads(reader, warp)
        det = set(r["value"] for r in reads if r["value"] in FIELD_NUMS)
        tp = len(det & gt); fp = len(det - gt); fn = len(gt - det)
        noise = sum(1 for r in reads if r["value"] not in gt)
        agg["tp"] += tp; agg["fp"] += fp; agg["fn"] += fn; agg["noise"] += noise

        for name, (rimg, rr) in per_rot.items():
            ov = rimg.copy()
            for r in rr:
                x1, y1, x2, y2 = r["box"]
                c = (0, 200, 0) if r["value"] in gt else (0, 0, 255)
                cv2.rectangle(ov, (x1, y1), (x2, y2), c, 2)
                cv2.putText(ov, str(r["value"]), (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            cv2.imwrite(os.path.join(out, f"{idx}_warp_{name}_ocr.png"), ov)
        print(f"[{idx}] warp={warp.shape[1]}x{warp.shape[0]} "
              f"det={sorted(det)} GT={sorted(gt)} tp={tp} fp={fp} fn={fn} "
              f"noise={noise} all_reads={sorted(r['value'] for r in reads)}")

    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print(f"\n==== de-warp + EasyOCR ====")
    print(f"P={p:.2f} R={r:.2f} F1={f1:.2f}  TP={tp} FP={fp} FN={fn} noise={agg['noise']}")
    print(f"(baseline raw EasyOCR M5: P=0.67 R=0.17 F1=0.27)")


if __name__ == "__main__":
    main()
