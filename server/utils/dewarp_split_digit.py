"""
PROTOTYPE: de-warp -> strip yard lines -> per-DIGIT recognition.

Insight (from the user): after de-warp+upright the painted number is two glyphs
split by the yard line running between them, in order X0 OR 0X. So whole-number
OCR fragments. But every field number is (non-zero digit X in 1..5) + "0", and
X alone identifies the line (value = X*10). So we only need to recognise SINGLE
digits and find the non-zero one.

Pipeline per frame:
  1. compute_calibration -> dewarp to top-down strip (reuse dewarp_ocr.dewarp).
  2. rotate strip upright (CCW and CW; the two sidelines face opposite ways).
  3. white-mask -> strip long lines (removes the yard lines separating the
     digits) -> connected-component digit blobs.
  4. recognise each blob as a single digit with tesseract (psm 10) AND easyocr;
     keep the best.
  5. a non-zero digit blob (1..5) with a neighbouring "0" blob -> field number
     X*10. (0-neighbour gate suppresses stray single-digit false positives.)

Scored vs the same GT. Baselines: raw EasyOCR M5 F1=0.27; whole-number de-warp
P=1.00 R=0.25 F1=0.40.

Run: cd server && OCR_OUT=/path python -m experiments.dewarp_split_digit
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

from utils.perspective import compute_calibration
from utils.dewarp_ocr import dewarp

FIELD_NUMS = {10, 20, 30, 40, 50}
GT: Dict[int, set] = {
    5500: {20, 30, 40, 50},
    15000: {10, 20, 30},
    21000: {10},
    27000: {20, 30, 40, 50},
}
VIDEO = "data/videos/NFL_Blitz/U_91sJB-hwk.mp4"
_HSV_LOW, _HSV_HIGH = (0, 0, 170), (180, 60, 255)


def _digit_blobs(strip) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), _HSV_LOW, _HSV_HIGH)
    h, w = mask.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 8), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 8)))
    lines = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk),
                           cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk))
    blobs = cv2.subtract(mask, lines)
    blobs = cv2.morphologyEx(blobs, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(blobs, 8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 200:
            continue
        lo, sh = max(bw, bh), max(1, min(bw, bh))
        if not (25 <= lo <= 320) or lo / sh > 4.5:
            continue
        boxes.append((x, y, bw, bh))
    return boxes, mask


def _prep(mask_crop):
    """single-digit crop (white-on-black mask) -> padded, upscaled, black-on-white."""
    if mask_crop.size == 0:
        return None
    hh = 64
    s = hh / max(1, mask_crop.shape[0])
    up = cv2.resize(mask_crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    up = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=0)
    return 255 - up      # black digit on white background (tesseract-friendly)


def _tess_digit(prep) -> Tuple[Optional[int], float]:
    d = pytesseract.image_to_data(
        prep, config="--psm 10 -c tessedit_char_whitelist=0123456789",
        output_type=pytesseract.Output.DICT)
    best = (None, -1.0)
    for t, c in zip(d["text"], d["conf"]):
        t = (t or "").strip()
        try:
            c = float(c)
        except ValueError:
            continue
        if len(t) == 1 and t.isdigit() and c > best[1]:
            best = (int(t), c)
    return best


def _easy_digit(reader, prep) -> Tuple[Optional[int], float]:
    res = reader.readtext(prep, allowlist="0123456789", detail=1)
    best = (None, -1.0)
    for _, text, prob in res:
        text = (text or "").strip()
        if len(text) == 1 and text.isdigit() and prob * 100 > best[1]:
            best = (int(text), prob * 100)
    return best


def process(reader, strip) -> Tuple[List[dict], set]:
    """Return (blob recognitions, detected field-number value set)."""
    boxes, mask = _digit_blobs(strip)
    recs = []
    for (x, y, bw, bh) in boxes:
        crop = mask[y:y + bh, x:x + bw]
        prep = _prep(crop)
        if prep is None:
            continue
        td, tc = _tess_digit(prep)
        ed, ec = _easy_digit(reader, prep)
        # prefer whichever recogniser is more confident
        digit, conf, src = (td, tc, "tess") if tc >= ec else (ed, ec, "easy")
        if digit is None or conf < 40:
            continue
        recs.append({"digit": digit, "conf": round(conf, 1), "src": src,
                     "box": (x, y, x + bw, y + bh),
                     "cx": x + bw / 2, "cy": y + bh / 2, "sz": max(bw, bh)})
    # pair a non-zero digit with a nearby "0" -> field number
    zeros = [r for r in recs if r["digit"] == 0]
    detected = set()
    for r in recs:
        if r["digit"] in (1, 2, 3, 4, 5):
            for z in zeros:
                if (abs(r["cy"] - z["cy"]) < 1.2 * max(r["sz"], z["sz"])
                        and abs(r["cx"] - z["cx"]) < 3.0 * max(r["sz"], z["sz"])):
                    detected.add(r["digit"] * 10)
                    r["paired"] = True
                    break
    return recs, detected


def main():
    out = os.environ.get("OCR_OUT", "ocr_out")
    os.makedirs(out, exist_ok=True)
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    cap = cv2.VideoCapture(VIDEO)
    agg = {"tp": 0, "fp": 0, "fn": 0}
    for idx, gt in GT.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        calib = compute_calibration(frame)
        if calib is None:
            print(f"[{idx}] calibration failed"); continue
        warp = dewarp(frame, calib)
        if warp is None:
            print(f"[{idx}] dewarp failed"); continue

        det_all = set()
        for name, rimg in [("ccw", cv2.rotate(warp, cv2.ROTATE_90_COUNTERCLOCKWISE)),
                           ("cw", cv2.rotate(warp, cv2.ROTATE_90_CLOCKWISE))]:
            recs, det = process(reader, rimg)
            det_all |= det
            ov = rimg.copy()
            for r in recs:
                x1, y1, x2, y2 = r["box"]
                good = r.get("paired") and (r["digit"] * 10) in gt
                c = (0, 200, 0) if good else (0, 165, 255)
                cv2.rectangle(ov, (x1, y1), (x2, y2), c, 2)
                cv2.putText(ov, f"{r['digit']}", (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
            cv2.imwrite(os.path.join(out, f"{idx}_split_{name}.png"), ov)

        tp = len(det_all & gt); fp = len(det_all - gt); fn = len(gt - det_all)
        agg["tp"] += tp; agg["fp"] += fp; agg["fn"] += fn
        print(f"[{idx}] detected={sorted(det_all)} GT={sorted(gt)} tp={tp} fp={fp} fn={fn}")

    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print(f"\n==== de-warp + split + per-digit ====")
    print(f"P={p:.2f} R={r:.2f} F1={f1:.2f}  TP={tp} FP={fp} FN={fn}")
    print("baselines: raw EasyOCR F1=0.27 ; whole-number de-warp P=1.00 R=0.25 F1=0.40")


if __name__ == "__main__":
    main()
