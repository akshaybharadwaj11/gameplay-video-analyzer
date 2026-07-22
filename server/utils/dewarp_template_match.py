"""
PROTOTYPE: de-warp -> strip lines -> per-digit TEMPLATE MATCHING.

Replaces the per-digit OCR (which mis-reads the stylized Madden glyphs, esp. the
thin "1") with normalized-cross-correlation template matching over the fixed
glyph set {0,1,2,3,4,5}.

Templates are BOOTSTRAPPED automatically: run single-digit OCR over every blob
in the de-warped GT frames, keep only the very-high-confidence reads as labelled
exemplars (top-K per digit). Matching then recognises the blobs OCR was NOT
confident about, lifting recall while the fixed-font correlation keeps precision.

A blob -> best-matching template digit (if score >= MATCH_THRESH). A non-zero
digit (1..5) paired with a nearby "0" -> field number X*10 (X identifies the
line regardless of X0/0X order).

Scored vs the same GT. Baselines: raw EasyOCR F1=0.27 ; whole-number de-warp
F1=0.40 ; per-digit OCR P=0.75 R=0.50 F1=0.60.

Run: cd server && OCR_OUT=/path python -m experiments.dewarp_template_match
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.perspective import compute_calibration
from utils.dewarp_ocr import dewarp
from utils.dewarp_split_digit import (
    _digit_blobs, _prep, _tess_digit, _easy_digit, GT)

TH, TW = 56, 40            # normalized glyph size for matching
BOOTSTRAP_CONF = 85.0      # min OCR conf to accept a blob as a template
TEMPLATES_PER_DIGIT = 6
MATCH_THRESH = 0.45        # min NCC to accept a match
FLIP_MARGIN = -0.05        # accept value digit if upright_score - flipped_score
                           # >= this. The Madden "1" is nearly flip-symmetric, so
                           # a real upright "1" has margin ~0; an upside-down
                           # far-sideline glyph matches the flipped template far
                           # better (margin ~ -0.5). A small negative threshold
                           # keeps real 1s and rejects the phantom "10"s.
VIDEO = "data/videos/NFL_Blitz/U_91sJB-hwk.mp4"


def _norm(mask_crop) -> Optional[np.ndarray]:
    if mask_crop is None or mask_crop.size == 0:
        return None
    g = cv2.resize(mask_crop, (TW, TH), interpolation=cv2.INTER_AREA)
    return (g > 127).astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    av, bv = a.ravel() - a.mean(), b.ravel() - b.mean()
    na, nb = np.linalg.norm(av), np.linalg.norm(bv)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(av @ bv / (na * nb))


def _sample_frame_indices(video_path: str, n: int = 40) -> List[int]:
    """`n` evenly-spaced frame indices across `video_path`'s full length.

    Used to bootstrap templates from whatever video is actually being
    analyzed (no hand-picked GT needed) when a caller isn't the standalone
    `main()` evaluation, which stays pinned to its own hardcoded GT frames.
    """
    cap = cv2.VideoCapture(video_path)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if count <= 0:
        return []
    n = min(n, count)
    return sorted({int(i * count / n) for i in range(n)})


def _all_blobs(video_path: Optional[str] = None, frame_indices: Optional[List[int]] = None):
    """Yield (frame_idx, rot, box, mask_crop, strip_img) over the given frames.

    Defaults (no args) reproduce the original behavior exactly: the hardcoded
    `VIDEO`/`GT` this module's `main()` evaluation is scored against.
    """
    video_path = video_path or VIDEO
    indices = frame_indices if frame_indices is not None else GT
    cap = cv2.VideoCapture(video_path)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if not ok:
            continue
        c = compute_calibration(f)
        if c is None:
            continue
        w = dewarp(f, c)
        if w is None:
            continue
        for rot, rimg in [("ccw", cv2.rotate(w, cv2.ROTATE_90_COUNTERCLOCKWISE)),
                          ("cw", cv2.rotate(w, cv2.ROTATE_90_CLOCKWISE))]:
            boxes, mask = _digit_blobs(rimg)
            for b in boxes:
                x, y, bw, bh = b
                yield idx, rot, b, mask[y:y + bh, x:x + bw], rimg
    cap.release()


def build_templates(reader, out_dir, video_path: Optional[str] = None,
                     frame_indices: Optional[List[int]] = None) -> Dict[int, List[np.ndarray]]:
    """Bootstrap labelled glyph templates from high-confidence OCR reads.

    `video_path`/`frame_indices` default to this module's hardcoded GT video
    (`main()`'s evaluation target); pass them to bootstrap from a different
    video instead (e.g. whichever one is currently being analyzed).
    """
    cand: Dict[int, List[Tuple[float, np.ndarray]]] = {d: [] for d in range(6)}
    for idx, rot, box, crop, _ in _all_blobs(video_path, frame_indices):
        prep = _prep(crop)
        if prep is None:
            continue
        td, tc = _tess_digit(prep)
        ed, ec = _easy_digit(reader, prep)
        digit, conf = (td, tc) if tc >= ec else (ed, ec)
        if digit is None or digit > 5 or conf < BOOTSTRAP_CONF:
            continue
        norm = _norm(crop)
        if norm is not None:
            cand[digit].append((conf, norm))
    templates: Dict[int, List[np.ndarray]] = {}
    for d in range(6):
        best = sorted(cand[d], key=lambda t: -t[0])[:TEMPLATES_PER_DIGIT]
        templates[d] = [t[1] for t in best]

    # Seed the rare glyphs (1, 5) that the bootstrap can't capture — OCR never
    # reads them confidently, so 10/50 would be undetectable without these
    # hand-picked exemplars saved under experiments/seed_templates/<digit>_*.png.
    seed_dir = os.path.join(os.path.dirname(__file__), "seed_templates")
    if os.path.isdir(seed_dir):
        for fn in sorted(os.listdir(seed_dir)):
            if not fn.endswith(".png"):
                continue
            d = int(fn.split("_")[0])
            img = cv2.imread(os.path.join(seed_dir, fn), cv2.IMREAD_GRAYSCALE)
            norm = _norm(img)
            if norm is not None:
                templates.setdefault(d, []).append(norm)

    montage_cells = []
    for d in range(6):
        print(f"  digit {d}: {len(templates[d])} templates")
        for g in templates[d]:
            cell = (g * 255).astype(np.uint8)
            cell = cv2.copyMakeBorder(cell, 2, 14, 2, 2, cv2.BORDER_CONSTANT, value=128)
            cv2.putText(cell, str(d), (2, TH + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
            montage_cells.append(cell)
    if montage_cells:
        hh = max(c.shape[0] for c in montage_cells)
        row = np.hstack([cv2.copyMakeBorder(c, 0, hh - c.shape[0], 4, 4,
                        cv2.BORDER_CONSTANT, value=128) for c in montage_cells])
        cv2.imwrite(os.path.join(out_dir, "templates.png"), row)
    return templates


def classify(crop, templates) -> Tuple[Optional[int], float, float]:
    """Return (best_digit, upright_score, best_flipped_score).

    `best_flipped_score` is the best NCC of this glyph against any template
    rotated 180 deg — high when the glyph is actually upside-down (an
    upside-down far-sideline number), which lets callers reject those."""
    norm = _norm(crop)
    if norm is None:
        return None, 0.0, 0.0
    best_d, best_up, best_flip = None, -1.0, -1.0
    for d, tmpls in templates.items():
        for t in tmpls:
            if _ncc(norm, t) > best_up:
                best_d, best_up = d, _ncc(norm, t)
            fl = _ncc(norm, t[::-1, ::-1])
            if fl > best_flip:
                best_flip = fl
    if best_up < MATCH_THRESH:
        return None, best_up, best_flip
    return best_d, best_up, best_flip


def detect(rimg, templates, flip_margin: float = FLIP_MARGIN) -> List[dict]:
    """Detect field-number digits in one rotated strip and pair X0/0X.

    Returns per-blob recs; a value digit (1..5) is `paired` (with `value`
    X*10) only when a "0" sits alongside AND the digit is clearly upright
    (upright_score - flipped_score >= flip_margin), which suppresses the
    phantom reads from upside-down far-sideline numbers."""
    boxes, mask = _digit_blobs(rimg)
    recs = []
    for (x, y, bw, bh) in boxes:
        d, up, fl = classify(mask[y:y + bh, x:x + bw], templates)
        if d is None:
            continue
        recs.append({"d": d, "s": round(up, 2), "fl": round(fl, 2),
                     "box": (x, y, x + bw, y + bh),
                     "cx": x + bw / 2, "cy": y + bh / 2, "sz": max(bw, bh)})
    zeros = [r for r in recs if r["d"] == 0]
    for r in recs:
        if r["d"] in (1, 2, 3, 4, 5) and (r["s"] - r["fl"]) >= flip_margin:
            for z in zeros:
                if (abs(r["cy"] - z["cy"]) < 1.2 * max(r["sz"], z["sz"])
                        and abs(r["cx"] - z["cx"]) < 3.0 * max(r["sz"], z["sz"])):
                    r["paired"] = True
                    r["value"] = r["d"] * 10
                    break
    return recs


def main():
    out = os.environ.get("OCR_OUT", "ocr_out")
    os.makedirs(out, exist_ok=True)
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    print("bootstrapping templates from high-confidence OCR reads...")
    templates = build_templates(reader, out)

    cap = cv2.VideoCapture(VIDEO)
    agg = {"tp": 0, "fp": 0, "fn": 0}
    for idx, gt in GT.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if not ok:
            continue
        c = compute_calibration(f)
        if c is None:
            continue
        warp = dewarp(f, c)
        det_all = set()
        for name, rimg in [("ccw", cv2.rotate(warp, cv2.ROTATE_90_COUNTERCLOCKWISE)),
                          ("cw", cv2.rotate(warp, cv2.ROTATE_90_CLOCKWISE))]:
            recs = detect(rimg, templates)
            for r in recs:
                if r.get("paired"):
                    det_all.add(r["value"])
            ov = rimg.copy()
            for r in recs:
                x1, y1, x2, y2 = r["box"]
                good = r.get("paired") and r["value"] in gt
                col = (0, 200, 0) if good else (0, 165, 255)
                cv2.rectangle(ov, (x1, y1), (x2, y2), col, 2)
                cv2.putText(ov, f"{r['d']}:{r['s']}", (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.imwrite(os.path.join(out, f"{idx}_tmpl_{name}.png"), ov)

        tp = len(det_all & gt); fp = len(det_all - gt); fn = len(gt - det_all)
        agg["tp"] += tp; agg["fp"] += fp; agg["fn"] += fn
        print(f"[{idx}] detected={sorted(det_all)} GT={sorted(gt)} tp={tp} fp={fp} fn={fn}")

    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print(f"\n==== de-warp + split + TEMPLATE MATCH ====")
    print(f"P={p:.2f} R={r:.2f} F1={f1:.2f}  TP={tp} FP={fp} FN={fn}")
    print("baselines: raw OCR 0.27 ; whole-number 0.40 ; per-digit OCR 0.60")


if __name__ == "__main__":
    main()
