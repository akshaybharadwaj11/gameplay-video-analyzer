"""
Read painted yard NUMBERS from a frame and return them as absolute yard lines.

This is the bridge that gives a yard line a true absolute identity (e.g. "the
30-yard line") instead of the relative label `detect_yardlines` produces. It
reuses the OCR pipeline validated under `experiments/` (de-warp -> split-digit
-> flip-gated template match, seeded for the rare 1/4/5 glyphs) and maps each
detected number back onto the original frame.

Back-projection: a read lands in the rotated de-warp strip. We un-rotate its
box centre to warp coordinates, then push it through the inverse of the strip
homography `H2 = S @ calib.H` to get the original-frame pixel. (Verified: the
projected point lands on the painted number's yard line.) The number straddles
its line, so that pixel's y IS the line's pixel-y.

Heavy deps (easyocr, pytesseract for template bootstrap) are imported lazily and
degrade gracefully: if unavailable, `read()` returns [] and callers fall back to
relative-only anchoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import cv2
import numpy as np

MARGIN_YD = 8.0   # must match experiments.dewarp_ocr.dewarp's default band margin


@dataclass(frozen=True)
class NumberLine:
    """An OCR-read painted yard number, tied to its line in the original frame."""
    yard_value: int       # absolute painted number (10, 20, 30, 40, 50)
    pixel_y:    float      # original-frame y of the number's yard line
    x_center:   float      # original-frame x of the number
    lon_yd:     float      # downfield yards in the de-warp (for sanity/debug)
    conf:       float      # template-match score (upright NCC)


class YardNumberReader:
    """Lazily-initialised reader; call `read(frame_bgr, calib)` per use."""

    def __init__(self) -> None:
        self._tried = False
        self._ok = False
        self._templates = None
        self._dewarp = None
        self._detect = None
        self._s = None        # PX_PER_YD
        self._bootstrap_video: Optional[str] = None

    def set_bootstrap_source(self, video_path: Optional[str]) -> None:
        """Bootstrap templates from `video_path` instead of the module default.

        Must be called before the first `.available`/`.read()` use (those
        trigger `_ensure()`, which is a one-shot lazy init). No-op once
        already initialized.
        """
        if self._tried:
            return
        self._bootstrap_video = video_path

    def _ensure(self) -> bool:
        if self._tried:
            return self._ok
        self._tried = True
        try:
            import tempfile
            import easyocr
            from utils.dewarp_ocr import dewarp, PX_PER_YD
            from utils.dewarp_template_match import build_templates, detect, _sample_frame_indices
        except Exception as e:  # noqa: BLE001 - want any failure to degrade, not crash
            print(f"[ocr_anchor] OCR unavailable ({e}); anchor falls back to relative")
            return False
        try:
            reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            tmp = tempfile.mkdtemp(prefix="ocr_anchor_")
            frame_indices = None
            if self._bootstrap_video is not None:
                frame_indices = _sample_frame_indices(self._bootstrap_video)
            self._templates = build_templates(
                reader, tmp, video_path=self._bootstrap_video, frame_indices=frame_indices)
            self._dewarp = dewarp
            self._detect = detect
            self._s = PX_PER_YD
            self._ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[ocr_anchor] template bootstrap failed ({e}); relative fallback")
            self._ok = False
        return self._ok

    @property
    def available(self) -> bool:
        return self._ensure()

    def _h2(self, calib):
        lon1 = calib.y_max_yards + MARGIN_YD
        s = self._s
        S = np.array([[s, 0.0, 0.0],
                      [0.0, -s, lon1 * s],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        return S @ calib.H, lon1

    @staticmethod
    def _rot_to_warp(xr, yr, Hw, Ww, rot):
        """Inverse of cv2.rotate(warp, ROTATE_90_*): rotated (xr,yr) -> warp (xw,yw)."""
        if rot == "ccw":                    # inverse of ROTATE_90_COUNTERCLOCKWISE
            return Ww - 1 - yr, xr
        return yr, Hw - 1 - xr              # inverse of ROTATE_90_CLOCKWISE

    def read(self, frame_bgr: np.ndarray, calib: Any) -> List[NumberLine]:
        """Absolute yard-number lines visible in `frame_bgr` (needs `calib`)."""
        if calib is None or not self._ensure():
            return []
        warp = self._dewarp(frame_bgr, calib)
        if warp is None:
            return []
        H2, lon1 = self._h2(calib)
        try:
            H2inv = np.linalg.inv(H2)
        except np.linalg.LinAlgError:
            return []
        Hw, Ww = warp.shape[:2]
        found: List[NumberLine] = []
        for rot, fwd in (("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
                         ("cw", cv2.ROTATE_90_CLOCKWISE)):
            rimg = cv2.rotate(warp, fwd)
            for r in self._detect(rimg, self._templates):
                if not r.get("paired"):
                    continue
                xw, yw = self._rot_to_warp(r["cx"], r["cy"], Hw, Ww, rot)
                p = H2inv @ np.array([xw, yw, 1.0])
                if p[2] == 0:
                    continue
                found.append(NumberLine(
                    yard_value=int(r["value"]),
                    pixel_y=float(p[1] / p[2]),
                    x_center=float(p[0] / p[2]),
                    lon_yd=float(lon1 - yw / self._s),
                    conf=float(r.get("s", 0.0)),
                ))
        return self._dedupe(found)

    @staticmethod
    def _dedupe(lines: List[NumberLine], y_tol: float = 40.0) -> List[NumberLine]:
        """Same painted number read twice (e.g. both sidelines / both rotations)
        collapses to one line when the reads share a value and a near pixel-y;
        the higher-confidence read wins. Two same-valued numbers far apart in y
        (e.g. both field-halves' 30s on camera) are kept separate."""
        out: List[NumberLine] = []
        for L in sorted(lines, key=lambda z: -z.conf):
            if any(o.yard_value == L.yard_value and abs(o.pixel_y - L.pixel_y) < y_tol
                   for o in out):
                continue
            out.append(L)
        return out
