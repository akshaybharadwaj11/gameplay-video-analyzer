"""
OCR-anchored ball-carrier / opponent geometry.

Same idea and math as `YardlineRelativeGeometryObserver` — anchor every
measurement to a yard line and only report motion/angle when the SAME physical
line persists, so camera pan cancels and deltas are real player motion. The
ONE change: the anchor line's identity comes from the OCR-read painted yard
NUMBER (e.g. "the 30-yard line"), not from tracking the nearest line by pixel
continuity. That upgrades the anchor from a relative label to an ABSOLUTE one,
so `field_yard` is a true on-field position and the same-line test is decided
by number identity rather than fragile pixel nearness.

Cadence: OCR (de-warp + template match) is expensive, so the absolute label is
re-stamped every `ocr_every_n_frames`; between refreshes the anchor is carried
by pixel continuity over the `detect_yardlines` grid (which also supplies the
perspective-correct perpendicular interpolation for every player). The absolute
anchor is tied to that grid each frame by nearest pixel-y, so its current
relative label is read off the grid and pan still cancels.

Anchor selection modes (both implemented; set `anchor_mode`):
  * "nearest_bc"  — the number line closest to the ball carrier (least
                    extrapolation for the BC↔opponent geometry).
  * "confident"   — the highest OCR-confidence number line.

No-number fallback: if OCR yields nothing and the carried anchor is lost (no
grid line within `line_match_px`), the frame emits no geometry (skip).

Coordinate frame (line-relative, field-aligned):
    perp_yd    — yards from the anchor line (nearer camera = positive).
    lat_yd     — across-field yards, from the homography (bird's-eye).
    field_yard — absolute painted yard of the player's downfield position
                 (perp_yd + anchor's absolute yard).

Outputs (both on by default): drawn anchor line + BC→opponent connectors on the
TRACKED video, and `ocr_anchored_geometry.json` beside the probability JSONs,
flushed per play. Register via `Tracking.register_observer(...)`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import RESULTS, RESULTS_DIR
from utils.perspective import detect_yardlines, CalibrationCache
from utils.ocr_anchor import YardNumberReader, NumberLine
from utils.tracking_observer import FrameContext, PlayContext, TrackingObserver


@dataclass(frozen=True)
class OcrAnchoredGeometryConfig:
    draw:        bool = True
    write_json:  bool = True
    json_name:   Optional[str] = None   # defaults to RESULTS.ocr_anchored_geometry_json

    anchor_mode:         str   = "nearest_bc"   # "nearest_bc" | "confident"
    ocr_every_n_frames:  int   = 5      # cadence to re-stamp the absolute label
    visible_yard_start:  int   = 5      # bottom-most detected line's relative label
    line_match_px:       float = 45.0   # max pixel drift to call it the same line
    move_thresh_yd:      float = 0.3    # min displacement (yд) to count as "moved"
    max_speed_yd_s:      float = 15.0   # movement-speed plausibility cap

    # Own calibration fallback when the frame carries none.
    calib_mode:            str = "cached"
    calib_every_n_frames:  int = 5

    # Style (BGR).
    ref_line_color:  Tuple[int, int, int] = (255, 255, 0)    # cyan
    conn_color:      Tuple[int, int, int] = (0, 215, 255)    # amber
    move_color:      Tuple[int, int, int] = (255, 0, 255)    # magenta
    label_color:     Tuple[int, int, int] = (255, 255, 255)  # white
    font_scale:      float = 0.45


@dataclass
class _Anchor:
    abs_yard:       int
    pixel_y:        float
    base_positions: Dict[int, Tuple[float, Optional[float]]]
    base_feet:      Dict[int, Tuple[float, float]]
    base_frame_idx: int
    needs_baseline: bool = True


class OcrAnchoredGeometryObserver(TrackingObserver):
    """BC↔opponent geometry anchored to the OCR-identified yard-number line."""

    def __init__(self, owner, cfg: OcrAnchoredGeometryConfig = OcrAnchoredGeometryConfig()):
        self.owner = owner
        self.cfg = cfg
        self._fps: int = 30
        self._plays: List[dict] = []
        self._cur_play: Optional[dict] = None
        self._anchor: Optional[_Anchor] = None
        self._anchor_rel: Optional[float] = None   # anchor's relative label this frame
        self._last_ocr_fi: int = -10 ** 9
        self._reader = YardNumberReader()
        self._calib_cache = CalibrationCache(
            mode=cfg.calib_mode,
            cache_every_n_frames=cfg.calib_every_n_frames,
            visible_yard_start=cfg.visible_yard_start,
        )

    # ---- lifecycle --------------------------------------------------------

    def on_session_start(self, owner) -> None:
        self._fps = int(getattr(owner, "fps", 30)) or 30
        # Bootstrap OCR digit templates from whatever video is actually being
        # analyzed, rather than the module's hardcoded default (which isn't
        # present on every machine and only covers one specific video).
        video_path = getattr(getattr(owner, "frame_handler", None), "video_path", None)
        if video_path:
            self._reader.set_bootstrap_source(video_path)

    def on_play_start(self, play: PlayContext) -> None:
        self._cur_play = {
            "play_index": int(play.play_index),
            "start_time_frame": int(play.start_time_frame),
            "anchor_mode": self.cfg.anchor_mode,
            "frames": [],
        }
        self._plays.append(self._cur_play)
        self._anchor = None
        self._anchor_rel = None
        self._last_ocr_fi = -10 ** 9
        self._calib_cache.reset()

    def on_play_end(self, play: PlayContext) -> None:
        if self.cfg.write_json:
            self._write_json()

    def on_session_end(self, owner) -> None:
        if self.cfg.write_json:
            print(f"OCR-anchored geometry saved -> {self._write_json()}")

    # ---- per-frame --------------------------------------------------------

    def on_frame_drawn(self, frame: FrameContext) -> None:
        rec = {"frame_idx": int(frame.frame_idx), "reference": None,
               "ball_carrier": None, "opponents": []}

        feet, bc_tid, opp_side = self._players(frame)
        lines = detect_yardlines(frame.frame_bgr, self.cfg.visible_yard_start)
        calib = frame.calibration
        if calib is None:
            calib = self._calib_cache.get(frame.frame_bgr, frame.frame_idx)

        self._update_anchor(frame, lines, calib, feet, bc_tid)

        if self._anchor is not None and self._anchor_rel is not None \
                and len(lines) >= 2 and feet:
            self._process(frame, lines, feet, bc_tid, opp_side, rec)

        if self.cfg.write_json and self._cur_play is not None:
            self._cur_play["frames"].append(rec)

    # ---- anchor management ------------------------------------------------

    def _update_anchor(self, frame, lines, calib, feet, bc_tid) -> None:
        fi = frame.frame_idx
        bc_feet = feet.get(bc_tid)

        # 1) OCR refresh: re-stamp the absolute label on cadence (or if we have
        #    no anchor yet). Tie the read to the current grid by pixel-y.
        refresh_due = (self._anchor is None
                       or (fi - self._last_ocr_fi) >= self.cfg.ocr_every_n_frames)
        if refresh_due and calib is not None and self._reader.available:
            numbers = self._reader.read(frame.frame_bgr, calib)
            self._last_ocr_fi = fi
            pick = self._select(numbers, bc_feet)
            if pick is not None and lines:
                tied = self._nearest_line(lines, pick.pixel_y, self.cfg.line_match_px)
                if tied is not None:
                    if self._anchor is None or self._anchor.abs_yard != pick.yard_value:
                        self._anchor = _Anchor(
                            abs_yard=pick.yard_value, pixel_y=tied.pixel_y,
                            base_positions={}, base_feet={}, base_frame_idx=fi,
                            needs_baseline=True)
                    else:
                        self._anchor.pixel_y = tied.pixel_y   # same number, refresh y

        # 2) carry by pixel continuity onto the current grid; read its relative
        #    label so pan cancels. Lost (no line within threshold) -> drop anchor.
        self._anchor_rel = None
        if self._anchor is not None:
            cand = self._nearest_line(lines, self._anchor.pixel_y,
                                      self.cfg.line_match_px) if lines else None
            if cand is not None:
                self._anchor.pixel_y = cand.pixel_y
                self._anchor_rel = cand.yard_value
            else:
                self._anchor = None

    def _select(self, numbers: List[NumberLine], bc_feet) -> Optional[NumberLine]:
        if not numbers:
            return None
        if self.cfg.anchor_mode == "confident" or bc_feet is None:
            return max(numbers, key=lambda n: n.conf)
        # nearest_bc: number line closest to the ball carrier's feet (downfield).
        by = bc_feet[1]
        return min(numbers, key=lambda n: abs(n.pixel_y - by))

    @staticmethod
    def _nearest_line(lines, y: float, max_px: Optional[float] = None):
        best = min(lines, key=lambda L: abs(L.pixel_y - y))
        if max_px is not None and abs(best.pixel_y - y) > max_px:
            return None
        return best

    # ---- geometry (mirrors YardlineRelativeGeometryObserver) --------------

    def _process(self, frame, lines, feet, bc_tid, opp_side, rec) -> None:
        lines = sorted(lines, key=lambda L: L.pixel_y)
        xp = np.array([L.pixel_y for L in lines], dtype=float)
        fp = np.array([L.yard_value for L in lines], dtype=float)
        fpos = frame.field_positions or {}

        rel_anchor = float(self._anchor_rel)
        abs_anchor = int(self._anchor.abs_yard)
        offset = abs_anchor - rel_anchor   # abs = interp_rel + offset

        cur_pos: Dict[int, Tuple[float, Optional[float]]] = {}
        cur_abs: Dict[int, float] = {}
        cur_feet: Dict[int, Tuple[float, float]] = {}
        for tid, (fx, fy) in feet.items():
            rel = self._interp_yard(fy, xp, fp)
            perp = rel - rel_anchor
            lv = fpos.get(tid)
            lat = float(lv[0]) if lv is not None else None
            cur_pos[tid] = (perp, lat)
            cur_abs[tid] = rel + offset
            cur_feet[tid] = (fx, fy)

        # stability gate: baseline held while the same absolute anchor persists
        # and someone moves; re-baseline on (re)acquire or a still frame.
        anc = self._anchor
        is_new = False
        if anc.needs_baseline:
            anc.base_positions, anc.base_feet, anc.base_frame_idx = cur_pos, cur_feet, frame.frame_idx
            anc.needs_baseline = False
            is_new = True
        else:
            moved_any = any(self._moved(cur_pos[t], anc.base_positions.get(t)) for t in cur_pos)
            if not moved_any:
                anc.base_positions, anc.base_feet, anc.base_frame_idx = cur_pos, cur_feet, frame.frame_idx
                is_new = True

        gated = (not is_new)
        dt = max(1, frame.frame_idx - anc.base_frame_idx) / float(self._fps)

        rec["reference"] = {
            "anchor_yard": abs_anchor,
            "relative_label": round(rel_anchor, 1),
            "line_pixel_y": round(anc.pixel_y, 1),
            "anchor_mode": self.cfg.anchor_mode,
            "is_new_reference": bool(is_new),
            "num_lines": len(lines),
            "lat_source": "homography",
        }

        def _r(v):
            return round(v, 3) if v is not None else None

        bc = cur_pos.get(bc_tid)
        if bc is not None:
            rec["ball_carrier"] = {
                "tid": int(bc_tid),
                "field_yard": round(cur_abs[bc_tid], 2),
                "dist_from_anchor_yd": round(abs(bc[0]), 3),
                "perp_yd": round(bc[0], 3),
                "lat_yd": _r(bc[1]),
                **self._motion(bc_tid, cur_pos, gated, dt),
            }

        for tid, pos in cur_pos.items():
            if tid == bc_tid:
                continue
            entry = {
                "tid": int(tid),
                "field_yard": round(cur_abs[tid], 2),
                "dist_from_anchor_yd": round(abs(pos[0]), 3),
                "perp_yd": round(pos[0], 3),
                "lat_yd": _r(pos[1]),
                "bearing_deg": None,
                "distance_to_bc_yd": None,
                "approach_angle_deg": None,
            }
            if bc is not None and bc[1] is not None and pos[1] is not None:
                d_perp, d_lat = pos[0] - bc[0], pos[1] - bc[1]
                entry["bearing_deg"] = round(math.degrees(math.atan2(d_lat, d_perp)), 2)
                entry["distance_to_bc_yd"] = round(math.hypot(d_perp, d_lat), 3)
            entry.update(self._motion(tid, cur_pos, gated, dt, bc=bc))
            rec["opponents"].append(entry)

        if self.cfg.draw:
            self._draw(frame, feet, bc_tid, rec, gated)

    # ---- helpers (shared shape with the yardline observer) ----------------

    def _players(self, frame: FrameContext):
        bc_tid = frame.play.notes.get("ballcarrier_tid")
        if (frame.results is None or frame.results[0].boxes.id is None
                or bc_tid is None):
            return {}, None, "D"
        id_to_side = frame.play.id_to_side
        opp_side = "A" if id_to_side.get(bc_tid) == "D" else "D"
        boxes = frame.results[0].boxes.xyxy.cpu().numpy()
        ids = frame.results[0].boxes.id.cpu().numpy().astype(int)
        feet: Dict[int, Tuple[float, float]] = {}
        for (x1, y1, x2, y2), tid in zip(boxes, ids):
            tid = int(tid)
            if tid == bc_tid or id_to_side.get(tid) == opp_side:
                feet[tid] = ((x1 + x2) / 2.0, float(y2))
        return feet, bc_tid, opp_side

    @staticmethod
    def _interp_yard(y: float, xp: np.ndarray, fp: np.ndarray) -> float:
        if y <= xp[0]:
            if len(xp) >= 2 and xp[1] != xp[0]:
                slope = (fp[1] - fp[0]) / (xp[1] - xp[0])
                return float(fp[0] + slope * (y - xp[0]))
            return float(fp[0])
        if y >= xp[-1]:
            if len(xp) >= 2 and xp[-1] != xp[-2]:
                slope = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
                return float(fp[-1] + slope * (y - xp[-1]))
            return float(fp[-1])
        return float(np.interp(y, xp, fp))

    def _moved(self, cur, base) -> bool:
        if base is None:
            return False
        dp = cur[0] - base[0]
        dl = (cur[1] - base[1]) if (cur[1] is not None and base[1] is not None) else 0.0
        return math.hypot(dp, dl) >= self.cfg.move_thresh_yd

    def _motion(self, tid, cur_pos, gated, dt,
                bc: Optional[Tuple[float, Optional[float]]] = None) -> dict:
        out = {"moved": False, "movement_yd": None,
               "movement_dir_deg": None, "movement_speed_yd_s": None}
        if bc is not None:
            out["approach_angle_deg"] = None
        if not gated or self._anchor is None:
            return out
        base = self._anchor.base_positions.get(tid)
        cur = cur_pos.get(tid)
        if base is None or cur is None:
            return out
        dp = cur[0] - base[0]
        have_lat = (cur[1] is not None and base[1] is not None)
        dl = (cur[1] - base[1]) if have_lat else 0.0
        mag = math.hypot(dp, dl)
        if mag < self.cfg.move_thresh_yd:
            return out
        out["moved"] = True
        out["movement_yd"] = round(mag, 3)
        if have_lat:
            out["movement_dir_deg"] = round(math.degrees(math.atan2(dl, dp)), 2)
        spd = mag / dt if dt > 0 else 0.0
        out["movement_speed_yd_s"] = round(spd, 3) if spd <= self.cfg.max_speed_yd_s else None
        if bc is not None and have_lat and bc[1] is not None:
            to_bc = (bc[0] - cur[0], bc[1] - cur[1])
            nb = math.hypot(*to_bc)
            if nb > 1e-6 and mag > 1e-6:
                cosang = max(-1.0, min(1.0, (dp * to_bc[0] + dl * to_bc[1]) / (mag * nb)))
                out["approach_angle_deg"] = round(math.degrees(math.acos(cosang)), 2)
        return out

    def _draw(self, frame, feet, bc_tid, rec, gated) -> None:
        canvas = frame.annotated_frame
        if canvas is None or self._anchor is None:
            return
        y = int(round(self._anchor.pixel_y))
        w = canvas.shape[1]
        cv2.line(canvas, (0, y), (w - 1, y), self.cfg.ref_line_color, 2, lineType=cv2.LINE_AA)
        cv2.putText(canvas, f"{self._anchor.abs_yard}-YD ANCHOR", (8, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, self.cfg.font_scale,
                    self.cfg.ref_line_color, 1, lineType=cv2.LINE_AA)

        bc_feet = feet.get(bc_tid)
        if bc_feet is None:
            return
        bx, by = int(bc_feet[0]), int(bc_feet[1])
        opp_by_tid = {o["tid"]: o for o in rec["opponents"]}
        for tid, (fx, fy) in feet.items():
            if tid == bc_tid:
                continue
            dx, dy = int(fx), int(fy)
            cv2.line(canvas, (bx, by), (dx, dy), self.cfg.conn_color, 1, lineType=cv2.LINE_AA)
            o = opp_by_tid.get(tid)
            if o and o["distance_to_bc_yd"] is not None:
                mx, my = (bx + dx) // 2, (by + dy) // 2
                cv2.putText(canvas, f"{o['distance_to_bc_yd']:.1f}y", (mx + 2, my),
                            cv2.FONT_HERSHEY_SIMPLEX, self.cfg.font_scale,
                            self.cfg.label_color, 1, lineType=cv2.LINE_AA)
            if gated and o and o.get("moved"):
                base_px = self._anchor.base_feet.get(tid)
                if base_px is not None:
                    cv2.arrowedLine(canvas, (int(base_px[0]), int(base_px[1])),
                                    (dx, dy), self.cfg.move_color, 1,
                                    line_type=cv2.LINE_AA, tipLength=0.3)

    def _write_json(self) -> str:
        name = self.cfg.json_name or RESULTS.ocr_anchored_geometry_json
        path = str(RESULTS_DIR / name)
        payload = {
            "fps": int(self._fps),
            "anchor_mode": self.cfg.anchor_mode,
            "ocr_every_n_frames": int(self.cfg.ocr_every_n_frames),
            "coordinate_system": {
                "anchor": "the OCR-read painted yard NUMBER line (absolute identity);"
                          " carried by pixel continuity between OCR refreshes",
                "field_yard": "absolute painted yard of the player's downfield position",
                "perp_yd": "yards from the anchor line (nearer camera = positive),"
                           " interpolated over the detected-line grid (pan-cancelled)",
                "lat_yd": "across-field yards from the homography; null when unavailable",
                "dist_from_anchor_yd": "|perp_yd|",
                "bearing_deg": "atan2(d_lat, d_perp) for carrier->opponent; 0=downfield",
                "movement_dir_deg": "opponent displacement direction since the baseline",
                "approach_angle_deg": "angle between an opponent's movement and the"
                                      " direction to the carrier; 0=straight at, 180=away",
                "movement_speed_yd_s": "displacement / elapsed; null if implausible",
                "gate": "motion/angles only while the same absolute anchor persists and"
                        " a player moved; (re)acquire/still steps report positions only",
            },
            "plays": self._plays,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path
