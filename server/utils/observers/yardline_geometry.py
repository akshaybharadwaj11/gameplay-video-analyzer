"""
Yardline-relative ball-carrier / opponent geometry.

A homography-free alternative to `DefenderGeometryObserver`. Instead of
projecting players through a per-frame-refit homography (whose jitter produced
garbage motion), this anchors every measurement to a detected yard line and
only reports motion/angle when the SAME physical line persists between steps —
so camera pan cancels out and the deltas are real player motion.

Per step (each frame a yard line is detected):
  1. Pick a reference yard line and measure every player's line-relative
     coordinates + distance from the line, in yards (scaled from pixels by the
     known 5-yд line spacing for the perpendicular axis and the sideline-to-
     sideline width ≈ FIELD_WIDTH_YARDS for the lateral axis).
  2. Decide whether this is the SAME line as the previous step by tracking it
     via pixel-position continuity (nearest detected line within a threshold;
     it is allowed to drift as the camera pans).
       * same line + a player moved  -> compute displacement + angles vs the
                                         reference baseline (keep the baseline).
       * same line + nobody moved     -> re-baseline (this becomes the new ref).
       * different line               -> re-baseline.

Coordinate frame (line-relative, field-aligned):
    perp_yd — downfield yards from the reference line (feet below the line in
              the image = nearer camera = positive).
    lat_yd  — across-field yards from the line's pixel centre.
Because this frame is field-aligned, angles computed in it approximate true
field-plane angles. The perpendicular axis is well scaled (5-yд line spacing);
the lateral axis inherits the weaker sideline-width estimate.

Outputs (both on by default):
    * draw=True       — reference line + BC->opponent connectors (+ movement
                        arrows) drawn on the TRACKED video frame (image space).
    * write_json=True — yardline_geometry.json alongside the probability JSONs,
                        flushed per play so partial runs still produce output.

Ordering: register via `Tracking.register_observer(...)`. It computes/draws in
`on_frame_drawn`, after `_TrackedFrameDrawer` has drawn boxes onto
`annotated_frame` and before `_TrackedVideoSink` writes it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import RESULTS, RESULTS_DIR
from utils.perspective import detect_yardlines
from utils.tracking_observer import FrameContext, PlayContext, TrackingObserver


@dataclass(frozen=True)
class YardlineGeometryConfig:
    draw:        bool = True
    write_json:  bool = True

    visible_yard_start:  int   = 5      # bottom-most detected line's yard label
    line_match_px:       float = 45.0   # max pixel drift to call it the same line
    move_thresh_yd:      float = 0.3    # min displacement (yд) to count as "moved"
    max_speed_yd_s:      float = 15.0   # movement-speed plausibility cap

    # Style (BGR).
    ref_line_color:  Tuple[int, int, int] = (255, 255, 0)    # cyan
    conn_color:      Tuple[int, int, int] = (0, 215, 255)    # amber
    move_color:      Tuple[int, int, int] = (255, 0, 255)    # magenta
    label_color:     Tuple[int, int, int] = (255, 255, 255)  # white
    font_scale:      float = 0.45


@dataclass
class _Reference:
    line_y:    float
    positions: Dict[int, Tuple[float, float]]   # tid -> (perp_yd, lat_yd)
    feet_px:   Dict[int, Tuple[float, float]]    # tid -> (fx, fy)
    frame_idx: int


class YardlineRelativeGeometryObserver(TrackingObserver):
    """Line-anchored BC<->opponent geometry with a same-line stability gate."""

    def __init__(self, owner, cfg: YardlineGeometryConfig = YardlineGeometryConfig()):
        self.owner = owner
        self.cfg = cfg
        self._fps: int = 30
        self._plays: List[dict] = []
        self._cur_play: Optional[dict] = None
        self._ref: Optional[_Reference] = None

    # ---- lifecycle --------------------------------------------------------

    def on_session_start(self, owner) -> None:
        self._fps = int(getattr(owner, "fps", 30)) or 30

    def on_play_start(self, play: PlayContext) -> None:
        self._cur_play = {
            "play_index": int(play.play_index),
            "start_time_frame": int(play.start_time_frame),
            "frames": [],
        }
        self._plays.append(self._cur_play)
        self._ref = None

    def on_play_end(self, play: PlayContext) -> None:
        if self.cfg.write_json:
            self._write_json()

    def on_session_end(self, owner) -> None:
        if self.cfg.write_json:
            print(f"Yardline geometry saved -> {self._write_json()}")

    # ---- per-frame --------------------------------------------------------

    def on_frame_drawn(self, frame: FrameContext) -> None:
        rec = {"frame_idx": int(frame.frame_idx), "reference": None,
               "ball_carrier": None, "opponents": []}

        feet, bc_tid, opp_side = self._players(frame)
        lines = detect_yardlines(frame.frame_bgr, self.cfg.visible_yard_start)

        if len(lines) >= 2 and feet:
            self._process(frame, lines, feet, bc_tid, opp_side, rec)

        if self.cfg.write_json and self._cur_play is not None:
            self._cur_play["frames"].append(rec)

    def _process(self, frame, lines, feet, bc_tid, opp_side, rec) -> None:
        # 1) choose the reference line: track the previous one by continuity,
        #    else fall back to the bottom-most (nearest) line.
        lines = sorted(lines, key=lambda L: L.pixel_y)   # ascending pixel_y
        bottom = lines[-1]
        same_line = False
        if self._ref is not None:
            cand = min(lines, key=lambda L: abs(L.pixel_y - self._ref.line_y))
            if abs(cand.pixel_y - self._ref.line_y) <= self.cfg.line_match_px:
                ref_line, same_line = cand, True
            else:
                ref_line = bottom
        else:
            ref_line = bottom

        # 2) per-player coords.
        #    Perpendicular (downfield): interpolate each player's yard from the
        #    FULL detected-line grid (respects perspective foreshortening), then
        #    take it relative to the tracked reference line — which cancels both
        #    camera pan and the relative-yard relabelling.
        #    Lateral (across-field): from the homography (published by the
        #    bird's-eye drawer on `frame.field_positions`), because the yard-line
        #    width spans beyond the frame and can't scale the lateral axis.
        xp = np.array([L.pixel_y for L in lines], dtype=float)
        fp = np.array([L.yard_value for L in lines], dtype=float)
        fpos = frame.field_positions or {}

        cur_pos: Dict[int, Tuple[float, Optional[float]]] = {}
        cur_feet: Dict[int, Tuple[float, float]] = {}
        for tid, (fx, fy) in feet.items():
            perp = self._interp_yard(fy, xp, fp) - ref_line.yard_value
            lv = fpos.get(tid)
            lat = float(lv[0]) if lv is not None else None
            cur_pos[tid] = (perp, lat)
            cur_feet[tid] = (fx, fy)

        # 3) stability gate.
        is_new_ref = False
        if self._ref is None or not same_line:
            self._ref = _Reference(ref_line.pixel_y, cur_pos, cur_feet, frame.frame_idx)
            is_new_ref = True
        else:
            self._ref.line_y = ref_line.pixel_y          # let the tracked line drift
            moved_any = any(
                self._moved(cur_pos[t], self._ref.positions.get(t))
                for t in cur_pos
            )
            if not moved_any:                            # nobody moved -> re-baseline
                self._ref = _Reference(ref_line.pixel_y, cur_pos, cur_feet, frame.frame_idx)
                is_new_ref = True

        gated = (not is_new_ref)   # movement/angles only across a held baseline
        dt = max(1, frame.frame_idx - self._ref.frame_idx) / float(self._fps)

        rec["reference"] = {
            "line_pixel_y": round(ref_line.pixel_y, 1),
            "yard_value": ref_line.yard_value,
            "same_line": bool(same_line),
            "is_new_reference": bool(is_new_ref),
            "num_lines": len(lines),
            "lat_source": "homography",
        }

        def _r(v):
            return round(v, 3) if v is not None else None

        bc = cur_pos.get(bc_tid)
        if bc is not None:
            rec["ball_carrier"] = {
                "tid": int(bc_tid),
                "dist_from_line_yd": round(abs(bc[0]), 3),
                "perp_yd": round(bc[0], 3),
                "lat_yd": _r(bc[1]),
                **self._motion(bc_tid, cur_pos, gated, dt),
            }

        for tid, pos in cur_pos.items():
            if tid == bc_tid:
                continue
            entry = {
                "tid": int(tid),
                "dist_from_line_yd": round(abs(pos[0]), 3),
                "perp_yd": round(pos[0], 3),
                "lat_yd": _r(pos[1]),
                "bearing_deg": None,
                "distance_to_bc_yd": None,
                "approach_angle_deg": None,   # kept present even on BC-less frames
            }
            if bc is not None and bc[1] is not None and pos[1] is not None:
                d_perp, d_lat = pos[0] - bc[0], pos[1] - bc[1]
                entry["bearing_deg"] = round(math.degrees(math.atan2(d_lat, d_perp)), 2)
                entry["distance_to_bc_yd"] = round(math.hypot(d_perp, d_lat), 3)
            entry.update(self._motion(tid, cur_pos, gated, dt, bc=bc))
            rec["opponents"].append(entry)

        if self.cfg.draw:
            self._draw(frame, ref_line, feet, bc_tid, rec, gated)

    # ---- helpers ----------------------------------------------------------

    def _players(self, frame: FrameContext):
        """Return (feet{tid:(x,y)}, bc_tid, opponent_side)."""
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
        """Map a pixel-y to a downfield yard by piecewise-linear interpolation
        over the detected-line grid (`xp` ascending pixel_y, `fp` yard values),
        with linear extrapolation using the nearest segment beyond the ends."""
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
        """Displacement-since-baseline fields; movement angle is relative to the
        ball carrier when `bc` is supplied (opponents). Falls back to the
        downfield axis alone when the homography lateral is unavailable."""
        out = {"moved": False, "movement_yd": None,
               "movement_dir_deg": None, "movement_speed_yd_s": None}
        if bc is not None:
            out["approach_angle_deg"] = None
        if not gated or self._ref is None:
            return out
        base = self._ref.positions.get(tid)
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

    def _draw(self, frame, ref_line, feet, bc_tid, rec, gated) -> None:
        canvas = frame.annotated_frame
        if canvas is None:
            return
        # reference line + label
        y = int(round(ref_line.pixel_y))
        cv2.line(canvas, (ref_line.x_left, y), (ref_line.x_right, y),
                 self.cfg.ref_line_color, 2, lineType=cv2.LINE_AA)
        cv2.putText(canvas, "REF LINE", (ref_line.x_left + 5, max(15, y - 6)),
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
            cv2.line(canvas, (bx, by), (dx, dy), self.cfg.conn_color, 1,
                     lineType=cv2.LINE_AA)
            o = opp_by_tid.get(tid)
            if o and o["distance_to_bc_yd"] is not None:
                mx, my = (bx + dx) // 2, (by + dy) // 2
                cv2.putText(canvas, f"{o['distance_to_bc_yd']:.1f}y", (mx + 2, my),
                            cv2.FONT_HERSHEY_SIMPLEX, self.cfg.font_scale,
                            self.cfg.label_color, 1, lineType=cv2.LINE_AA)
            # movement arrow from the baseline feet position, if it moved
            if gated and self._ref is not None and o and o.get("moved"):
                base_px = self._ref.feet_px.get(tid)
                if base_px is not None:
                    cv2.arrowedLine(canvas, (int(base_px[0]), int(base_px[1])),
                                    (dx, dy), self.cfg.move_color, 1,
                                    line_type=cv2.LINE_AA, tipLength=0.3)

    def _write_json(self) -> str:
        path = str(RESULTS_DIR / RESULTS.yardline_geometry_json)
        payload = {
            "fps": int(self._fps),
            "coordinate_system": {
                "perp_yd": "downfield yards from the reference line, interpolated"
                           " over the full detected-line grid (perspective-correct)",
                "lat_yd": "across-field yards from the homography (bird's-eye);"
                          " null when calibration was unavailable that frame",
                "dist_from_line_yd": "|perp_yd|",
                "bearing_deg": "atan2(d_lat, d_perp) for carrier->opponent;"
                               " 0=downfield, +90=+lateral",
                "movement_dir_deg": "direction of opponent displacement since the"
                                    " reference, in the line frame",
                "approach_angle_deg": "angle between an opponent's movement and the"
                                      " direction to the ball carrier; 0=straight at"
                                      " carrier, 180=directly away",
                "movement_speed_yd_s": "displacement / elapsed; null if implausible",
                "gate": "motion/angles reported only when the same line persists"
                        " and a player moved; new-reference steps report positions"
                        " and bearings only",
            },
            "plays": self._plays,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path
