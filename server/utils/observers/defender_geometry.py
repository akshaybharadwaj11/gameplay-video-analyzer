"""
Defender-to-ball-carrier geometry observer.

Consumes the per-player field coordinates published by a perspective-aware
heatmap drawer (`FrameContext.field_positions`, populated by
`BirdsEyeHeatmapObserver`) and, for every frame, computes the spatial
relationship between each defender and the ball carrier:

    * distance_yd        — Euclidean distance on the field, in yards
    * angle_deg          — bearing of the defender relative to the ball
                           carrier (see coordinate convention below)
    * direction_unit     — unit vector [u_lat, u_lon] from carrier -> defender
    * closing_speed_yd_s — rate the gap is shrinking, yards/second
                           (positive = defender closing on the carrier)

Two outputs, both enabled by default (`DefenderGeometryConfig`):

    * draw=True       — draws a line + distance label from the ball carrier
                        to each defender on the bird's-eye heatmap canvas.
    * write_json=True — writes `defender_geometry.json` into RESULTS_DIR,
                        alongside the probability JSONs.

Ordering contract
-----------------
Register this via `Tracking.register_observer(...)` so it lands *before* the
heatmap drawer. The heatmap drawer publishes `frame.field_positions` in its
`on_tracking_results`; this observer reads them in `on_frame_drawn`, which
(for a registered observer) runs *before* the heatmap drawer writes its
canvas to disk — so lines drawn here are included in the heatmap video.

Coordinate convention
----------------------
Field coordinates come straight from the calibration homography:
    lat_yd — lateral (across-field) yards on the homography's native
             [0, FIELD_WIDTH_YARDS≈53.33] axis
    lon_yd — longitudinal (down-field) yards; larger = farther from camera
Distances/angles are computed on this native yard grid (both axes in yards),
NOT the rescaled canvas grid, so magnitudes are in real yards.

`angle_deg = degrees(atan2(dlat, dlon))` for the carrier->defender vector:
    0°    → defender is directly down-field of the carrier (larger lon)
    +90°  → defender is toward the +lateral sideline (larger lat)
    ±180° → defender is directly up-field (behind, toward the camera)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2

from config import RESULTS, RESULTS_DIR
from utils.tracking_observer import FrameContext, PlayContext, TrackingObserver


@dataclass(frozen=True)
class DefenderGeometryConfig:
    """Toggles + style knobs for the defender-geometry observer."""

    draw:        bool = True    # draw BC->defender lines/labels on the heatmap
    write_json:  bool = True    # dump defender_geometry.json at session end

    # Draw only the K nearest defenders (0 = draw all). Metrics in the JSON
    # always cover every defender regardless of this cap.
    draw_top_k:  int = 0

    # Max frame gap (in frames) over which closing speed is still computed.
    # Guards against bogus speeds across a tracker/calibration dropout.
    max_speed_frame_gap: int = 3

    # Closing speed is the derivative of a noisy, per-frame-recalibrated field
    # position, so it must be smoothed before differentiating. We EMA-smooth
    # each player's (lat, lon) with this weight on the newest sample (lower =
    # smoother), compute the carrier-defender gap from the smoothed tracks,
    # then differentiate. As a final safety net, speeds whose magnitude exceeds
    # `max_closing_speed_yd_s` (faster than any human can run) are treated as
    # residual calibration noise and reported as null.
    smooth_alpha:          float = 0.3
    max_closing_speed_yd_s: float = 12.0

    # Style (BGR — cv2 draws in BGR).
    line_color_bgr:  Tuple[int, int, int] = (0, 215, 255)   # amber
    label_color_bgr: Tuple[int, int, int] = (255, 255, 255)  # white
    line_thickness:  int = 1
    font_scale:      float = 0.4


class DefenderGeometryObserver(TrackingObserver):
    """Per-frame defender<->ball-carrier geometry: draw + JSON."""

    def __init__(
        self,
        owner,
        cfg: DefenderGeometryConfig = DefenderGeometryConfig(),
    ):
        self.owner = owner
        self.cfg = cfg
        self._fps: int = 30

        # JSON accumulation.
        self._plays: List[dict] = []
        self._cur_play: Optional[dict] = None

        # closing-speed state (reset per play):
        #   smoothed field position per tid (incl. the ball carrier)
        self._smooth_pos: Dict[int, Tuple[float, float]] = {}
        #   previous smoothed carrier-defender gap: tid -> (dist_yd, frame_idx)
        self._prev_dist: Dict[int, Tuple[float, int]] = {}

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
        self._smooth_pos = {}
        self._prev_dist = {}

    def on_play_end(self, play: PlayContext) -> None:
        # Flush after every play so a partial / interrupted run still leaves a
        # valid, up-to-date defender_geometry.json on disk.
        if self.cfg.write_json:
            self._write_json()

    def on_frame_drawn(self, frame: FrameContext) -> None:
        positions = frame.field_positions
        bc_tid = frame.play.notes.get("ballcarrier_tid")
        if not positions or bc_tid is None or bc_tid not in positions:
            # No calibration / no carrier projected this frame — carry no
            # geometry forward (leave closing-speed state so the next valid
            # frame doesn't over-count, but drop stale pairs).
            return

        bc_lat, bc_lon, bc_cx, bc_cy = positions[bc_tid]
        id_to_side = frame.play.id_to_side

        # Opponents = the team opposite the ball carrier. The carrier is the
        # ball-handler on offense, so its opponents are normally the defenders
        # ("D"); but derive it from the carrier's own tag so a turnover or a
        # snap-frame mis-tag can't make us draw to teammates. When the carrier
        # side is unknown, default to defenders (the offense-carries-the-ball
        # assumption).
        bc_side = id_to_side.get(bc_tid)
        opp_side = "A" if bc_side == "D" else "D"

        # Smoothed carrier position feeds the (noise-sensitive) closing speed;
        # the reported distance/angle use the raw per-frame position.
        bc_lat_s, bc_lon_s = self._ema(bc_tid, bc_lat, bc_lon)

        records: List[dict] = []
        for tid, (lat, lon, cx, cy) in positions.items():
            if tid == bc_tid:
                continue
            if id_to_side.get(tid) != opp_side:
                continue

            dlat = lat - bc_lat
            dlon = lon - bc_lon
            dist = math.hypot(dlat, dlon)
            angle = math.degrees(math.atan2(dlat, dlon))
            if dist > 1e-6:
                u_lat, u_lon = dlat / dist, dlon / dist
            else:
                u_lat, u_lon = 0.0, 0.0

            lat_s, lon_s = self._ema(tid, lat, lon)
            dist_s = math.hypot(lat_s - bc_lat_s, lon_s - bc_lon_s)
            closing = self._closing_speed(tid, dist_s, frame.frame_idx)

            records.append({
                "tid": int(tid),
                "distance_yd": round(dist, 3),
                "angle_deg": round(angle, 2),
                "direction_unit": [round(u_lat, 4), round(u_lon, 4)],
                "closing_speed_yd_s": (
                    None if closing is None else round(closing, 3)
                ),
                # canvas coords kept for consumers that want to overlay later.
                "canvas_xy": ([int(cx), int(cy)]
                              if cx is not None and cy is not None else None),
            })

        if self.cfg.draw and frame.heatmap_frame is not None:
            self._draw(frame, bc_cx, bc_cy, records, positions)

        if self.cfg.write_json and self._cur_play is not None:
            self._cur_play["frames"].append({
                "frame_idx": int(frame.frame_idx),
                "ball_carrier_tid": int(bc_tid),
                "ball_carrier_field": {
                    "lat_yd": round(bc_lat, 3),
                    "lon_yd": round(bc_lon, 3),
                },
                "opponents": records,
            })

    def on_session_end(self, owner) -> None:
        if not self.cfg.write_json:
            return
        path = self._write_json()
        print(f"Defender geometry saved -> {path}")

    def _write_json(self) -> str:
        """Serialize accumulated per-play geometry to disk. Idempotent —
        called after every play (partial) and once more at session end."""
        path = str(RESULTS_DIR / RESULTS.defender_geometry_json)
        payload = {
            "fps": int(self._fps),
            "coordinate_system": {
                "lat_yd": "lateral yards on homography axis [0, ~53.33]",
                "lon_yd": "down-field yards; larger = farther from camera",
                "angle_deg": "degrees(atan2(dlat, dlon)) for carrier->opponent;"
                             " 0=down-field, +90=+lateral sideline, ±180=up-field",
                "closing_speed_yd_s": "positive = opponent closing on carrier",
                "opponents": "players on the team opposite the ball carrier"
                             " (normally the defenders)",
            },
            "plays": self._plays,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    # ---- helpers ----------------------------------------------------------

    def _ema(self, tid: int, lat: float, lon: float) -> Tuple[float, float]:
        """Exponential-moving-average of a player's field position, used to
        denoise the per-frame-recalibrated projection before differentiating."""
        prev = self._smooth_pos.get(tid)
        if prev is None:
            sm = (lat, lon)
        else:
            a = self.cfg.smooth_alpha
            sm = (a * lat + (1 - a) * prev[0], a * lon + (1 - a) * prev[1])
        self._smooth_pos[tid] = sm
        return sm

    def _closing_speed(
        self, tid: int, dist: float, frame_idx: int
    ) -> Optional[float]:
        """Rate the (smoothed) carrier-defender gap is shrinking, in yd/s.

        Positive = closing (distance decreasing). None when there is no usable
        previous sample, or when the result exceeds `max_closing_speed_yd_s`
        (residual calibration noise faster than any human could move).
        """
        prev = self._prev_dist.get(tid)
        self._prev_dist[tid] = (dist, frame_idx)
        if prev is None:
            return None
        prev_dist, prev_frame = prev
        d_frames = frame_idx - prev_frame
        if d_frames <= 0 or d_frames > self.cfg.max_speed_frame_gap:
            return None
        dt = d_frames / float(self._fps)
        if dt <= 0:
            return None
        speed = (prev_dist - dist) / dt
        if abs(speed) > self.cfg.max_closing_speed_yd_s:
            return None
        return speed

    def _draw(
        self,
        frame: FrameContext,
        bc_cx: Optional[int],
        bc_cy: Optional[int],
        records: List[dict],
        positions: Dict[int, Tuple[float, float, Optional[int], Optional[int]]],
    ) -> None:
        if bc_cx is None or bc_cy is None:
            return  # carrier off-canvas — nothing to anchor lines to.

        drawn = sorted(records, key=lambda r: r["distance_yd"])
        if self.cfg.draw_top_k > 0:
            drawn = drawn[: self.cfg.draw_top_k]

        canvas = frame.heatmap_frame
        for r in drawn:
            xy = r["canvas_xy"]
            if xy is None:
                continue
            dx, dy = xy
            cv2.line(canvas, (bc_cx, bc_cy), (dx, dy),
                     self.cfg.line_color_bgr, self.cfg.line_thickness,
                     lineType=cv2.LINE_AA)
            mx, my = (bc_cx + dx) // 2, (bc_cy + dy) // 2
            cv2.putText(canvas, f"{r['distance_yd']:.1f}y", (mx + 2, my - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, self.cfg.font_scale,
                        self.cfg.label_color_bgr, 1, lineType=cv2.LINE_AA)
