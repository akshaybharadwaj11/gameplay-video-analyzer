"""
Ball-carrier detection observer.

Runs the fine-tuned `best_ballCarrier_detection.pt` model every frame and binds
its detections to a tracker ID, then stabilises that binding over time before
publishing the ball-carrier tid on `play.notes["ballcarrier_tid"]` for downstream
observers.

Stability bundle (config: BallCarrierConfig):
  * offense_only        — only bind to Attacker-tagged tracks (`id_to_side == "A"`),
                          so blockers/defenders can't be mistaken for the carrier.
                          Falls back to all tracks when no side info is available yet.
  * stickiness          — if the current carrier is still detected this frame, keep it.
  * hysteresis          — a *different* track must win `switch_after_frames`
                          consecutive frames before it takes over, so a single noisy
                          high-confidence detection can't flip the tag.
  * continuity          — among challengers, prefer the track nearest the last
                          carrier position (tie-break toward spatial continuity).
  * play-boundary reset — re-acquire the carrier each play (reset_on_play_start)
                          instead of carrying a stale tid into the next play.

Cost: one extra YOLO forward pass per frame.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from config import BALLCARRIER, BallCarrierConfig
from utils.geometry import iou
from utils.tracking_observer import FrameContext, PlayContext, TrackingObserver


class BallCarrierObserver(TrackingObserver):
    """Per-frame ball-carrier tid resolver with temporal stabilisation."""

    def __init__(self, owner, cfg: BallCarrierConfig = BALLCARRIER):
        self.owner = owner
        self.cfg = cfg
        self._last_known_tid: Optional[int] = None
        self._last_center: Optional[Tuple[float, float]] = None
        self._challenger_tid: Optional[int] = None
        self._challenger_count: int = 0

    # ---- lifecycle --------------------------------------------------------

    def on_play_start(self, play: PlayContext) -> None:
        if self.cfg.reset_on_play_start:
            # Re-acquire fresh: don't let the previous play's carrier bleed in.
            self._last_known_tid = None
            self._last_center = None
        self._challenger_tid = None
        self._challenger_count = 0
        play.notes["ballcarrier_tid"] = self._last_known_tid

    # ---- per-frame --------------------------------------------------------

    def on_tracking_results(self, frame: FrameContext) -> None:
        matched = self._match_detections(frame)   # {tid: (score, center)}
        if matched:
            self._resolve(matched)
        frame.play.notes["ballcarrier_tid"] = self._last_known_tid

    # ---- detection -> track binding --------------------------------------

    def _match_detections(self, frame: FrameContext) -> Dict[int, Tuple[float, Tuple[float, float]]]:
        """Every candidate track this frame that a detection binds to, scored by IoU.

        Returns {tid: (best_iou, center)}. Empty when nothing usable this frame.
        """
        if frame.results is None or frame.results[0].boxes.id is None:
            return {}

        bc_res = self.owner.ballCarrier_detection_model(frame.frame_bgr, verbose=False)[0]
        if bc_res.boxes is None or len(bc_res.boxes) == 0:
            return {}
        confs = bc_res.boxes.conf.cpu().numpy()
        keep = np.where(confs >= self.cfg.conf_threshold)[0]
        if keep.size == 0:
            return {}
        det_boxes = bc_res.boxes.xyxy.cpu().numpy()[keep]

        trk_boxes = frame.results[0].boxes.xyxy.cpu().numpy()
        trk_ids = frame.results[0].boxes.id.cpu().numpy().astype(int)
        candidates = self._candidate_tids(frame, trk_ids)

        matched: Dict[int, Tuple[float, Tuple[float, float]]] = {}
        for db in det_boxes:
            for tb, tid in zip(trk_boxes, trk_ids):
                if int(tid) not in candidates:
                    continue
                v = iou(db, tb)
                if v < self.cfg.iou_match_threshold:
                    continue
                center = ((tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0)
                prev = matched.get(int(tid))
                if prev is None or v > prev[0]:
                    matched[int(tid)] = (float(v), center)
        return matched

    def _candidate_tids(self, frame: FrameContext, trk_ids) -> set:
        """Offense-only track ids when we have side tags, else all tracked ids."""
        all_ids = {int(t) for t in trk_ids}
        if not self.cfg.offense_only:
            return all_ids
        id_to_side = getattr(frame.play, "id_to_side", None) or {}
        offense = {int(t) for t, s in id_to_side.items() if s == "A" and int(t) in all_ids}
        return offense if offense else all_ids   # fall back before tagging exists

    # ---- stabilisation ----------------------------------------------------

    def _resolve(self, matched: Dict[int, Tuple[float, Tuple[float, float]]]) -> None:
        # Stickiness: current carrier still detected -> reaffirm, clear challenger.
        if self._last_known_tid is not None and self._last_known_tid in matched:
            self._last_center = matched[self._last_known_tid][1]
            self._challenger_tid = None
            self._challenger_count = 0
            return

        # Otherwise pick the best challenger: highest IoU, tie-broken by proximity
        # to the last known carrier position (spatial continuity).
        challenger = min(
            matched.items(),
            key=lambda kv: (-kv[1][0], self._jump(kv[1][1])),
        )[0]

        if challenger == self._challenger_tid:
            self._challenger_count += 1
        else:
            self._challenger_tid = challenger
            self._challenger_count = 1

        # Take over immediately if there is no current carrier; otherwise the
        # challenger must persist switch_after_frames consecutive frames.
        if self._last_known_tid is None or self._challenger_count >= self.cfg.switch_after_frames:
            self._last_known_tid = challenger
            self._last_center = matched[challenger][1]
            self._challenger_tid = None
            self._challenger_count = 0

    def _jump(self, center: Tuple[float, float]) -> float:
        """Pixel distance from the last carrier position (0 when unknown)."""
        if self._last_center is None:
            return 0.0
        return float(np.hypot(center[0] - self._last_center[0],
                              center[1] - self._last_center[1]))
