"""
Ball-carrier detection observer.

Scores every currently-tracked player box each frame with the learned carrier
combiner (ring_score + ball_score + side-tag + defender_proximity + optional
jersey_score -- see scripts/train_carrier_combiner.py), then stabilises which
track holds the "ball carrier" tag over time before publishing it on
`play.notes["ballcarrier_tid"]` for downstream observers.

This replaces two things at once from the previous version(s):
  * Per-frame candidate scoring used to be either raw
    `best_ballCarrier_detection.pt` confidence, or that model's boxes
    IoU-matched onto tracks. Both are now replaced by the combiner directly
    scoring every already-tracked box: on the golden benchmark the combiner
    scores 66.7% vs. 55.6% for raw detector confidence, and scoring tracks
    directly means the tid is known immediately -- no separate detector pass,
    no IoU-match step.
  * Track-to-track stability across frames (which of this frame's candidates
    should actually take over the tag) is unrelated to that per-frame scoring
    choice, so the stability bundle below is kept as-is and just consumes
    combiner scores instead of IoU-match scores.

Stability bundle (config: BallCarrierConfig):
  * offense_only        — only bind to Attacker-tagged tracks (`id_to_side == "A"`),
                          so blockers/defenders can't be mistaken for the carrier.
                          Falls back to all tracks when no side info is available yet.
  * stickiness          — if the current carrier is still a valid candidate this
                          frame, keep it.
  * hysteresis          — a *different* track must win `switch_after_frames`
                          consecutive frames before it takes over, so a single
                          noisy high-scoring frame can't flip the tag.
  * continuity          — among challengers, prefer the track nearest the last
                          carrier position (tie-break toward spatial continuity).
  * play-boundary reset — re-acquire the carrier each play (reset_on_play_start)
                          instead of carrying a stale tid into the next play.

tag_onehot (pass/tackle/juke/...) is always zero at runtime: those features
are computed at training time from the ground-truth annotation CSV (this
frame *is* a JUKE event), which doesn't exist for live video. ring_score
dominates the model by a wide margin (see day4_learned_combiner.md), so
this doesn't remove most of the signal.
"""

from __future__ import annotations

import json
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import BALLCARRIER, BallCarrierConfig
from utils.carrier_scoring import (
    ball_score, defender_proximity, feet_ring_score, jersey_score, score_row,
)
from utils.tracking_observer import FrameContext, PlayContext, TrackingObserver

_ZERO_TAGS = {"tag_pass_throw": 0, "tag_pass_catch": 0, "tag_tackle": 0, "tag_move": 0}


class BallCarrierObserver(TrackingObserver):
    """Per-frame ball-carrier tid resolver with temporal stabilisation."""

    def __init__(self, owner, cfg: BallCarrierConfig = BALLCARRIER):
        self.owner = owner
        self.cfg = cfg
        self._last_known_tid: Optional[int] = None
        self._last_center: Optional[Tuple[float, float]] = None
        self._challenger_tid: Optional[int] = None
        self._challenger_count: int = 0
        with open(cfg.combiner_path) as f:
            self.model = json.load(f)
        self.use_jersey = "jersey_score" in self.model["features"]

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
        scored = self._score_candidates(frame)   # {tid: (combiner_score, center)}
        if scored:
            self._resolve(scored)
        frame.play.notes["ballcarrier_tid"] = self._last_known_tid

    # ---- per-frame candidate scoring --------------------------------------

    def _score_candidates(self, frame: FrameContext) -> Dict[int, Tuple[float, Tuple[float, float]]]:
        """Every eligible tracked box this frame, scored by the learned
        combiner. Returns {tid: (score, center)}, restricted to
        `min_score`-and-above and to offense-tagged tracks when offense_only
        (see `_candidate_tids`). Empty when nothing usable this frame."""
        if frame.results is None or frame.results[0].boxes.id is None:
            return {}

        trk_boxes = frame.results[0].boxes.xyxy.cpu().numpy()
        trk_ids = frame.results[0].boxes.id.cpu().numpy().astype(int)
        if len(trk_boxes) == 0:
            return {}

        candidates = self._candidate_tids(frame, trk_ids)
        id_to_side = frame.play.id_to_side
        frame_h, frame_w = frame.frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame.frame_bgr, cv2.COLOR_BGR2HSV)
        defender_boxes = [tb for tb, tid in zip(trk_boxes, trk_ids) if id_to_side.get(tid) == "D"]

        scored: Dict[int, Tuple[float, Tuple[float, float]]] = {}
        for tb, tid in zip(trk_boxes, trk_ids):
            if int(tid) not in candidates:
                continue
            side = id_to_side.get(tid)
            own_defender_boxes = [db for db in defender_boxes if db is not tb]
            row = {
                "ring_score": feet_ring_score(hsv, tb, frame_w, frame_h),
                "ball_score": ball_score(hsv, tb, frame_w, frame_h),
                "is_attacker": int(side == "A"),
                "is_defender": int(side == "D"),
                "defender_proximity": defender_proximity(tb, own_defender_boxes),
                **_ZERO_TAGS,
            }
            if self.use_jersey:
                jersey, _ = jersey_score(frame.frame_bgr, tb, frame_w, frame_h,
                                          min_conf=self.cfg.min_jersey_conf)
                row["jersey_score"] = jersey
            score = score_row(self.model, row)
            if score < self.cfg.min_score:
                continue
            center = ((tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0)
            scored[int(tid)] = (float(score), center)
        return scored

    def _candidate_tids(self, frame: FrameContext, trk_ids) -> set:
        """Offense-only track ids when we have side tags, else all tracked ids."""
        all_ids = {int(t) for t in trk_ids}
        if not self.cfg.offense_only:
            return all_ids
        id_to_side = getattr(frame.play, "id_to_side", None) or {}
        offense = {int(t) for t, s in id_to_side.items() if s == "A" and int(t) in all_ids}
        return offense if offense else all_ids   # fall back before tagging exists

    # ---- stabilisation ----------------------------------------------------

    def _resolve(self, scored: Dict[int, Tuple[float, Tuple[float, float]]]) -> None:
        # Stickiness: current carrier still a valid candidate -> reaffirm, clear challenger.
        if self._last_known_tid is not None and self._last_known_tid in scored:
            self._last_center = scored[self._last_known_tid][1]
            self._challenger_tid = None
            self._challenger_count = 0
            return

        # Otherwise pick the best challenger: highest combiner score, tie-broken
        # by proximity to the last known carrier position (spatial continuity).
        challenger = min(
            scored.items(),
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
            self._last_center = scored[challenger][1]
            self._challenger_tid = None
            self._challenger_count = 0

    def _jump(self, center: Tuple[float, float]) -> float:
        """Pixel distance from the last carrier position (0 when unknown)."""
        if self._last_center is None:
            return 0.0
        return float(np.hypot(center[0] - self._last_center[0],
                              center[1] - self._last_center[1]))
