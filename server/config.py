"""Central configuration for the CV pipeline.

Single source for paths and tuning knobs, exposed two ways:
  * Legacy module globals — GAME, VIDEOS_DIR, MOVE_ANNOT_FOLDER,
    START_TIMES_ANNOT_FOLDER (consumed via `from config import *`).
  * Frozen dataclasses with singletons — TRACKER, HUDDLE, RESULTS, BALLCARRIER.

Paths accept environment overrides: GVA_MODELS_DIR, GVA_RESULTS_DIR,
GVA_DATA_DIR, GVA_OUTPUTS_DIR.

NOTE: This file was reconstructed from the pipeline's actual import/usage sites.
The structure, paths, model filenames and result filenames are recovered
exactly. The numeric tuning knobs marked "(tuning)" below are reasonable
defaults — the originals were lost with an uncommitted revision; verify them
against your intended values if you need to reproduce prior results exactly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# --------------------------------------------------------------------------
# Paths (with env overrides)
# --------------------------------------------------------------------------
SERVER_ROOT: Path = Path(__file__).resolve().parent


def _path(env_var: str, default: Path) -> Path:
    """Return an env-overridable absolute path."""
    return Path(os.environ.get(env_var, default))


MODELS_DIR:  Path = _path("GVA_MODELS_DIR",  SERVER_ROOT / "models")
RESULTS_DIR: Path = _path("GVA_RESULTS_DIR", SERVER_ROOT / "results")
DATA_DIR:    Path = _path("GVA_DATA_DIR",    SERVER_ROOT / "data")
OUTPUTS_DIR: Path = _path("GVA_OUTPUTS_DIR", SERVER_ROOT / "outputs")

# --------------------------------------------------------------------------
# Legacy globals (scoped to the game); kept as strings for the CSV/download layer
# --------------------------------------------------------------------------
GAME = "NFL_Blitz"
VIDEOS_DIR = f"./data/videos/{GAME}"
START_TIMES_ANNOT_FOLDER = f"./data/Annotations/start_times/{GAME}"
MOVE_ANNOT_FOLDER = f"./data/Annotations/actions/{GAME}"


# --------------------------------------------------------------------------
# Tracker (YOLO + ByteTrack) — consumed by utils/tracking.py
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackerConfig:
    yolo_weights:   str = str(MODELS_DIR / "yolo11m.pt")
    bytetrack_yaml: str = str(MODELS_DIR / "my_bytetrack.yaml")
    classes:        Tuple[int, ...] = (0,)      # COCO class 0 = person
    conf_threshold: float = 0.25                # (tuning)
    iou_threshold:  float = 0.5                 # (tuning)
    img_size:       int   = 1280                # (tuning) wide field, small players


# --------------------------------------------------------------------------
# Huddle / side-tagging + ball-carrier model weights — utils/tracking.py
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class HuddleConfig:
    huddle_weights:      str = str(MODELS_DIR / "best_huddle_detection.pt")
    ballcarrier_weights: str = str(MODELS_DIR / "best_ballCarrier_detection.pt")
    pre_snap_window_s:   float = 1.0            # (tuning) seek this far before snap
    tag_iou_threshold:   float = 0.5            # (tuning) A/D tag IoU match


# --------------------------------------------------------------------------
# Ball-carrier observer — utils/observers/ball_carrier.py
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BallCarrierConfig:
    # Learned combiner (ring/ball/side-tag/defender-proximity/jersey) that
    # scores every tracked player box each frame -- see
    # scripts/train_carrier_combiner.py. Golden-set precision 66.7% vs. 55.6%
    # for the old approach (best_ballCarrier_detection.pt's own top-confidence
    # box, no re-ranking) -- replaces per-frame scoring, but keeps the
    # detection-stability bundle below (that's an orthogonal, still-valuable
    # improvement: temporal consistency of *which track* holds the tag, not
    # which signal scores a track highest in a single frame).
    combiner_path:   str = str(MODELS_DIR / "carrier_combiner_v6.json")
    min_score:       float = 0.5   # (tuning) min combiner probability to consider a track this frame
    min_jersey_conf: float = 0.75  # (tuning) OCR confidence gate for the optional jersey_score feature

    # --- detection-stability bundle ---------------------------------------
    offense_only:        bool  = True   # only bind to Attacker-tagged tracks
    switch_after_frames: int   = 5      # a challenger must win this many frames to take over
    continuity_max_jump_px: float = 250.0  # prefer the track nearest the last carrier
    reset_on_play_start: bool  = True   # re-acquire per play instead of carrying tid across plays


# --------------------------------------------------------------------------
# Output artifact filenames (written into RESULTS_DIR)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ResultsConfig:
    tracked_video:      str = "tracked_video.mp4"
    tracked_video_raw:  str = "tracked_video_raw.mp4"
    heatmap_video:      str = "heatmap_video.mp4"
    heatmap_video_raw:  str = "heatmap_video_raw.mp4"
    timeline_map_json:  str = "tracked_timeline_map.json"
    ocr_anchored_geometry_json: str = "ocr_anchored_geometry.json"
    yardline_geometry_json:     str = "yardline_geometry.json"
    defender_geometry_json:     str = "defender_geometry.json"


# --------------------------------------------------------------------------
# Singletons
# --------------------------------------------------------------------------
TRACKER = TrackerConfig()
HUDDLE = HuddleConfig()
BALLCARRIER = BallCarrierConfig()
RESULTS = ResultsConfig()

__all__ = [
    "GAME", "VIDEOS_DIR", "START_TIMES_ANNOT_FOLDER", "MOVE_ANNOT_FOLDER",
    "SERVER_ROOT", "MODELS_DIR", "RESULTS_DIR", "DATA_DIR", "OUTPUTS_DIR",
    "TrackerConfig", "HuddleConfig", "BallCarrierConfig", "ResultsConfig",
    "TRACKER", "HUDDLE", "BALLCARRIER", "RESULTS",
]
