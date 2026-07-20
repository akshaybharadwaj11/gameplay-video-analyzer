"""
Plug-in tracking observers.

Each observer is a self-contained TrackingObserver that can be added to a
`Tracking` instance via `register_observer()` or, for heatmap drawers,
`replace_heatmap_drawer()`.

Public surface:
    BallCarrierObserver         — per-frame ball-carrier tid resolver
    BirdsEyeHeatmapObserver     — bird's-eye field heatmap drawer
    BirdsEyeConfig              — canvas/style knobs for the bird's-eye drawer
    PerspectiveConfig           — calibration cadence policy
    DefenderGeometryObserver    — defender<->ball-carrier distance/angle/direction
    DefenderGeometryConfig      — toggles/style for the geometry observer
"""

from .ball_carrier import BallCarrierObserver
from .birds_eye_heatmap import (
    BirdsEyeConfig,
    BirdsEyeHeatmapObserver,
    PerspectiveConfig,
)
from .defender_geometry import (
    DefenderGeometryConfig,
    DefenderGeometryObserver,
)
from .yardline_geometry import (
    YardlineGeometryConfig,
    YardlineRelativeGeometryObserver,
)
from .ocr_anchored_geometry import (
    OcrAnchoredGeometryConfig,
    OcrAnchoredGeometryObserver,
)

__all__ = [
    "BallCarrierObserver",
    "BirdsEyeHeatmapObserver",
    "BirdsEyeConfig",
    "PerspectiveConfig",
    "DefenderGeometryObserver",
    "DefenderGeometryConfig",
    "YardlineRelativeGeometryObserver",
    "YardlineGeometryConfig",
    "OcrAnchoredGeometryObserver",
    "OcrAnchoredGeometryConfig",
]
