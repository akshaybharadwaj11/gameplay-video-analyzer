"""
Adapter: OCR-anchored geometry JSON -> RATT_1 convergence-angle analysis.

The OCR-yardline stack (`server/utils/ocr_anchor.py` +
`server/utils/observers/ocr_anchored_geometry.py`) already produces, per frame
and per player, a metric field-aligned position in yards:

    field_yard  -- absolute downfield yard (pan-cancelled; continuous across
                   anchor switches because the anchor's identity is OCR-read)
    lat_yd      -- across-field yards from the homography

That is exactly the "absolute field coordinates" `convergence_angle_exact.py`
consumes. So integration is a pure DATA adapter -- neither the RATT_1 scripts
nor the OCR observer are modified. We reshape the observer's JSON into RATT_1's
row schema and reuse RATT_1's own `compute_windows` / `circular_mean` verbatim.

Column mapping (per opponent, per frame):
    play_id      <- play_index
    frame_index  <- frame_idx
    defender_id  <- opponent tid
    defender_x   <- opponent.field_yard        ball_x <- ball_carrier.field_yard
    defender_y   <- opponent.lat_yd            ball_y <- ball_carrier.lat_yd

We map the downfield axis to `field_yard` (absolute) rather than `perp_yd`
(relative to the current anchor): `perp_yd` re-zeros whenever the anchor line
changes, which would inject a spurious jump inside a 15-frame window; the
absolute `field_yard` stays continuous.

Caveats:
  * A frame is skipped when it has no `reference` or no `ball_carrier`, and a
    row is dropped when either the BC or the opponent has a null `lat_yd`
    (homography unavailable). RATT_1 needs frame `i + WINDOW_SIZE` to exist
    EXACTLY, so such gaps silently reduce the number of valid windows -- they
    do not error.
  * RATT_1's `WINDOW_SIZE = 15` means "0.25 s at 60 fps". The source video here
    runs at ~59 fps, so the window is genuinely ~0.25 s; on a 30 fps source the
    same 15 frames would span ~0.5 s. The frame math is unaffected; only the
    wall-clock meaning of the window shifts.

Usage:
    python ocr_geometry_adapter.py                      # default nearest_bc JSON
    python ocr_geometry_adapter.py --anchor confident
    python ocr_geometry_adapter.py --json /path/to.json --csv out.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd

# RATT_1 algorithm, reused verbatim (module import is side-effect free; its
# main() is guarded by __main__).
from convergence_angle_exact import circular_mean, compute_windows

_HERE = Path(__file__).resolve().parent
# server/results lives at <repo>/server/results; this file is at <repo>/RATT_1.
_DEFAULT_RESULTS_DIR = _HERE.parent / "server" / "results"

RATT_COLUMNS = [
    "play_id", "frame_index", "defender_id",
    "defender_x", "defender_y", "ball_x", "ball_y",
]

# Extra per-frame geometry metrics appended when include_metrics=True. These are
# a superset of the RATT schema, so RATT_1 (which matches columns by name) still
# consumes the CSV unchanged.
#   distance_to_bc_yd    -- opponent's distance to the ball carrier (yards)
#   bearing_deg          -- positional direction BC->opponent (0=downfield)
#   convergence_angle_deg-- approach angle: opponent movement vs beeline to BC
#                           (0=straight at BC, 180=away); null unless the
#                           opponent moved this frame
METRIC_COLUMNS = ["distance_to_bc_yd", "bearing_deg", "convergence_angle_deg"]


def default_json_path(anchor_mode: str = "nearest_bc") -> Path:
    """Path to the observer's JSON for the given anchor mode.

    Honors the same GVA_RESULTS_DIR override the server config uses, so this
    resolves correctly regardless of where results were written.
    """
    results_dir = Path(os.environ.get("GVA_RESULTS_DIR", _DEFAULT_RESULTS_DIR))
    return results_dir / f"ocr_anchored_geometry_{anchor_mode}.json"


def build_dataframe(json_path: os.PathLike | str,
                    include_metrics: bool = False) -> pd.DataFrame:
    """Reshape an `ocr_anchored_geometry_*.json` into RATT_1's row schema.

    One row per (frame, opponent). Frames without a reference/ball carrier and
    rows with a null lateral coordinate (BC or opponent) are omitted. With
    include_metrics=True the per-frame distance/bearing/convergence-angle
    columns (METRIC_COLUMNS) are appended alongside the positions.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    columns = RATT_COLUMNS + (METRIC_COLUMNS if include_metrics else [])
    rows = []
    for play in payload.get("plays", []):
        play_id = play.get("play_index")
        for fr in play.get("frames", []):
            ref = fr.get("reference")
            bc = fr.get("ball_carrier")
            if ref is None or bc is None:
                continue
            ball_x = bc.get("field_yard")
            ball_y = bc.get("lat_yd")
            if ball_x is None or ball_y is None:
                continue
            frame_index = fr.get("frame_idx")
            for opp in fr.get("opponents", []):
                dx = opp.get("field_yard")
                dy = opp.get("lat_yd")
                if dx is None or dy is None:
                    continue
                row = [play_id, frame_index, opp.get("tid"),
                       dx, dy, ball_x, ball_y]
                if include_metrics:
                    row += [opp.get("distance_to_bc_yd"),
                            opp.get("bearing_deg"),
                            opp.get("approach_angle_deg")]
                rows.append(tuple(row))

    return pd.DataFrame(rows, columns=columns)


def to_csv(json_path: os.PathLike | str, out_path: os.PathLike | str,
           include_metrics: bool = False) -> pd.DataFrame:
    """Write the RATT_1-schema CSV (optionally with metric columns); returns df."""
    df = build_dataframe(json_path, include_metrics=include_metrics)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows ({len(df.columns)} cols) -> {out_path}")
    return df


COMBINED_COLUMNS = [
    "play_id", "frame_index", "defender_id", "defender_x", "defender_y",
    "ball_x", "ball_y", "second", "t_start_s", "t_end_s", "opponent_tid",
    "n_frames_moved", "mean_convergence_angle_deg", "mean_distance_to_bc_yd",
]


def build_combined(json_path: os.PathLike | str) -> pd.DataFrame:
    """Per-frame defender rows joined with per-second convergence aggregates.

    One row per (frame, opponent). The 7 RATT position columns are carried
    per-frame; `second` is the play-relative 1-second bin (t=0 at each play's
    first tracked frame). The aggregate columns (n_frames_moved,
    mean_convergence_angle_deg [circular mean], mean_distance_to_bc_yd) are
    computed per (play_id, defender_id, second) over that bin's MOVED frames
    and joined onto every frame in the bin. Bins with no moved frames get
    n_frames_moved=0 and null means.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    fps = float(payload.get("fps", 59)) or 59.0

    rows = []
    for play in payload.get("plays", []):
        pid = play.get("play_index")
        frames = play.get("frames", [])
        if not frames:
            continue
        f0 = frames[0].get("frame_idx")
        for fr in frames:
            ref, bc = fr.get("reference"), fr.get("ball_carrier")
            if ref is None or bc is None:
                continue
            bx, by = bc.get("field_yard"), bc.get("lat_yd")
            if bx is None or by is None:
                continue
            fi = fr.get("frame_idx")
            sec = int((fi - f0) / fps)
            for opp in fr.get("opponents", []):
                dx, dy = opp.get("field_yard"), opp.get("lat_yd")
                if dx is None or dy is None:
                    continue
                rows.append({
                    "play_id": pid, "frame_index": fi, "defender_id": opp.get("tid"),
                    "defender_x": dx, "defender_y": dy, "ball_x": bx, "ball_y": by,
                    "second": sec,
                    "_ang": opp.get("approach_angle_deg"),
                    "_dist": opp.get("distance_to_bc_yd"),
                    "_moved": bool(opp.get("moved")),
                })

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COMBINED_COLUMNS)

    key = ["play_id", "defender_id", "second"]
    moved = df[df["_moved"] & df["_ang"].notna() & df["_dist"].notna()]
    agg = (moved.groupby(key)
                .agg(n_frames_moved=("_ang", "size"),
                     mean_distance_to_bc_yd=("_dist", "mean"))
                .reset_index())
    ang = (moved.groupby(key)["_ang"]
                .apply(lambda s: circular_mean(list(s)))
                .reset_index(name="mean_convergence_angle_deg"))
    agg = agg.merge(ang, on=key, how="left")

    out = df.merge(agg, on=key, how="left")
    out["opponent_tid"] = out["defender_id"]
    out["t_start_s"] = out["second"]
    out["t_end_s"] = out["second"] + 1
    out["n_frames_moved"] = out["n_frames_moved"].fillna(0).astype(int)
    out["mean_convergence_angle_deg"] = out["mean_convergence_angle_deg"].round(2)
    out["mean_distance_to_bc_yd"] = out["mean_distance_to_bc_yd"].round(2)
    return out[COMBINED_COLUMNS]


def to_combined_csv(json_path: os.PathLike | str,
                    out_path: os.PathLike | str) -> pd.DataFrame:
    """Write the combined per-frame + per-second-aggregate CSV; returns df."""
    df = build_combined(json_path)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows ({len(df.columns)} cols) -> {out_path}")
    return df


def run(json_path: Optional[os.PathLike | str] = None,
        anchor_mode: str = "confident") -> None:
    """Build the frame from the OCR JSON and drive RATT_1's analysis verbatim.

    Mirrors `convergence_angle_exact.main()`'s reporting, but sourced from the
    OCR-anchored geometry instead of a hand-authored CSV.
    """
    path = Path(json_path) if json_path is not None else default_json_path(anchor_mode)
    if not path.exists():
        print(f"Error: geometry JSON not found: {path}")
        return

    df = build_dataframe(path)
    if df.empty:
        print(f"No usable rows in {path} (need reference + ball_carrier + lat_yd).")
        return

    all_angles = []
    print(f"Source: {path}")
    print(f"{'Play ID':<12} {'Mean Conv. Angle (deg)':>23} {'Sample Count':>14}")
    print("-" * 51)

    for play_id, play_df in df.groupby("play_id"):
        play_angles = []
        for _, def_df in play_df.groupby("defender_id"):
            play_angles.extend(compute_windows(def_df))

        if not play_angles:
            print(f"{str(play_id):<12} {'no valid windows':>23} {'0':>14}")
            continue

        play_mean = circular_mean(play_angles)
        all_angles.extend(play_angles)
        print(f"{str(play_id):<12} {play_mean:>23.2f} {len(play_angles):>14}")

    print("-" * 51)
    if all_angles:
        game_mean = circular_mean(all_angles)
        print(f"{'GAME AVERAGE':<12} {game_mean:>23.2f} {len(all_angles):>14}")
    else:
        print("No valid windows found across any play.")


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--json", default=None,
                   help="Path to ocr_anchored_geometry_*.json (overrides --anchor).")
    p.add_argument("--anchor", default="confident",
                   choices=["nearest_bc", "confident"],
                   help="Which observer JSON to use when --json is not given.")
    p.add_argument("--csv", default=None,
                   help="If set, write the RATT_1-schema CSV here and exit.")
    p.add_argument("--with-metrics", action="store_true",
                   help="Append distance/bearing/convergence-angle columns to the CSV.")
    p.add_argument("--combined-csv", default=None,
                   help="Write the per-frame + per-second-aggregate CSV here and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    json_path = Path(args.json) if args.json else default_json_path(args.anchor)
    if args.combined_csv:
        to_combined_csv(json_path, args.combined_csv)
        return
    if args.csv:
        to_csv(json_path, args.csv, include_metrics=args.with_metrics)
        return
    run(json_path)


if __name__ == "__main__":
    main()
