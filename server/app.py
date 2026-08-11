from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pathlib import Path
import json
import shutil
import re
import sys
import threading
import uuid

import warnings
warnings.filterwarnings("ignore")

from video_processor import process_from_app

# RATT_1 adapter (Step 2: geometry JSON -> convergence-angle analysis). Its
# module does `from convergence_angle_exact import ...` unqualified, so its
# own directory must be on sys.path before importing it.
sys.path.insert(0, str(Path(__file__).resolve().parent / "utils" / "RATT_1"))
from ocr_geometry_adapter import build_dataframe, to_csv, to_combined_csv, compute_windows, circular_mean

app = Flask(__name__)

CORS(
    app,
    resources={r"/*": {"origins": "*"}},
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

RESULTS_DIR = Path("results")
CACHE_DIR = RESULTS_DIR / "cache"
# Bump this when analysis/tracking output format changes so stale cache is ignored.
CACHE_VERSION = "v5_restore_original_tracking"

_analyze_jobs = {}


def _job_progress(job_id, percent, message):
    job = _analyze_jobs.get(job_id)
    if job is not None and job.get("status") == "running":
        job["percent"] = int(percent)
        job["message"] = message


def _analyze_result_payload(schema_filename, start_times_name, cache_hit, probs_players, probs_time, tracked_timeline_map, tracked_video_url, heatmap_video_url, message):
    return {
        "ok": True,
        "cache_hit": cache_hit,
        "filename": schema_filename,
        "start_times_name": start_times_name,
        "message": message,
        "probs_by_players": probs_players,
        "probs_by_time": probs_time,
        "tracked_video_url": tracked_video_url,
        "heatmap_video_url": heatmap_video_url,
        "tracked_timeline_map": tracked_timeline_map,
    }

GEOMETRY_JSON = "ocr_anchored_geometry_confident.json"

RESULT_FILES = [
    "move_policy_by_defenderCount_bin.json",
    "move_policy_by_frameCountSincePlayStart_bin.json",
    "move_vs_defenders_events.csv",
    "move_vs_timeSinceDownFrameCount.csv",
    "tracked_video.mp4",
    "heatmap_video.mp4",
    "tracked_timeline_map.json",
    # Step 2 (convergence) reads this back out of results/ after a cache hit,
    # so it must round-trip through cache like the other artifacts do.
    GEOMETRY_JSON,
]


def _cache_key(schema_filename):
    stem = Path(schema_filename).stem
    safe_stem = re.sub(r'[^a-zA-Z0-9_-]', '_', stem)
    return f"{CACHE_VERSION}_{safe_stem}"


def _get_cache(schema_filename):
    """Return the cache dir for this schema if ALL result files are present."""
    key = _cache_key(schema_filename)
    cache = CACHE_DIR / key
    if cache.is_dir() and all((cache / f).exists() for f in RESULT_FILES):
        return cache
    return None


def _save_cache(schema_filename):
    """Copy current results into a per-schema cache folder."""
    key = _cache_key(schema_filename)
    cache = CACHE_DIR / key
    cache.mkdir(parents=True, exist_ok=True)
    for f in RESULT_FILES:
        src = RESULTS_DIR / f
        if src.exists():
            shutil.copy2(src, cache / f)
    print(f"[Cache Saved] {cache}")


@app.post("/analyze")
def analyze():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No CSV uploaded"}), 400

    schema_file = request.files["file"]
    schema_filename = request.form.get("filename") or schema_file.filename

    # Save schema CSV → data/Annotations/actions/
    actions_dir = Path("data/Annotations/actions/NFL_Blitz")
    actions_dir.mkdir(parents=True, exist_ok=True)

    schema_path = actions_dir / schema_filename
    schema_file.save(schema_path)

    print(f"[Schema Saved] {schema_path}")
    start_times_file = request.files.get("start_times")
    start_times_name = None
    if start_times_file and start_times_file.filename:
        start_times_name = start_times_file.filename

        # Save start_times CSV → data/Annotations/starttime/
        starttime_dir = Path("data/Annotations/start_times/NFL_Blitz")
        starttime_dir.mkdir(parents=True, exist_ok=True)

        start_times_path = starttime_dir / start_times_name
        start_times_file.save(start_times_path)

        print(f"[StartTimes Saved] {start_times_path}")

    # --- Check cache ---
    cached = _get_cache(schema_filename)
    if cached:
        print(f"[Cache Hit] {cached}")
        with (cached / "move_policy_by_defenderCount_bin.json").open() as f:
            probs_players = json.load(f)
        with (cached / "move_policy_by_frameCountSincePlayStart_bin.json").open() as f:
            probs_time = json.load(f)
        with (cached / "tracked_timeline_map.json").open() as f:
            tracked_timeline_map = json.load(f)

        cache_key = _cache_key(schema_filename)
        return jsonify(_analyze_result_payload(
            schema_filename, start_times_name, True,
            probs_players, probs_time, tracked_timeline_map,
            f"/results/cache/{cache_key}/tracked_video.mp4",
            f"/results/cache/{cache_key}/heatmap_video.mp4",
            f"Loaded cached results for '{schema_filename}'",
        ))

    # --- No cache: run analysis in background so the UI can poll progress ---
    job_id = uuid.uuid4().hex
    _analyze_jobs[job_id] = {
        "status": "running",
        "percent": 0,
        "message": "Starting",
    }
    print(f"[Cache Miss] Running full analysis for '{schema_filename}' (job {job_id})")

    def _run():
        try:
            def progress(p, msg):
                _job_progress(job_id, p, msg)

            process_from_app(schema_filename, progress_cb=progress)

            path_players = RESULTS_DIR / "move_policy_by_defenderCount_bin.json"
            path_time = RESULTS_DIR / "move_policy_by_frameCountSincePlayStart_bin.json"
            if not path_players.exists() or not path_time.exists():
                raise RuntimeError("Analysis finished but result JSON files are missing")

            with path_players.open("r", encoding="utf-8") as f:
                probs_players = json.load(f)
            with path_time.open("r", encoding="utf-8") as f:
                probs_time = json.load(f)
            with (RESULTS_DIR / "tracked_timeline_map.json").open("r", encoding="utf-8") as f:
                tracked_timeline_map = json.load(f)

            _save_cache(schema_filename)
            _analyze_jobs[job_id] = {
                "status": "done",
                "percent": 100,
                "message": "Done",
                "result": _analyze_result_payload(
                    schema_filename, start_times_name, False,
                    probs_players, probs_time, tracked_timeline_map,
                    "/results/tracked_video.mp4",
                    "/results/heatmap_video.mp4",
                    f"Processed CSV '{schema_filename}'",
                ),
            }
        except Exception as e:
            print(f"[Analyze Failed] job {job_id}: {e}")
            _analyze_jobs[job_id] = {
                "status": "error",
                "percent": 0,
                "message": str(e),
                "error": str(e),
            }

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"ok": True, "job_id": job_id})


@app.get("/analyze/status/<job_id>")
def analyze_status(job_id):
    job = _analyze_jobs.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "Unknown job"}), 404
    return jsonify({"ok": True, **job})


def _approach_direction(angle_deg):
    """Bucket a mean convergence angle into a human-readable label.

    0deg = defender moving straight at the ball carrier, 180deg = straight
    away; the ranges below are symmetric +/-45deg around those poles.
    """
    if angle_deg is None:
        return None
    a = angle_deg % 360
    if a <= 45 or a >= 315:
        return "Converging"
    if 135 <= a <= 225:
        return "Diverging"
    return "Lateral"


@app.post("/convergence")
def convergence():
    """Step 2 (RUN.md): geometry JSON from the last Analyze -> convergence angles.

    Reads whatever ocr_anchored_geometry_confident.json currently sits in
    results/ (populated by /analyze, either freshly or restored from cache),
    and mirrors ocr_geometry_adapter.run()'s per-play/game-average angle calc
    plus writes the same two CSVs the CLI's step 2b/2c options produce.
    """
    geometry_path = RESULTS_DIR / GEOMETRY_JSON
    if not geometry_path.exists():
        return jsonify({
            "ok": False,
            "error": "No tracked geometry found — run Analyze first.",
        }), 400

    df = build_dataframe(geometry_path)
    if df.empty:
        return jsonify({
            "ok": False,
            "error": "Geometry JSON has no usable rows (missing reference/ball-carrier/lateral coords).",
        }), 400

    per_play = []
    all_angles = []
    for play_id, play_df in df.groupby("play_id"):
        play_angles = []
        for _, def_df in play_df.groupby("defender_id"):
            play_angles.extend(compute_windows(def_df))

        mean_angle = circular_mean(play_angles) if play_angles else None
        all_angles.extend(play_angles)

        per_play.append({
            "play_id": play_id,
            "mean_angle_deg": round(mean_angle, 2) if mean_angle is not None else None,
            "approach_direction": _approach_direction(mean_angle),
            "sample_windows": len(play_angles),
        })

    game_mean = circular_mean(all_angles) if all_angles else None

    to_csv(geometry_path, RESULTS_DIR / "ratt_input_with_metrics.csv", include_metrics=True)
    to_combined_csv(geometry_path, RESULTS_DIR / "convergence_metrics_combined.csv")

    return jsonify({
        "ok": True,
        "per_play": per_play,
        "game_average_angle_deg": round(game_mean, 2) if game_mean is not None else None,
        "game_approach_direction": _approach_direction(game_mean),
        "sample_windows": len(all_angles),
        "ratt_csv_url": "/results/ratt_input_with_metrics.csv",
        "combined_csv_url": "/results/convergence_metrics_combined.csv",
    })


@app.route("/results/<path:filename>")
def serve_result(filename):
    return send_from_directory("results", filename)


if __name__ == '__main__':
    app.run()
