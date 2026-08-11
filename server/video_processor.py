import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import cv2
import json
import shutil
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from config import *
from utils.frames_process import FrameHandler
from utils.tracking import Tracking
from utils.tracking_refiner.refined_tracking import RefinedTracking
from utils.probability_creation import SaveEventDataAndProbabilities
from utils.geometry import iou  # re-exported for callers that imported it from here

from utils.tracking_refiner import RefinedTracking
from utils.observers import (
    BallCarrierObserver, BirdsEyeHeatmapObserver,
    BirdsEyeConfig, PerspectiveConfig,
    YardlineRelativeGeometryObserver,
    OcrAnchoredGeometryObserver, OcrAnchoredGeometryConfig,
)


def process_from_app(csv_name, max_plays=None, progress_cb=None):

    def print_line_to_fill_terminal(character='-'):
        """
        Prints a single character repeatedly to fill the entire width of the terminal.

        Args:
            character (str): The character to be printed. Defaults to '-'.
        """
        try:
            # Get the terminal width
            terminal_width = shutil.get_terminal_size().columns
            
            # Print the character repeated to fill the width
            print(character * terminal_width)
        except OSError:
            # Handle cases where terminal size cannot be determined (e.g., non-interactive environments)
            print("Warning: Could not determine terminal size. Printing a default line.")
            print(character * 80) # Print a default length line
        return
    
    print(csv_name)

    # ----------------  data loader  -------------------------
    if progress_cb:
        progress_cb(5, "Loading annotations / video")
    yolo_model_path = './models/yolo11m.pt'
    move_annot_filepath = f'{MOVE_ANNOT_FOLDER}/{csv_name}'
    huddle_annot_filepath = f'{START_TIMES_ANNOT_FOLDER}/start times {csv_name}'
    frame_handler = FrameHandler(move_annot_filepath, huddle_annot_filepath, VIDEOS_DIR, yolo_model_path)
    if not getattr(frame_handler, "video_exists_on_yt", False):
        raise RuntimeError(f"Failed to download source video: {getattr(frame_handler, 'video_url', 'unknown')}")
    if not hasattr(frame_handler, "huddle_to_moves_map"):
        raise RuntimeError("Frame handler initialization failed before huddle mapping.")
    if progress_cb:
        progress_cb(15, "Huddle frames ready")

    # Optional cap for quick debug runs: keep only the first `max_plays` plays
    # that actually contain (attacking) moves, so the tracking loop processes a
    # small subset instead of the whole game. None = process everything.
    if max_plays is not None:
        kept = [(k, v) for k, v in frame_handler.huddle_to_moves_map.items() if v][:max_plays]
        frame_handler.huddle_to_moves_map = dict(kept)
        print(f"[debug] limited to first {len(kept)} plays with moves")

    # Start tracking algo
    tracker = RefinedTracking(csv_name, frame_handler)
    tracker.progress_cb = progress_cb

    # --- CALIBRATION CADENCE TOGGLE (edit this one line) ---
    persp_cfg = PerspectiveConfig(mode="cached", cache_every_n_frames=5)
    # persp_cfg = PerspectiveConfig(mode="every_frame")

    # --- ORIENTATION TOGGLE (edit this one line) ---
    birds_eye_cfg = BirdsEyeConfig(orientation="portrait")
    # birds_eye_cfg = BirdsEyeConfig(orientation="landscape")

    tracker.replace_heatmap_drawer(
        BirdsEyeHeatmapObserver(tracker, birds_eye_cfg, persp_cfg)
    )
    tracker.register_observer(BallCarrierObserver(tracker))
    # OCR-anchored BC<->opponent geometry: same line-relative math as the
    # yardline observer, but the anchor line's identity comes from the OCR-read
    # painted yard NUMBER (absolute, e.g. "the 30-yard line") rather than the
    # nearest pixel-tracked line. Only the "confident" anchor mode is used
    # (highest-OCR-confidence line), re-stamped every 20 frames; it draws the
    # anchor line and writes the geometry JSON.
    tracker.register_observer(OcrAnchoredGeometryObserver(
        tracker, OcrAnchoredGeometryConfig(
            anchor_mode="confident", draw=True, ocr_every_n_frames=20,
            json_name="ocr_anchored_geometry_confident.json")))
    # Legacy relative-anchor version, kept for comparison (disabled):
    # tracker.register_observer(YardlineRelativeGeometryObserver(tracker))
    moves_2_defenderCount_dict, moves_2_timeSincePlayBegan, tracked_video_path, heatmap_video_path, tracked_timeline_map_path = tracker.track_in_each_play()

    # tracker = Tracking(csv_name=csv_name, frame_handler=frame_handler)
    # moves_2_defenderCount_dict, moves_2_timeSincePlayBegan, tracked_video_path, heatmap_video_path, tracked_timeline_map_path = tracker.track_in_each_play()
    del(tracker)

    print_line_to_fill_terminal()
    
    def_count_event_csv_filepath = './results/move_vs_defenders_events.csv'
    def_count_prob_json_filepath = './results/move_policy_by_defenderCount_bin.json'
    time_since_play_event_csv_filepath = './results/move_vs_timeSinceDownFrameCount.csv'
    time_since_play_prob_json_filepath = './results/move_policy_by_frameCountSincePlayStart_bin.json'

    if progress_cb:
        progress_cb(95, "Computing move probabilities")

    # Defender count: groupby_header = "num_defenders"
    SaveEventDataAndProbabilities(groupby_header="num_defenders",
                                  events_dict=moves_2_defenderCount_dict,
                                  event_csv_filepath=def_count_event_csv_filepath,
                                  prob_json_filepath=def_count_prob_json_filepath)
    
    # Time Since Play Began: groupby_header = "TimeSincePlayBegan"
    SaveEventDataAndProbabilities(groupby_header="TimeSincePlayBegan",
                                  events_dict=moves_2_timeSincePlayBegan,
                                  event_csv_filepath=time_since_play_event_csv_filepath,
                                  prob_json_filepath=time_since_play_prob_json_filepath)

    if progress_cb:
        progress_cb(100, "Done")

    return tracked_video_path, heatmap_video_path, tracked_timeline_map_path

# For Testing
if __name__ == '__main__':
    process_from_app('#14.csv')
