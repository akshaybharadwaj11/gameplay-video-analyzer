# Run commands — yardline detection → convergence output

End-to-end flow: OCR yardline detection + player tracking → OCR-anchored
BC↔opponent geometry → RATT convergence-angle output / metrics CSVs.

All paths are relative to the repo root
(`gameplay-video-analyzer/`). The CV pipeline runs from `server/`; the RATT
adapter runs from `server/utils/RATT_1/`.

---

## 0. One-time setup

```bash
# conda env (from server/environment.yml) — creates "GameplayAnalyzer".
# Installs the CUDA build of PyTorch, plus easyocr/pytesseract.
conda env create -f server/environment.yml        # skip if already created
conda activate GameplayAnalyzer

# Tesseract binary — not a pip package, must be on PATH
brew install tesseract      # skip if `tesseract --version` already works
                            # Windows: https://github.com/UB-Mannheim/tesseract/wiki
```

### GPU — verify before any long run

Analysis is dominated by two YOLO forward passes per frame. Measured on one
1280x720 frame from this pipeline:

| | CPU | GPU (RTX 4070 Laptop) |
|---|---|---|
| YOLO11m track @1280 | 650 ms | tens of ms |
| ballCarrier YOLO | 368 ms | tens of ms |
| **end to end** | **~1 s/frame** | **10x-plus faster** |

At ~1 s/frame a full game takes **hours**. Nothing errors on CPU — you just
wait, with no clue why. So assert it, and launch a real kernel while you are
at it (see the Blackwell note below — `is_available()` alone is not enough):

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CPU-only torch - see below'; (torch.zeros(8, device='cuda') + 1).sum().item(); print('GPU OK:', torch.cuda.get_device_name(0), '| sm_%d%d' % torch.cuda.get_device_capability(0))"
```

`server/environment.yml` pins `torch==2.11.0` against
`https://download.pytorch.org/whl/cu128`, resolving to `2.11.0+cu128`.
That pin has to stay: `ultralytics` depends on torch, and left alone pip takes
the default PyPI wheel — CPU-only on Windows.

**RTX 50-series (Blackwell) needs cu128 or newer.** Those cards are compute
capability `sm_120`, and sm_120 kernels first ship in the CUDA 12.8 builds. An
older cu126 wheel still reports `torch.cuda.is_available() == True` on a 5060,
then fails at the first kernel launch with *"no kernel image is available for
execution on the device"*. That is why the check above runs an actual
operation instead of trusting the availability flag. cu128 covers Ada
(`sm_89`) and Blackwell (`sm_120`) alike, so one pin works across the team.

If the check fails, reinstall explicitly:

```bash
pip uninstall -y torch torchvision
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
```

Needs an NVIDIA GPU and a driver >= 525 — check with `nvidia-smi`. No NVIDIA
GPU (including any Mac, which has no CUDA wheels at all)? Delete the three
torch lines from `server/environment.yml` and accept CPU speed.

Note `easyocr` is still pinned to CPU in `server/utils/ocr_anchor.py`
(`gpu=False`); it runs every 20 frames, so the impact is small.

### Required data/model/source files (NOT reliably tracked in git)

If the repo was freshly cloned/reset, confirm these exist before running — the
pipeline fails without them:

| File | Location | Needed by |
|------|----------|-----------|
| `yolo11m.pt` | `server/models/` | player tracking |
| `best_huddle_detection.pt` | `server/models/` | A/D side tagging |
| `best_ballCarrier_detection.pt` | `server/models/` | ball-carrier detection |
| `my_bytetrack.yaml` | `server/models/` | ByteTrack config |
| `dewarp_ocr.py`, `dewarp_template_match.py`, `dewarp_split_digit.py` | `server/utils/` | OCR yard-number reader |
| `config.py` (full, with `RESULTS`/`TRACKER`/`HUDDLE`/`BALLCARRIER`) | `server/` | all modules |

```bash
# Sanity-check the pieces are wired up
cd server
python -c "import config, video_processor; print('imports OK')"
python -c "from utils.ocr_anchor import YardNumberReader; print('OCR available =', YardNumberReader().available)"
```

---

## 1. CV pipeline — yardline detection + tracking + geometry

Config knobs are inline in `server/video_processor.py` (~line 89): the
OCR-anchored observer uses `anchor_mode="confident"`, `ocr_every_n_frames=20`,
`draw=True`.

```bash
cd server
conda activate gameplayanalyzer

# Full run (all plays):
python video_processor.py

# …or limit the number of plays (faster verify):
python -c "from video_processor import process_from_app; process_from_app('#14.csv', max_plays=1)"
```

**Produces (in `server/results/`):**
- `ocr_anchored_geometry_confident.json` — per-frame yardline anchor + BC↔opponent distance/bearing/convergence angle
- `tracked_video.mp4` — tracked video with anchor line, connectors, distance labels
- `heatmap_video.mp4`, move-probability JSONs/CSVs

**Sanity check (anchors must be populated, no OCR fallback):**
```bash
python3 -c "import json; d=json.load(open('results/ocr_anchored_geometry_confident.json')); [print('play', p['play_index'], 'frames', len(p['frames']), 'with_ref', sum(1 for f in p['frames'] if f['reference'])) for p in d['plays']]"
```
If `with_ref` is 0, OCR fell back to relative — recheck the `server/utils/`
dewarp files and `pytesseract`.

---

## 2. Convergence output (RATT adapter)

Runs from `server/utils/RATT_1/`. Point `--json` at the geometry JSON from step 1.

```bash
cd server/utils/RATT_1
conda activate gameplayanalyzer
JSON=../../results/ocr_anchored_geometry_confident.json

# a) Per-play + game-average convergence angle, printed to console
#    (reuses convergence_angle_exact.py verbatim)
python ocr_geometry_adapter.py --json "$JSON"

# b) Per-frame CSV: RATT schema + distance/bearing/convergence-angle columns
python ocr_geometry_adapter.py --json "$JSON" --with-metrics \
  --csv ../../results/ratt_input_with_metrics.csv

# c) Combined CSV: per-frame positions + per-second convergence aggregates
#    columns: play_id,frame_index,defender_id,defender_x,defender_y,ball_x,ball_y,
#             second,t_start_s,t_end_s,opponent_tid,n_frames_moved,
#             mean_convergence_angle_deg,mean_distance_to_bc_yd
python ocr_geometry_adapter.py --json "$JSON" \
  --combined-csv ../../results/convergence_metrics_combined.csv

# d) RATT-pure 7-column CSV (no metrics), to feed RATT externally
python ocr_geometry_adapter.py --json "$JSON" --csv ../../results/ratt_input.csv
```

---

## Notes

- `ocr_every_n_frames` (anchor refresh cadence) and `anchor_mode`
  (`confident` | `nearest_bc`) are set in `server/video_processor.py`. Higher
  cadence → more stable anchor, fewer switches.
- The adapter maps `field_yard`→x and `lat_yd`→y (yards, pan-cancelled). Rows
  with a null lateral coordinate or no reference/ball-carrier are dropped.
- `second` bins are play-relative (t=0 at each play's first tracked frame);
  convergence angle is a circular mean, distance an arithmetic mean, both over
  each bin's *moved* frames.
- Run the RATT adapter from `server/utils/RATT_1/` so its
  `from convergence_angle_exact import …` resolves.
