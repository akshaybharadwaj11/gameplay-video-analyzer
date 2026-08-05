# CLAUDE.md — gameplay-video-analyzer (server/)

Context for working in this directory. See `RUN.md` for step-by-step run
commands (yardline/convergence pipeline). This file covers the ball-carrier
detection/combiner work and things a fresh session would otherwise have to
rediscover the hard way.

All paths below are relative to `server/` unless stated otherwise.

## Ball-carrier identification: three layers

1. **`models/best_ballCarrier_detection.pt`** — YOLO fine-tuned to directly
   detect "the ball carrier" via the in-game blue control-ring indicator.
   Trained externally (Colab/Kaggle) via `bc_training/train_ballcarrier.py`.
   Alone, scores **55.6%** on the golden benchmark (`results/golden_dataset`,
   36 hand-picked frames) — see `scripts/evaluate_detector_on_golden.py`.

2. **The learned combiner** (`scripts/train_carrier_combiner.py`) — logistic
   regression over hand-crafted features (`ring_score`, `ball_score`,
   `is_attacker`/`is_defender`, `defender_proximity`, move-tag one-hot,
   optionally `jersey_score`). Feature extraction:
   `scripts/extract_training_features.py`. **`models/carrier_combiner_v6.json`
   is the best-validated model (66.7% golden precision)** — versions v2–v6 are
   tied at that number; v7 (added a motion-speed feature) regressed to 58.3%;
   the jersey feature (added this session) measured a hard **zero** effect —
   see "jersey_score" below. Don't chase more hand-crafted features on this
   family; `day4_learned_combiner.md`/`day12_ball_detector_pretrained_check.md`
   in `results/` document why the previous rounds plateaued.

3. **Runtime wiring** — `utils/observers/ball_carrier.py`
   (`BallCarrierObserver`) now scores every currently-tracked player box each
   frame with the combiner and binds the highest-scoring tid directly,
   replacing the old approach of running the detector separately and
   IoU-matching its top box onto a track. This is a straight swap-in: the
   combiner already outperforms the raw detector's own confidence (66.7% vs
   55.6%), and scoring already-tracked boxes means the tid is known
   immediately (no extra detector forward pass, no IoU-match step).
   Config: `config.py`'s `BallCarrierConfig` (`combiner_path`, `min_score`,
   `min_jersey_conf`).

### Shared scoring code lives in `utils/carrier_scoring.py`

`feet_ring_score`, `ball_score`, `jersey_score`, `defender_proximity`,
`score_row` used to be defined only in `scripts/extract_training_features.py`
(a dev/training script) and duplicated by hand into whatever needed them.
They're now in `utils/carrier_scoring.py` so production code
(`utils/observers/ball_carrier.py`) isn't importing from `scripts/`.
`extract_training_features.py` imports and re-exports them, so
`evaluate_combiner_on_golden.py` / `evaluate_ring_jersey_ball_on_golden.py` /
`visualize_ring_ball_on_golden.py` / `relabel_from_annotations.py` (which all
do `from extract_training_features import ...`) needed no changes. If you add
a new hand-crafted feature, add it here, not as a fresh copy elsewhere.

### `jersey_score` — implemented, gated, contributes ~nothing

OCR (pytesseract) on the torso band, gated by confidence (`min_conf`, 0.5 at
training time / 0.75 at runtime — a low-confidence read is reported as `0.0`
rather than passed through). Confirmed via controlled A/B (same train/val
split, jersey vs. no-jersey): **identical accuracy on every one of the 36
golden images**, identical per-image correct/incorrect. It only clears the
confidence gate on ~5% of candidates. Kept because it's harmless and
occasionally right (correctly read "5" for McNabb in one golden case), but
don't expect it to move any metric. `tag_onehot` (pass/tackle/juke/...)
features are always zero at runtime — those come from the ground-truth
annotation CSV at training time, which doesn't exist for live video.

### Retraining the combiner (including on Colab GPU)

`server/bc_training/`:
- `train_carrier_combiner_colab.py` — orchestrates the retrain (extract
  features for train+val, train, optionally eval on golden), auto-downloads
  results on Colab. Usage/flags in its docstring.
- `ball_combiner_dataset.zip` / `ball_combiner_weights.zip` /
  `ball_combiner_scripts.zip` — upload these three to Colab/Kaggle alongside
  the script. `ball_combiner_scripts.zip` is a straight zip of `scripts/` so
  Colab runs the *exact* same feature/training code as local, no drift.

Regenerating the source dataset locally: `data/ball_labeling_split/` (295
images, 260/35 train/val split) was rebuilt via
`scripts/relabel_from_annotations.py --model models/carrier_combiner_v6.json`
after the original hand-reviewed training batch (`/tmp/annot_merge`) was lost
to a machine reboot (`/tmp` doesn't survive reboots — if you're building any
multi-step labeling pipeline, write intermediates under `server/`, not
`/tmp`). **Caveat**: this regenerated batch has zero human review (the
original had ~92% of train images manually checked); it's self-labeled by
v6's own best-candidate pick, which measurably reproduces v6's own blind
spots (`TACKLE_BIG_HIT` and `PASS_CATCH` stuck at the same low ratios across
every version, old and new). A retrain on this batch alone will plateau
around **63.9%**, not 66.7% — that gap is dataset provenance, not a feature
or code regression. Don't extend this batch further without a human review
pass, or without independent (not self-referential) labeling.

## Ball detection (the actual football object) — not a trained model

`ball_score` in `carrier_scoring.py` is a classical HSV color-heuristic
("cheap stand-in for a trained detector," per its docstring), not a learned
detector. There's an in-progress effort to build one:
`scripts/ball_autolabel_v2.py` (auto-labels via COCO's pretrained "sports
ball" class near the known carrier box) + `scripts/ball_manual_batch.py` /
`ball_manual_apply.py` (montage-based manual review) for the ~85-95% of
frames auto-labeling can't resolve. **Use `scripts/ball_manual_select.py`
instead of the montage+JSON workflow** — it's an OpenCV drag-and-drop tool
(`cv2.selectROI`) that writes YOLO labels directly, no hand-typed JSON
coordinates, and it's resumable (skips already-labeled frames). Point its
`--out-labels-dir` at somewhere under `server/`, never `/tmp` (see the reboot
caveat above — a full batch of manual labels was lost this way once already).

## Known gotchas found this session

- **`#141.csv`'s and `#14.csv`'s annotation timestamps don't match the video
  the pipeline loads.** Both point to YouTube video `U_91sJB-hwk`, and
  `data/videos/NFL_Blitz/` has *two* files for it: `U_91sJB-hwk.mp4` (full,
  ~600s, ~60s of Team-Select/loading intro) and `U_91sJB-hwk-minimal.mp4` (a
  trimmed cut, ~163s). The video-path resolver
  (`utils/csv_process.py`) always builds `{video_name}.mp4` from the YouTube
  URL slug, so it always loads the full cut — but these CSVs' timestamps were
  authored against the minimal cut, so every annotated event lands ~50-60s
  early, in menu screens. Confirmed by pulling frames from both files at the
  same timestamp. If you need to test/relabel against these CSVs, temporarily
  swap the files (back up first!) or fix the resolver to prefer `-minimal`
  when both exist.
- **`#140.csv` points to `kVoeOjOrGa0.mp4`, which is a ~1MB file** — almost
  certainly a broken/placeholder download, not a real recording. Not
  investigated further; don't trust it without checking first.
- **`#15.csv`/`#16.csv`/`#17.csv` use an older dot-separated timestamp format**
  (e.g. `1.17` meaning 1 min 17 sec, per the *original* convention) while the
  current `utils/frames_process.py:convert_timestamp_to_frames` only splits on
  `:` (added by the "Timestamp processing for milliseconds added" commit).
  These likely parse wrong today (`"1.17"` → `float("1.17")` = 1.17 raw
  seconds, not 77 seconds) if run through `frames_process.py`'s parser — not
  yet fixed or worked around. The `scripts/` pipeline
  (`parse_annotations.py`) has its own, different parser and is unaffected.
- **The live tracking pipeline never explicitly requests MPS**, and Ultralytics
  YOLO only auto-selects MPS if `device="mps"` is passed explicitly (empirically
  verified: `select_device()` falls through to CPU otherwise, even with MPS
  available). So `video_processor.py`'s tracking loop already runs CPU-only by
  default — no override needed to force CPU. Only the offline `scripts/`
  explicitly opt into MPS (`device = "mps" if torch.backends.mps.is_available() ...`).
