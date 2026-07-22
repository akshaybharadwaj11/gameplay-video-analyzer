# Ball-carrier detector retraining

Pipeline to rebuild `models/best_ballCarrier_detection.pt` when the detector
mis-identifies the carrier (e.g. prefers a receiver/lineman over the true ball
handler). Auto-labels footage via the on-screen blue control-indicator ring,
lets you review, then fine-tunes a YOLO detector on Kaggle/Colab GPU.

## 1. Auto-label a video → YOLO dataset (local)

```bash
conda activate gameplayanalyzer
python server/tools/ballcarrier_training/build_bc_dataset.py \
    --video server/data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
    --out   server/results/bc_training/bc_dataset
```

How it labels: the vivid-blue selection ring marks the human-controlled player,
who is the ball carrier — and it follows the carrier after a handoff/pitch. Per
frame we detect players and pick the one whose feet overlap the ring. Frames are
gated to live gameplay (green-field ratio ≥ 0.20) to drop field-goal / replay /
cutscene scenes, and tiny distant boxes are rejected. Ring frames → positives;
some ring-free frames → negatives (empty labels) to suppress false positives.

Produces `images/`, `labels/`, `data.yaml`, and `review_raw.mp4`.

## 2. Review

```bash
ffmpeg -y -i server/results/bc_training/bc_dataset/review_raw.mp4 \
    -c:v libx264 -pix_fmt yuv420p server/results/bc_training/review.mp4
```

Watch the green box track the ball carrier. Most-likely error spots are
pileups / handoffs where the ring sits between two players — delete the bad
`images/*` + matching `labels/*` pair, or tune the constants at the top of
`build_bc_dataset.py` (`MIN_GREEN`, `FOOT_BLUE_MIN`, box-size gates) and rerun.

## 3. Train on Kaggle / Colab GPU

Zip and upload the dataset, then run `train_ballcarrier.py` (see its header for
Colab and Kaggle commands). Training on Apple MPS locally is too slow.

```bash
cd server/results/bc_training/bc_dataset && zip -r ../bc_dataset.zip images labels data.yaml
```

## 4. Deploy

Download `best.pt` from the run → replace `server/models/best_ballCarrier_detection.pt`.
This pairs with the stability bundle in `utils/observers/ball_carrier.py`
(offense-only + hysteresis + continuity): the detector fixes *which* player,
the bundle keeps the tag *stable*.

## Notes / limits

- **Single-video bias:** a dataset from one game (same teams/stadium/camera)
  won't generalize far. Run the labeler over more videos and merge the datasets.
- The heuristic is specific to this HUD (blue ring + TURBO/scoreboard masks). A
  different game UI needs the HSV ranges and masked regions re-tuned.
