# Gameplay Video Analyzer

Annotate time ranges in game film, tag the action (SPIN, JUKE, etc.), and run analysis by counting defenders “in front” of the ball carrier. Outputs feed a simple graphs view.

## Stack

* **Client**: React + video.js (YouTube + MP4), custom timeline for range selection
* **Server**: Flask API that downloads/tracks video (YOLO + ByteTrack) and computes move/defender stats
* **CSS** in `client/src/styles.css` (no inline styles)
* **Model** currently a TFLite file in `client/public/models/` — see “Model status” below

---

## File structure

```
GAMEPLAY-VIDEO-ANALYZER/
├─ client/
│  ├─ public/
│  │  ├─ index.html
│  │  └─ models/
│  │     └─ model.tflite            # replace here if you have a new model
│  ├─ src/
│  │  ├─ components/
│  │  │  ├─ VideoPlayer.jsx         # playback, range select, annotate modal, Analyze button
│  │  │  ├─ AnnotationTimeline.jsx  # editable table of annotations (start/end/tag/modifier/down)
│  │  │  ├─ StartTimesTimeline.jsx  # editable table of play start times
│  │  │  ├─ GraphsPanel.jsx         # shows counts returned by analysis (per tag)
│  │  │  └─ Loader.jsx              # small spinner
│  │  ├─ App.jsx                    # wires everything together, header pills, passes modelPath
│  │  ├─ index.js                   # React entry
│  │  └─ styles.css                 # all app styling + variables
│  ├─ .env                          # GENERATE_SOURCEMAP=false
│  ├─ package.json                  # scripts (start/build/deploy) + deps
│  └─ package-lock.json
├─ server/
│  ├─ app.py                        # Flask API: /analyze, /results/<file>
│  ├─ config.py                     # GAME + data folder paths
│  ├─ video_processor.py            # top-level analysis pipeline
│  ├─ utils/                        # tracking, YOLO detection, frame/CSV processing, etc.
│  ├─ models/                       # yolo11m.pt, yolo26m.pt, best_huddle_detection.pt, ByteTrack config
│  ├─ data/
│  │  ├─ videos/<GAME>/             # downloaded/cached source videos
│  │  └─ Annotations/
│  │     ├─ actions/<GAME>/         # tag schema CSVs (TagName,StartTime,EndTime,Modifiers)
│  │     └─ start_times/<GAME>/     # play start-time CSVs
│  ├─ results/                      # analysis outputs (json/csv) + per-schema cache/
│  ├─ environment.yml               # conda env spec (GameplayAnalyzer)
│  └─ python_setup.md               # backend setup notes
├─ patches/                         # (optional) patch files for dependencies
└─ README.md
```

### What edits go where

* **Video controls / range selection / hotkeys** → `client/src/components/VideoPlayer.jsx`
* **Annotation modal fields (tag, modifier, down)** → `client/src/components/VideoPlayer.jsx`
* **Annotation table columns / CSV export** → `client/src/components/AnnotationTimeline.jsx`
* **Start-time table** → `client/src/components/StartTimesTimeline.jsx`
* **Graphs rendering** → `client/src/components/GraphsPanel.jsx`
* **Styling** (buttons, modal, grid, etc.) → `client/src/styles.css`
* **Model path** passed to player → `client/src/App.jsx` (`<VideoPlayer modelPath="/models/…">`)
* **Backend URL** the client calls → `backendUrl` prop in `client/src/components/VideoPlayer.jsx` (defaults to `http://127.0.0.1:5000`)
* **Detection / tracking / analysis logic** → `server/video_processor.py` and `server/utils/`
* **Which game's data folders are used** → `server/config.py` (`GAME`)

---

## Local setup

### Backend (server)

```bash
cd server

# 1) Create the conda environment (first time only)
conda env create -f environment.yml

# 2) Install PyTorch (pick the command for your OS/CUDA from https://pytorch.org/get-started/locally/)

# 3) Activate and run
conda activate GameplayAnalyzer
python app.py
```

This starts the Flask API on `http://127.0.0.1:5000` (Flask default).

### Frontend (client)

```bash
cd client

# 1) Install
npm install

# 2) Run dev server (http://localhost:3000)
npm start
```

Run both at once (separate terminals) for full functionality — the client calls the Flask API at `http://127.0.0.1:5000` for `/analyze` and `/results/...`.

---

## How to use (quick)

1. **Load a video** (YouTube URL or MP4).
   * If you load a YouTube URL, the server will automatically download (or reuse) `server/data/videos/NFL_Blitz/<youtube_id>.mp4` during **Analyze**.
2. **Make a selection**:

   * Hold **Shift** and drag on the scrub bar **or**
   * Use **[** to set Start, **]** to set End.
   * **,** frame back · **.** frame forward · **Space** play/pause
   * When you press **]**, playback auto-pauses at that moment.
3. **Annotate**: click **Annotate** → choose **Tag**, **Modifier**, **Down** → **Add**.
4. **Load schema CSV (optional)**: matches columns `TagName,StartTime,EndTime,Modifiers`.
5. **Analyze**: press **Analyze** to compute defender counts per tag (see model note below). Results are cached per schema file under `server/results/cache/`, so re-running the same schema is instant.
6. **View results**: open **Graphs** to see counts arrays grouped by tag.

---

## Deploy (GitHub Pages)

We publish the production build to the `gh-pages` branch using the `gh-pages` package. You **do not** switch branches manually.

```bash
# from client/, while on main
cd client
npm run deploy
```

This will:

1. build the app,
2. push the build artifacts to `gh-pages`,
3. leave you on `main`.

Note: GitHub Pages only serves the static client — the Flask backend (video download, tracking, analysis) must be run separately/locally or hosted elsewhere for `/analyze` to work.

### One-time check

In `client/package.json`, ensure the homepage is set:

```json
"homepage": "https://<username>.github.io/<repo-name>/"
```

GitHub → **Settings → Pages** → Source = `gh-pages` branch.

---

## Branches and permissions

* **main**: working development branch
* **gh-pages**: generated by `npm run deploy` (don't touch manually)

If a teammate has **Write** access and `main` isn't protected, they can:

```bash
git push origin main      # update code only
cd client && npm run deploy   # publish the site
```

Pushing to `main` **does not** update the live site. `npm run deploy` does.

---

## Keyboard shortcuts

* **Space**: play/pause
* **,**: frame back
* **.**: frame forward
* **[**: set Start
* **]**: set End (also pauses playback)

---

## Common warnings

* **Source map warning from mediapipe `vision_bundle_mjs.js.map`**
  Harmless in dev. It's a missing map in the npm package. Ignore it.

* **TFJS “kernel already registered” logs**
  Happens if the runtime is injected twice during hot reload. Harmless after a full refresh.

---

Questions? Look at `client/src/components/VideoPlayer.jsx` first (client) and `server/video_processor.py` (backend) — they're the heart of the app.
