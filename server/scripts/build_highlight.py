"""Turn the per-sample signal from analyze_plays.py into play segments and
stitch them into a single highlight video with ffmpeg.

A play is detected as a run of samples where players are spread across much
of the frame (live snap/play), bounded on either side by samples where
players are clustered into a small region (huddle / pre-snap / dead time).
Hysteresis + a debounce count avoid flickering on noisy single-frame
detections.

Usage:
    python scripts/build_highlight.py --samples results/U_91sJB-hwk_samples.json \
        --video data/videos/NFL_Blitz/U_91sJB-hwk.mp4 \
        --out results/U_91sJB-hwk_highlights.mp4 --target-seconds 150
"""
import argparse
import json
import subprocess


def smoothed_area(samples, window=3):
    areas = [s["w"] * s["h"] if s["n"] >= 6 else 0.0 for s in samples]
    out = []
    half = window // 2
    for i in range(len(areas)):
        lo, hi = max(0, i - half), min(len(areas), i + half + 1)
        window_vals = sorted(areas[lo:hi])
        out.append(window_vals[len(window_vals) // 2])
    return out


def find_segments(samples, live_enter, huddle_enter, debounce, pre_roll, post_roll,
                   min_play_s, max_play_s, merge_gap_s):
    areas = smoothed_area(samples)
    n = len(samples)

    # Debounced state machine: "live" vs "not live" (huddle/dead/unknown)
    state = "not_live"
    run_len = 0
    raw_segments = []
    seg_start_idx = None

    for i in range(n):
        a = areas[i]
        candidate = "live" if a >= live_enter else ("not_live" if a <= huddle_enter else state)

        if candidate == state:
            run_len = 0
        else:
            run_len += 1
            if run_len >= debounce:
                # commit transition
                if state == "not_live" and candidate == "live":
                    seg_start_idx = i - debounce + 1
                elif state == "live" and candidate == "not_live":
                    end_idx = i - debounce + 1
                    if seg_start_idx is not None:
                        raw_segments.append((seg_start_idx, end_idx))
                    seg_start_idx = None
                state = candidate
                run_len = 0

    if state == "live" and seg_start_idx is not None:
        raw_segments.append((seg_start_idx, n - 1))

    # Convert to times with pre/post roll, clip to video bounds
    last_t = samples[-1]["t"]
    segments = []
    for s, e in raw_segments:
        start_t = max(0.0, samples[s]["t"] - pre_roll)
        end_t = min(last_t, samples[e]["t"] + post_roll)
        if end_t - start_t >= min_play_s:
            segments.append([start_t, min(end_t, start_t + max_play_s)])

    # Merge segments that are close together (debounce flicker)
    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = max(merged[-1][1], seg[1])
        else:
            merged.append(seg)

    return merged


def select_segments(segments, target_seconds, max_clips, mode="even"):
    """Pick a subset of chronologically-ordered segments to hit a target
    total duration. "even" samples across the whole timeline so the result
    spans the full source video rather than just its first few minutes;
    "chrono" simply takes segments in order until the target is hit."""
    total_available = sum(e - s for s, e in segments)
    if target_seconds is None or total_available <= target_seconds:
        candidates = segments
    elif mode == "chrono":
        candidates = segments
    else:
        avg_dur = total_available / len(segments)
        est_count = max(1, round(target_seconds / avg_dur))
        stride = max(1, round(len(segments) / est_count))
        candidates = segments[::stride]

    selected = []
    total = 0.0
    for seg in candidates:
        if max_clips is not None and len(selected) >= max_clips:
            break
        if target_seconds is not None and total >= target_seconds:
            break
        selected.append(seg)
        total += seg[1] - seg[0]
    return selected, total


def cut_and_concat(video_path, segments, out_path):
    if not segments:
        raise RuntimeError("No segments to cut")

    filter_parts = []
    v_labels = []
    a_labels = []
    for i, (start, end) in enumerate(segments):
        filter_parts.append(
            f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{i}]"
        )
        filter_parts.append(
            f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{i}]"
        )
        v_labels.append(f"[v{i}]")
        a_labels.append(f"[a{i}]")

    concat_inputs = "".join(f"{v}{a}" for v, a in zip(v_labels, a_labels))
    filter_parts.append(f"{concat_inputs}concat=n={len(segments)}:v=1:a=1[outv][outa]")
    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac",
        out_path,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-seconds", type=float, default=150.0)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--select-mode", choices=["even", "chrono"], default="even")
    ap.add_argument("--live-enter", type=float, default=0.18)
    ap.add_argument("--huddle-enter", type=float, default=0.06)
    ap.add_argument("--debounce", type=int, default=2)
    ap.add_argument("--pre-roll", type=float, default=0.4)
    ap.add_argument("--post-roll", type=float, default=1.0)
    ap.add_argument("--min-play-s", type=float, default=1.5)
    ap.add_argument("--max-play-s", type=float, default=12.0)
    ap.add_argument("--merge-gap-s", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="only print segments, don't cut video")
    args = ap.parse_args()

    with open(args.samples) as f:
        data = json.load(f)
    samples = data["samples"]

    segments = find_segments(
        samples, args.live_enter, args.huddle_enter, args.debounce,
        args.pre_roll, args.post_roll, args.min_play_s, args.max_play_s, args.merge_gap_s,
    )
    total_available = sum(e - s for s, e in segments)
    print(f"[build] found {len(segments)} candidate play segments, "
          f"{total_available:.1f}s of live action total")
    for i, (s, e) in enumerate(segments):
        print(f"  play {i+1}: {s:.1f}s - {e:.1f}s ({e-s:.1f}s)")

    selected, total = select_segments(segments, args.target_seconds, args.max_clips, args.select_mode)
    print(f"[build] selected {len(selected)} plays, {total:.1f}s total")

    if not args.dry_run:
        cut_and_concat(args.video, selected, args.out)
        print(f"[build] wrote {args.out}")
