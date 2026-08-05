"""Parse the manually-annotated move CSVs under data/Annotations/actions/ into
a flat, per-video list of timestamped ball-carrier events.

Two incompatible timestamp notations exist across files (verified against each
file's own start-times list and the real video duration, not just guessed):

  * colon "mm:ss.ms" (e.g. "01:37.06")            -> unambiguous.
  * dot "M.F" with NO colon (e.g. "16.34", "1.2")  -> minutes.seconds, where
    the digits after the dot are the SECONDS *as a string*, not a decimal
    fraction of a minute. A single trailing digit is right-padded with a
    zero: "1.2" means 1:20, not 1:02 (confirmed: "TACKLE_BIG_HIT,1.17,1.2"
    would have end before start under the "1:02" reading).

Files using each notation are auto-detected per value (presence of ':').

Also handles the #14/#141 overlap: both annotate youtu.be/U_91sJB-hwk with
overlapping but non-identical timestamps (different annotation passes).
Events within DEDUP_WINDOW_S of each other on the same video are treated as
the same real-world moment; only one is kept, preferring whichever source
file has more total events (assumed to be the more complete/later pass).
"""
import argparse
import csv
import os
import re
from collections import defaultdict

DEDUP_WINDOW_S = 2.0


def parse_timestamp(raw: str) -> float:
    """Parse a single StartTime/EndTime cell into seconds. See module
    docstring for the two notations this handles."""
    s = raw.strip()
    if not s:
        raise ValueError("empty timestamp")
    if ":" in s:
        parts = s.split(":")
        parts.reverse()
        return sum(float(p) * (60 ** i) for i, p in enumerate(parts))
    if "." in s:
        minutes_str, frac = s.split(".", 1)
        frac = (frac + "0")[:2]  # "3" -> "30", "17" -> "17", "375" -> "37"
        minutes = int(minutes_str) if minutes_str else 0
        seconds = int(frac)
        return minutes * 60 + seconds
    # bare integer, e.g. "1" -> 1:00
    return float(s) * 60


def video_id_from_url(url: str) -> str:
    url = url.strip()
    tail = url.split("/")[-1]
    if "?" in tail:
        tail = tail.split("?")[0]
    if "watch?v=" in url:  # long-form watch URLs
        m = re.search(r"v=([\w-]+)", url)
        if m:
            return m.group(1)
    return tail


def load_actions_csv(path):
    """Returns (video_id, [events]). Each event is a dict with keys:
    tag, start_s, end_s, modifier, down, source."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))

    link_row = next(r for r in rows if r and r[0].strip().upper().startswith("LINK"))
    video_id = video_id_from_url(link_row[1])

    header_idx = next(i for i, r in enumerate(rows) if r and r[0].strip() == "TagName")
    events = []
    for r in rows[header_idx + 1:]:
        if not r or not r[0].strip():
            continue
        tag = r[0].strip()
        try:
            start_s = parse_timestamp(r[1])
            end_s = parse_timestamp(r[2]) if len(r) > 2 and r[2].strip() else start_s
        except (ValueError, IndexError) as e:
            print(f"[warn] {path}: skipping unparseable row {r}: {e}")
            continue
        modifier = r[3].strip() if len(r) > 3 else ""
        down = r[4].strip() if len(r) > 4 else ""
        events.append({
            "tag": tag, "start_s": start_s, "end_s": end_s,
            "modifier": modifier, "down": down, "source": os.path.basename(path),
        })
    return video_id, events


def load_all_events(actions_dir):
    """Scans every CSV under actions_dir, groups by resolved video_id, and
    dedupes overlapping annotation passes on the same video.
    Returns {video_id: [events]}."""
    per_file = []
    for root, _, files in os.walk(actions_dir):
        for fn in sorted(files):
            if not fn.lower().endswith(".csv"):
                continue
            path = os.path.join(root, fn)
            video_id, events = load_actions_csv(path)
            per_file.append((video_id, events))

    by_video = defaultdict(list)
    for video_id, events in per_file:
        by_video[video_id].append(events)

    result = {}
    for video_id, event_lists in by_video.items():
        # Prefer the richer (larger) file's events when timestamps collide.
        # Dedup only ever compares ACROSS files -- within a single file's own
        # event stream, nothing is dropped (adjacent tags like PASS_THROW ->
        # PASS_CATCH are often <1s apart and are both real, distinct events).
        event_lists.sort(key=len, reverse=True)
        kept = list(event_lists[0])
        kept_times = [e["start_s"] for e in kept]
        for events in event_lists[1:]:
            for ev in events:
                if any(abs(ev["start_s"] - t) < DEDUP_WINDOW_S for t in kept_times):
                    continue
                kept.append(ev)
                kept_times.append(ev["start_s"])
        kept.sort(key=lambda e: e["start_s"])
        result[video_id] = kept
    return result


def load_start_times_csv(path):
    """start_times CSVs always use colon 'mm:ss' format. Returns (video_id, [huddle_start_s, ...])."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    link_row = next(r for r in rows if r and r[0].strip().upper().startswith("LINK"))
    video_id = video_id_from_url(link_row[1])
    header_idx = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Timestamps")
    times = []
    for r in rows[header_idx + 1:]:
        if not r or not r[0].strip():
            continue
        try:
            times.append(parse_timestamp(r[0]))
        except ValueError:
            continue
    times.sort()
    return video_id, times


def load_all_huddle_starts(start_times_dir):
    """Returns {video_id: sorted [huddle_start_s, ...]}, merged across files per video."""
    by_video = defaultdict(set)
    for root, _, files in os.walk(start_times_dir):
        for fn in sorted(files):
            if not fn.lower().endswith(".csv"):
                continue
            video_id, times = load_start_times_csv(os.path.join(root, fn))
            by_video[video_id].update(times)
    return {vid: sorted(times) for vid, times in by_video.items()}


def huddle_start_for(event_start_s, huddle_starts):
    """The most recent huddle start at or before this event -- i.e. which play it belongs to."""
    candidates = [h for h in huddle_starts if h <= event_start_s]
    return max(candidates) if candidates else (huddle_starts[0] if huddle_starts else 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-dir", default="data/Annotations/actions")
    args = ap.parse_args()

    by_video = load_all_events(args.annotations_dir)
    total = 0
    for video_id, events in sorted(by_video.items()):
        tags = defaultdict(int)
        for e in events:
            tags[e["tag"]] += 1
        total += len(events)
        print(f"{video_id}: {len(events)} events  "
              f"(span {events[0]['start_s']:.1f}s - {events[-1]['start_s']:.1f}s)  "
              f"{dict(tags)}")
    print(f"\nTOTAL after dedup: {total} events across {len(by_video)} videos")
