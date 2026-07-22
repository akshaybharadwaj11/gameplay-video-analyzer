import pandas as pd
import numpy as np

WINDOW_SIZE = 15  # 0.25 seconds at 60fps
CSV_PATH = r"C:\Users\kesha\Desktop\GA\RATT_1\sample_defenders.csv"

def circular_mean(angles_deg):
    angles_rad = np.deg2rad(angles_deg)
    mean_angle = np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad)))
    return np.rad2deg(mean_angle)

def angle_between(v1, v2):
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return None
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_theta))

def compute_windows(group):
    group = group.sort_values("frame_index").reset_index(drop=True)
    frames = group["frame_index"].values
    xs = group["relative_x"].values
    ys = group["relative_y"].values

    results = []
    for i in range(len(frames) - 1):
        start_frame = frames[i]
        end_frame = start_frame + WINDOW_SIZE
        end_idx = np.searchsorted(frames, end_frame)
        if end_idx >= len(frames) or frames[end_idx] != end_frame:
            continue

        d_start = np.sqrt(xs[i]**2 + ys[i]**2)
        d_end   = np.sqrt(xs[end_idx]**2 + ys[end_idx]**2)

        if d_end >= d_start:
            continue  # defender moving away, skip

        # Defender's actual movement vector in relative space
        move_vec = np.array([xs[end_idx] - xs[i], ys[end_idx] - ys[i]])

        # Beeline vector: from defender's relative position toward ball carrier (origin)
        beeline_vec = np.array([-xs[i], -ys[i]])

        angle = angle_between(move_vec, beeline_vec)
        if angle is not None:
            results.append(angle)

    return results

def main():
    df = pd.read_csv(CSV_PATH)

    required = {"play_id", "frame_index", "defender_id", "relative_x", "relative_y"}
    if not required.issubset(df.columns):
        print(f"Error: CSV must contain columns: {required}")
        return

    all_angles = []
    print(f"{'Play ID':<12} {'Mean Angle (deg)':>18} {'Sample Count':>14}")
    print("-" * 46)

    for play_id, play_df in df.groupby("play_id"):
        play_angles = []
        for _, def_df in play_df.groupby("defender_id"):
            play_angles.extend(compute_windows(def_df))

        if not play_angles:
            print(f"{str(play_id):<12} {'no valid windows':>18} {'0':>14}")
            continue

        play_mean = circular_mean(play_angles)
        all_angles.extend(play_angles)
        print(f"{str(play_id):<12} {play_mean:>18.2f} {len(play_angles):>14}")

    print("-" * 46)
    if all_angles:
        game_mean = circular_mean(all_angles)
        print(f"{'GAME AVERAGE':<12} {game_mean:>18.2f} {len(all_angles):>14}")
    else:
        print("No valid windows found across any play.")

if __name__ == "__main__":
    main()