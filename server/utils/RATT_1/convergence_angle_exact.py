import pandas as pd
import numpy as np

WINDOW_SIZE = 15  # 0.25 seconds at 60fps
CSV_PATH = r"C:\Users\kesha\Desktop\GA\RATT_1\sample_defenders_exact.csv"

# Expected columns:
#   play_id, frame_index, defender_id
#   defender_x, defender_y  -- absolute field coordinates of the defender
#   ball_x, ball_y          -- absolute field coordinates of the ball carrier

def circular_mean(angles_deg):
    angles_rad = np.deg2rad(angles_deg)
    mean_angle = np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad)))
    return np.rad2deg(mean_angle)

def angle_between(v1, v2):
    """
    Returns the angle in degrees between two 2D vectors.
    Result is in [0, 180]: 0 means same direction (beeline), larger means more lead.
    """
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return None
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_theta))

def compute_windows(group):
    """
    For each valid 15-frame window where the defender is closing on the ball carrier,
    compute the angle between:
      - the defender's movement vector (where they actually moved)
      - the direct vector from the defender to the ball carrier at window start (the beeline)
    """
    group = group.sort_values("frame_index").reset_index(drop=True)
    frames = group["frame_index"].values
    def_x  = group["defender_x"].values
    def_y  = group["defender_y"].values
    ball_x = group["ball_x"].values
    ball_y = group["ball_y"].values

    results = []
    for i in range(len(frames) - 1):
        start_frame = frames[i]
        end_frame   = start_frame + WINDOW_SIZE
        end_idx     = np.searchsorted(frames, end_frame)

        if end_idx >= len(frames) or frames[end_idx] != end_frame:
            continue

        # Distance from defender to ball carrier at start and end of window
        d_start = np.sqrt((def_x[i]     - ball_x[i])    **2 + (def_y[i]     - ball_y[i])    **2)
        d_end   = np.sqrt((def_x[end_idx] - ball_x[end_idx])**2 + (def_y[end_idx] - ball_y[end_idx])**2)

        if d_end >= d_start:
            continue  # defender not closing on ball carrier, skip

        # Vector of defender's actual movement over the window
        move_vec = np.array([def_x[end_idx] - def_x[i], def_y[end_idx] - def_y[i]])

        # Direct vector from defender's start position to ball carrier's start position
        beeline_vec = np.array([ball_x[i] - def_x[i], ball_y[i] - def_y[i]])

        angle = angle_between(move_vec, beeline_vec)
        if angle is not None:
            results.append(angle)

    return results

def main():
    df = pd.read_csv(CSV_PATH)

    required = {"play_id", "frame_index", "defender_id",
                "defender_x", "defender_y", "ball_x", "ball_y"}
    if not required.issubset(df.columns):
        print(f"Error: CSV must contain columns: {required}")
        return

    all_angles = []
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

if __name__ == "__main__":
    main()
