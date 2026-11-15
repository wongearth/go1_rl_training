#!/usr/bin/env python3
import argparse
import os
import numpy as np
import pandas as pd

def print_stat_block(title, df_metrics):
    print(f"\n=== {title} ===")
    print(f"{'metric':<20} {'mean':>8} {'median':>8} {'std':>8} {'p90':>8} {'max':>8}")
    print("-" * 65)
    for metric_name, values in df_metrics.items():
        if len(values) == 0:
            continue
        mean_v = np.mean(values)
        med_v = np.median(values)
        std_v = np.std(values)
        p90_v = np.percentile(values, 90)
        max_v = np.max(values)
        print(f"{metric_name:<20} {mean_v:8.2f} {med_v:8.2f} {std_v:8.2f} {p90_v:8.2f} {max_v:8.2f}")

def main():
    parser = argparse.ArgumentParser(description="Analyze 100-episode terminal statistics with % error.")
    parser.add_argument("--csv", type=str, required=True, help="Path to the results CSV file")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"[ERROR] File not found: {args.csv}")
        return

    # Read data using pandas
    df = pd.read_csv(args.csv)
    
    has_target_vel = 'vel_x' in df.columns and 'vel_y' in df.columns
    has_1s_metrics = 'err_x_1s' in df.columns

    # Filter out near-zero commanded distances (< 0.1m) and small rotations (< 10 deg)
    if 'cmd_x' in df.columns and 'cmd_y' in df.columns and 'cmd_yaw' in df.columns:
        cmd_dist = np.hypot(df['cmd_x'], df['cmd_y'])
        cmd_yaw_deg = np.abs(df['cmd_yaw']) * (180.0 / np.pi)
        
        # Mask for valid episodes
        valid_mask = (cmd_dist >= 0.1) & (cmd_yaw_deg >= 10.0)
        df_filtered = df[valid_mask]
        
        print(f"\n[INFO] Loaded {len(df)} total episodes from {args.csv}")
        print(f"[INFO] Analyzed {len(df_filtered)} valid episodes (Excluded cmd_dist < 0.1m or cmd_yaw < 10deg)")
        
        valid_cmd_dist = np.hypot(df_filtered['cmd_x'], df_filtered['cmd_y'])
        valid_cmd_yaw = np.abs(df_filtered['cmd_yaw']) # Keep in radians for direct ratio
    else:
        df_filtered = df
        valid_cmd_dist = None
        valid_cmd_yaw = None
        print(f"\n[INFO] Loaded {len(df)} episodes. (Missing cmd columns, skipping exclusions).")

    if len(df_filtered) == 0:
        print("[WARNING] No episodes matched the filter criteria.")
        return

    # =========================================================================
    # 1. AT-TARGET-TIME METRICS (t = T_target)
    # =========================================================================
    target_metrics = {}
    target_metrics["dist err (cm)"] = np.hypot(df_filtered['err_x'], df_filtered['err_y']) * 100.0
    
    # Distance and Yaw percentage error
    if valid_cmd_dist is not None and valid_cmd_yaw is not None:
        target_metrics["dist err (%)"] = (np.hypot(df_filtered['err_x'], df_filtered['err_y']) / valid_cmd_dist) * 100.0
        target_metrics["yaw err (%)"] = (np.abs(df_filtered['err_yaw']) / valid_cmd_yaw) * 100.0

    target_metrics["|x| err (cm)"] = np.abs(df_filtered['err_x']) * 100.0
    target_metrics["|y| err (cm)"] = np.abs(df_filtered['err_y']) * 100.0
    target_metrics["|yaw| err (deg)"] = np.abs(df_filtered['err_yaw']) * (180.0 / np.pi)

    if has_target_vel:
        target_metrics["lin vel (cm/s)"] = np.hypot(df_filtered['vel_x'], df_filtered['vel_y']) * 100.0
        target_metrics["|yaw| vel (deg/s)"] = np.abs(df_filtered['vel_yaw']) * (180.0 / np.pi)

    print_stat_block("Target Time (tg) Absolute & Percentage Errors", target_metrics)


    # =========================================================================
    # 2. POST-ARRIVAL METRICS (t = T_target + 1.0s)
    # =========================================================================
    if has_1s_metrics:
        post_metrics = {}
        post_metrics["dist err (cm)"] = np.hypot(df_filtered['err_x_1s'], df_filtered['err_y_1s']) * 100.0
        
        # Distance and Yaw percentage error at +1s
        if valid_cmd_dist is not None and valid_cmd_yaw is not None:
            post_metrics["dist err (%)"] = (np.hypot(df_filtered['err_x_1s'], df_filtered['err_y_1s']) / valid_cmd_dist) * 100.0
            post_metrics["yaw err (%)"] = (np.abs(df_filtered['err_yaw_1s']) / valid_cmd_yaw) * 100.0

        post_metrics["|x| err (cm)"] = np.abs(df_filtered['err_x_1s']) * 100.0
        post_metrics["|y| err (cm)"] = np.abs(df_filtered['err_y_1s']) * 100.0
        post_metrics["|yaw| err (deg)"] = np.abs(df_filtered['err_yaw_1s']) * (180.0 / np.pi)
        post_metrics["lin vel (cm/s)"] = np.hypot(df_filtered['vel_x_1s'], df_filtered['vel_y_1s']) * 100.0
        post_metrics["|yaw| vel (deg/s)"] = np.abs(df_filtered['vel_yaw_1s']) * (180.0 / np.pi)

        print_stat_block("Post-Arrival (+1s) Absolute & Percentage Errors", post_metrics)

if __name__ == "__main__":
    main()