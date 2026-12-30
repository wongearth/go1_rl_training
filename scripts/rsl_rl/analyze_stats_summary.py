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

    print(f"\n[INFO] Loaded {len(df)} total episodes from {args.csv}")
    print(f"[INFO] Absolute error metrics (cm/deg) are calculated across ALL episodes.")

    # Calculate percentage errors ONLY for valid episodes
    df_pct_valid = None
    if 'cmd_x' in df.columns and 'cmd_y' in df.columns and 'cmd_yaw' in df.columns:
        cmd_dist = np.hypot(df['cmd_x'], df['cmd_y'])
        cmd_yaw_deg = np.abs(df['cmd_yaw']) * (180.0 / np.pi)
        
        # Mask for valid episodes (for percentage calculation only)
        valid_mask = (cmd_dist >= 0.2) & (cmd_yaw_deg >= 30.0)
        df_pct_valid = df[valid_mask].copy()
        
        print(f"[INFO] Percentage metrics calculated across {len(df_pct_valid)} valid episodes (Excluded cmd_dist < 0.2m or cmd_yaw < 30deg)")
        
        valid_cmd_dist = np.hypot(df_pct_valid['cmd_x'], df_pct_valid['cmd_y'])
        valid_cmd_yaw = np.abs(df_pct_valid['cmd_yaw']) # Keep in radians for direct ratio
    else:
        print(f"[WARNING] Missing cmd columns, skipping percentage error calculations.")

    if len(df) == 0:
        print("[WARNING] No episodes found in CSV.")
        return

    # =========================================================================
    # 1. AT-TARGET-TIME METRICS (t = T_target)
    # =========================================================================
    target_metrics = {}
    
    # Absolute errors (ALL episodes)
    target_metrics["dist err (cm)"] = np.hypot(df['err_x'], df['err_y']) * 100.0
    target_metrics["|x| err (cm)"] = np.abs(df['err_x']) * 100.0
    target_metrics["|y| err (cm)"] = np.abs(df['err_y']) * 100.0
    target_metrics["|yaw| err (deg)"] = np.abs(df['err_yaw']) * (180.0 / np.pi)

    # Percentage errors (FILTERED episodes)
    if df_pct_valid is not None and len(df_pct_valid) > 0:
        target_metrics["dist err (%)"] = (np.hypot(df_pct_valid['err_x'], df_pct_valid['err_y']) / valid_cmd_dist) * 100.0
        target_metrics["yaw err (%)"] = (np.abs(df_pct_valid['err_yaw']) / valid_cmd_yaw) * 100.0

    # Velocities (ALL episodes)
    if has_target_vel:
        target_metrics["lin vel (cm/s)"] = np.hypot(df['vel_x'], df['vel_y']) * 100.0
        target_metrics["|yaw| vel (deg/s)"] = np.abs(df['vel_yaw']) * (180.0 / np.pi)

    print_stat_block("Target Time (tg) Absolute & Percentage Errors", target_metrics)


    # =========================================================================
    # 2. POST-ARRIVAL METRICS (t = T_target + 1.0s)
    # =========================================================================
    if has_1s_metrics:
        post_metrics = {}
        
        # Absolute errors (ALL episodes)
        post_metrics["dist err (cm)"] = np.hypot(df['err_x_1s'], df['err_y_1s']) * 100.0
        post_metrics["|x| err (cm)"] = np.abs(df['err_x_1s']) * 100.0
        post_metrics["|y| err (cm)"] = np.abs(df['err_y_1s']) * 100.0
        post_metrics["|yaw| err (deg)"] = np.abs(df['err_yaw_1s']) * (180.0 / np.pi)
        
        # Percentage errors (FILTERED episodes)
        if df_pct_valid is not None and len(df_pct_valid) > 0:
            post_metrics["dist err (%)"] = (np.hypot(df_pct_valid['err_x_1s'], df_pct_valid['err_y_1s']) / valid_cmd_dist) * 100.0
            post_metrics["yaw err (%)"] = (np.abs(df_pct_valid['err_yaw_1s']) / valid_cmd_yaw) * 100.0

        # Velocities (ALL episodes)
        post_metrics["lin vel (cm/s)"] = np.hypot(df['vel_x_1s'], df['vel_y_1s']) * 100.0
        post_metrics["|yaw| vel (deg/s)"] = np.abs(df['vel_yaw_1s']) * (180.0 / np.pi)

        print_stat_block("Post-Arrival (+1s) Absolute & Percentage Errors", post_metrics)

if __name__ == "__main__":
    main()