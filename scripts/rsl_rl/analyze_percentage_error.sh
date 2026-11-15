#!/usr/bin/env bash
# Calculate error as a percentage of the commanded distance and yaw.
# Prints episodes where either error exceeds 10%.
# Usage: bash calculate_percentage_error.sh <NOISE_MODEL> <NOISE_K>

set -u

NOISE_MODEL=${1:-drift}
NOISE_K=${2:-0}
K_STR=${NOISE_K%.*}

VEL_CSV="data/results_velocity_replanning_${NOISE_MODEL}_k${K_STR}.csv"
P2P_CSV="data/results_p2pt_${NOISE_MODEL}_k${K_STR}.csv"

echo "=================================================="
echo "Percentage Error Analysis | Noise: ${NOISE_MODEL} (k=${NOISE_K})"
echo "=================================================="

if [[ ! -f "${VEL_CSV}" || ! -f "${P2P_CSV}" ]]; then
    echo "[ERROR] Missing CSV files:"
    echo "  - ${VEL_CSV}"
    echo "  - ${P2P_CSV}"
    exit 1
fi

python - <<EOF
import csv
import math
import numpy as np

def analyze_percentage(filepath, policy_name):
    with open(filepath, 'r') as f:
        data = list(csv.reader(f))[1:] # Skip header
        
    pct_dist_errors = []
    pct_yaw_errors = []
    bad_eps = []
    
    for i, r in enumerate(data):
        # Indices: cmd_x(0), cmd_y(1), cmd_yaw(2), target_time(3), err_x(4), err_y(5), err_yaw(6)
        cmd_x = float(r[0])
        cmd_y = float(r[1])
        cmd_yaw_rad = float(r[2])
        cmd_t = float(r[3])
        
        cmd_dist = math.hypot(cmd_x, cmd_y)
        cmd_yaw_deg = abs(cmd_yaw_rad) * (180.0 / math.pi)
        
        # Exclude near-zero commands to prevent inflated percentages
        if cmd_dist >= 0.1 and cmd_yaw_deg >= 10.0:
            err_dist = math.hypot(float(r[4]), float(r[5]))
            err_yaw_deg = abs(float(r[6])) * (180.0 / math.pi)
            
            pct_dist = (err_dist / cmd_dist) * 100.0
            pct_yaw = (err_yaw_deg / cmd_yaw_deg) * 100.0
            
            pct_dist_errors.append(pct_dist)
            pct_yaw_errors.append(pct_yaw)
            
            if pct_dist > 10.0 or pct_yaw > 10.0:
                bad_eps.append((i, pct_dist, pct_yaw, cmd_dist, cmd_yaw_deg, err_dist, err_yaw_deg, cmd_x, cmd_y, cmd_t))
            
    if pct_dist_errors:
        mean_d = np.mean(pct_dist_errors)
        med_d = np.median(pct_dist_errors)
        p90_d = np.percentile(pct_dist_errors, 90)
        
        mean_y = np.mean(pct_yaw_errors)
        med_y = np.median(pct_yaw_errors)
        p90_y = np.percentile(pct_yaw_errors, 90)
        
        print(f"--- {policy_name} ---")
        print(f"Summary (Dist): Mean {mean_d:5.1f}% | Median {med_d:5.1f}% | P90 {p90_d:5.1f}%")
        print(f"Summary (Yaw) : Mean {mean_y:5.1f}% | Median {med_y:5.1f}% | P90 {p90_y:5.1f}%")
        print(f"(Valid eps: {len(pct_dist_errors)})")
        
        print(f"[DEBUG] Episodes with > 10% distance OR > 10% yaw error:")
        if bad_eps:
            for ep, p_dist, p_yaw, c_dist, c_yaw, e_dist, e_yaw, cx, cy, ct in bad_eps:
                print(f"        -> Episode {ep:<3}: Dist Err {p_dist:5.1f}% | Yaw Err {p_yaw:5.1f}%")
                print(f"           [Command] X: {cx:5.2f}m, Y: {cy:5.2f}m, Theta: {c_yaw:6.1f}deg, T_target: {ct:4.2f}s")
                print(f"           [Errors ] Dist: {e_dist*100:.1f}cm, Yaw: {e_yaw:5.1f}deg")
        else:
            print("        -> None.")
        print("")
    else:
        print(f"--- {policy_name} ---")
        print("No valid episodes with cmd_dist >= 0.1m and cmd_yaw >= 10.0deg\n")

analyze_percentage("${VEL_CSV}", "CL-VTB (Baseline)")
analyze_percentage("${P2P_CSV}", "P2P-T (Proposed)")
EOF