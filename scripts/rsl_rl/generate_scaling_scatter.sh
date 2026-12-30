#!/usr/bin/env bash
# Generate a 1x2 IEEE scatter plot for Error Scaling.
# Usage: bash generate_scaling_scatter.sh <NOISE_MODEL> <NOISE_K> [target|post|both]

set -u

NOISE_MODEL=${1:?Need noise_model (none, drift, etc) as arg 1}
NOISE_K=${2:?Need noise_k as arg 2}
PHASE_REQ=${3:-both}

echo "=================================================="
echo "Generating Error Scaling Plots | Noise: ${NOISE_MODEL}_k${NOISE_K} | Mode: ${PHASE_REQ}"
echo "=================================================="

# Dynamically point to the correct CSV files based on the noise parameters
VEL_CSV="data/results_velocity_CL_${NOISE_MODEL}_k${NOISE_K}.csv"
P2P_CSV="data/results_p2pt_${NOISE_MODEL}_k${NOISE_K}.csv"

mkdir -p data/fig

# Determine which phases to run
PHASES=()
if [[ "${PHASE_REQ}" == "target" || "${PHASE_REQ}" == "both" ]]; then
    PHASES+=("target")
fi
if [[ "${PHASE_REQ}" == "post" || "${PHASE_REQ}" == "both" ]]; then
    PHASES+=("post")
fi

for PHASE in "${PHASES[@]}"; do

    # Embed the noise model into the output filename
    OUT_PDF="data/fig/fig_error_scaling_${NOISE_MODEL}_k${NOISE_K}_${PHASE}.pdf"
    
    python - <<EOF
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# IEEE 1-column width is exactly 3.5 inches
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 6,
    'axes.titlesize': 7,
    'legend.fontsize': 6,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'lines.markersize': 3,
})

def load_and_analyze(filepath, policy_name, phase_mode):
    # Columns: 0:cmd_x, 1:cmd_y, 2:cmd_yaw, 3:cmd_t, 4:err_x, 5:err_y, 6:err_yaw
    data = np.genfromtxt(filepath, delimiter=',', skip_header=1)
    
    cmd_x = data[:, 0]
    cmd_y = data[:, 1]
    cmd_yaw_rad = data[:, 2]
    cmd_t = data[:, 3]
    
    cmd_dist = np.hypot(cmd_x, cmd_y)               # m
    cmd_yaw = np.abs(cmd_yaw_rad) * (180.0 / np.pi) # deg
    
    # Select extraction columns based on requested phase
    if phase_mode == "post" and data.shape[1] > 12:
        err_dist = np.hypot(data[:, 10], data[:, 11])         # m
        err_yaw = np.abs(data[:, 12]) * (180.0 / np.pi)       # deg
        phase_title = "Post-Arrival (+1s)"
    else:
        err_dist = np.hypot(data[:, 4], data[:, 5])           # m
        err_yaw = np.abs(data[:, 6]) * (180.0 / np.pi)        # deg
        phase_title = "Target Time (tg)"
        
    # Mask out micro-commands
    valid_mask = (cmd_dist >= 0.20) & (cmd_yaw >= 30.0)
    
    plot_cmd_dist = cmd_dist[valid_mask]
    plot_cmd_yaw = cmd_yaw[valid_mask]
    plot_pct_dist = (err_dist[valid_mask] / plot_cmd_dist) * 100.0
    plot_pct_yaw = (err_yaw[valid_mask] / plot_cmd_yaw) * 100.0
    
    return plot_cmd_dist, plot_cmd_yaw, plot_pct_dist, plot_pct_yaw, phase_title

# 1. Analyze and extract data
cmd_dist_vel, cmd_yaw_vel, pct_dist_vel, pct_yaw_vel, phase_str = load_and_analyze("${VEL_CSV}", "CL-VTB", "${PHASE}")
cmd_dist_p2p, cmd_yaw_p2p, pct_dist_p2p, pct_yaw_p2p, _ = load_and_analyze("${P2P_CSV}", "P2P-T", "${PHASE}")

# 2. Generate Plot
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.8))

# Subplot 1: Distance Scaling (CL-VTB is C0/Blue, P2P-T is C1/Orange)
axs[0].scatter(cmd_dist_vel, pct_dist_vel, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[0].scatter(cmd_dist_p2p, pct_dist_p2p, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[0].set_title(f'Distance Scaling (${NOISE_MODEL} k=${NOISE_K})')
axs[0].set_xlabel('Commanded Distance (m)')
axs[0].set_ylabel('Distance Error (%)')
axs[0].grid(True, alpha=0.3)

# Subplot 2: Yaw Scaling (CL-VTB is C0/Blue, P2P-T is C1/Orange)
axs[1].scatter(cmd_yaw_vel, pct_yaw_vel, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[1].scatter(cmd_yaw_p2p, pct_yaw_p2p, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[1].set_title(f'Yaw Scaling (${NOISE_MODEL} k=${NOISE_K})')
axs[1].set_xlabel('Commanded Yaw (deg)')
axs[1].set_ylabel('Yaw Error (%)')
axs[1].grid(True, alpha=0.3)

# Unified Legend
lines, labels = axs[0].get_legend_handles_labels()
fig.legend(lines, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.15), frameon=False)

fig.tight_layout(pad=0.2)
fig.savefig("${OUT_PDF}", format='pdf', bbox_inches='tight')
EOF

    echo "[DONE] Generated ${OUT_PDF}"
done