#!/usr/bin/env bash
# Generate a 2x2 IEEE scatter plot for Error Scaling.
# Row 1: Target Time, Row 2: Post-Arrival (+1s)
# Usage: bash generate_scaling_scatter_2x2.sh <NOISE_MODEL> <NOISE_K>

set -u

NOISE_MODEL=${1:?Need noise_model (none, drift, etc) as arg 1}
NOISE_K=${2:?Need noise_k as arg 2}

echo "=================================================="
echo "Generating 2x2 Error Scaling Plot | Noise: ${NOISE_MODEL}_k${NOISE_K}"
echo "=================================================="

# Dynamically point to the correct CSV files based on the noise parameters
VEL_CSV="data/results_velocity_CL_${NOISE_MODEL}_k${NOISE_K}.csv"
P2P_CSV="data/results_p2pt_${NOISE_MODEL}_k${NOISE_K}.csv"
OUT_PDF="data/fig/fig_error_scaling_${NOISE_MODEL}_k${NOISE_K}_2x2.pdf"

mkdir -p data/fig

python - <<EOF
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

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

def load_and_analyze(filepath, phase_mode):
    if not os.path.exists(filepath):
        print(f"[WARNING] File not found: {filepath}")
        return np.array([]), np.array([]), np.array([]), np.array([])
        
    # Columns: 0:cmd_x, 1:cmd_y, 2:cmd_yaw, 3:cmd_t, 4:err_x, 5:err_y, 6:err_yaw
    data = np.genfromtxt(filepath, delimiter=',', skip_header=1)
    
    cmd_x = data[:, 0]
    cmd_y = data[:, 1]
    cmd_yaw_rad = data[:, 2]
    
    cmd_dist = np.hypot(cmd_x, cmd_y)               # m
    cmd_yaw = np.abs(cmd_yaw_rad) * (180.0 / np.pi) # deg
    
    # Select extraction columns based on requested phase
    if phase_mode == "post" and data.shape[1] > 12:
        err_dist = np.hypot(data[:, 10], data[:, 11])         # m
        err_yaw = np.abs(data[:, 12]) * (180.0 / np.pi)       # deg
    else:
        err_dist = np.hypot(data[:, 4], data[:, 5])           # m
        err_yaw = np.abs(data[:, 6]) * (180.0 / np.pi)        # deg
        
    # Mask out micro-commands
    valid_mask = (cmd_dist >= 0.20) & (cmd_yaw >= 30.0)
    
    plot_cmd_dist = cmd_dist[valid_mask]
    plot_cmd_yaw = cmd_yaw[valid_mask]
    plot_pct_dist = (err_dist[valid_mask] / plot_cmd_dist) * 100.0
    plot_pct_yaw = (err_yaw[valid_mask] / plot_cmd_yaw) * 100.0
    
    return plot_cmd_dist, plot_cmd_yaw, plot_pct_dist, plot_pct_yaw

# 1. Analyze and extract data
cd_v_tg, cy_v_tg, pd_v_tg, py_v_tg = load_and_analyze("${VEL_CSV}", "target")
cd_p_tg, cy_p_tg, pd_p_tg, py_p_tg = load_and_analyze("${P2P_CSV}", "target")

cd_v_po, cy_v_po, pd_v_po, py_v_po = load_and_analyze("${VEL_CSV}", "post")
cd_p_po, cy_p_po, pd_p_po, py_p_po = load_and_analyze("${P2P_CSV}", "post")

# 2. Generate Plot (2x2 grid)
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.8), sharex='row')

# Share Y-axis vertically between Row 1 and Row 2 for the Linear column
axs[0, 1].sharey(axs[0, 0])

# Share Y-axis vertically between Row 1 and Row 2 for the Angular column
axs[1, 1].sharey(axs[1, 0])

# --- ROW 1: Target Time ---
axs[0, 0].scatter(cd_v_tg, pd_v_tg, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[0, 0].scatter(cd_p_tg, pd_p_tg, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[0, 0].set_ylabel('Distance Error (%)')
axs[0, 0].grid(True, alpha=0.3)
axs[0, 0].set_title('At target time')
axs[0, 0].set_xlabel('Commanded Distance (m)')

axs[1, 0].scatter(cy_v_tg, py_v_tg, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[1, 0].scatter(cy_p_tg, py_p_tg, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[1, 0].set_ylabel('Yaw Error (%)')
axs[1, 0].grid(True, alpha=0.3)
axs[1, 0].set_xlabel('Commanded Yaw (deg)')


# Add shared title for Row 1
# axs[0, 0].annotate('Target Time (tg)', xy=(1.0, 1.05), xycoords='axes fraction', 
#                    ha='center', va='bottom', fontsize=7)

# --- ROW 2: Post-Arrival (+1s) ---
axs[0, 1].scatter(cd_v_po, pd_v_po, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[0, 1].scatter(cd_p_po, pd_p_po, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[0, 1].set_xlabel('Commanded Distance (m)')
# axs[0, 1].set_ylabel('Distance Error (%)')
axs[0, 1].grid(True, alpha=0.3)
axs[0, 1].set_title('Post-Arrival (+1s)')

axs[1, 1].scatter(cy_v_po, py_v_po, alpha=0.5, label='CL-VTB', color='C0', edgecolors='none')
axs[1, 1].scatter(cy_p_po, py_p_po, alpha=0.7, label='P2P-T', color='C1', edgecolors='none')
axs[1, 1].set_xlabel('Commanded Yaw (deg)')
# axs[1, 1].set_ylabel('Yaw Error (%)')
axs[1, 1].grid(True, alpha=0.3)


# Add shared title for Row 2
# axs[1, 0].annotate('   Post-Arrival (+1s)', xy=(1.0, 1.05), xycoords='axes fraction', 
                #    ha='center', va='bottom', fontsize=7)

# Unified Legend
lines, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(lines, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.12), frameon=False)

# Hide inner y-axis labels on the bottom row to prevent clutter
# axs[1, 0].tick_params(labelleft=False)
# axs[1, 1].tick_params(labelleft=False)

# Hide y-axis numerical values for the second column
axs[0, 1].tick_params(labelleft=False)
axs[1, 1].tick_params(labelleft=False)

fig.tight_layout(pad=0.2)
fig.savefig("${OUT_PDF}", format='pdf', bbox_inches='tight')
EOF

echo "[DONE] Generated ${OUT_PDF}"