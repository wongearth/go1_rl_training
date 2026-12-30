#!/usr/bin/env python3
import argparse
import os
import numpy as np
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# IEEE 1-column formatting (exactly 3.5 inches wide)
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 6,
    'axes.titlesize': 7,
    'legend.fontsize': 6,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'lines.linewidth': 1.2,
})

def load_boundary_data(csv_path):
    if not os.path.exists(csv_path):
        print(f"[WARNING] Missing file {csv_path}. Returning zeros.")
        return np.array([0.0]), np.array([0.0])
        
    data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
    
    # +1s Post-Arrival Metrics
    # Indices based on the 16-column header:
    # 13: vel_x_1s, 14: vel_y_1s, 15: vel_yaw_1s
    
    lin_vel_1s = np.hypot(data[:, 13], data[:, 14]) * 100.0 # cm/s
    ang_vel_1s = np.abs(data[:, 15]) * (180.0 / math.pi)    # deg/s
    
    return lin_vel_1s, ang_vel_1s

def plot_cdf(ax, data_vel, data_p2p, xlabel, title):
    if len(data_vel) > 1 and len(data_p2p) > 1:
        x_vel = np.sort(data_vel)
        y_vel = np.arange(1, len(x_vel) + 1) / len(x_vel)
        
        x_p2p = np.sort(data_p2p)
        y_p2p = np.arange(1, len(x_p2p) + 1) / len(x_p2p)
        
        # Colors: C1 (Orange) for CL-VTB Baseline, C0 (Blue) for P2P-T
        ax.plot(x_vel, y_vel, label='CL-VTB', color='C0')
        ax.plot(x_p2p, y_p2p, label='P2P-T', color='C1')
        
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Cumulative Fraction')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze 2x2 Boundary Perturbation Stability")
    parser.add_argument("--out_pdf", default="data/fig/fig_push_recovery_stability_2x2.pdf", help="Output PDF name")
    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.out_pdf), exist_ok=True)

    # 1. Load Linear Push Data (Now returns Linear Vel, Angular Vel)
    lvel_vel_lin, avel_vel_lin = load_boundary_data("data/results_vel_CL_boundary_push_linear.csv")
    lvel_p2p_lin, avel_p2p_lin = load_boundary_data("data/results_p2pt_boundary_push_linear.csv")

    # 2. Load Angular Push Data (Now returns Linear Vel, Angular Vel)
    lvel_vel_ang, avel_vel_ang = load_boundary_data("data/results_vel_CL_boundary_push_angular.csv")
    lvel_p2p_ang, avel_p2p_ang = load_boundary_data("data/results_p2pt_boundary_push_angular.csv")

    # Generate a 2x2 IEEE plot grid (3.5 inches wide)
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.5), sharey=True)

    # === ROW 1: LINEAR PUSH ===
    # Left: Linear Velocity Damping | Right: Angular Velocity Damping

    plot_cdf(axs[0, 0], lvel_vel_lin, lvel_p2p_lin, 'Linear Velocity (cm/s)', '')
    plot_cdf(axs[0, 1], avel_vel_lin, avel_p2p_lin, 'Angular Velocity (deg/s)', '')

    # Add a shared title centered above the first row
    axs[0, 0].annotate('Linear Push', xy=(1.0, 1.05), xycoords='axes fraction', 
                       ha='center', va='bottom', fontsize=7)
    
    # === ROW 2: ANGULAR PUSH ===
    # Left: Linear Velocity Damping | Right: Angular Velocity Damping
    # Set titles to empty strings so we can create a shared title
    plot_cdf(axs[1, 0], lvel_vel_ang, lvel_p2p_ang, 'Linear Velocity (cm/s)', '')
    plot_cdf(axs[1, 1], avel_vel_ang, avel_p2p_ang, 'Angular Velocity (deg/s)', '')

    # Add a shared title centered above the second row
    axs[1, 0].annotate('Angular Push', xy=(1.0, 1.05), xycoords='axes fraction', 
                       ha='center', va='bottom', fontsize=7)
    

    # Clean up y-axis labels on the right column
    axs[0, 1].set_ylabel('')
    axs[0, 1].tick_params(labelleft=False)
    axs[1, 1].set_ylabel('')
    axs[1, 1].tick_params(labelleft=False)

    # Unified Legend at the top
    lines, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(lines, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.10), frameon=False)

    fig.tight_layout(pad=0.2)
    fig.savefig(args.out_pdf, format='pdf', bbox_inches='tight')
    print(f"[PLOT] Generated {args.out_pdf}\n")