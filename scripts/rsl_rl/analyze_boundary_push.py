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
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'legend.fontsize': 6,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'lines.linewidth': 1.2,
})

def load_boundary_data(csv_path):
    if not os.path.exists(csv_path):
        print(f"[WARNING] Missing file {csv_path}. Returning zeros.")
        return np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0])
        
    data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
    
    # +1s Post-Arrival Metrics
    # Indices based on the 16-column header:
    # 10: err_x_1s, 11: err_y_1s, 12: err_yaw_1s, 13: vel_x_1s, 14: vel_y_1s, 15: vel_yaw_1s
    
    dist_1s = np.hypot(data[:, 10], data[:, 11]) * 100.0   # cm
    yaw_1s = np.abs(data[:, 12]) * (180.0 / math.pi)       # degrees
    
    lin_vel_1s = np.hypot(data[:, 13], data[:, 14]) * 100.0 # cm/s
    ang_vel_1s = np.abs(data[:, 15]) * (180.0 / math.pi)    # deg/s
    
    return dist_1s, yaw_1s, lin_vel_1s, ang_vel_1s

def print_stats(name, dist, yaw, lin_vel, ang_vel):
    print(f"=== {name} : Post-Perturbation Recovery (+1s) ===")
    print(f"  Distance Err (cm)  : Mean {np.mean(dist):5.2f} | Median {np.median(dist):5.2f} | Max {np.max(dist):5.2f}")
    print(f"  Yaw Err (deg)      : Mean {np.mean(yaw):5.2f} | Median {np.median(yaw):5.2f} | Max {np.max(yaw):5.2f}")
    print(f"  Lin. Vel (cm/s)    : Mean {np.mean(lin_vel):5.2f} | Median {np.median(lin_vel):5.2f} | Max {np.max(lin_vel):5.2f}")
    print(f"  Ang. Vel (deg/s)   : Mean {np.mean(ang_vel):5.2f} | Median {np.median(ang_vel):5.2f} | Max {np.max(ang_vel):5.2f}\n")

def plot_cdf(ax, data_vel, data_p2p, xlabel, title):
    if len(data_vel) > 1 and len(data_p2p) > 1:
        x_vel = np.sort(data_vel)
        y_vel = np.arange(1, len(x_vel) + 1) / len(x_vel)
        
        x_p2p = np.sort(data_p2p)
        y_p2p = np.arange(1, len(x_p2p) + 1) / len(x_p2p)
        
        # Colors: C1 (Orange) for Baseline, C0 (Blue) for P2P-T
        ax.plot(x_vel, y_vel, label='CL-VTB (Baseline)', color='C1')
        ax.plot(x_p2p, y_p2p, label='P2P-T (Proposed)', color='C0')
        
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Cumulative Fraction')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Boundary Perturbation Recovery Data")
    parser.add_argument("--push_type", type=str, default="linear", choices=["linear", "angular"], help="Type of push to analyze")
    parser.add_argument("--csv_vel", type=str, default=None, help="Baseline CSV (auto-resolved if omitted)")
    parser.add_argument("--csv_p2p", type=str, default=None, help="P2P-T CSV (auto-resolved if omitted)")
    parser.add_argument("--out_pdf", type=str, default=None, help="Output PDF name (auto-resolved if omitted)")
    args = parser.parse_args()

    # Dynamically resolve file paths based on push type
    csv_vel = args.csv_vel or f"data/results_vel_CL_boundary_push_{args.push_type}.csv"
    csv_p2p = args.csv_p2p or f"data/results_p2pt_boundary_push_{args.push_type}.csv"
    out_pdf = args.out_pdf or f"data/fig/fig_boundary_push_recovery_{args.push_type}_3x3.pdf"

    # Ensure output directory exists
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)

    # Load data
    dist_vel, yaw_vel, lvel_vel, avel_vel = load_boundary_data(csv_vel)
    dist_p2p, yaw_p2p, lvel_p2p, avel_p2p = load_boundary_data(csv_p2p)

    # Determine dynamic text
    push_text = "50N Linear Impulse (0.5 m/s)" if args.push_type == "linear" else "Angular Impulse (3.0 rad/s)"

    # Print terminal summary table
    print("\n" + "="*60)
    print(f" 100-EPISODE BOUNDARY PERTURBATION ANALYSIS: {args.push_type.upper()}")
    print(f" ({push_text} injected at T - 0.2s)")
    print("="*60)
    print_stats("Velocity Replanning", dist_vel, yaw_vel, lvel_vel, avel_vel)
    print_stats("P2P-T Policy", dist_p2p, yaw_p2p, lvel_p2p, avel_p2p)

    # Generate a 3x3 IEEE plot grid
    fig, axs = plt.subplots(3, 3, figsize=(7.16, 6)) # Standard IEEE double-column width
    # fig, axs = plt.subplots(3, 3, figsize=(3.5, 4.0), sharex=True)

    # Define bins dynamically
    bins_dist = np.linspace(0, max(np.max(dist_vel), np.max(dist_p2p), 1), 30)
    bins_yaw = np.linspace(0, max(np.max(yaw_vel), np.max(yaw_p2p), 1), 30)
    bins_lvel = np.linspace(0, max(np.max(lvel_vel), np.max(lvel_p2p), 1), 30)
    bins_avel = np.linspace(0, max(np.max(avel_vel), np.max(avel_p2p), 1), 30)

    # === ROW 1: DISTANCE ERROR ===
    axs[0, 0].hist(dist_vel, bins=bins_dist, alpha=0.6, label='CL-VTB', color='C1')
    axs[0, 0].hist(dist_p2p, bins=bins_dist, alpha=0.6, label='P2P-T', color='C0')
    axs[0, 0].set_title(f'(a) Distance err ({args.push_type} push)')
    axs[0, 0].set_xlabel('Distance error (cm)')
    axs[0, 0].set_ylabel('Episodes')
    axs[0, 0].grid(True, alpha=0.3)
    axs[0, 0].legend()
    
    plot_cdf(axs[0, 1], dist_vel, dist_p2p, 'Distance error (cm)', '(b) Distance error CDF')
    
    axs[0, 2].scatter(dist_vel, dist_p2p, alpha=0.5, color='purple', s=10)
    max_val_dist = max(np.max(dist_vel), np.max(dist_p2p), 1)
    axs[0, 2].plot([0, max_val_dist], [0, max_val_dist], 'k--', linewidth=1)
    axs[0, 2].set_title('(c) Paired distance error')
    axs[0, 2].set_xlabel('CL-VTB dist. err (cm)')
    axs[0, 2].set_ylabel('P2P-T dist. err (cm)')
    axs[0, 2].grid(True, alpha=0.3)

    # === ROW 2: YAW ERROR ===
    axs[1, 0].hist(yaw_vel, bins=bins_yaw, alpha=0.6, color='C1')
    axs[1, 0].hist(yaw_p2p, bins=bins_yaw, alpha=0.6, color='C0')
    axs[1, 0].set_title('(d) Yaw error distribution')
    axs[1, 0].set_xlabel('|Yaw| error (deg)')
    axs[1, 0].set_ylabel('Episodes')
    axs[1, 0].grid(True, alpha=0.3)

    plot_cdf(axs[1, 1], yaw_vel, yaw_p2p, '|Yaw| error (deg)', '(e) Yaw error CDF')
    
    axs[1, 2].scatter(yaw_vel, yaw_p2p, alpha=0.5, color='purple', s=10)
    max_val_yaw = max(np.max(yaw_vel), np.max(yaw_p2p), 1)
    axs[1, 2].plot([0, max_val_yaw], [0, max_val_yaw], 'k--', linewidth=1)
    axs[1, 2].set_title('(f) Paired yaw error')
    axs[1, 2].set_xlabel('CL-VTB yaw err (deg)')
    axs[1, 2].set_ylabel('P2P-T yaw err (deg)')
    axs[1, 2].grid(True, alpha=0.3)

    # === ROW 3: ARRIVAL VELOCITY ===
    axs[2, 0].hist(lvel_vel, bins=bins_lvel, alpha=0.6, color='C1')
    axs[2, 0].hist(lvel_p2p, bins=bins_lvel, alpha=0.6, color='C0')
    axs[2, 0].set_title('(g) Terminal linear velocity')
    axs[2, 0].set_xlabel('Linear velocity (cm/s)')
    axs[2, 0].set_ylabel('Episodes')
    axs[2, 0].grid(True, alpha=0.3)
    
    axs[2, 1].hist(avel_vel, bins=bins_avel, alpha=0.6, color='C1')
    axs[2, 1].hist(avel_p2p, bins=bins_avel, alpha=0.6, color='C0')
    axs[2, 1].set_title('(h) Terminal angular velocity')
    axs[2, 1].set_xlabel('Angular velocity (deg/s)')
    axs[2, 1].set_ylabel('Episodes')
    axs[2, 1].grid(True, alpha=0.3)

    plot_cdf(axs[2, 2], lvel_vel, lvel_p2p, 'Linear velocity (cm/s)', '(i) Terminal linear vel CDF')

    fig.tight_layout(pad=0.5)
    # fig.tight_layout(pad=0.1, h_pad=0.4, w_pad=0.2)

    fig.savefig(out_pdf, format='pdf', bbox_inches='tight')
    print(f"[PLOT] Generated {out_pdf}\n")