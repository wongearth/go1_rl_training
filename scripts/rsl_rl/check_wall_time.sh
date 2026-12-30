#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <MYEXPERIMENT_FOLDER>"
    exit 1
fi

# Adjust BASE_DIR if your path is relative (e.g., "logs/rsl_rl")
BASE_DIR="/logs/rl_srl"

# Allow passing either just the folder name or a full/relative path
if [ -d "$1" ]; then
    EXP_DIR="$1"
elif [ -d "${BASE_DIR}/$1" ]; then
    EXP_DIR="${BASE_DIR}/$1"
elif [ -d "logs/rsl_rl/$1" ]; then
    EXP_DIR="logs/rsl_rl/$1"
else
    echo "Error: Could not find '$1', '${BASE_DIR}/$1', or 'logs/rsl_rl/$1'"
    exit 1
fi

python3 - "$EXP_DIR" <<'EOF'
import os
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

exp_dir = sys.argv[1]
event_files = []

for root, _, files in os.walk(exp_dir):
    for f in files:
        if "tfevents" in f:
            event_files.append(os.path.join(root, f))

if not event_files:
    print(f"No TensorBoard event files found under: {exp_dir}")
    sys.exit(1)

runs = []
for path in event_files:
    ea = EventAccumulator(path)
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        continue
    events = ea.Scalars(tags[0])
    if len(events) < 2:
        continue
    duration_sec = events[-1].wall_time - events[0].wall_time
    rel_run = os.path.relpath(os.path.dirname(path), exp_dir)
    runs.append((events[0].wall_time, rel_run, events[0].step, events[-1].step, duration_sec))

runs.sort(key=lambda x: x[0])

total_sec = 0.0
print(f"{'Run Folder':<28} {'Steps':<18} {'Wall Time':>12}")
print("-" * 60)
for _, rel_run, s_start, s_end, dur in runs:
    total_sec += dur
    print(f"{rel_run:<28} {f'{s_start} -> {s_end}':<18} {dur/60.0:>9.1f} min")

print("-" * 60)
print(f"Total active wall time: {total_sec/60.0:.1f} min ({total_sec/3600.0:.2f} hr) across {len(runs)} run(s)")
EOF