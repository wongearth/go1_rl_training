#!/usr/bin/env bash
# Collect P2P-T results ONE EPISODE PER FRESH PROCESS (flat or rough terrain).
#
# Usage:
#   bash scripts/rsl_rl/collect_p2pt_noise_rough.sh <TASK> <NOISE_MODEL> <NOISE_K> [NUM] [CHECKPOINT] [RESULTS_CSV] [COMMANDS_CSV] [TERRAIN] [ROUGH_MIN] [ROUGH_MAX] [ROUGH_STEP]

set -u

TASK="${1:?need task id as arg 1}"
NOISE_MODEL="${2:?need noise_model (none|gaussian|drift) as arg 2}"
NOISE_K="${3:?need noise_k as arg 3}"
NUM="${4:-100}"
CKPT="${5:-}"
RESULTS_CSV_ARG="${6:-}"
COMMANDS_CSV="${7:-p2p_commands.csv}"
TERRAIN="${8:-plane}"
ROUGH_MIN="${9:-0.01}"
ROUGH_MAX="${10:-0.03}"
ROUGH_STEP="${11:-0.01}"

SCRIPT="scripts/rsl_rl/play_p2pt_single.py"

# Build default output path based on terrain type
if [[ -n "${RESULTS_CSV_ARG}" ]]; then
    RESULTS_CSV="${RESULTS_CSV_ARG}"
elif [[ "${TERRAIN}" == "rough" ]]; then
    RESULTS_CSV="data/results_p2pt_${NOISE_MODEL}_k${NOISE_K}_rough_${ROUGH_MIN}-${ROUGH_MAX}.csv"
else
    RESULTS_CSV="data/results_p2pt_${NOISE_MODEL}_k${NOISE_K}.csv"
fi

# Optional --checkpoint flag
CKPT_ARG=()
if [[ -n "${CKPT}" ]]; then
    CKPT_ARG=(--checkpoint "${CKPT}")
fi

# Optional noise/drift flag
NOISE_ARG=()
if [[ "${NOISE_MODEL}" != "none" && "${NOISE_K}" != "0" ]]; then
    NOISE_ARG=(--noise_model "${NOISE_MODEL}" --noise_k "${NOISE_K}")
fi

# Optional rough-terrain flag
TERRAIN_ARGS=()
if [[ "${TERRAIN}" == "rough" ]]; then
    TERRAIN_ARGS=(--terrain rough --rough_range "${ROUGH_MIN}" "${ROUGH_MAX}" --rough_step "${ROUGH_STEP}")
fi

mkdir -p data
rm -f "${RESULTS_CSV}"

echo "[collect] task=${TASK} noise_model=${NOISE_MODEL} k=${NOISE_K} episodes=${NUM}"
echo "[collect] terrain=${TERRAIN} (range=${ROUGH_MIN}..${ROUGH_MAX} m, step=${ROUGH_STEP} m)"
echo "[collect] commands=${COMMANDS_CSV}  results=${RESULTS_CSV}"

for (( i=0; i<NUM; i++ )); do
    echo "=================== EPISODE ${i} / ${NUM} ==================="
    python "${SCRIPT}" \
        --task "${TASK}" \
        ${CKPT_ARG[@]+"${CKPT_ARG[@]}"} \
        --commands_csv "${COMMANDS_CSV}" \
        --results_csv "${RESULTS_CSV}" \
        --play_episode "${i}" \
        --once --append --headless \
        ${NOISE_ARG[@]+"${NOISE_ARG[@]}"} \
        ${TERRAIN_ARGS[@]+"${TERRAIN_ARGS[@]}"}

    rc=$?
    if [[ $rc -ne 0 ]]; then
        echo "[collect] WARNING: episode ${i} exited with code ${rc}; continuing."
    fi
done

echo "[collect] DONE. Results in ${RESULTS_CSV}"

# Quick tally with Target Time (t_g) and Post-Arrival (+1s) metrics
python - "${RESULTS_CSV}" <<'PY'
import csv, sys, math
p = sys.argv[1]
data = list(csv.reader(open(p)))[1:]
n = len(data)

if n:
    errs = [math.hypot(float(r[4]), float(r[5])) for r in data]
    errs_sorted = sorted(errs)
    mean = sum(errs)/n
    med = errs_sorted[n//2]
    big = sum(1 for e in errs if e > 0.4)
    print(f"[collect] {n} episodes | Target Time (t_g)   -> mean dist err {mean*100:.1f}cm | median {med*100:.1f}cm | >40cm: {big}")

    if len(data[0]) >= 16:
        errs_1s = [math.hypot(float(r[10]), float(r[11])) for r in data]
        mean_1s = sum(errs_1s)/n
        vels_1s = [math.hypot(float(r[13]), float(r[14])) for r in data]
        mean_vel_1s = sum(vels_1s)/n
        print(f"[collect] {n} episodes | Post-Arrival (+1s) -> mean dist err {mean_1s*100:.1f}cm | mean term vel {mean_vel_1s*100:.1f}cm/s")
PY