#!/usr/bin/env bash
# Capture diagnostic simulated RGB/state samples. Does not run a robot.
set -euo pipefail
dest=${1:?Supply a new output directory}
export PYTHONPATH=.:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 STACK_JITTER=0
export STACK_TAPE_DIR="$dest/fullrate"
mkdir -p "$dest"
run_cases() {
    local name=$1 dx=$2
    shift 2
    export STACK_BIAS_MM=$dx STACK_MOUNT_MM=$((dx/2))
    STACK_TAPES=$(IFS=,; echo "$*")
    export STACK_TAPES
    python worklog/stack-rigid/retreat.py --front-rgb --front-profile stack --urdf track1_details/track1_reference_scripts/assets/SO101/so101.urdf --cross-view \
        --rigid-tracking --rescan-home --seeds "$@" --out "$dest/sensors$name"
}
run_cases a 2 42297 42219 42042 33060 52165 52000 52001 52002 52003
run_cases b 0 41118 51002 51000 51001 51003 51004 51065
run_cases c -2 53000 53001 53002 53003 53004 53094 53176
python worklog/stack-rigid/replay.py "$STACK_TAPE_DIR"
