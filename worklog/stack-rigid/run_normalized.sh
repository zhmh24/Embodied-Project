#!/usr/bin/env bash
# Replay the Stack file policy in SAPIEN. Requires only the V2 unit conversion file.
set -euo pipefail
suite=${1:?Choose pilot or fresh}
dest=${2:?Supply a new output directory}
console=${3:?Path to the extracted robot_console folder}
test -r "$console/scripts/joint_units.py"
export PYTHONPATH=.:"$console/scripts":${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOOP_WIDTH=.22
case $suite in
    pilot) starts=(91000 92000 93000); count=50 ;;
    fresh) starts=(101000 102000 103000); count=100 ;;
    *) echo "Unknown suite $suite" >&2; exit 2 ;;
esac
mkdir -p "$dest"
run_one() {
    local name=$1 mode=$2 start=$3
    local flags=()
    case $mode in
        free) flags=(--no-rigid-tracking --no-occlusion-tracking) ;;
        tracking) flags=(--rigid-tracking --no-occlusion-tracking) ;;
        exposed) flags=(--rigid-tracking --occlusion-tracking) ;;
    esac
    local encoded=1 refined=0
    if [[ $name == plain ]]; then encoded=0; fi
    if [[ $name == refined || $mode == exposed ]]; then refined=1; fi
    local seeds=()
    for ((i=0; i<count; i++)); do seeds+=("$((start+i))"); done
    LOOP_MODE=$mode LOOP_ENCODED=$encoded LOOP_REFINED=$refined \
        python worklog/stack-rigid/normalized.py --front-profile stack --urdf track1_details/track1_reference_scripts/assets/SO101/so101.urdf --front-rgb --cross-view \
            --no-rescan-home "${flags[@]}" --seeds "${seeds[@]}" --out "$dest/$name/$mode$start"
}
for n in "${starts[@]}"; do
    run_one plain free "$n"
    if [[ $suite == pilot ]]; then
        run_one plain tracking "$n"
        run_one plain exposed "$n"
        run_one encoded tracking "$n"
    fi
    run_one encoded exposed "$n"
    run_one refined tracking "$n"
done
python worklog/stack-rigid/native_results.py "$suite" --plain "$dest/plain" \
    --encoded "$dest/encoded" --refined "$dest/refined" --output "$dest/native-$suite.csv"
