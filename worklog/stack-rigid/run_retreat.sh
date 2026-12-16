#!/usr/bin/env bash
# Final-state and independent camera perturbation checks, run at the repository root.
set -euo pipefail
suite=${1:?Choose retreat, jitter, occluded, recovered, retry, retest or passive}
dest=${2:?Supply a new output directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:${PYTHONPATH:-}
mkdir -p "$dest"
case "$suite" in
    retreat) count=200; names=(long); export STACK_JITTER=0 ;;
    jitter) count=100; names=(single clear); export STACK_JITTER=1 ;;
    occluded) count=200; names=(prior improved); export STACK_JITTER=1 ;;
    recovered) count=100; names=(recovered); export STACK_JITTER=1 ;;
    retry) count=100; names=(tuned); export STACK_JITTER=1 ;;
    retest) count=200; names=(tuned); export STACK_JITTER=1 ;;
    passive) count=200; names=(untreated settled); export STACK_JITTER=1 ;;
    *) echo "Unknown suite $suite" >&2; exit 2 ;;
esac
for index in 0 1 2; do
    if [[ $suite == retreat ]]; then
        start=$((51000+index*1000))
        case $index in
            0) export STACK_BIAS_MM=0 STACK_MOUNT_MM=0 ;;
            1) export STACK_BIAS_MM=2 STACK_MOUNT_MM=1 ;;
            2) export STACK_BIAS_MM=-2 STACK_MOUNT_MM=-1 ;;
        esac
    else
        start=$((61000+index*1000))
        if [[ $suite == occluded || $suite == retest ]]; then start=$((71000+index*1000)); fi
        if [[ $suite == passive ]]; then start=$((81000+index*1000)); fi
        export STACK_BIAS_MM=0 STACK_MOUNT_MM=0
    fi
    seeds=()
    for ((i=0;i<count;i++)); do seeds+=("$((start+i))"); done
    for name in "${names[@]}"; do
        case $name in
            single|prior|untreated) flags=(--no-rescan-home --no-occlusion-tracking) ;;
            improved|recovered|tuned|settled) flags=(--no-rescan-home --occlusion-tracking) ;;
            *) flags=(--rescan-home --no-occlusion-tracking) ;;
        esac
        python worklog/stack-rigid/retreat.py --front-rgb --front-profile stack --urdf track1_details/track1_reference_scripts/assets/SO101/so101.urdf --cross-view \
            --rigid-tracking "${flags[@]}" --seeds "${seeds[@]}" --out "$dest/$name$start"
    done
done
python worklog/stack-rigid/stability.py "$suite" --runs "$dest" --output "$dest/$suite.csv"
