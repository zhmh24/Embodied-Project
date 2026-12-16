#!/usr/bin/env bash
# Run one group at a time. No post-selection, fixed starts or simulator pose inputs.
set -euo pipefail
suite=${1:?Choose stress, encoder, heldout or final}
dest=${2:?Supply a new output directory}
case "$suite" in
  stress) starts=(28000 29000 30000); count=300; names=(extra); export STACK_ENCODER=0 ;;
  encoder) starts=(32000 33000 34000); count=100; names=(original tracked); export STACK_ENCODER=1 ;;
  heldout) starts=(41000 42000 43000); count=300; names=(control follow); export STACK_ENCODER=1 ;;
  final) starts=(51000 52000 53000); count=200; names=(reference final); export STACK_ENCODER=1 ;;
  *) echo "Unknown suite" >&2; exit 2 ;;
esac
export PYTHONPATH=".:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export STACK_CONDITION=degraded
mkdir -p "$dest"
for index in 0 1 2; do
    first=${starts[$index]}
    seeds=()
    for ((i=0;i<count;i++)); do seeds+=("$((first+i))"); done
    case $index in
        0) export STACK_BIAS_MM=0 STACK_MOUNT_MM=0 ;;
        1) export STACK_BIAS_MM=2 STACK_MOUNT_MM=1 ;;
        2) export STACK_BIAS_MM=-2 STACK_MOUNT_MM=-1 ;;
    esac
    for tag in "${names[@]}"; do
        case "$tag" in
            original|control|reference) flag=--no-rigid-tracking ;;
            *) flag=--rigid-tracking ;;
        esac
        python worklog/stack-rigid/stress.py --front-profile stack --urdf track1_details/track1_reference_scripts/assets/SO101/so101.urdf --front-rgb --cross-view \
            --rescan-home "$flag" --seeds "${seeds[@]}" --out "$dest/$tag$first"
    done
done
if [[ $suite == stress ]]; then checker=stress_results; else checker=paired; fi
python "worklog/stack-rigid/$checker.py" "$suite" --runs "$dest" --output "$dest/$suite.csv"
