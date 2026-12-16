#!/usr/bin/env bash
# From the repository root on a SAPIEN host with the course assets.
set -euo pipefail
suite=${1:?Choose first or confirm}
dest=${2:?Supply a new output directory}
case "$suite" in
  first) starts=(12000 12300 12600); count=200; prefix="" ;;
  confirm) starts=(21000 22000 23000); count=300; prefix=confirm ;;
  *) echo "Unknown suite" >&2; exit 2 ;;
esac
export PYTHONPATH=".:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$dest"
for index in 0 1 2; do
    first=${starts[$index]}
    seeds=()
    for ((i=0;i<count;i++)); do seeds+=("$((first+i))"); done
    case $index in
        0) evaluator=(python -m track1.evaluate_stack) ;;
        1) evaluator=(env BIAS_DIRECTION=forward python worklog/front-real/perturb.py stack) ;;
        2) evaluator=(env BIAS_DIRECTION=reverse python worklog/front-real/perturb.py stack) ;;
    esac
    for tag in before after; do
        if [[ $tag == before ]]; then flag=--no-rigid-tracking; else flag=--rigid-tracking; fi
        "${evaluator[@]}" --front-profile stack --urdf track1_details/track1_reference_scripts/assets/SO101/so101.urdf --front-rgb --cross-view --rescan-home "$flag" \
            --seeds "${seeds[@]}" --out "$dest/$prefix$tag$first"
    done
done
python worklog/stack-rigid/paired.py "$suite" --runs "$dest" --output "$dest/$suite.csv"
