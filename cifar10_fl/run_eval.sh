#!/usr/bin/env bash
set -euo pipefail

# Use the same DATA_DIR and CHECKPOINT_DIR as run_train.sh.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(dirname -- "$script_dir")
data_dir=${DATA_DIR:-"$repo_dir/data/cifar10"}
checkpoint_dir=${CHECKPOINT_DIR:-"$repo_dir/checkpoints"}
gpu=${GPU:-0}

seeds=("$@")
if [ "$#" -eq 0 ]; then
    seeds=(0 1 2)
fi

accuracies=()
for seed in "${seeds[@]}"; do
    result=$(python -u "$script_dir/main.py" --eval-only --gpu "$gpu" \
        --data_dir "$data_dir" \
        --checkpoint "$checkpoint_dir/flism_resnet50_seed${seed}_round100.pt")
    printf '%s\n' "$result"
    accuracy=$(awk '/^Test Accuracy: / { print $3; found = 1 } END { exit !found }' <<< "$result")
    accuracies+=("$accuracy")
done

printf '%s\n' "${accuracies[@]}" |
    awk '{ total += $1 } END { printf "Mean Top-1 Test Accuracy (%d seeds): %.2f%%\n", NR, 100 * total / NR }'
