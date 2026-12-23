#!/usr/bin/env bash
set -euo pipefail

# Pass seed numbers to run a subset. Set WANDB=1 to enable W&B logging.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(dirname -- "$script_dir")
data_dir=${DATA_DIR:-"$repo_dir/data/cifar10"}
checkpoint_dir=${CHECKPOINT_DIR:-"$repo_dir/checkpoints"}
gpu=${GPU:-0}

seeds=("$@")
if [ "$#" -eq 0 ]; then
    seeds=(0 1 2)
fi

training_args=(
    --data_dir "$data_dir"
    --gpu "$gpu"
    --method flism
    --backbone resnet50
    --pretrained True
    --rounds 100
    --num_users 100
    --frac 0.1
    --local_epochs 5
    --batch_size 64
    --lr 1e-3
    --alpha 1.0
    --kd_lambda 0.1
    --kd_temp 1.0
    --eval_interval 2
)
if [ "${WANDB:-0}" = 1 ]; then
    training_args+=(--wandb --note 'flism_resnet50_round100')
fi

for seed in "${seeds[@]}"; do
    python -u "$script_dir/main.py" "${training_args[@]}" --seed "$seed" \
        --checkpoint "$checkpoint_dir/flism_resnet50_seed${seed}_round100.pt"
done
