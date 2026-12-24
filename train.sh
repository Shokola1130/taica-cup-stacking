#!/usr/bin/env bash
set -euo pipefail
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
ds="datasets/private/cup-native-strict82-82220"
run="act-cup-native-82220-fixed100"
lerobot-train --dataset.repo_id=private/cup-native-strict82-82220 --dataset.root="$PWD/$ds" --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --steps=12000 --save_freq=2000 --log_freq=100 --batch_size=8 --seed=65536 --output_dir="outputs/train/$run" --job_name="$run" --wandb.enable=false --policy.push_to_hub=false
candidate=act-cup-strict82-finetune24k
checkpoint="$PWD/outputs/train/$run/checkpoints/012000/pretrained_model"
lerobot-train --policy.path="$checkpoint" --policy.device=cuda --policy.push_to_hub=false --dataset.repo_id=private/cup-native-strict82-82220 --dataset.root="$PWD/$ds" --dataset.video_backend=pyav --steps=24000 --save_freq=8000 --log_freq=100 --batch_size=8 --seed=65537 --output_dir="outputs/train/$candidate" --job_name="$candidate" --wandb.enable=false
