#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo "Usage: evaluate.sh CHECKPOINT HORIZON SEED TRIALS" >&2; exit 2; }
test "$(sha256sum eval/cup_stacking_eval.py | cut -d' ' -f1)" = 5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path="$1" --policy_action_horizon="$2" --enable_cameras --headless --device=cuda --num_envs=5 --eval_rounds="$4" --seed="$3"
