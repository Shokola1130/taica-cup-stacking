# TAICA Physical AI: ACT Cup Stacking

Reproducibility package for simulated Franka cup stacking in the 2026 Physical AI course. This repository contains the experiment modifications and scripts, not course credentials, personal records, or proprietary user files.

## Verified environment and data collection

- Course upstream: https://github.com/HCIS-Lab/physical-ai26-course-project
- Course revision: `60e3e6ec4c347115e1da25fcbc75410c79f1bafd`
- LeIsaac revision: `24d3bcd3f1e4585740fc79921782c41617237812`
- Official VM: Isaac Sim 5.1 / Isaac Lab 2.3.2; L40S; CUDA-enabled PyTorch 2.7.0+cu128.
- Official evaluator SHA-256: `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

Follow the upstream installation instructions for the course simulator on a supported GPU. Apply the included data-collection patch only; the official grader is unmodified.

```sh
git clone https://github.com/HCIS-Lab/physical-ai26-course-project.git course
cd course
git checkout --detach 60e3e6ec4c347115e1da25fcbc75410c79f1bafd
git apply --check ../course-changes.patch
git apply ../course-changes.patch
printf '%s  %s\n' 5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf eval/cup_stacking_eval.py | sha256sum -c -
# After setting up the native course simulator environment:
python -u scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --seed 82220 --num_demos 150 --num_envs 5 --device cuda --headless --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id private/cup-native-train-82220
```

The original collection recorded 89 episodes from 150 attempts. Offline filtering removed seven unstable/nonconforming episodes, leaving 82 valid demonstrations / 48,790 frames. To reproduce filtering and training, use the following from the course directory with LeRobot installed:

```sh
python ../filter_dataset.py datasets/private/cup-native-train-82220 datasets/private/cup-native-strict82-82220
python ../verify_rollout_data_pyav.py datasets/private/cup-native-strict82-82220 --require-minimum 40
bash ../train.sh
```

The filtering script reproduces the exact seven episode indices removed for the archived seed-82220 collection. For a newly generated dataset, perform the independent audit and derive exclusions from its actual validation results, because simulator execution may not be deterministic.

## Evaluation

```sh
# Development: use this seed for tuning only.
bash ../evaluate.sh outputs/train/act-cup-native-82220-fixed100/checkpoints/012000/pretrained_model 100 17699 10
# Frozen original model, initial held-out evaluation.
bash ../evaluate.sh outputs/train/act-cup-native-82220-fixed100/checkpoints/012000/pretrained_model 100 26012173 50
```

## Verified final results

The initial 12,000-step ACT model recorded 2/50 (4.0%) official successes on holdout seed 26012173. The continuation model was trained for 24,000 additional optimization steps from the initial checkpoint, with a fresh optimizer (seed 65537). Its development scores were 4/10, 0/10 and 0/10 at execution horizons 100, 25 and 10 respectively. The horizon-100 model was selected using development performance, before the independent holdout.

| Run | Seed | Success |
|---|---:|---:|
| Initial model, horizon 100 | 26012173 | 2/50 (4%) |
| Selected continuation model, horizon 100 | 26012174 | 15/50 (30%) |
| Diagnostic run, selected model | 17699 | 4/10 |

The independent holdout seeds differ; the observed increase is not a paired causal estimate. All official numerical scores use the unmodified evaluator. Scripted demonstrations are not considered successful learned-policy rollouts.

```sh
# Development (pre-selection only):
for h in 100 25 10; do
  bash ../evaluate.sh outputs/train/act-cup-strict82-finetune24k/checkpoints/024000/pretrained_model "$h" 17699 10
done
# Final independent holdout (never used for selection):
bash ../evaluate.sh outputs/train/act-cup-strict82-finetune24k/checkpoints/024000/pretrained_model 100 26012174 50
# Optional diagnostic: place the separate diagnostic copy beside upstream rollout.py.
cp ../rollout_cup_diagnostic.py scripts/rollout_cup_diagnostic.py
CUP_DIAGNOSTIC_DIR="$PWD/outputs/diagnostic" python -u scripts/rollout_cup_diagnostic.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/act-cup-strict82-finetune24k/checkpoints/024000/pretrained_model --policy_action_horizon=100 --enable_cameras --headless --device=cuda --num_envs=5 --eval_rounds=10 --seed=17699
```

The diagnostic script records real front/wrist RGB frames every 60 policy steps and cup positions every six steps, without altering the evaluator. It is distinct from the official holdout. The diagnostic recorded four successes; five failures showed no 0.035 m rise above the early minimum blue-cup height, while one lifted and failed.

## License

Upstream copyright and MIT license are preserved. See LICENSE. Course simulator assets and dependencies retain their original licenses.
