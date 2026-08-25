#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

EXP_NAME="${EXP_NAME:-manifeel_usb_act}"
DATASET_PATH="${DATASET_PATH:-data/usb_quan_Aug05}"
DEVICE="${DEVICE:-cuda:0}"
GPU_INDEX="${GPU_INDEX:-0}"
# Vulkan ordinal; set independently when CUDA and Vulkan enumerations differ.
GRAPHICS_DEVICE_ID="${GRAPHICS_DEVICE_ID:-${GPU_INDEX}}"
SEED="${SEED:-42}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
NUM_EVAL_EPISODES="${NUM_EVAL_EPISODES:-50}"
MAX_STEPS="${MAX_STEPS:-300}"
USE_LOW_FREQ_IMAGE="${USE_LOW_FREQ_IMAGE:-true}"
VISUAL_STREAMS="${VISUAL_STREAMS:-front=front:rgb@visual+fingertip_depth@live+tactile_saliency@live}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_PROJECT="${WANDB_PROJECT:-manifeel_act}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES is set. Do not use it with explicit Isaac Gym/Vulkan ordinals." >&2
  exit 2
fi

python Imitation/train.py \
  exp_name="${EXP_NAME}" \
  seed="${SEED}" \
  model=act \
  data=manifeel_usb \
  evaluate=manifeel_usb \
  data.dataset_path="${DATASET_PATH}" \
  data.use_low_freq_image="${USE_LOW_FREQ_IMAGE}" \
  data.visual_streams="${VISUAL_STREAMS}" \
  model.chunk_size="${CHUNK_SIZE}" \
  training.device="${DEVICE}" \
  training.num_epochs="${NUM_EPOCHS}" \
  training.batch_size="${BATCH_SIZE}" \
  training.num_workers="${NUM_WORKERS}" \
  training.eval_interval="${EVAL_INTERVAL}" \
  training.num_eval_episodes="${NUM_EVAL_EPISODES}" \
  evaluate.env.max_steps="${MAX_STEPS}" \
  "evaluate.env.isaacgym_overrides=[sim_device=cuda:${GPU_INDEX},rl_device=cuda:${GPU_INDEX},graphics_device_id=${GRAPHICS_DEVICE_ID}]" \
  wandb.project="${WANDB_PROJECT}" \
  wandb.mode="${WANDB_MODE}"
