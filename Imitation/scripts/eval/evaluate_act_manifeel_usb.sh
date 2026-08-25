#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to an ACT checkpoint.}"
DATASET_PATH="${DATASET_PATH:-data/usb_quan_Aug05}"
DEVICE="${DEVICE:-cuda:0}"
GPU_INDEX="${GPU_INDEX:-0}"
GRAPHICS_DEVICE_ID="${GRAPHICS_DEVICE_ID:-${GPU_INDEX}}"
EVAL_SEED="${EVAL_SEED:-42}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
NUM_EPISODES="${NUM_EPISODES:-50}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-300}"
USE_LOW_FREQ_IMAGE="${USE_LOW_FREQ_IMAGE:-true}"
USE_VIEWER="${USE_VIEWER:-false}"
VISUAL_STREAMS="${VISUAL_STREAMS:-front=front:rgb@visual+fingertip_depth@live+tactile_saliency@live}"

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES is set. Do not use it with explicit Isaac Gym/Vulkan ordinals." >&2
  exit 2
fi

python Imitation/evaluate_rgbs.py \
  exp_name=manifeel_usb_act_eval \
  model=act \
  data=manifeel_usb \
  evaluate=manifeel_usb \
  data.dataset_path="${DATASET_PATH}" \
  data.use_low_freq_image="${USE_LOW_FREQ_IMAGE}" \
  "data.visual_streams='${VISUAL_STREAMS}'" \
  model.chunk_size="${CHUNK_SIZE}" \
  training.device="${DEVICE}" \
  evaluate.seed="${EVAL_SEED}" \
  evaluate.checkpoint_path="${CHECKPOINT_PATH}" \
  evaluate.num_episodes="${NUM_EPISODES}" \
  evaluate.env.num_envs="${NUM_ENVS}" \
  evaluate.env.max_steps="${MAX_STEPS}" \
  evaluate.env.use_viewer="${USE_VIEWER}" \
  "evaluate.env.isaacgym_overrides=[\"sim_device=cuda:${GPU_INDEX}\",\"rl_device=cuda:${GPU_INDEX}\",\"graphics_device_id=${GRAPHICS_DEVICE_ID}\"]"
