#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_repo_root() {
  local dir="${SCRIPT_DIR}"

  while [[ "${dir}" != "/" ]]; do
    if [[ -f "${dir}/Imitation/train.py" ]]; then
      echo "${dir}"
      return 0
    fi
    dir="$(dirname "${dir}")"
  done

  echo "Failed to locate repo root from ${SCRIPT_DIR}" >&2
  return 1
}

REPO_ROOT="$(find_repo_root)"
source "${SCRIPT_DIR}/../wandb_common.sh"

default_device() {
  python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")'
}

run_charger_training() {
  local default_exp_name="$1"
  local model_name="$2"
  local num_tac_queries="$3"
  shift 3
  local -a extra_overrides=("$@")

  local exp_name="${EXP_NAME:-${default_exp_name}}"
  local data_config="${DATA_CONFIG:-default}"
  local evaluate_config="${EVALUATE_CONFIG:-default}"
  local dataset_path="${DATASET_PATH:-Demos/charger/glider.hdf5}"
  local eval_env_config="${EVAL_ENV_CONFIG:-}"
  local device="${DEVICE:-$(default_device)}"
  local seed="${SEED:-42}"

  local train_ratio="${TRAIN_RATIO:-0.9}"
  local val_ratio="${VAL_RATIO:-0.1}"
  local num_epochs="${NUM_EPOCHS:-15}"
  local eval_mode="${EVAL_MODE:-epoch}"
  local eval_interval="${EVAL_INTERVAL:-${EVAL_FREQ:-1}}"
  local eval_last_n_epochs="${EVAL_LAST_N_EPOCHS:-0}"
  local num_eval_episodes="${NUM_EVAL_EPISODES:-50}"
  local final_eval="${FINAL_EVAL:-true}"
  local batch_size="${BATCH_SIZE:-32}"
  local num_workers="${NUM_WORKERS:-4}"
  local early_stopping_patience="${EARLY_STOPPING_PATIENCE:-100}"
  local max_steps="${MAX_STEPS:-500}"
  local charger_pos_noise="${CHARGER_POS_NOISE:-0.05}"
  local charger_rot_noise="${CHARGER_ROT_NOISE:-10}"
  local receptacle_pos_noise="${RECEPTACLE_POS_NOISE:-0.05}"
  local receptacle_rot_noise="${RECEPTACLE_ROT_NOISE:-10}"
  local wandb_enabled="${WANDB_ENABLED:-true}"
  local wandb_mode="${WANDB_MODE:-online}"
  local method_variant
  method_variant="$(wandb_method_variant "${model_name}" "${num_tac_queries}")"
  local data_variant
  data_variant="$(wandb_data_variant "${data_config}" "${dataset_path}" "${exp_name}")"
  local experiment_purpose="${WANDB_PURPOSE:-$(wandb_experiment_purpose "${data_variant}")}"

  local wandb_project="${WANDB_PROJECT:-hwdex}"
  local wandb_entity="${WANDB_ENTITY:-}"
  local wandb_job_type="${WANDB_JOB_TYPE:-train}"
  # local wandb_name="${WANDB_NAME:-${method_variant}-${data_variant}-s${seed}}"
  local wandb_name="${exp_name}"
  local wandb_group="${WANDB_GROUP:-charger/imitation/${experiment_purpose}}"
  local wandb_tags="${WANDB_TAGS:-$(wandb_default_tags "charger" "${model_name}" "${num_tac_queries}" "${data_variant}" "${experiment_purpose}")}"

  local use_low_freq_image="${USE_LOW_FREQ_IMAGE:-false}"
  local chunk_size="${CHUNK_SIZE:-100}"
  local action_head_mode="${ACTION_HEAD_MODE:-shared}"
  local eval_base_mode="${EVAL_BASE_MODE:-auto}"
  local include_charger_pose_in_state="${INCLUDE_CHARGER_POSE_IN_STATE:-false}"
  local state_input_mode="${STATE_INPUT_MODE:-full}"
  local image_update_interval="${IMAGE_UPDATE_INTERVAL:-1}"
  local visual_input_mode="${VISUAL_INPUT_MODE:-rgb}"
  local visual_base_camera="${VISUAL_BASE_CAMERA:-third_person_cam1}"
  local visual_streams="${VISUAL_STREAMS:-}"
  local use_rgb_reconstruction_aux="${USE_RGB_RECONSTRUCTION_AUX:-false}"
  local rgb_reconstruction_loss_mode="${RGB_RECONSTRUCTION_LOSS_MODE:-uniform}"
  local rgb_reconstruction_loss_weight="${RGB_RECONSTRUCTION_LOSS_WEIGHT:-0.05}"
  local rgb_reconstruction_size="${RGB_RECONSTRUCTION_SIZE:-56}"
  local rgb_reconstruction_saliency_alpha="${RGB_RECONSTRUCTION_SALIENCY_ALPHA:-10.0}"

  cd "${REPO_ROOT}"

  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
  if [[ -z "${DISPLAY:-}" ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
  fi

  echo "============================================================"
  echo "Starting imitation training"
  echo "  exp_name: ${exp_name}"
  echo "  model: ${model_name}"
  echo "  dataset: ${dataset_path}"
  echo "  data config: ${data_config}"
  echo "  evaluate config: ${evaluate_config}"
  echo "  device: ${device}"
  echo "  num_tac_queries: ${num_tac_queries}"
  echo "  eval_mode: ${eval_mode}"
  echo "  eval_interval: ${eval_interval}"
  echo "  eval_last_n_epochs: ${eval_last_n_epochs}"
  echo "  final_eval: ${final_eval}"
  echo "  wandb_enabled: ${wandb_enabled}"
  echo "  wandb_mode: ${wandb_mode}"
  echo "  wandb_project: ${wandb_project}"
  echo "  wandb_job_type: ${wandb_job_type}"
  echo "  wandb_group: ${wandb_group}"
  echo "  wandb_name: ${wandb_name}"
  echo "  wandb_tags: ${wandb_tags}"
  echo "  visual_input_mode: ${visual_input_mode}"
  echo "  visual_base_camera: ${visual_base_camera}"
  echo "  state_input_mode: ${state_input_mode}"
  echo "  action_head_mode: ${action_head_mode}"
  if [[ "${model_name}" == "act" ]]; then
    echo "  use_rgb_reconstruction_aux: ${use_rgb_reconstruction_aux}"
    if [[ "${use_rgb_reconstruction_aux}" == "true" ]]; then
      echo "  rgb_reconstruction_loss_mode: ${rgb_reconstruction_loss_mode}"
      echo "  rgb_reconstruction_size: ${rgb_reconstruction_size}"
    fi
  fi
  if [[ -n "${visual_streams}" ]]; then
    echo "  visual_streams: ${visual_streams}"
  fi
  echo "============================================================"

  local -a model_overrides=()
  model_overrides+=("model.chunk_size=${chunk_size}")
  if [[ "${model_name}" == "vitacformer" ]]; then
    model_overrides+=("model.num_tac_queries=${num_tac_queries}")
  elif [[ "${model_name}" == "act" ]]; then
    model_overrides+=("model.action_head_mode=${action_head_mode}")
    model_overrides+=("model.use_rgb_reconstruction_aux=${use_rgb_reconstruction_aux}")
    model_overrides+=("model.rgb_reconstruction_loss_mode=${rgb_reconstruction_loss_mode}")
    model_overrides+=("model.rgb_reconstruction_loss_weight=${rgb_reconstruction_loss_weight}")
    model_overrides+=("model.rgb_reconstruction_size=${rgb_reconstruction_size}")
    model_overrides+=("model.rgb_reconstruction_saliency_alpha=${rgb_reconstruction_saliency_alpha}")
  fi

  local -a eval_overrides=()
  if [[ -n "${eval_env_config}" ]]; then
    eval_overrides+=("evaluate/env=${eval_env_config}")
  fi

  local -a wandb_overrides=(
    "wandb.enabled=${wandb_enabled}"
    "wandb.mode=${wandb_mode}"
    "wandb.project=${wandb_project}"
    "wandb.job_type=${wandb_job_type}"
    "wandb.group=${wandb_group}"
    "wandb.tags=[${wandb_tags}]"
  )
  if [[ -n "${wandb_entity}" ]]; then
    wandb_overrides+=("wandb.entity=${wandb_entity}")
  fi
  if [[ -n "${wandb_name}" ]]; then
    wandb_overrides+=("wandb.name=${wandb_name}")
  fi

  local -a visual_overrides=(
    "++data.visual_input_mode=${visual_input_mode}"
    "++data.visual_base_camera=${visual_base_camera}"
  )
  if [[ -n "${visual_streams}" ]]; then
    visual_overrides+=("++data.visual_streams=${visual_streams}")
  fi

  python Imitation/train.py \
    exp_name="${exp_name}" \
    seed="${seed}" \
    model="${model_name}" \
    data="${data_config}" \
    evaluate="${evaluate_config}" \
    data.dataset_path="${dataset_path}" \
    data.train_ratio="${train_ratio}" \
    data.val_ratio="${val_ratio}" \
    "${model_overrides[@]}" \
    training.device="${device}" \
    training.num_epochs="${num_epochs}" \
    training.eval_mode="${eval_mode}" \
    training.eval_interval="${eval_interval}" \
    training.eval_last_n_epochs="${eval_last_n_epochs}" \
    training.num_eval_episodes="${num_eval_episodes}" \
    training.final_eval="${final_eval}" \
    training.batch_size="${batch_size}" \
    training.num_workers="${num_workers}" \
    training.early_stopping_patience="${early_stopping_patience}" \
    "${wandb_overrides[@]}" \
    "${eval_overrides[@]}" \
    evaluate.env.base_mode="${eval_base_mode:-auto}" \
    evaluate.env.max_steps="${max_steps}" \
    evaluate.env.rand_dict.charger_pos="${charger_pos_noise}" \
    evaluate.env.rand_dict.charger_rot="${charger_rot_noise}" \
    evaluate.env.rand_dict.receptacle_pos="${receptacle_pos_noise}" \
    evaluate.env.rand_dict.receptacle_rot="${receptacle_rot_noise}" \
    ++data.use_low_freq_image="${use_low_freq_image}" \
    ++data.include_charger_pose_in_state="${include_charger_pose_in_state}" \
    ++data.state_input_mode="${state_input_mode}" \
    ++data.image_update_interval="${image_update_interval}" \
    ++data.image_update_offset="${IMAGE_UPDATE_OFFSET:-0}" \
    "${visual_overrides[@]}" \
    "${extra_overrides[@]}"
}
