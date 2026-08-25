#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_repo_root() {
  local dir="${SCRIPT_DIR}"

  while [[ "${dir}" != "/" ]]; do
    if [[ -f "${dir}/Imitation/evaluate.py" ]]; then
      echo "${dir}"
      return 0
    fi
    dir="$(dirname "${dir}")"
  done

  echo "Failed to locate repo root from ${SCRIPT_DIR}" >&2
  return 1
}

REPO_ROOT="$(find_repo_root)"

default_device() {
  python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")'
}

main() {
  # Editable configuration section.
  # Keep the evaluation settings aligned with scripts/imitation/train/charger/act/train_act_charger.sh.
  local exp_name="charger_vitacformer_tac0_glider_cam1_new_chunk50_eval"
  local model_name="act"
  local data_config="charger_cam1"
  local evaluate_config="charger_cam1"
  local dataset_path="Demos/charger/glider_force_test_post.hdf5"
  local checkpoint_path="logs/charger_act_glider_rgb_fingertip_depth_lowfreq_val42/08-19-07-57/checkpoints/epoch_14_step_11520_success_0.3.pth"
  local device="${DEVICE:-$(default_device)}"
  local chunk_size="50"
  local action_head_mode="${ACTION_HEAD_MODE:-shared}"
  local num_tac_queries="0"
  local num_episodes="50"
  local max_steps="300"
  local use_low_freq_image="true"
  local charger_pos_noise="0.05"
  local charger_rot_noise="10"
  local receptacle_pos_noise="0.03"
  local receptacle_rot_noise="10"
  local glider_init_pos_noise="${GLIDER_INIT_POS_NOISE:-0.0}"
  local glider_init_rot_noise="${GLIDER_INIT_ROT_NOISE:-0.0}"
  local use_viewer="false"
  local render_cameras="true"
  local eval_base_mode="glider"
  local include_charger_pose_in_state="false"
  local include_receptacle_pose_in_state="false"
  local image_update_interval="1"
  local image_update_offset="0"
  # local USE_RGBS_SALIENCY="false"
  # local USE_SALIENCY_AS_CAMERA="false"
  # local USE_RGBS_ROBOT_ONLY="false"
  # local USE_RGBS_OBJECT_ONLY="false"
  # local depth_input_mode="${DEPTH_INPUT_MODE:-rgb_depth_fingertip_saliency}"
  # local spatial_input_mode=none
  local eval_seed="${EVAL_SEED:-42}"
  local VISUAL_INPUT_MODE="rgb_fingertip_depth"
  local visual_streams='"third_person_cam1=third_person_cam1:rgb+scene_depth+fingertip_depth"'
  local VISUAL_HISTORY_STRIDE=1
  local STATE_INPUT_MODE="qpos_only"
  # local use_future_contact_bins="${USE_FUTURE_CONTACT_BINS:-false}"
  # local future_contact_horizons="${FUTURE_CONTACT_HORIZONS:-[1,3,5,10]}"
  # local future_contact_num_bins="${FUTURE_CONTACT_NUM_BINS:-20}"
  # local future_contact_bin_edges="${FUTURE_CONTACT_BIN_EDGES:-null}"
  # local future_contact_loss_weight="${FUTURE_CONTACT_LOSS_WEIGHT:-0.05}"
  local use_rgb_reconstruction_aux="${USE_RGB_RECONSTRUCTION_AUX:-false}"
  local rgb_reconstruction_loss_mode="${RGB_RECONSTRUCTION_LOSS_MODE:-saliency_weighted}"
  local rgb_reconstruction_loss_weight="${RGB_RECONSTRUCTION_LOSS_WEIGHT:-0.05}"
  local rgb_reconstruction_size="${RGB_RECONSTRUCTION_SIZE:-56}"
  local rgb_reconstruction_saliency_alpha="${RGB_RECONSTRUCTION_SALIENCY_ALPHA:-10.0}"
  # local camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1]}"
  # local USE_FUTURE_CONTACT_AUX="false"
  # if [[ "${spatial_input_mode}" == "xyz_two_stream" ]]; then
  #   camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1,third_person_cam1_fingertips]}"
  # elif [[ "${spatial_input_mode}" == "depth_single_stream" || "${spatial_input_mode}" == "xyz_single_stream" ]]; then
  #   camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1]}"
  # elif [[ "${depth_input_mode}" == "depth_camera_fingertip_saliency" ]]; then
  #   camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1_depth,third_person_cam1_fingertips]}"
  # elif [[ "${depth_input_mode}" == "rgb_depth_fingertip_saliency" ]]; then
  #   camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1,third_person_cam1_fingertips]}"
  # elif [[ "${USE_SALIENCY_AS_CAMERA:-false}" == "true" ]]; then
  #   camera_names="${CAMERA_NAMES_OVERRIDE:-[third_person_cam1,third_person_cam1_saliency]}"
  # fi

  cd "${REPO_ROOT}"

  if [[ ! -f "${checkpoint_path}" ]]; then
    echo "Checkpoint not found: ${checkpoint_path}" >&2
    return 1
  fi

  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
  if [[ "${use_viewer}" == "true" && -z "${DISPLAY:-}" ]]; then
    echo "DISPLAY is not set. Falling back to headless evaluation." >&2
    use_viewer="false"
    render_cameras="false"
  fi
  if [[ "${use_viewer}" != "true" && -z "${DISPLAY:-}" ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
  fi

  local -a model_overrides=()
  model_overrides+=("model.chunk_size=${chunk_size}")
  if [[ "${model_name}" == "vitacformer" ]]; then
    model_overrides+=("model.num_tac_queries=${num_tac_queries}")
  elif [[ "${model_name}" == "act" ]]; then
    model_overrides+=("model.action_head_mode=${action_head_mode}")
    # model_overrides+=("model.use_future_contact_bins=${use_future_contact_bins}")
    # model_overrides+=("model.future_contact_horizons=${future_contact_horizons}")
    # model_overrides+=("model.future_contact_num_bins=${future_contact_num_bins}")
    # model_overrides+=("model.future_contact_bin_edges=${future_contact_bin_edges}")
    # model_overrides+=("model.future_contact_loss_weight=${future_contact_loss_weight}")
    model_overrides+=("model.use_rgb_reconstruction_aux=${use_rgb_reconstruction_aux}")
    model_overrides+=("model.rgb_reconstruction_loss_mode=${rgb_reconstruction_loss_mode}")
    model_overrides+=("model.rgb_reconstruction_loss_weight=${rgb_reconstruction_loss_weight}")
    model_overrides+=("model.rgb_reconstruction_size=${rgb_reconstruction_size}")
    model_overrides+=("model.rgb_reconstruction_saliency_alpha=${rgb_reconstruction_saliency_alpha}")
  fi

  if [[ -n "${visual_streams}" ]]; then
    visual_overrides+=("++data.visual_streams=${visual_streams}")
  fi

  echo "============================================================"
  echo "Starting imitation evaluation"
  echo "  exp_name: ${exp_name}"
  echo "  model: ${model_name}"
  echo "  dataset: ${dataset_path}"
  echo "  data config: ${data_config}"
  echo "  evaluate config: ${evaluate_config}"
  echo "  checkpoint: ${checkpoint_path}"
  echo "  device: ${device}"
  echo "  num_episodes: ${num_episodes}"
  echo "  use_viewer: ${use_viewer}"
  echo "  render_cameras: ${render_cameras}"
  echo "============================================================"

  python Imitation/evaluate_rgbs.py \
    exp_name="${exp_name}" \
    model="${model_name}" \
    data="${data_config}" \
    evaluate="${evaluate_config}" \
    data.dataset_path="${dataset_path}" \
    training.device="${device}" \
    evaluate.seed="${eval_seed}" \
    evaluate.env.seed="${eval_seed}" \
    evaluate.checkpoint_path="${checkpoint_path}" \
    evaluate.num_episodes="${num_episodes}" \
    evaluate.env.base_mode="${eval_base_mode:-auto}" \
    evaluate.env.max_steps="${max_steps}" \
    evaluate.env.use_viewer="${use_viewer}" \
    evaluate.env.render_cameras="${render_cameras}" \
    evaluate.env.rand_dict.charger_pos="${charger_pos_noise}" \
    evaluate.env.rand_dict.charger_rot="${charger_rot_noise}" \
    evaluate.env.rand_dict.receptacle_pos="${receptacle_pos_noise}" \
    evaluate.env.rand_dict.receptacle_rot="${receptacle_rot_noise}" \
    ++evaluate.env.rand_dict.glider_init_pos="${glider_init_pos_noise}" \
    ++evaluate.env.rand_dict.glider_init_rot="${glider_init_rot_noise}" \
    "${model_overrides[@]}" \
    ++data.use_low_freq_image="${use_low_freq_image}" \
    ++evaluate.action_diff_stats=false \
    ++evaluate.debug_processed_tactile=false \
    ++evaluate.tactile_ablation="none" \
    ++evaluate.vt_attn_maps=false \
    ++evaluate.vt_attn_interval=50 \
    ++evaluate.vt_attn_output_dir=outputs/vt_attn_maps_rand2_chunk50 \
    ++evaluate.vt_attn_alpha=0.5 \
    ++evaluate.modality_attn_scores=false \
    ++evaluate.modality_attn_interval=50 \
    ++evaluate.modality_attn_output_dir=outputs/modality_attn_scores/cam1_addstate/ \
    ++data.include_charger_pose_in_state="${include_charger_pose_in_state}" \
    ++data.include_receptacle_pose_in_state="${include_receptacle_pose_in_state}" \
    ++data.image_update_interval="${image_update_interval}" \
    ++data.image_update_offset="${image_update_offset:-0}" \
    ++evaluate.show_policy_input_view=true \
    ++data.visual_input_mode=${VISUAL_INPUT_MODE} \
    ++data.visual_history_stride=${VISUAL_HISTORY_STRIDE} \
    ++data.state_input_mode=${STATE_INPUT_MODE:-full} \
    "${visual_overrides[@]}"
    # ++data.use_future_contact_bins="${use_future_contact_bins}" \
    # ++data.future_contact_horizons="${future_contact_horizons}" \
    # ++data.future_contact_num_bins="${future_contact_num_bins}" \
    # ++data.future_contact_bin_edges="${future_contact_bin_edges}" \
    # data.camera_names="${camera_names}"
    # ++data.depth_input_mode="${depth_input_mode}" \
    # ++data.spatial_input_mode="${spatial_input_mode}" \
    # ++data.use_rgbs_saliency="${USE_RGBS_SALIENCY:-false}" \
    # ++data.use_saliency_as_camera="${USE_SALIENCY_AS_CAMERA:-false}" \
    # ++data.use_rgbs_robot_only="${USE_RGBS_ROBOT_ONLY:-false}" \
    # ++data.use_rgbs_object_only="${USE_RGBS_OBJECT_ONLY:-false}" \
    # ++data.use_future_contact_aux="${USE_FUTURE_CONTACT_AUX:-false}" \
    # ++model.use_future_contact_aux="${USE_FUTURE_CONTACT_AUX:-false}" \
    # ++data.future_contact_horizons=[1,3,5,10] \
    # ++model.future_contact_horizons=[1,3,5,10] \
}

main "$@"
