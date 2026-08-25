#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

DATA_CONFIG="${DATA_CONFIG:-charger_cam1}"
EVALUATE_CONFIG="${EVALUATE_CONFIG:-charger_cam1}"

EVAL_MODE="epoch"
NUM_EPOCHS=15

SEED=42

DATASET_PATH="Demos/charger/glider_multiview_new_post.hdf5"
NUM_EVAL_EPISODES="20"
EVAL_INTERVAL=15
MAX_STEPS="300"
EVAL_LAST_N_EPOCHS=3
CHARGER_POS_NOISE="0.05"
CHARGER_ROT_NOISE="10"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
EVAL_BASE_MODE="glider"
USE_LOW_FREQ_IMAGE=true
INCLUDE_CHARGER_POSE_IN_STATE="${INCLUDE_CHARGER_POSE_IN_STATE:-false}"
# USE_RGBS_SALIENCY=false
# USE_RGBS_ROBOT_ONLY=false
# USE_RGBS_OBJECT_ONLY=false
# USE_SALIENCY_AS_CAMERA=false
# DEPTH_INPUT_MODE=none
# SPATIAL_INPUT_MODE=depth_single_stream
# CAMERA_NAMES_OVERRIDE='[third_person_cam1,third_person_cam1_saliency,third_person_cam1_robot_only,third_person_cam1_object_only]'
VISUAL_INPUT_MODE=depth_single_no_scene_depth
STATE_ONLY_ACT=false
VISUAL_STREAMS='"third_person_cam1=third_person_cam1:rgb+fingertip_depth"'
STATE_INPUT_MODE=qpos_only
USE_FUTURE_CONTACT_BINS=false
USE_RGB_RECONSTRUCTION_AUX=false
RGB_RECONSTRUCTION_LOSS_MODE=saliency_weighted
RGB_RECONSTRUCTION_SALIENCY_ALPHA=10
RGB_RECONSTRUCTION_SIZE=56
WANDB_ENABLED=true
WANDB_MODE=offline

run_charger_training \
  "charger_act_glider_depth_single_no_scene_depth_lowfreq_val42" \
  "act" \
  "0"
