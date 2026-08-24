#!/usr/bin/env python3
"""Replay USB demonstrations to reconstruct front-view metric scene depth.

The original demonstrations do not store socket or plug root states.  This
tool searches their missing socket XY and in-gripper plug pitch using the
recorded actions, the task's success test, and front/side RGB agreement.  It
is intentionally a separate offline utility: it does not affect training or
normal evaluation resets.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import hydra
import numpy as np
import zarr
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from manifeel.utils.usb_front_modalities import normalize_inverse_depth


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "usb_quan_Aug05"
DEPTH_KEY = "front_scene_depth_reconstructed"
VALID_KEY = "front_scene_depth_reconstructed_valid"
INITIAL_DEPTH_KEY = "front_scene_depth_initial_reconstructed"
INITIAL_VALID_KEY = "front_scene_depth_initial_reconstructed_valid"


class ReconstructionError(RuntimeError):
    """Raised for a safe, actionable reconstruction failure."""


@dataclass(frozen=True)
class Candidate:
    socket_x: float
    socket_y: float
    pitch_rad: float


@dataclass
class CandidateScore:
    candidate: Candidate
    success: bool
    rgb_loss: float
    pos_rmse_m: float
    rot_rmse_rad: float


def _repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Zarr dataset path.")
    parser.add_argument("--isaacgym-config", default="isaacgym_config_usb.yaml",
                        help="Config name under manifeel/config (default: isaacgym_config_usb.yaml).")
    parser.add_argument("--episodes", type=int, nargs="*", default=[0, 1, 2],
                        help="Zero-based episodes; debug defaults to 0 1 2.")
    parser.add_argument("--all", action="store_true", help="Process every episode (required with --write).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--debug", action="store_true", help="Write comparison video/JSON only; never changes Zarr.")
    mode.add_argument("--write", action="store_true", help="Write reconstructed depth arrays (requires --all).")
    parser.add_argument("--debug-dir", default="reconstruction_debug", help="Directory for --debug artifacts.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing reconstruction output arrays.")
    parser.add_argument("--fast-initial-depth", action="store_true",
                        help="Evaluate a configurable pitch × XY grid and write only episode-initial scene depth.")
    parser.add_argument("--fast-pitch-half-deg", type=float, default=5.0,
                        help="Fast-mode pitch half range in degrees (default: 5).")
    parser.add_argument("--fast-pitch-count", type=int, default=5,
                        help="Fast-mode number of evenly spaced pitch values (default: 5).")
    parser.add_argument("--fast-xy-half-mm", type=float, default=6.0,
                        help="Fast-mode socket X/Y offset half range in mm (default: 6).")
    parser.add_argument("--fast-xy-count", type=int, default=5,
                        help="Fast-mode number of evenly spaced X values and Y values (default: 5).")
    parser.add_argument("--batch-size", type=int, default=64, help="Parallel Isaac Gym candidates.")
    parser.add_argument("--sim-device", default="cuda:0")
    parser.add_argument("--rl-device", default="cuda:0")
    parser.add_argument("--graphics-device-id", type=int, default=0,
                        help="Vulkan physical-device ordinal, not necessarily CUDA ordinal.")
    parser.add_argument("--coarse-pitch-half-deg", type=float, default=5.0,
                        help="Coarse pitch half range in degrees (default: 5).")
    parser.add_argument("--coarse-pitch-count", type=int, default=5,
                        help="Number of evenly spaced coarse pitch values (default: 5).")
    parser.add_argument("--fine-pitch-half-deg", type=float, default=1.0,
                        help="Fine pitch half range around the coarse winner in degrees (default: 1).")
    parser.add_argument("--fine-pitch-step-deg", type=float, default=0.5,
                        help="Fine pitch step in degrees (default: 0.5).")
    parser.add_argument("--max-state-pos-rmse", type=float, default=0.02, help="State-fit threshold in metres.")
    parser.add_argument("--max-state-rot-rmse", type=float, default=0.35, help="State-fit threshold in radians.")
    parser.add_argument("--fps", type=float, default=20.0, help="Debug video FPS.")
    parser.add_argument("--near", type=float, default=0.1,
                        help="Near plane for fast-mode inverse-depth encoding (default: 0.1 m).")
    parser.add_argument("--far", type=float, default=2.0,
                        help="Far plane for fast-mode inverse-depth encoding (default: 2.0 m).")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.coarse_pitch_half_deg < 0:
        parser.error("--coarse-pitch-half-deg must be non-negative")
    if args.coarse_pitch_count < 1 or args.coarse_pitch_count % 2 == 0:
        parser.error("--coarse-pitch-count must be a positive odd integer")
    if args.fine_pitch_half_deg < 0 or args.fine_pitch_step_deg <= 0:
        parser.error("fine pitch range must be non-negative and --fine-pitch-step-deg must be positive")
    fine_intervals = 2.0 * args.fine_pitch_half_deg / args.fine_pitch_step_deg
    if not math.isclose(fine_intervals, round(fine_intervals), rel_tol=0.0, abs_tol=1e-8):
        parser.error("--fine-pitch-step-deg must evenly divide twice --fine-pitch-half-deg")
    if args.fast_pitch_half_deg < 0:
        parser.error("--fast-pitch-half-deg must be non-negative")
    if args.fast_pitch_count < 1 or args.fast_pitch_count % 2 == 0:
        parser.error("--fast-pitch-count must be a positive odd integer")
    if args.fast_xy_half_mm < 0:
        parser.error("--fast-xy-half-mm must be non-negative")
    if args.fast_xy_count < 1 or args.fast_xy_count % 2 == 0:
        parser.error("--fast-xy-count must be a positive odd integer")
    if args.near <= 0 or args.far <= args.near:
        parser.error("require 0 < --near < --far")
    if args.write and not args.all:
        parser.error("--write requires --all so output arrays are never only partially reconstructed")
    if args.overwrite and not args.write:
        parser.error("--overwrite is only meaningful with --write")
    return args


def _dataset(root_path: Path):
    try:
        root = zarr.open(str(root_path), mode="r")
    except Exception as error:
        raise ReconstructionError(f"could not open Zarr dataset {root_path}: {error}") from error
    if "data" not in root or "meta" not in root or "episode_ends" not in root["meta"]:
        raise ReconstructionError("dataset must contain data/ and meta/episode_ends")
    data = root["data"]
    required = ("front", "side", "state", "action")
    missing = [key for key in required if key not in data]
    if missing:
        raise ReconstructionError(f"dataset is missing required data key(s): {', '.join(missing)}")
    frame_count = int(data["front"].shape[0])
    if data["front"].shape != (frame_count, 256, 256, 3):
        raise ReconstructionError(f"data/front must be (T,256,256,3), got {data['front'].shape}")
    if data["side"].shape != data["front"].shape:
        raise ReconstructionError("data/side must match data/front shape for RGB fitting")
    if data["state"].shape != (frame_count, 7) or data["action"].shape[0] != frame_count:
        raise ReconstructionError("data/state must be (T,7) and data/action must share T")
    ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if ends.ndim != 1 or not len(ends) or ends[-1] != frame_count or np.any(np.diff(ends) <= 0):
        raise ReconstructionError("meta/episode_ends is invalid")
    return root, data, ends


def _episode_range(episode: int, ends: np.ndarray) -> tuple[int, int]:
    if episode < 0 or episode >= len(ends):
        raise ReconstructionError(f"episode {episode} is outside [0, {len(ends) - 1}]")
    return (0 if episode == 0 else int(ends[episode - 1]), int(ends[episode]))


def _add_depth_camera(cfg) -> None:
    """Append a front camera with identical geometry but IMAGE_DEPTH output."""
    OmegaConf.set_struct(cfg, False)
    cameras = cfg.task.env.camera_configs
    front = next((camera for camera in cameras if camera.name == "front"), None)
    if front is None:
        raise ReconstructionError("USB config does not define a front camera")
    if any(camera.name == "front_depth" for camera in cameras):
        raise ReconstructionError("config already contains a front_depth camera; choose another config")
    depth = OmegaConf.create(OmegaConf.to_container(front, resolve=True))
    depth.name = "front_depth"
    depth.image_type = "depth"
    cameras.append(depth)


def _make_task(args: argparse.Namespace):
    # Isaac Gym must be imported before isaacgymenvs.  Keeping these imports
    # local also makes ``--help`` usable on login/headless machines.
    global torch
    import isaacgym  # noqa: F401
    import torch
    from isaacgymenvs.tasks.tacsl.tacsl_task_USB import TacSLTaskUSB
    from isaacgymenvs.utils.reformat import omegaconf_to_dict

    config_dir = REPO_ROOT / "manifeel" / "config"
    config_name = Path(args.isaacgym_config).name
    cfg = hydra.compose(
        config_name=config_name,
        overrides=[
            f"num_envs={args.batch_size}",
            f"sim_device={args.sim_device}",
            f"rl_device={args.rl_device}",
            f"graphics_device_id={args.graphics_device_id}",
            "headless=true",
            "force_render=true",
        ],
    )
    _add_depth_camera(cfg)
    task = TacSLTaskUSB(
        cfg=omegaconf_to_dict(cfg.task), rl_device=str(cfg.rl_device), sim_device=str(cfg.sim_device),
        graphics_device_id=int(cfg.graphics_device_id), headless=bool(cfg.headless),
        virtual_screen_capture=False, force_render=True,
    )
    task._capture_replay_camera_images = True
    return task, cfg, config_dir


def _quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _plug_root_from_eef(eef_pos: np.ndarray, eef_quat: np.ndarray,
                        plug_length: float, socket_height: float,
                        peg_in_hand_buffer: float, pitch: float) -> np.ndarray:
    """Apply the task's exact EEF -> tip -> pitched plug-root translation chain."""
    tip_dist = (socket_height * 1.1 * peg_in_hand_buffer + plug_length * 0.8) / 2.0
    eef_to_tip_z = tip_dist - plug_length
    rotation = Rotation.from_quat(eef_quat)
    tip = eef_pos + rotation.apply([0.0, 0.0, eef_to_tip_z])
    root = tip + (rotation * Rotation.from_euler("y", pitch)).apply([0.0, 0.0, plug_length])
    return root.astype(np.float32)


def _initial_socket_xy(task, final_states: np.ndarray, pitch: float) -> np.ndarray:
    plug_length = float(task.plug_lengths[0, 0].detach().cpu())
    socket_height = float(task.socket_heights[0, 0].detach().cpu())
    buffer = float(task.cfg_task.env.peg_in_hand_buffer)
    roots = np.asarray([
        _plug_root_from_eef(state[:3], state[3:], plug_length, socket_height, buffer, pitch)
        for state in final_states
    ])
    # The task's success keypoint is socket root (insertion_frac=1), so
    # T_socket_root_to_goal is identity unless a future calibration changes it.
    return np.median(roots[:, :2], axis=0)


def _grid(center_xy: np.ndarray, xy_half: float, xy_step: float,
          pitch_center: float, pitch_half: float, pitch_step: float) -> list[Candidate]:
    offsets = np.arange(-xy_half, xy_half + xy_step * 0.25, xy_step)
    pitches = np.arange(pitch_center - pitch_half, pitch_center + pitch_half + pitch_step * 0.25, pitch_step)
    return [Candidate(float(center_xy[0] + dx), float(center_xy[1] + dy), float(pitch))
            for pitch, dx, dy in itertools.product(pitches, offsets, offsets)]


def _as_float_image(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype == np.uint8:
        return value.astype(np.float32) / 255.0
    return np.clip(value.astype(np.float32), 0.0, 1.0)


def _central_charbonnier(rendered: torch.Tensor, target: np.ndarray) -> np.ndarray:
    """Robust RGB fit in a centred socket ROI, returned once per candidate."""
    image = rendered[..., :3]
    if image.dtype == torch.uint8:
        image = image.float() / 255.0
    else:
        image = image.float().clamp(0.0, 1.0)
    target_t = torch.as_tensor(_as_float_image(target), device=image.device).unsqueeze(0)
    h, w = image.shape[1:3]
    pad_y, pad_x = int(h * 0.125), int(w * 0.125)
    diff = image[:, pad_y:h - pad_y, pad_x:w - pad_x] - target_t[:, pad_y:h - pad_y, pad_x:w - pad_x]
    return torch.sqrt(diff.square() + 1e-6).mean(dim=(1, 2, 3)).detach().cpu().numpy()


def _score_candidates(task, candidates: Sequence[Candidate], data, start: int, end: int,
                      args: argparse.Namespace) -> list[CandidateScore]:
    """Replay all candidates in fixed-size Isaac Gym batches."""
    selected = sorted({0, max(0, (end - start) // 2), end - start - 1})
    scores: list[CandidateScore] = []
    initial = np.asarray(data["state"][start], dtype=np.float32)
    socket_z = float(task.cfg_task.randomize.socket_pos_xyz_initial[2])
    action = np.asarray(data["action"][start:end], dtype=np.float32)
    recorded_state = np.asarray(data["state"][start:end], dtype=np.float32)

    for offset in range(0, len(candidates), task.num_envs):
        batch = list(candidates[offset:offset + task.num_envs])
        valid_count = len(batch)
        batch += [batch[-1]] * (task.num_envs - valid_count)
        socket = np.asarray([[item.socket_x, item.socket_y, socket_z] for item in batch], dtype=np.float32)
        pitch = np.asarray([item.pitch_rad for item in batch], dtype=np.float32)
        eef_pos = np.repeat(initial[None, :3], task.num_envs, axis=0)
        eef_quat = np.repeat(initial[None, 3:], task.num_envs, axis=0)
        task.reset_replay_candidates(torch.from_numpy(eef_pos), torch.from_numpy(eef_quat),
                                     torch.from_numpy(socket), torch.from_numpy(pitch))
        rgb_total = np.zeros(task.num_envs, dtype=np.float64)
        pos_sq, rot_sq, samples = np.zeros(task.num_envs), np.zeros(task.num_envs), 0
        success = np.zeros(task.num_envs, dtype=bool)
        for frame, action_t in enumerate(action):
            task.compute_observations()  # render the observation before action[t]
            if frame in selected:
                images = task._last_camera_images
                rgb_total += _central_charbonnier(images["front"], data["front"][start + frame])
                rgb_total += _central_charbonnier(images["side"], data["side"][start + frame])
                pos = task.fingertip_midpoint_pos.detach().cpu().numpy()
                quat = task.fingertip_midpoint_quat.detach().cpu().numpy()
                pos_sq += np.sum((pos - recorded_state[frame, :3]) ** 2, axis=1)
                rot_sq += _quat_angle(quat, recorded_state[frame, 3:]) ** 2
                samples += 1
            actions = np.repeat(action_t[None], task.num_envs, axis=0)
            task.step(torch.from_numpy(actions).to(task.device))
            success |= task._check_success().detach().cpu().numpy().astype(bool)
        for index, candidate in enumerate(batch[:valid_count]):
            scores.append(CandidateScore(
                candidate=candidate, success=bool(success[index]),
                rgb_loss=float(rgb_total[index] / max(samples * 2, 1)),
                pos_rmse_m=float(math.sqrt(pos_sq[index] / max(samples, 1))),
                rot_rmse_rad=float(math.sqrt(rot_sq[index] / max(samples, 1))),
            ))
    return scores


def _best(scores: Iterable[CandidateScore], args: argparse.Namespace) -> CandidateScore | None:
    scores = list(scores)
    if not scores:
        return None
    valid = [item for item in scores if item.success and item.pos_rmse_m <= args.max_state_pos_rmse
             and item.rot_rmse_rad <= args.max_state_rot_rmse]
    # Keep a diagnostic best candidate even if the strict state threshold is not met.
    pool = valid or [item for item in scores if item.success] or scores
    return min(pool, key=lambda item: (not item.success, item.rgb_loss, item.pos_rmse_m, item.rot_rmse_rad))


def _best_fast(scores: Iterable[CandidateScore], args: argparse.Namespace) -> CandidateScore | None:
    """Select a successful state-tracking replay without RGB scoring."""
    scores = list(scores)
    if not scores:
        return None
    valid = [item for item in scores if item.success and item.pos_rmse_m <= args.max_state_pos_rmse
             and item.rot_rmse_rad <= args.max_state_rot_rmse]
    pool = valid or [item for item in scores if item.success] or scores
    return min(pool, key=lambda item: (not item.success, item.pos_rmse_m, item.rot_rmse_rad))


def _fast_search_values(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Return fast-mode pitch degrees and symmetric socket offsets in metres."""
    pitch_degrees = np.linspace(-args.fast_pitch_half_deg, args.fast_pitch_half_deg,
                               args.fast_pitch_count)
    xy_offsets_m = np.linspace(-args.fast_xy_half_mm, args.fast_xy_half_mm,
                               args.fast_xy_count) / 1000.0
    return pitch_degrees, xy_offsets_m


def _fast_candidates(task, data, start: int, end: int, args: argparse.Namespace) -> list[Candidate]:
    """Return the configurable fast-mode pitch by socket-XY candidate grid."""
    final_states = np.asarray(data["state"][max(start, end - 10):end], dtype=np.float32)
    pitch_degrees, xy_offsets_m = _fast_search_values(args)
    candidates = []
    for pitch_deg in pitch_degrees:
        pitch = math.radians(pitch_deg)
        center = _initial_socket_xy(task, final_states, pitch)
        for offset_x, offset_y in itertools.product(xy_offsets_m, repeat=2):
            candidates.append(Candidate(float(center[0] + offset_x), float(center[1] + offset_y), pitch))
    return candidates


def _encode_scene_depth(raw_depth: np.ndarray, near: float, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Match the augment script's inverse-depth encoding with a separate mask."""
    raw_depth = np.asarray(raw_depth, dtype=np.float32)
    valid = np.isfinite(raw_depth) & (raw_depth > 0.0)
    encoded = np.zeros_like(raw_depth, dtype=np.float32)
    if np.any(valid):
        encoded[valid] = normalize_inverse_depth(raw_depth[valid], near, far)
    return encoded[..., None], valid[..., None]


def _score_fast_candidates(task, candidates: Sequence[Candidate], data, start: int, end: int,
                           args: argparse.Namespace, progress=None):
    """Replay fast candidates while rendering only their reset observation once."""
    selected = sorted({0, max(0, (end - start) // 2), end - start - 1})
    initial = np.asarray(data["state"][start], dtype=np.float32)
    action = np.asarray(data["action"][start:end], dtype=np.float32)
    recorded_state = np.asarray(data["state"][start:end], dtype=np.float32)
    socket_z = float(task.cfg_task.randomize.socket_pos_xyz_initial[2])
    original_camera_obs = bool(task.cfg_task.env.use_camera_obs)
    original_shear_force = bool(task.cfg_task.env.use_shear_force)
    scores, initial_depths, initial_rgbs = [], [], []

    try:
        # Tactile fields are irrelevant to success/state matching and costly.
        task.cfg_task.env.use_shear_force = False
        batch_count = math.ceil(len(candidates) / task.num_envs)
        for batch_index, offset in enumerate(range(0, len(candidates), task.num_envs), start=1):
            batch = list(candidates[offset:offset + task.num_envs])
            valid_count = len(batch)
            batch += [batch[-1]] * (task.num_envs - valid_count)
            socket = np.asarray([[item.socket_x, item.socket_y, socket_z] for item in batch], dtype=np.float32)
            pitch = np.asarray([item.pitch_rad for item in batch], dtype=np.float32)
            eef_pos = np.repeat(initial[None, :3], task.num_envs, axis=0)
            eef_quat = np.repeat(initial[None, 3:], task.num_envs, axis=0)

            # reset_replay_candidates ends by computing an observation.  Keep
            # cameras on for this one initial depth capture, then disable them.
            task.cfg_task.env.use_camera_obs = True
            task.reset_replay_candidates(torch.from_numpy(eef_pos), torch.from_numpy(eef_quat),
                                         torch.from_numpy(socket), torch.from_numpy(pitch))
            images = task._last_camera_images
            initial_depths.extend(images["front_depth"][:valid_count].detach().cpu().numpy().astype(np.float32))
            initial_rgbs.extend(images["front"][:valid_count].detach().cpu().numpy().copy())
            task.cfg_task.env.use_camera_obs = False

            pos_sq, rot_sq, samples = np.zeros(task.num_envs), np.zeros(task.num_envs), 0
            success = np.zeros(task.num_envs, dtype=bool)
            for frame, action_t in enumerate(action):
                if frame in selected:
                    pos = task.fingertip_midpoint_pos.detach().cpu().numpy()
                    quat = task.fingertip_midpoint_quat.detach().cpu().numpy()
                    pos_sq += np.sum((pos - recorded_state[frame, :3]) ** 2, axis=1)
                    rot_sq += _quat_angle(quat, recorded_state[frame, 3:]) ** 2
                    samples += 1
                actions = np.repeat(action_t[None], task.num_envs, axis=0)
                task.step(torch.from_numpy(actions).to(task.device))
                success |= task._check_success().detach().cpu().numpy().astype(bool)
                if progress is not None:
                    progress.set_description(f"episode replay {batch_index}/{batch_count}")
                    progress.update(1)

            for index, candidate in enumerate(batch[:valid_count]):
                scores.append(CandidateScore(
                    candidate=candidate, success=bool(success[index]), rgb_loss=0.0,
                    pos_rmse_m=float(math.sqrt(pos_sq[index] / max(samples, 1))),
                    rot_rmse_rad=float(math.sqrt(rot_sq[index] / max(samples, 1))),
                ))
    finally:
        task.cfg_task.env.use_camera_obs = original_camera_obs
        task.cfg_task.env.use_shear_force = original_shear_force
    return scores, np.asarray(initial_depths, dtype=np.float32), np.asarray(initial_rgbs)


def _search(task, data, start: int, end: int, args: argparse.Namespace):
    final_states = np.asarray(data["state"][max(start, end - 10):end], dtype=np.float32)
    coarse: list[Candidate] = []
    for pitch in np.linspace(-math.radians(args.coarse_pitch_half_deg),
                             math.radians(args.coarse_pitch_half_deg),
                             args.coarse_pitch_count):
        centre = _initial_socket_xy(task, final_states, float(pitch))
        coarse.extend(_grid(centre, .008, .002, float(pitch), 0.0, 1.0))
    coarse_scores = _score_candidates(task, coarse, data, start, end, args)
    best_coarse = _best(coarse_scores, args)
    if best_coarse is None:
        raise ReconstructionError("internal error: coarse candidate grid was empty")

    fine = _grid(np.array([best_coarse.candidate.socket_x, best_coarse.candidate.socket_y]),
                 .002, .0005, best_coarse.candidate.pitch_rad,
                 math.radians(args.fine_pitch_half_deg), math.radians(args.fine_pitch_step_deg))
    fine_scores = _score_candidates(task, fine, data, start, end, args)
    best = _best(fine_scores, args) or best_coarse
    return best, coarse_scores, fine_scores


def _depth_color(depth: np.ndarray) -> np.ndarray:
    valid = depth > 0
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid):
        values = np.clip((depth[valid] - .1) / 1.5, 0.0, 1.0)
        scaled[valid] = (255 * (1.0 - values)).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)


def _normalized_depth_color(depth: np.ndarray) -> np.ndarray:
    """False colour for an already normalized inverse-depth image."""
    return cv2.applyColorMap((np.clip(depth, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)


def _save_fast_debug(path: Path, recorded_front: np.ndarray, replayed_front: np.ndarray,
                     encoded_depth: np.ndarray, best: CandidateScore) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    panel = np.concatenate((
        _as_float_image(recorded_front)[..., ::-1] * 255.0,
        _as_float_image(replayed_front)[..., ::-1] * 255.0,
        _normalized_depth_color(encoded_depth[..., 0]),
    ), axis=1).astype(np.uint8)
    cv2.putText(panel, f"socket=({best.candidate.socket_x:.4f}, {best.candidate.socket_y:.4f}) "
                       f"pitch={math.degrees(best.candidate.pitch_rad):+.1f}deg success={best.success}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), panel):
        raise ReconstructionError(f"could not write fast debug image: {path}")


def _debug_writer(path: Path, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (768, 256))
    if not writer.isOpened():
        raise ReconstructionError(f"could not open debug video writer: {path}")
    return writer


def _replay_best(task, best: CandidateScore, data, start: int, end: int,
                 debug_path: Path | None, fps: float):
    """Replay once, returning metric Z depth and optional debug video."""
    initial = np.asarray(data["state"][start], dtype=np.float32)
    socket_z = float(task.cfg_task.randomize.socket_pos_xyz_initial[2])
    socket = np.array([[best.candidate.socket_x, best.candidate.socket_y, socket_z]], dtype=np.float32)
    # The task batch has a fixed size; duplicate the winner for unused slots.
    socket = np.repeat(socket, task.num_envs, axis=0)
    pitch = np.full(task.num_envs, best.candidate.pitch_rad, dtype=np.float32)
    task.reset_replay_candidates(
        torch.from_numpy(np.repeat(initial[None, :3], task.num_envs, axis=0)),
        torch.from_numpy(np.repeat(initial[None, 3:], task.num_envs, axis=0)),
        torch.from_numpy(socket), torch.from_numpy(pitch))
    depths = np.zeros((end - start, 256, 256, 1), dtype=np.float32)
    writer = _debug_writer(debug_path, fps) if debug_path else None
    try:
        for frame, action_t in enumerate(np.asarray(data["action"][start:end], dtype=np.float32)):
            task.compute_observations()
            images = task._last_camera_images
            depth = images["front_depth"][0].detach().cpu().numpy().astype(np.float32)
            depths[frame, ..., 0] = depth
            if writer is not None:
                real = _as_float_image(data["front"][start + frame])
                simulated = _as_float_image(images["front"][0].detach().cpu().numpy())
                panel = np.concatenate((real[..., ::-1] * 255, simulated[..., ::-1] * 255,
                                        _depth_color(depth)), axis=1).astype(np.uint8)
                cv2.putText(panel, f"frame {frame:03d}  socket=({best.candidate.socket_x:.4f}, {best.candidate.socket_y:.4f}) "
                                   f"pitch={math.degrees(best.candidate.pitch_rad):+.2f}deg",
                            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
                writer.write(panel)
            task.step(torch.from_numpy(np.repeat(action_t[None], task.num_envs, axis=0)).to(task.device))
    finally:
        if writer is not None:
            writer.release()
    return depths


def _fingerprint(cfg) -> str:
    text = OmegaConf.to_yaml(cfg, resolve=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prepare_output(root_path: Path, overwrite: bool, depth_key: str, valid_key: str):
    root = zarr.open(str(root_path), mode="a")
    data = root["data"]
    existing = [key for key in (depth_key, valid_key) if key in data]
    if existing and not overwrite:
        raise ReconstructionError(f"existing output key(s): {', '.join(existing)}; re-run with --overwrite")
    for key in existing:
        del data[key]
    front = data["front"]
    chunks = (min(front.chunks[0], front.shape[0]), 256, 256, 1)
    return root, data.create_dataset(depth_key, shape=(*front.shape[:3], 1), chunks=chunks,
                                     dtype=np.float32, compressor=front.compressor), \
        data.create_dataset(valid_key, shape=(*front.shape[:3], 1), chunks=chunks,
                            dtype=bool, compressor=front.compressor)


def main() -> None:
    args = _parse_args()
    dataset_path = _repo_path(args.dataset)
    root, data, ends = _dataset(dataset_path)
    episodes = list(range(len(ends))) if args.all else list(dict.fromkeys(args.episodes))
    for episode in episodes:
        _episode_range(episode, ends)

    depth_key = INITIAL_DEPTH_KEY if args.fast_initial_depth else DEPTH_KEY
    valid_key = INITIAL_VALID_KEY if args.fast_initial_depth else VALID_KEY
    output = _prepare_output(dataset_path, args.overwrite, depth_key, valid_key) if args.write else None
    config_dir = REPO_ROOT / "manifeel" / "config"
    reports = []
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        task, cfg, _ = _make_task(args)
        calibration = {
            "socket_root_to_goal": [0.0, 0.0, 0.0],
            "method": "TacSLTaskUSB success keypoint convention (insertion_frac=1)",
            "note": "The task defines socket-root as its goal keypoint; physical hole alignment is selected by replay success and RGB fit.",
        }
        episode_bar = tqdm(episodes, desc="episodes", unit="episode", file=sys.stderr)
        for episode in episode_bar:
            start, end = _episode_range(episode, ends)
            if args.fast_initial_depth:
                candidates = _fast_candidates(task, data, start, end, args)
                fast_pitch_degrees, fast_xy_offsets_m = _fast_search_values(args)
                replay_steps = math.ceil(len(candidates) / task.num_envs) * (end - start)
                with tqdm(total=replay_steps, desc=f"episode {episode} replay", unit="step",
                          leave=False, file=sys.stderr) as replay_bar:
                    scores, raw_depths, replayed_fronts = _score_fast_candidates(
                        task, candidates, data, start, end, args, progress=replay_bar)
                best = _best_fast(scores, args)
                if best is None:
                    raise ReconstructionError("internal error: fast candidate grid was empty")
                best_index = scores.index(best)
                encoded_depth, valid_mask = _encode_scene_depth(raw_depths[best_index], args.near, args.far)
                report = {
                    "episode": episode, "start": start, "end": end, "mode": "fast_initial_depth",
                    "best": asdict(best), "candidate_count": len(candidates),
                    "successes": int(sum(item.success for item in scores)), "rgb_scoring": False,
                    "selection": "success_then_eef_position_rmse_then_eef_rotation_rmse",
                    "pitch_degrees": fast_pitch_degrees.tolist(),
                    "xy_offsets_mm": (fast_xy_offsets_m * 1000.0).tolist(),
                    "depth_encoding": "inverse_depth_unit_range_with_zero_background",
                    "depth_near": args.near, "depth_far": args.far,
                    "asset_calibration": calibration, "config_sha256": _fingerprint(cfg),
                    "plug_length_m": float(task.plug_lengths[0, 0].detach().cpu()),
                    "socket_height_m": float(task.socket_heights[0, 0].detach().cpu()),
                }
                reports.append(report)
                episode_bar.set_postfix(successes=report["successes"],
                                        approx=not best.success, pos_mm=f"{best.pos_rmse_m * 1000.0:.1f}")
                if args.debug:
                    debug_path = _repo_path(args.debug_dir) / f"episode_{episode:03d}.png"
                    _save_fast_debug(debug_path, data["front"][start], replayed_fronts[best_index],
                                     encoded_depth, best)
                    json_path = _repo_path(args.debug_dir) / f"episode_{episode:03d}.json"
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(f"debug episode {episode}: {debug_path}")
                else:
                    _, depth_array, valid_array = output
                    repeat_shape = (end - start, *encoded_depth.shape)
                    depth_array[start:end] = np.broadcast_to(encoded_depth, repeat_shape)
                    valid_array[start:end] = np.broadcast_to(valid_mask, repeat_shape)
                    print(f"wrote initial depth for episode {episode}: {best.candidate}")
            else:
                best, coarse, fine = _search(task, data, start, end, args)
                debug_path = _repo_path(args.debug_dir) / f"episode_{episode:03d}.mp4" if args.debug else None
                depths = _replay_best(task, best, data, start, end, debug_path, args.fps)
                report = {
                    "episode": episode, "start": start, "end": end, "best": asdict(best),
                    "coarse_candidates": len(coarse), "fine_candidates": len(fine),
                    "coarse_successes": int(sum(item.success for item in coarse)),
                    "fine_successes": int(sum(item.success for item in fine)),
                    "pitch_search": {
                        "coarse_half_deg": args.coarse_pitch_half_deg,
                        "coarse_count": args.coarse_pitch_count,
                        "fine_half_deg": args.fine_pitch_half_deg,
                        "fine_step_deg": args.fine_pitch_step_deg,
                        "no_success_policy": "approximate_candidate",
                    },
                    "asset_calibration": calibration, "config_sha256": _fingerprint(cfg),
                    "plug_length_m": float(task.plug_lengths[0, 0].detach().cpu()),
                    "socket_height_m": float(task.socket_heights[0, 0].detach().cpu()),
                }
                reports.append(report)
                episode_bar.set_postfix(successes=report["fine_successes"], approx=not best.success)
                if args.debug:
                    json_path = _repo_path(args.debug_dir) / f"episode_{episode:03d}.json"
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(f"debug episode {episode}: {debug_path}")
                else:
                    _, depth_array, valid_array = output
                    depth_array[start:end] = depths
                    valid_array[start:end] = depths > 0.0
                    print(f"wrote episode {episode}: {best.candidate}")

    if args.write:
        root_write, _, _ = output
        metadata_key = "front_scene_depth_initial_reconstruction" if args.fast_initial_depth \
            else "front_scene_depth_reconstruction"
        metric = "inverse-depth [0,1] from Isaac Gym front IMAGE_DEPTH, zero background" \
            if args.fast_initial_depth else "Isaac Gym front IMAGE_DEPTH converted to positive camera-frame Z metres"
        root_write.attrs[metadata_key] = json.dumps({"version": 1, "metric": metric, "reports": reports})
        print(f"wrote data/{depth_key} and data/{valid_key} to {dataset_path}")


if __name__ == "__main__":
    try:
        main()
    except ReconstructionError as error:
        raise SystemExit(f"error: {error}")
