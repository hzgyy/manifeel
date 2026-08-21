#!/usr/bin/env python3
"""Add front-view fingertip depth and RGB-S-style tactile saliency to a Zarr dataset.

The script is intentionally offline: it uses the recorded fingertip-midpoint
pose, the USB task camera configuration, and the Franka/GelSight URDF. It does
not create an Isaac Gym simulation or replay object physics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import yaml
import zarr
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_triangle import RayMeshIntersector
from urdfpy import URDF
from manifeel.utils.usb_front_modalities import USBFrontModalityRenderer


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "usb_quan_Aug05"
DEFAULT_TASK_CONFIG = REPO_ROOT / "manifeel" / "config" / "task" / "TacSLTaskUSB.yaml"
DEFAULT_URDF = (
    REPO_ROOT.parent
    / "manifeel-isaacgymenvs"
    / "assets"
    / "tacsl"
    / "urdf"
    / "tacsl_franka_gelsight_r15.urdf"
)
DEPTH_KEY = "front_fingertip_depth"
SALIENCY_KEY = "front_tactile_saliency"
TEMP_PREFIX = "__front_modalities_tmp_"
EPSILON = 1e-8


class AugmentationError(RuntimeError):
    """Raised when a dataset cannot be augmented safely."""


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _transform(position: Iterable[float], quaternion_xyzw: Iterable[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _load_usb_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("env"), dict):
        raise AugmentationError(f"{path} is not a TacSL task YAML with an env section")
    return config


def _front_camera(config: Dict[str, Any]) -> Dict[str, Any]:
    for camera in config["env"].get("camera_configs", []):
        if camera.get("name") == "front":
            if camera.get("is_body_camera"):
                raise AugmentationError("front camera must have a fixed world pose for offline augmentation")
            return camera
    raise AugmentationError("task YAML does not define a front camera")


def _camera_projector(camera: Dict[str, Any]) -> Tuple[np.ndarray, float, float, float, float, int, int]:
    height, width = (int(value) for value in camera["image_size"])
    fov_x = math.radians(float(camera["horizontal_fov"]))
    fx = width / (2.0 * math.tan(fov_x / 2.0))
    # Isaac Gym's cameras use square pixels; horizontal FOV therefore determines fy too.
    fy = fx
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    world_from_camera = _transform(*camera["camera_pose"])
    return np.linalg.inv(world_from_camera), fx, fy, cx, cy, height, width


def _project_points(
    points_world: np.ndarray,
    camera_from_world: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project points using Isaac Gym's camera convention (+X forward, +Y left, +Z up)."""
    points_camera = _transform_points(camera_from_world, points_world)
    depth = points_camera[:, 0]
    valid = depth > EPSILON
    pixels = np.full((len(points_world), 2), np.nan, dtype=np.float32)
    pixels[valid, 0] = cx - fx * points_camera[valid, 1] / depth[valid]
    pixels[valid, 1] = cy - fy * points_camera[valid, 2] / depth[valid]
    return pixels, depth.astype(np.float32), valid


def _relative_link_transforms(robot: URDF, gripper_width: float) -> Dict[str, np.ndarray]:
    link_names = (
        "panda_fingertip_centered",
        "elastomer_right",
        "elastomer_tip_left",
        "elastomer_tip_right",
    )
    missing = [name for name in link_names if name not in robot.link_map]
    if missing:
        raise AugmentationError(f"URDF is missing expected USB links: {', '.join(missing)}")
    fk = robot.link_fk(
        cfg={
            "panda_finger_joint1": gripper_width,
            "panda_finger_joint2": gripper_width,
        }
    )
    centered = fk[robot.link_map["panda_fingertip_centered"]]
    centered_from_world = np.linalg.inv(centered)
    return {name: centered_from_world @ fk[robot.link_map[name]] for name in link_names[1:]}


def _generate_right_taxels(robot: URDF, relative_links: Dict[str, np.ndarray], rows: int, cols: int) -> np.ndarray:
    """Reproduce TacSL's mesh-ray tactile-point generation for elastomer_right."""
    mesh = robot.link_map["elastomer_right"].visuals[0].geometry.mesh.meshes[0]
    elastomer_dims = np.diff(mesh.bounds, axis=0).squeeze()
    slim_axis = int(np.argmin(elastomer_dims))
    tip_in_elastomer = np.linalg.inv(relative_links["elastomer_right"]) @ relative_links["elastomer_tip_right"]

    plane_axes = [axis for axis in range(3) if axis != slim_axis]
    div_sizes = (elastomer_dims[plane_axes] - 0.006) / (np.asarray((rows, cols)) + 1.0)
    spacing = float(np.min(div_sizes))
    center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0

    coordinate_values = []
    division_index = 0
    for axis in range(3):
        if axis == slim_axis:
            coordinate_values.append([np.sign(tip_in_elastomer[axis, 3])])
            continue
        n_divisions = (rows, cols)[division_index]
        values = np.linspace(
            center[axis] - spacing * (n_divisions + 1.0) / 2.0,
            center[axis] + spacing * (n_divisions + 1.0) / 2.0,
            n_divisions + 2,
        )[1:-1]
        coordinate_values.append(values)
        division_index += 1

    ray_origins = np.asarray(list(itertools.product(*coordinate_values)), dtype=np.float64)
    ray_direction = np.zeros(3, dtype=np.float64)
    ray_direction[slim_axis] = -np.sign(tip_in_elastomer[slim_axis, 3])
    _, ray_indices, locations = RayMeshIntersector(mesh).intersects_id(
        ray_origins,
        np.tile(ray_direction, (len(ray_origins), 1)),
        return_locations=True,
        multiple_hits=False,
    )
    if len(ray_indices) != rows * cols:
        raise AugmentationError(
            f"TacSL taxel generation found {len(ray_indices)} points, expected {rows * cols}"
        )
    return locations[ray_indices.argsort()].astype(np.float32)


def _draw_max(canvas: np.ndarray, u: float, v: float, value: float, sigma: float) -> None:
    radius = int(math.ceil(3.0 * sigma))
    x0, x1 = max(0, int(math.floor(u)) - radius), min(canvas.shape[1], int(math.floor(u)) + radius + 1)
    y0, y1 = max(0, int(math.floor(v)) - radius), min(canvas.shape[0], int(math.floor(v)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - u
    ys = np.arange(y0, y1, dtype=np.float32) - v
    response = value * np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
    np.maximum(canvas[y0:y1, x0:x1], response, out=canvas[y0:y1, x0:x1])


def _draw_signed_max_abs(canvas: np.ndarray, u: float, v: float, value: float, sigma: float) -> None:
    radius = int(math.ceil(3.0 * sigma))
    x0, x1 = max(0, int(math.floor(u)) - radius), min(canvas.shape[1], int(math.floor(u)) + radius + 1)
    y0, y1 = max(0, int(math.floor(v)) - radius), min(canvas.shape[0], int(math.floor(v)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - u
    ys = np.arange(y0, y1, dtype=np.float32) - v
    response = value * np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
    patch = canvas[y0:y1, x0:x1]
    np.copyto(patch, response, where=np.abs(response) > np.abs(patch))


def _normalized_inverse_depth(depth: float, near: float, far: float) -> float:
    clipped = min(max(depth, near), far)
    # Near points have the largest cue, normalized in inverse-depth space.
    return (1.0 / clipped - 1.0 / far) / (1.0 / near - 1.0 / far)


def _render_depth(
    tip_pixels: np.ndarray,
    tip_depths: np.ndarray,
    tip_valid: np.ndarray,
    height: int,
    width: int,
    near: float,
    far: float,
    sigma: float,
) -> np.ndarray:
    output = np.zeros((height, width), dtype=np.float32)
    for pixel, depth, valid in zip(tip_pixels, tip_depths, tip_valid):
        if valid:
            _draw_max(output, float(pixel[0]), float(pixel[1]), _normalized_inverse_depth(float(depth), near, far), sigma)
    return output[..., None]


def _render_saliency(
    taxel_pixels: np.ndarray,
    taxel_valid: np.ndarray,
    force_field: np.ndarray,
    height: int,
    width: int,
    normal_limit: float,
    shear_x_limit: float,
    shear_y_limit: float,
    normal_gamma: float,
    shear_gamma: float,
    contact_threshold: float,
    sigma_min: float,
    sigma_max: float,
) -> np.ndarray:
    output = np.zeros((height, width, 3), dtype=np.float32)
    forces = np.asarray(force_field, dtype=np.float32).reshape(-1, 3)
    normal_force = np.maximum(forces[:, 0], 0.0)
    contact = normal_force > contact_threshold
    normal = np.tanh(normal_gamma * normal_force / normal_limit)
    shear_x = np.tanh(shear_gamma * forces[:, 1] / shear_x_limit)
    shear_y = np.tanh(shear_gamma * forces[:, 2] / shear_y_limit)
    shear_x[~contact] = 0.0
    shear_y[~contact] = 0.0
    sigma = sigma_min + normal * (sigma_max - sigma_min)

    for index, (pixel, visible) in enumerate(zip(taxel_pixels, taxel_valid)):
        if not visible or not contact[index]:
            continue
        u, v = float(pixel[0]), float(pixel[1])
        if not (-3.0 * sigma[index] <= u < width + 3.0 * sigma[index] and -3.0 * sigma[index] <= v < height + 3.0 * sigma[index]):
            continue
        if normal[index] > 0:
            _draw_max(output[..., 0], u, v, float(normal[index]), float(sigma[index]))
        if shear_x[index] != 0:
            _draw_signed_max_abs(output[..., 1], u, v, float(shear_x[index]), float(sigma[index]))
        if shear_y[index] != 0:
            _draw_signed_max_abs(output[..., 2], u, v, float(shear_y[index]), float(sigma[index]))
    return output


def _force_limits(force_array, percentile: float) -> Tuple[float, float, float]:
    normal_values, shear_x_values, shear_y_values = [], [], []
    step = max(1, force_array.chunks[0])
    for start in range(0, force_array.shape[0], step):
        chunk = np.asarray(force_array[start:start + step], dtype=np.float32)
        normal_values.append(np.maximum(chunk[..., 0], 0.0).reshape(-1))
        shear_x_values.append(np.abs(chunk[..., 1]).reshape(-1))
        shear_y_values.append(np.abs(chunk[..., 2]).reshape(-1))
    return tuple(
        max(float(np.percentile(np.concatenate(values), percentile)), EPSILON)
        for values in (normal_values, shear_x_values, shear_y_values)
    )


def _validate_source(data, args) -> Tuple[Any, Any, Any, int, int, int]:
    required = (args.front_key, args.state_key, args.force_key)
    missing = [key for key in required if key not in data]
    if missing:
        raise AugmentationError(f"data group is missing: {', '.join(missing)}")
    front, state, force = (data[key] for key in required)
    if front.ndim != 4 or front.shape[-1] != 3:
        raise AugmentationError(f"data/{args.front_key} must have shape (T,H,W,3), got {front.shape}")
    if state.ndim != 2 or state.shape[1] != 7:
        raise AugmentationError(f"data/{args.state_key} must have shape (T,7), got {state.shape}")
    if force.ndim != 4 or force.shape[1:] != (args.rows, args.cols, 3):
        raise AugmentationError(
            f"data/{args.force_key} must have shape (T,{args.rows},{args.cols},3), got {force.shape}"
        )
    if len({front.shape[0], state.shape[0], force.shape[0]}) != 1:
        raise AugmentationError("front, state, and tactile force arrays must have the same number of frames")
    return front, state, force, front.shape[0], front.shape[1], front.shape[2]


def _validate_output_keys(args) -> None:
    output_keys = (args.depth_key, args.saliency_key)
    if not all(output_keys) or output_keys[0] == output_keys[1]:
        raise AugmentationError("depth-key and saliency-key must be distinct, non-empty names")
    source_keys = (args.front_key, args.state_key, args.force_key)
    collisions = sorted(set(output_keys) & set(source_keys))
    if collisions:
        raise AugmentationError(f"output keys must not replace source arrays: {', '.join(collisions)}")


def _prepare_outputs(data, front, frame_count: int, height: int, width: int, args):
    final_keys = (args.depth_key, args.saliency_key)
    existing = [key for key in final_keys if key in data]
    if existing and not args.overwrite:
        raise AugmentationError(
            f"output array(s) already exist: {', '.join(existing)}. Re-run with --overwrite to replace them."
        )
    temp_keys = tuple(f"{TEMP_PREFIX}{key}" for key in final_keys)
    for key in temp_keys:
        if key in data:
            if not args.overwrite:
                raise AugmentationError(f"stale temporary output data/{key} exists; use --overwrite to remove it")
            del data[key]
    chunk_frames = min(front.chunks[0], frame_count)
    compression = front.compressor
    depth = data.create_dataset(
        temp_keys[0], shape=(frame_count, height, width, 1), chunks=(chunk_frames, height, width, 1),
        dtype=np.float32, compressor=compression,
    )
    saliency = data.create_dataset(
        temp_keys[1], shape=(frame_count, height, width, 3), chunks=(chunk_frames, height, width, 3),
        dtype=np.float32, compressor=compression,
    )
    return depth, saliency, temp_keys


def _save_preview(path: Path, front: np.ndarray, tip_pixels: np.ndarray, taxel_pixels: np.ndarray, contact: np.ndarray) -> None:
    image = np.asarray(front)
    if image.dtype != np.uint8:
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    drawing = ImageDraw.Draw(canvas)
    for u, v in taxel_pixels[contact]:
        if np.isfinite(u) and np.isfinite(v):
            drawing.ellipse((u - 1, v - 1, u + 1, v + 1), fill=(0, 255, 255))
    for u, v in tip_pixels:
        if np.isfinite(u) and np.isfinite(v):
            drawing.ellipse((u - 4, v - 4, u + 4, v + 4), outline=(255, 0, 255), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Zarr dataset directory to augment in place.")
    parser.add_argument("--task-config", default=str(DEFAULT_TASK_CONFIG), help="TacSL USB task YAML.")
    parser.add_argument("--urdf", default=str(DEFAULT_URDF), help="Complete Franka/GelSight URDF.")
    parser.add_argument("--front-key", default="front")
    parser.add_argument("--state-key", default="state")
    parser.add_argument("--force-key", default="tactile_force_field_right")
    parser.add_argument("--depth-key", default=DEPTH_KEY)
    parser.add_argument("--saliency-key", default=SALIENCY_KEY)
    parser.add_argument("--gripper-width", type=float, default=None, help="Per-finger DOF; defaults to task env.franka_close_gripper_width.")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=14)
    parser.add_argument("--near", type=float, default=0.1)
    parser.add_argument("--far", type=float, default=2.0)
    parser.add_argument("--fingertip-sigma", type=float, default=4.0)
    parser.add_argument("--sigma-min", type=float, default=4.0)
    parser.add_argument("--sigma-max", type=float, default=12.0)
    parser.add_argument("--normal-gamma", type=float, default=1.0)
    parser.add_argument("--shear-gamma", type=float, default=1.0)
    parser.add_argument("--contact-threshold", type=float, default=0.0)
    parser.add_argument("--force-percentile", type=float, default=99.5)
    parser.add_argument("--preview-dir", default=None, help="Optional directory for front-image projection overlays.")
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output arrays.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print derived settings without writing.")
    args = parser.parse_args()
    if args.near < 0 or args.far <= args.near:
        parser.error("require 0 <= --near < --far")
    if min(args.rows, args.cols) <= 0 or args.preview_count < 0:
        parser.error("rows and cols must be positive; preview-count must not be negative")
    if min(args.fingertip_sigma, args.sigma_min, args.sigma_max, args.normal_gamma, args.shear_gamma) <= 0:
        parser.error("sigmas and gammas must be positive")
    if args.sigma_max < args.sigma_min:
        parser.error("--sigma-max must be at least --sigma-min")
    if not 0 < args.force_percentile <= 100:
        parser.error("--force-percentile must be in (0, 100]")
    if args.contact_threshold < 0:
        parser.error("--contact-threshold must be non-negative")
    if args.gripper_width is not None and args.gripper_width <= 0:
        parser.error("--gripper-width must be positive")
    return args


def main() -> None:
    args = _parse_args()
    dataset_path, task_config_path, urdf_path = (_path(value) for value in (args.dataset, args.task_config, args.urdf))
    if not dataset_path.is_dir():
        raise FileNotFoundError(dataset_path)
    if not task_config_path.is_file() or not urdf_path.is_file():
        raise FileNotFoundError(task_config_path if not task_config_path.is_file() else urdf_path)

    config = _load_usb_config(task_config_path)
    camera = _front_camera(config)
    camera_from_world, fx, fy, cx, cy, camera_height, camera_width = _camera_projector(camera)
    gripper_width = args.gripper_width
    if gripper_width is None:
        gripper_width = float(config["env"].get("franka_close_gripper_width", 0.0))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="urdfpy")
        robot = URDF.load(str(urdf_path))
    relative_links = _relative_link_transforms(robot, gripper_width)
    taxels_local = _generate_right_taxels(robot, relative_links, args.rows, args.cols)

    root = zarr.open(str(dataset_path), mode="a")
    if "data" not in root:
        raise AugmentationError("dataset has no data group")
    data = root["data"]
    _validate_output_keys(args)
    front, state, force, frame_count, height, width = _validate_source(data, args)
    if (height, width) != (camera_height, camera_width):
        raise AugmentationError(
            f"front array is {height}x{width}, but task front camera is {camera_height}x{camera_width}"
        )
    limits = _force_limits(force, args.force_percentile)
    renderer = USBFrontModalityRenderer(
        task_config=task_config_path,
        urdf=urdf_path,
        force_limits_value=limits,
        gripper_width=gripper_width,
        rows=args.rows,
        cols=args.cols,
        near=args.near,
        far=args.far,
        fingertip_sigma=args.fingertip_sigma,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        normal_gamma=args.normal_gamma,
        shear_gamma=args.shear_gamma,
        contact_threshold=args.contact_threshold,
    )
    print(
        f"[front-modalities] frames={frame_count} taxels={len(taxels_local)} gripper_width={gripper_width:.6f} "
        f"force_limits(normal,shear_x,shear_y)={limits}",
        flush=True,
    )
    if args.dry_run:
        return

    depth_output, saliency_output, temp_keys = _prepare_outputs(data, front, frame_count, height, width, args)
    preview_indices = set(np.linspace(0, frame_count - 1, min(args.preview_count, frame_count), dtype=int)) if args.preview_dir else set()
    preview_path = _path(args.preview_dir) if args.preview_dir else None
    try:
        for frame_index in range(frame_count):
            pose = np.asarray(state[frame_index], dtype=np.float64)
            frame_force = np.asarray(force[frame_index], dtype=np.float32)
            rendered = renderer.render_frame(pose, frame_force)
            depth_output[frame_index] = rendered["front_fingertip_depth"]
            saliency_output[frame_index] = rendered["front_tactile_saliency"]
            if frame_index in preview_indices and preview_path is not None:
                contact = frame_force[..., 0].reshape(-1) > args.contact_threshold
                _save_preview(
                    preview_path / f"front_projection_{frame_index:06d}.png",
                    front[frame_index],
                    rendered["tip_pixels"], rendered["taxel_pixels"], contact,
                )
            if frame_index % max(1, frame_count // 20) == 0 or frame_index + 1 == frame_count:
                print(f"[front-modalities] {frame_index + 1}/{frame_count}", flush=True)
    except Exception:
        for key in temp_keys:
            if key in data:
                del data[key]
        raise

    for key in (args.depth_key, args.saliency_key):
        if key in data:
            del data[key]
    data.move(temp_keys[0], args.depth_key)
    data.move(temp_keys[1], args.saliency_key)
    metadata = {
        "version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "task_config": str(task_config_path),
        "urdf": str(urdf_path),
        "front_key": args.front_key,
        "state_key": args.state_key,
        "force_key": args.force_key,
        "tactile_side": "right",
        "depth_key": args.depth_key,
        "saliency_key": args.saliency_key,
        "front_camera": camera,
        "gripper_width": gripper_width,
        "taxel_grid": [args.rows, args.cols],
        "depth_near": args.near,
        "depth_far": args.far,
        "fingertip_sigma": args.fingertip_sigma,
        "sigma_min": args.sigma_min,
        "sigma_max": args.sigma_max,
        "normal_gamma": args.normal_gamma,
        "shear_gamma": args.shear_gamma,
        "contact_threshold": args.contact_threshold,
        "force_percentile": args.force_percentile,
        "force_limits": {"normal": limits[0], "shear_x": limits[1], "shear_y": limits[2]},
        "shear_frame": "tactile_sensor",
        "shear_aggregation": "signed_max_abs",
        "depth_encoding": "inverse_depth_unit_range_with_zero_background",
    }
    root.attrs["front_visual_modalities"] = json.dumps(metadata, sort_keys=True)
    print(f"[front-modalities] wrote data/{args.depth_key} and data/{args.saliency_key}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (AugmentationError, FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"[front-modalities] error: {error}") from error
