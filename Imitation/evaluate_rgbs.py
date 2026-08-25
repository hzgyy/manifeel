import os
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.append(os.getcwd())

# Configure the legacy renderer only when its MuJoCo package is present.
try:
    from envs.utils.mujoco_rendering import configure_mujoco_rendering
    configure_mujoco_rendering()
except ImportError:
    pass

# Isaac Gym must be imported before torch for its CUDA extension loader.  The
# optional import keeps the original MuJoCo-only workflows usable on machines
# without Isaac Gym installed.
try:
    import isaacgym  # noqa: F401
except ImportError:
    isaacgym = None

try:
    import h5py
except ImportError:
    h5py = None
import hydra
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from Imitation.misc import (
    denormalize_action,
    get_device,
    load_checkpoint,
    process_tactile_observation,
    set_seed,
    should_normalize_tactile,
)
from Imitation.perception import visual_inputs
from Imitation.perception.state_inputs import (
    normalize_state_input_mode,
    select_proprio_state,
    selected_state_dim,
)
from Imitation.utils.success_tracker import SuccessTracker
# Legacy HDF5/MuJoCo visual generators are imported on demand.  ManiFeel
# provides the requested front modalities directly from Isaac Gym and should
# not require these external development scripts at import time.
depth_helpers = None
isolated_images = None
rgbs_saliency = None
visual_modalities = None
xyz_helpers = None


REPO_ROOT = Path(__file__).resolve().parents[1]
CHARGER_POSE_STATE_DIM = 7
_RGBS_DEPS_LOADED = False
_TANGENT_SALIENCY_DEPS_LOADED = False
_ISOLATED_DEPS_LOADED = False
_DEPTH_DEPS_LOADED = False
_XYZ_DEPS_LOADED = False
_POLICY_INPUT_VIEW_DISABLED = False


def _ensure_rgbs_dependencies() -> None:
    """Initialize reusable saliency-script globals once."""
    global _RGBS_DEPS_LOADED, rgbs_saliency
    if not _RGBS_DEPS_LOADED:
        from scripts.data_gene import add_rgbs_saliency_to_hdf5 as rgbs_saliency_module
        rgbs_saliency = rgbs_saliency_module
        rgbs_saliency.load_runtime_dependencies()
        _RGBS_DEPS_LOADED = True


def _ensure_tangent_saliency_dependencies() -> None:
    """Initialize signed-tangent saliency rendering helpers once."""
    global _TANGENT_SALIENCY_DEPS_LOADED, visual_modalities
    if not _TANGENT_SALIENCY_DEPS_LOADED:
        from scripts.data_gene import add_visual_modalities_to_hdf5 as visual_modalities_module
        visual_modalities = visual_modalities_module
        visual_modalities.load_runtime_dependencies()
        _TANGENT_SALIENCY_DEPS_LOADED = True


def _ensure_isolated_dependencies() -> None:
    """Initialize reusable robot-only render helpers once."""
    global _ISOLATED_DEPS_LOADED, isolated_images
    if not _ISOLATED_DEPS_LOADED:
        from scripts.data_gene import add_isolated_images_to_hdf5 as isolated_images_module
        isolated_images = isolated_images_module
        isolated_images.load_runtime_dependencies()
        _ISOLATED_DEPS_LOADED = True


def _ensure_depth_dependencies() -> None:
    """Initialize reusable depth-render helpers once."""
    global _DEPTH_DEPS_LOADED, depth_helpers
    if not _DEPTH_DEPS_LOADED:
        from scripts.data_gene import add_depth_maps_to_hdf5 as depth_helpers_module
        depth_helpers = depth_helpers_module
        depth_helpers.load_runtime_dependencies()
        _DEPTH_DEPS_LOADED = True


def _ensure_xyz_dependencies() -> None:
    """Initialize reusable XYZ-render helpers once."""
    global _XYZ_DEPS_LOADED, xyz_helpers
    if not _XYZ_DEPS_LOADED:
        from scripts.data_gene import add_xyz_maps_to_hdf5 as xyz_helpers_module
        xyz_helpers = xyz_helpers_module
        xyz_helpers.load_runtime_dependencies()
        _XYZ_DEPS_LOADED = True


def _resolve_repo_path(path_like) -> Path:
    path = Path(str(path_like)).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return REPO_ROOT / path


def _include_charger_pose_in_state(cfg: DictConfig) -> bool:
    return bool(getattr(cfg.data, "include_charger_pose_in_state", False))


def _state_input_mode(cfg: DictConfig) -> str:
    return normalize_state_input_mode(getattr(cfg.data, "state_input_mode", "full"))


def _select_policy_state(obs: Dict, cfg: DictConfig, qpos_dim: int) -> None:
    obs["state"] = select_proprio_state(obs["state"], _state_input_mode(cfg), qpos_dim)


def _policy_state_dim(env, cfg: DictConfig) -> int:
    mode = _state_input_mode(cfg)
    state_dim = selected_state_dim(env.get_state_dim(), mode, env.get_action_dim())
    if mode != "full":
        print(f"[state] state_input_mode={mode}: state_dim={state_dim}")
    return state_dim


def _append_charger_pose_to_state(obs: Dict, cfg: DictConfig) -> None:
    """Match the optional training state layout with charger pose appended."""
    if not _include_charger_pose_in_state(cfg):
        return
    if "charger_pose" not in obs:
        raise KeyError("data.include_charger_pose_in_state=true requires obs['charger_pose'].")
    obs["state"] = np.concatenate(
        [
            np.asarray(obs["state"], dtype=np.float32),
            np.asarray(obs["charger_pose"], dtype=np.float32),
        ],
        axis=-1,
    )


def _config_value(cfg: DictConfig, key: str, default=None):
    return OmegaConf.select(cfg, key, default=default)


def _resolve_visual_streams(cfg: DictConfig):
    return visual_inputs.resolve_visual_streams(cfg.data)


def _is_manifeel_env(env) -> bool:
    return bool(getattr(env, "is_manifeel_isaacgym", False))


def _build_robot_only_mask(cfg: DictConfig, env, visual_streams):
    if not visual_inputs.uses_robot_only(visual_streams):
        return None
    _ensure_isolated_dependencies()
    robot_mask = isolated_images.geom_mask_from_tokens(
        env.model,
        isolated_images.ROBOT_GEOM_TOKENS,
    )
    if not robot_mask.any():
        raise RuntimeError("RGB-S robot-only input found no matching robot geoms.")
    return robot_mask


def _build_object_only_mask(cfg: DictConfig, env, visual_streams):
    if not visual_inputs.uses_object_only(visual_streams):
        return None
    _ensure_isolated_dependencies()
    object_mask = isolated_images.geom_mask_from_tokens(
        env.model,
        isolated_images.DEFAULT_OBJECT_TOKENS,
        isolated_images.IGNORED_OBJECT_TOKENS,
    )
    if not object_mask.any():
        raise RuntimeError("RGB-S object-only input found no matching object geoms.")
    return object_mask


def _build_fingertip_xyz_mask(cfg: DictConfig, env, xyz_params: Optional[Dict], visual_streams):
    if not visual_inputs.uses_fingertip_xyz(visual_streams):
        return None
    _ensure_xyz_dependencies()
    source = "col" if xyz_params is None else xyz_params["fingertip_geom_source"]
    fingertip_mask = xyz_helpers.fingertip_geom_mask(env.model, source)
    if not fingertip_mask.any():
        raise RuntimeError("XYZ fingertip input found no matching fingertip geoms.")
    return fingertip_mask


def _load_rgbs_params(cfg: DictConfig) -> Dict[str, float]:
    """Load saliency normalization params from the training HDF5, with CLI overrides."""
    dataset_path = _resolve_repo_path(cfg.data.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"RGB-S dataset not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as f:
        attrs = f.attrs
        sigma = float(attrs.get("sigma", 4.0))
        force_threshold = float(attrs.get("force_threshold", 0.0))
        clip_value = attrs.get("clip_value", None)
        if clip_value is None:
            episode_keys = rgbs_saliency.available_episodes(f)
            clip_percentile = float(attrs.get("clip_percentile", 99.5))
            clip_value = rgbs_saliency.compute_clip_value(
                f,
                episode_keys,
                max_frames=None,
                force_threshold=force_threshold,
                clip_percentile=clip_percentile,
            )
        clip_value = float(clip_value)

    sigma = float(_config_value(cfg, "evaluate.rgbs_sigma", sigma))
    force_threshold = float(_config_value(cfg, "evaluate.rgbs_force_threshold", force_threshold))
    clip_value = float(_config_value(cfg, "evaluate.rgbs_clip_value", clip_value))
    if sigma <= 0:
        raise ValueError(f"evaluate.rgbs_sigma must be positive, got {sigma}")
    if clip_value <= 0:
        raise ValueError(f"evaluate.rgbs_clip_value must be positive, got {clip_value}")

    return {
        "sigma": sigma,
        "force_threshold": force_threshold,
        "clip_value": clip_value,
    }


def _load_tangent_saliency_params(cfg: DictConfig) -> Dict[str, float]:
    """Load signed tangent-saliency normalization from the training HDF5."""
    dataset_path = _resolve_repo_path(cfg.data.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Tangent-saliency dataset not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as f:
        attrs = f.attrs
        sigma = float(attrs.get("saliency_sigma", attrs.get("sigma", 4.0)))
        force_threshold = float(
            attrs.get("tangent_saliency_force_threshold", attrs.get("saliency_force_threshold", 0.0))
        )
        clip_percentile = float(attrs.get("tangent_saliency_clip_percentile", 99.5))
        clip_value = attrs.get("tangent_saliency_clip_value", None)
        if clip_value is None:
            clip_value = visual_modalities.compute_tangent_clip_value(
                f,
                visual_modalities.available_episodes(f),
                max_frames=None,
                force_threshold=force_threshold,
                clip_percentile=clip_percentile,
            )
        clip_value = float(clip_value)

    sigma = float(_config_value(cfg, "evaluate.tangent_saliency_sigma", sigma))
    force_threshold = float(
        _config_value(cfg, "evaluate.tangent_saliency_force_threshold", force_threshold)
    )
    clip_value = float(_config_value(cfg, "evaluate.tangent_saliency_clip_value", clip_value))
    if sigma <= 0:
        raise ValueError(f"evaluate.tangent_saliency_sigma must be positive, got {sigma}")
    if clip_value <= 0:
        raise ValueError(
            f"evaluate.tangent_saliency_clip_value must be positive, got {clip_value}"
        )
    return {
        "sigma": sigma,
        "force_threshold": force_threshold,
        "clip_value": clip_value,
    }


def _load_depth_params(cfg: DictConfig) -> Dict[str, float]:
    """Load depth normalization params from the training HDF5, with CLI overrides."""
    dataset_path = _resolve_repo_path(cfg.data.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Depth dataset not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as f:
        attrs = f.attrs
        near = float(attrs.get("depth_near", 0.1))
        far = float(attrs.get("depth_far", 2.0))
        fingertip_sigma = float(attrs.get("fingertip_sigma", 4.0))

    near = float(_config_value(cfg, "evaluate.depth_near", near))
    far = float(_config_value(cfg, "evaluate.depth_far", far))
    fingertip_sigma = float(_config_value(cfg, "evaluate.fingertip_depth_sigma", fingertip_sigma))
    if near < 0 or far <= near:
        raise ValueError(f"Require 0 <= depth_near < depth_far, got near={near}, far={far}")
    if fingertip_sigma <= 0:
        raise ValueError(f"evaluate.fingertip_depth_sigma must be positive, got {fingertip_sigma}")
    return {
        "near": near,
        "far": far,
        "fingertip_sigma": fingertip_sigma,
    }


def _load_xyz_params(cfg: DictConfig) -> Dict:
    """Load XYZ render and normalization params from the training HDF5."""
    dataset_path = _resolve_repo_path(cfg.data.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"XYZ dataset not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as f:
        attrs = f.attrs
        required = (
            "xyz_scene_min",
            "xyz_scene_max",
            "xyz_fingertip_min",
            "xyz_fingertip_max",
        )
        missing = [key for key in required if key not in attrs]
        if missing:
            raise KeyError(f"{dataset_path} missing XYZ attrs: {missing}")
        near = float(attrs.get("xyz_near", 0.1))
        far = float(attrs.get("xyz_far", 2.0))
        source = attrs.get("fingertip_geom_source", "col")
        if isinstance(source, bytes):
            source = source.decode("utf-8")
        params = {
            "near": near,
            "far": far,
            "fingertip_geom_source": str(source),
            "scene_range": (
                np.asarray(attrs["xyz_scene_min"], dtype=np.float32),
                np.asarray(attrs["xyz_scene_max"], dtype=np.float32),
            ),
            "fingertip_range": (
                np.asarray(attrs["xyz_fingertip_min"], dtype=np.float32),
                np.asarray(attrs["xyz_fingertip_max"], dtype=np.float32),
            ),
        }

    params["near"] = float(_config_value(cfg, "evaluate.xyz_near", params["near"]))
    params["far"] = float(_config_value(cfg, "evaluate.xyz_far", params["far"]))
    params["fingertip_geom_source"] = str(
        _config_value(cfg, "evaluate.fingertip_geom_source", params["fingertip_geom_source"])
    )
    if params["near"] < 0 or params["far"] <= params["near"]:
        raise ValueError(f"Require 0 <= xyz_near < xyz_far, got near={params['near']}, far={params['far']}")
    return params


def _render_scene_depth(env, camera_name: str, depth_params: Dict[str, float]) -> np.ndarray:
    return depth_helpers.render_depth_map(
        env,
        camera_name,
        depth_params["near"],
        depth_params["far"],
    )


def _render_fingertip_depth(
    env,
    camera_name: str,
    rgb_images: Dict[str, np.ndarray],
    fingertip_site_ids,
    depth_params: Dict[str, float],
) -> np.ndarray:
    if camera_name not in rgb_images:
        raise KeyError(f"Missing camera observation for fingertip depth render: {camera_name}")
    height, width = np.asarray(rgb_images[camera_name]).shape[:2]
    return depth_helpers.render_fingertip_depth_map(
        env,
        camera_name,
        fingertip_site_ids,
        height,
        width,
        depth_params["near"],
        depth_params["far"],
        depth_params["fingertip_sigma"],
    )


def _normalize_xyz(xyz: np.ndarray, xyz_range) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float32)
    valid = np.any(xyz != 0.0, axis=-1, keepdims=True)
    xyz_min, xyz_max = xyz_range
    scale = np.maximum(np.asarray(xyz_max) - np.asarray(xyz_min), 1e-6)
    xyz = np.clip((xyz - xyz_min) / scale, 0.0, 1.0)
    return np.where(valid, xyz, 0.0).astype(np.float32)


def _render_scene_xyz(env, camera_name: str, xyz_params: Dict) -> np.ndarray:
    depth = xyz_helpers.render_metric_depth(env, camera_name)
    xyz = xyz_helpers.depth_to_camera_xyz(
        depth,
        env,
        camera_name,
        xyz_params["near"],
        xyz_params["far"],
    )
    return _normalize_xyz(xyz, xyz_params["scene_range"])


def _render_fingertip_xyz(env, camera_name: str, fingertip_mask, xyz_params: Dict) -> np.ndarray:
    if fingertip_mask is None:
        raise RuntimeError("XYZ fingertip input requested but fingertip geom mask was not built.")
    xyz, _ = xyz_helpers.render_fingertip_xyz_map(
        env,
        camera_name,
        fingertip_mask,
        xyz_params["near"],
        xyz_params["far"],
    )
    return _normalize_xyz(xyz, xyz_params["fingertip_range"])


def _render_virtual_isolated_camera(env, base_camera_name: str, keep_mask, camera_kind: str) -> Dict[str, np.ndarray]:
    """Render a derived camera as a normal 3-channel RGB input."""
    if keep_mask is None:
        raise RuntimeError(f"{camera_kind} camera requested but its geom mask was not built.")
    if base_camera_name not in getattr(env, "_renderers", {}):
        raise KeyError(f"Missing renderer for {camera_kind} camera: {base_camera_name}")
    return {"rgb": isolated_images.render_isolated_image(env, base_camera_name, keep_mask)}


def _render_saliency(env, camera_name: str, tactile, site_map, rgbs_params: Dict[str, float], shape) -> np.ndarray:
    height, width = shape[:2]
    return rgbs_saliency.render_saliency_map(
        env,
        camera_name,
        tactile,
        site_map,
        height,
        width,
        sigma=rgbs_params["sigma"],
        force_threshold=rgbs_params["force_threshold"],
        clip_value=rgbs_params["clip_value"],
    )


def _current_tactile_tangent_force(env) -> np.ndarray:
    owner = getattr(env, "expert", env)
    hand = getattr(owner, "righthand", None)
    if hand is None or not hasattr(hand, "get_tactile_tangent_forces"):
        raise RuntimeError("Tangent saliency requires an environment with RightXHand tangent-force support.")
    return hand.get_tactile_tangent_forces()


def _render_tangent_saliency(
    env,
    camera_name: str,
    tangent_force: np.ndarray,
    site_map,
    tangent_params: Dict[str, float],
    shape,
) -> np.ndarray:
    height, width = shape[:2]
    return visual_modalities.render_tangent_saliency_map(
        env,
        camera_name,
        tangent_force,
        site_map,
        height,
        width,
        tangent_params["sigma"],
        tangent_params["force_threshold"],
        tangent_params["clip_value"],
    )
def _render_visual_component(
    env,
    component_kind: str,
    base_camera: str,
    rgb_images: Dict[str, np.ndarray],
    tactile: np.ndarray,
    site_map,
    rgbs_params: Dict[str, float],
    robot_mask=None,
    object_mask=None,
    depth_params: Optional[Dict[str, float]] = None,
    fingertip_site_ids=None,
    xyz_params: Optional[Dict] = None,
    fingertip_xyz_mask=None,
    tangent_force: Optional[np.ndarray] = None,
    tangent_params: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Render one raw component for a stream. Tensor assembly is shared elsewhere."""
    if getattr(env, "is_manifeel_isaacgym", False):
        # RGB may be a cached first frame; all non-RGB components come from
        # ManiFeel's native runtime modality builders.
        if component_kind == "rgb" and base_camera in rgb_images:
            return np.asarray(rgb_images[base_camera])
        return env.get_visual_component(component_kind, base_camera, rgb_images)

    if component_kind == "rgb":
        if base_camera not in rgb_images:
            raise KeyError(f"Missing camera observation: {base_camera}")
        return np.asarray(rgb_images[base_camera])

    if component_kind in {"saliency", "saliency_rgb"}:
        if base_camera not in rgb_images:
            raise KeyError(f"Missing camera observation for saliency render: {base_camera}")
        if site_map is None or rgbs_params is None:
            raise RuntimeError("Saliency input requested but saliency parameters were not initialized.")
        rgb = np.asarray(rgb_images[base_camera])
        return _render_saliency(env, base_camera, tactile, site_map, rgbs_params, rgb.shape)

    if component_kind == "tangent_saliency":
        if base_camera not in rgb_images:
            raise KeyError(f"Missing camera observation for tangent saliency render: {base_camera}")
        if site_map is None or tangent_force is None or tangent_params is None:
            raise RuntimeError("Tangent saliency input requested but its parameters were not initialized.")
        return _render_tangent_saliency(
            env,
            base_camera,
            tangent_force,
            site_map,
            tangent_params,
            np.asarray(rgb_images[base_camera]).shape,
        )

    if component_kind in {"scene_depth", "scene_depth_rgb"}:
        if depth_params is None:
            raise RuntimeError("Scene depth input requested but depth_params were not initialized.")
        return _render_scene_depth(env, base_camera, depth_params)

    if component_kind in {"fingertip_depth", "fingertip_depth_rgb"}:
        if depth_params is None or fingertip_site_ids is None:
            raise RuntimeError("Fingertip depth input requested but depth helpers were not initialized.")
        return _render_fingertip_depth(env, base_camera, rgb_images, fingertip_site_ids, depth_params)

    if component_kind == "scene_xyz":
        if xyz_params is None:
            raise RuntimeError("Scene XYZ input requested but xyz_params were not initialized.")
        return _render_scene_xyz(env, base_camera, xyz_params)

    if component_kind == "fingertip_xyz":
        if xyz_params is None or fingertip_xyz_mask is None:
            raise RuntimeError("Fingertip XYZ input requested but XYZ helpers were not initialized.")
        return _render_fingertip_xyz(env, base_camera, fingertip_xyz_mask, xyz_params)

    if component_kind == "robot_only":
        return _render_virtual_isolated_camera(env, base_camera, robot_mask, "robot-only")["rgb"]

    if component_kind == "object_only":
        return _render_virtual_isolated_camera(env, base_camera, object_mask, "object-only")["rgb"]

    if component_kind.startswith("zero"):
        raise ValueError("Zero components are synthetic and should not be rendered.")
    raise ValueError(f"Unsupported visual component: {component_kind}")


def _make_rgbs_images(
    env,
    rgb_images: Dict[str, np.ndarray],
    tactile: np.ndarray,
    visual_streams,
    site_map,
    rgbs_params: Optional[Dict[str, float]],
    robot_mask=None,
    object_mask=None,
    depth_params: Optional[Dict[str, float]] = None,
    fingertip_site_ids=None,
    xyz_params: Optional[Dict] = None,
    fingertip_xyz_mask=None,
    tangent_params: Optional[Dict[str, float]] = None,
    first_images: Optional[Dict[str, np.ndarray]] = None,
    first_visual_cache: Optional[Dict[tuple, np.ndarray]] = None,
    use_low_freq_image: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build raw per-stream components according to visual_inputs.StreamSpec."""
    first_images = first_images or {}
    first_visual_cache = first_visual_cache or {}
    first_stream_name = visual_streams[0].name if visual_streams else None
    tangent_force = (
        _current_tactile_tangent_force(env)
        if visual_inputs.uses_tangent_saliency(visual_streams)
        else None
    )
    output = {}

    for stream in visual_streams:
        item = {}
        for component in stream.components:
            kind = component.kind
            if kind.startswith("zero"):
                continue
            use_first = (
                use_low_freq_image
                and stream.name == first_stream_name
                and component.time == "visual"
            )
            cache_key = (stream.name, kind)
            if use_first and cache_key in first_visual_cache:
                item[kind] = first_visual_cache[cache_key]
                continue

            source_images = first_images if (use_first and kind == "rgb") else rgb_images
            item[kind] = _render_visual_component(
                env,
                kind,
                stream.base_camera,
                source_images,
                tactile,
                site_map,
                rgbs_params,
                robot_mask,
                object_mask,
                depth_params,
                fingertip_site_ids,
                xyz_params,
                fingertip_xyz_mask,
                tangent_force,
                tangent_params,
            )
        output[stream.name] = item
    return output


def _build_first_visual_cache(
    env,
    first_images: Dict[str, np.ndarray],
    obs: Dict,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask,
    object_mask,
    depth_params,
    fingertip_site_ids,
    xyz_params,
    fingertip_xyz_mask,
    tangent_params=None,
) -> Dict[tuple, np.ndarray]:
    """Cache first-frame rendered visual components for use_low_freq_image."""
    if not visual_streams:
        return {}
    stream = visual_streams[0]
    cache = {}
    tangent_force = (
        _current_tactile_tangent_force(env)
        if visual_inputs.uses_tangent_saliency(visual_streams)
        else None
    )
    for component in stream.components:
        if component.time != "visual" or component.kind in {"rgb", "zero1", "zero3"}:
            continue
        cache[(stream.name, component.kind)] = _render_visual_component(
            env,
            component.kind,
            stream.base_camera,
            first_images,
            obs.get("tactile"),
            site_map,
            rgbs_params,
            robot_mask,
            object_mask,
            depth_params,
            fingertip_site_ids,
            xyz_params,
            fingertip_xyz_mask,
            tangent_force,
            tangent_params,
        )
    return cache


def _prepare_debug_rgb(image: np.ndarray) -> np.ndarray:
    """Convert RGB or scalar maps into uint8 RGB for interactive inspection."""
    image = np.asarray(image)
    image = np.squeeze(image)
    if image.ndim == 2:
        image = np.clip(image.astype(np.float32), 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
        return np.repeat(image[..., None], 3, axis=2)
    if image.ndim == 3 and image.shape[2] == 1:
        return _prepare_debug_rgb(image[..., 0])
    if image.ndim == 3 and image.shape[2] == 2:
        encoded = np.clip(0.5 + 0.5 * image.astype(np.float32), 0.0, 1.0)
        return np.concatenate(
            [_prepare_debug_rgb(encoded[..., 0]), _prepare_debug_rgb(encoded[..., 1])], axis=1
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported debug image shape: {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
    else:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _collect_policy_input_tiles(rgbs_images: Dict[str, Dict[str, np.ndarray]], visual_streams):
    """Flatten per-camera policy-input components into named image tiles."""
    tiles = []
    component_order = visual_inputs.debug_component_order(visual_streams)
    for camera_name, item in rgbs_images.items():
        for component in component_order:
            if component in item:
                label = f"{camera_name}/{component}"
                tiles.append((label, _prepare_debug_rgb(item[component])))
    return tiles


def _make_tiled_debug_view(tiles, cols: int, scale: float) -> np.ndarray:
    if not tiles:
        raise ValueError("No policy input tiles to show.")
    cols = max(1, int(cols))
    rows = int(np.ceil(len(tiles) / cols))
    label_h = 22
    tile_h = max(image.shape[0] for _, image in tiles)
    tile_w = max(image.shape[1] for _, image in tiles)
    canvas = np.zeros((rows * (tile_h + label_h), cols * tile_w, 3), dtype=np.uint8)

    for idx, (label, image) in enumerate(tiles):
        row, col = divmod(idx, cols)
        y0 = row * (tile_h + label_h)
        x0 = col * tile_w
        if image.shape[:2] != (tile_h, tile_w):
            image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        cv2.putText(
            canvas,
            label,
            (x0 + 4, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        canvas[y0 + label_h:y0 + label_h + tile_h, x0:x0 + tile_w] = image

    scale = float(scale)
    if scale > 0 and scale != 1.0:
        height, width = canvas.shape[:2]
        canvas = cv2.resize(
            canvas,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return canvas


def _maybe_show_policy_inputs(rgbs_images: Dict[str, Dict[str, np.ndarray]], visual_streams, cfg: DictConfig) -> bool:
    """Show all current policy visual inputs. Return True when the user presses q."""
    global _POLICY_INPUT_VIEW_DISABLED
    if not bool(getattr(cfg.evaluate, "show_policy_input_view", False)):
        return False
    if _POLICY_INPUT_VIEW_DISABLED:
        return False
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("[policy-input-view] DISPLAY is not set; disabling OpenCV policy input view.")
        _POLICY_INPUT_VIEW_DISABLED = True
        return False

    tiles = _collect_policy_input_tiles(rgbs_images, visual_streams)
    view = _make_tiled_debug_view(
        tiles,
        getattr(cfg.evaluate, "policy_input_view_cols", 3),
        getattr(cfg.evaluate, "policy_input_view_scale", 1.0),
    )
    cv2.imshow("policy_input_rgbs", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(max(1, int(getattr(cfg.evaluate, "policy_input_view_wait_ms", 1)))) & 0xFF
    return key == ord("q")


def preprocess_rgbs_perceptual(
    obs: Dict,
    stats: Dict,
    cfg: DictConfig,
    visual_streams,
    device: torch.device,
    include_tactile: bool = False,
) -> Dict:
    """Normalize state/tactile and build policy images from resolved visual streams."""
    processed_obs = {}

    state = obs["state"]
    normalized_state = (state - stats["state_mean"]) / stats["state_std"]
    processed_obs["state"] = torch.from_numpy(normalized_state).float().unsqueeze(0).to(device)

    if include_tactile:
        if "tactile" not in obs:
            raise KeyError("VitacFormer RGB-S evaluation requires obs['tactile'].")
        tactile = process_tactile_observation(obs["tactile"], cfg)
        if should_normalize_tactile(cfg):
            tactile = (tactile - stats["tac_mean"]) / stats["tac_std"]
        processed_obs["tactile"] = torch.from_numpy(tactile).float().unsqueeze(0).to(device)

    rgb_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(cfg.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    saliency_resize = transforms.Resize(cfg.image_size)

    images = []
    for stream in visual_streams:
        if stream.name not in obs["rgbs_images"]:
            raise KeyError(f"Missing RGB-S stream observation: {stream.name}")
        images.append(
            visual_inputs.build_stream_tensor_from_components(
                obs["rgbs_images"][stream.name],
                stream,
                rgb_transform,
                saliency_resize,
                cfg.image_size,
            )
        )

    processed_obs["images"] = torch.stack(images, dim=0).unsqueeze(0).to(device)
    return processed_obs


def _manifeel_component_key(kind: str) -> str:
    keys = {
        "rgb": "front",
        "scene_depth": "front_scene_depth",
        "scene_depth_rgb": "front_scene_depth",
        "fingertip_depth": "front_fingertip_depth",
        "fingertip_depth_rgb": "front_fingertip_depth",
        "tactile_saliency": "front_tactile_saliency",
    }
    if kind not in keys:
        raise ValueError(f"Unsupported GPU ManiFeel ACT component: {kind}")
    return keys[kind]


def _gpu_eval_stats(stats, device):
    return {
        "state_mean": torch.as_tensor(stats["state_mean"], device=device, dtype=torch.float32),
        "state_std": torch.as_tensor(stats["state_std"], device=device, dtype=torch.float32),
        "action_mean": torch.as_tensor(stats["action_mean"], device=device, dtype=torch.float32),
        "action_std": torch.as_tensor(stats["action_std"], device=device, dtype=torch.float32),
    }


def _preprocess_manifeel_batch_gpu(obs, first_images, stats_gpu, cfg, visual_streams):
    """Build ACT's ``N×streams×C×H×W`` input entirely on CUDA."""
    device = obs["state"].device
    state = (obs["state"] - stats_gpu["state_mean"]) / stats_gpu["state_std"].clamp_min(1e-8)
    # This helper receives the root Hydra config, unlike the legacy CPU
    # preprocessor which receives ``cfg.data`` directly.
    image_size = tuple(int(value) for value in cfg.data.image_size)
    first_stream_name = visual_streams[0].name if visual_streams else None
    rgb_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    rgb_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    streams = []
    for stream in visual_streams:
        channels = []
        for component in stream.components:
            kind = component.kind
            if kind.startswith("zero"):
                count = 1 if kind == "zero1" else 3
                channels.append(torch.zeros((state.shape[0], count, *image_size), device=device))
                continue
            key = _manifeel_component_key(kind)
            use_first = (bool(getattr(cfg.data, "use_low_freq_image", False))
                         and stream.name == first_stream_name and component.time == "visual")
            source = first_images if use_first else obs["images"]
            if key not in source:
                raise KeyError(f"ManiFeel GPU observation is missing {key!r} for {kind!r}.")
            value = source[key]
            if value.ndim != 4:
                raise ValueError(f"Expected NCHW GPU tensor for {key!r}, got {tuple(value.shape)}")
            value = F.interpolate(value, size=image_size, mode="bilinear", align_corners=False)
            if kind == "rgb":
                if value.shape[1] != 3:
                    raise ValueError(f"ManiFeel front RGB must have 3 channels, got {value.shape[1]}")
                value = (value - rgb_mean) / rgb_std
            elif kind in {"scene_depth_rgb", "fingertip_depth_rgb"}:
                value = value.repeat(1, 3, 1, 1)
            # scalar depths stay [0,1]; tactile saliency retains normal
            # [0,1] plus signed shear [-1,1].  No ImageNet transform here.
            channels.append(value)
        streams.append(torch.cat(channels, dim=1))
    return {"state": state, "images": torch.stack(streams, dim=1)}


def _gpu_policy_input_debug(obs, first_images, cfg, visual_streams):
    """Copy only env000 components for optional OpenCV inspection."""
    rendered = {}
    first_stream_name = visual_streams[0].name if visual_streams else None
    for stream in visual_streams:
        item = {}
        for component in stream.components:
            if component.kind.startswith("zero"):
                continue
            source = first_images if (bool(getattr(cfg.data, "use_low_freq_image", False))
                                      and stream.name == first_stream_name
                                      and component.time == "visual") else obs["images"]
            value = source[_manifeel_component_key(component.kind)][0].detach().float().cpu()
            item[component.kind] = value.movedim(0, -1).numpy()
        rendered[stream.name] = item
    return rendered


def reset_evaluation_random_state(env, seed: Optional[int]) -> None:
    """Reset evaluation RNGs so scheduled evaluations can reuse the same scenes."""
    if seed is None:
        return
    seed = int(seed)
    if getattr(env, "is_manifeel_isaacgym", False):
        env.seed(seed)
        return
    if hasattr(env, "seed"):
        env.seed = seed
    if hasattr(env, "rng"):
        env.rng = np.random.default_rng(seed)
    expert = getattr(env, "expert", None)
    if expert is not None:
        if hasattr(expert, "seed"):
            expert.seed = seed
        if hasattr(expert, "rng"):
            expert.rng = np.random.default_rng(seed)


def _image_channels_for_streams(visual_streams) -> int:
    return visual_inputs.image_channels(visual_streams)


def _prepare_policy_input(
    env,
    obs,
    rgb_images,
    first_images,
    stats,
    cfg,
    model_type,
    device,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask,
    object_mask,
    depth_params=None,
    fingertip_site_ids=None,
    xyz_params=None,
    fingertip_xyz_mask=None,
    tangent_params=None,
    first_visual_cache=None,
):
    obs_for_model = obs.copy()
    obs_for_model["rgbs_images"] = _make_rgbs_images(
        env,
        rgb_images,
        obs.get("tactile"),
        visual_streams,
        site_map,
        rgbs_params,
        robot_mask,
        object_mask,
        depth_params,
        fingertip_site_ids,
        xyz_params,
        fingertip_xyz_mask,
        tangent_params,
        first_images,
        first_visual_cache,
        bool(getattr(cfg.data, "use_low_freq_image", False)),
    )
    _select_policy_state(obs_for_model, cfg, env.get_action_dim())
    _append_charger_pose_to_state(obs_for_model, cfg)
    obs_processed = preprocess_rgbs_perceptual(
        obs_for_model,
        stats,
        cfg.data,
        visual_streams,
        device,
        include_tactile=(model_type == "vitacformer"),
    )
    return obs_processed, obs_for_model["rgbs_images"]


def _prepare_policy_input_batch(
    env,
    obs,
    first_images,
    first_visual_caches,
    stats,
    cfg,
    model_type,
    device,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask,
    object_mask,
    depth_params=None,
    fingertip_site_ids=None,
    xyz_params=None,
    fingertip_xyz_mask=None,
    tangent_params=None,
):
    """Assemble one ACT inference batch from vectorized ManiFeel observations."""
    batch_size = int(env.num_envs)
    processed_items = []
    rgbs_items = []
    for index in range(batch_size):
        item_obs = {
            "state": np.asarray(obs["state"][index], dtype=np.float32),
            "images": {"front": np.asarray(obs["images"]["front"][index])},
        }
        processed, rgbs_images = _prepare_policy_input(
            env.get_env_view(index),
            item_obs,
            item_obs["images"],
            first_images[index],
            stats,
            cfg,
            model_type,
            device,
            visual_streams,
            site_map,
            rgbs_params,
            robot_mask,
            object_mask,
            depth_params,
            fingertip_site_ids,
            xyz_params,
            fingertip_xyz_mask,
            tangent_params,
            first_visual_caches[index],
        )
        processed_items.append(processed)
        rgbs_items.append(rgbs_images)

    keys = processed_items[0].keys()
    return {key: torch.cat([item[key] for item in processed_items], dim=0) for key in keys}, rgbs_items


def _test_manifeel_batch(
    model,
    env,
    stats,
    cfg,
    model_type,
    device,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask,
    object_mask,
    depth_params,
    fingertip_site_ids,
    xyz_params,
    fingertip_xyz_mask,
    tangent_params,
):
    """Evaluate a fixed number of episodes in waves of Isaac Gym environments."""
    total_episodes = int(cfg.evaluate.num_episodes)
    if total_episodes < 1:
        raise ValueError(f"evaluate.num_episodes must be positive, got {total_episodes}.")

    batch_size = int(env.num_envs)
    max_timesteps = int(env.max_step)
    chunk_size = int(cfg.model.chunk_size)
    action_dim = env.get_action_dim()
    success_tracker = SuccessTracker()
    completed = 0
    model.eval()

    with tqdm(total=total_episodes, desc=f"ACT Isaac Gym eval ({batch_size} envs)") as progress:
        with torch.no_grad():
            while completed < total_episodes:
                tracked = min(batch_size, total_episodes - completed)
                active = np.arange(batch_size) < tracked
                obs = env.reset_batch()
                first_images = [
                    {key: np.asarray(value[index]).copy() for key, value in obs["images"].items()}
                    for index in range(batch_size)
                ]
                first_visual_caches = [{} for _ in range(batch_size)]
                if bool(getattr(cfg.data, "use_low_freq_image", False)):
                    for index in range(batch_size):
                        item_obs = {
                            "state": obs["state"][index],
                            "images": {"front": obs["images"]["front"][index]},
                        }
                        first_visual_caches[index] = _build_first_visual_cache(
                            env.get_env_view(index),
                            first_images[index],
                            item_obs,
                            visual_streams,
                            site_map,
                            rgbs_params,
                            robot_mask,
                            object_mask,
                            depth_params,
                            fingertip_site_ids,
                            xyz_params,
                            fingertip_xyz_mask,
                            tangent_params,
                        )

                all_time_actions = torch.zeros(
                    (batch_size, max_timesteps, max_timesteps + chunk_size, action_dim),
                    device=device,
                )
                final_success = np.zeros(batch_size, dtype=bool)

                with torch.inference_mode():
                    for timestep in range(max_timesteps):
                        processed, rgbs_items = _prepare_policy_input_batch(
                            env,
                            obs,
                            first_images,
                            first_visual_caches,
                            stats,
                            cfg,
                            model_type,
                            device,
                            visual_streams,
                            site_map,
                            rgbs_params,
                            robot_mask,
                            object_mask,
                            depth_params,
                            fingertip_site_ids,
                            xyz_params,
                            fingertip_xyz_mask,
                            tangent_params,
                        )
                        # Interactive policy-input inspection is intentionally
                        # restricted to env000 in a vectorized rollout.
                        if _maybe_show_policy_inputs(rgbs_items[0], visual_streams, cfg):
                            cv2.destroyWindow("policy_input_rgbs")
                            return success_tracker

                        all_actions = model.get_action(processed)
                        expected_shape = (batch_size, chunk_size, action_dim)
                        if tuple(all_actions.shape) != expected_shape:
                            raise RuntimeError(
                                f"ACT batch action shape must be {expected_shape}, got {tuple(all_actions.shape)}."
                            )
                        all_time_actions[:, timestep, timestep:timestep + chunk_size] = all_actions

                        action_history = all_time_actions[:, :, timestep]
                        populated = torch.all(action_history != 0, dim=-1)
                        weights = torch.exp(
                            -0.01 * torch.arange(max_timesteps, device=device, dtype=action_history.dtype)
                        ).unsqueeze(0) * populated.to(action_history.dtype)
                        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
                        raw_actions = (action_history * weights.unsqueeze(-1)).sum(dim=1)
                        raw_actions[torch.from_numpy(~active).to(device)] = 0.0
                        actions = denormalize_action(
                            raw_actions.cpu().numpy(),
                            stats["action_mean"],
                            stats["action_std"],
                        )

                        obs, step_success, done, _ = env.step_batch(actions)
                        # Completed environments may already have been reset
                        # internally by Isaac Gym. Only score the rollout that
                        # was active at this timestep.
                        final_success[active] |= np.asarray(step_success, dtype=bool)[active]
                        active &= ~np.asarray(done, dtype=bool)
                        if not active.any():
                            break

                for index in range(tracked):
                    success_tracker.update({"success": {"final_success": bool(final_success[index])}})
                completed += tracked
                progress.update(tracked)
                rates = success_tracker.get_success_rates()
                progress.set_postfix({key: f"{value * 100:.1f}%" for key, value in rates.items()})

    if bool(getattr(cfg.evaluate, "show_policy_input_view", False)) and not _POLICY_INPUT_VIEW_DISABLED:
        cv2.destroyWindow("policy_input_rgbs")
    return success_tracker


def _test_manifeel_batch_gpu(
    model,
    env,
    stats,
    cfg,
    model_type,
    device,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask,
    object_mask,
    depth_params,
    fingertip_site_ids,
    xyz_params,
    fingertip_xyz_mask,
    tangent_params,
):
    """Vectorized ManiFeel ACT evaluation with no per-step image CPU copies."""
    del model_type, site_map, rgbs_params, robot_mask, object_mask, depth_params
    del fingertip_site_ids, xyz_params, fingertip_xyz_mask, tangent_params
    total_episodes = int(cfg.evaluate.num_episodes)
    if total_episodes < 1:
        raise ValueError(f"evaluate.num_episodes must be positive, got {total_episodes}.")
    batch_size, max_timesteps = int(env.num_envs), int(env.max_step)
    chunk_size, action_dim = int(cfg.model.chunk_size), env.get_action_dim()
    stats_gpu = _gpu_eval_stats(stats, device)
    success_tracker, completed = SuccessTracker(), 0
    profile_gpu = bool(getattr(env, "profile_gpu_pipeline", False))
    timing_events = {"preprocess": [], "act": [], "sim_and_modalities": []}
    timing_stream = torch.cuda.current_stream(device) if profile_gpu else None
    model.eval()

    with tqdm(total=total_episodes, desc=f"ACT Isaac Gym GPU eval ({batch_size} envs)") as progress:
        with torch.inference_mode():
            while completed < total_episodes:
                tracked = min(batch_size, total_episodes - completed)
                active = torch.arange(batch_size, device=device) < tracked
                obs = env.reset_batch_torch()
                model_index = device.index if device.index is not None else torch.cuda.current_device()
                env_index = (obs["state"].device.index if obs["state"].device.index is not None
                             else torch.cuda.current_device())
                if obs["state"].device.type != device.type or env_index != model_index:
                    raise RuntimeError(
                        "ACT model and ManiFeel Isaac Gym use different CUDA devices: "
                        f"model={device}, env={obs['state'].device}. Set training.device and "
                        "evaluate.env.isaacgym_overrides to the same CUDA ordinal."
                    )
                # Clone all requested visual tensors once at reset.  This is
                # the @visual source; @live components continue using obs.
                first_images = {key: value.clone() for key, value in obs["images"].items()}
                all_time_actions = torch.zeros(
                    (batch_size, max_timesteps, max_timesteps + chunk_size, action_dim), device=device
                )
                final_success = torch.zeros(batch_size, device=device, dtype=torch.bool)

                for timestep in range(max_timesteps):
                    if profile_gpu:
                        preprocess_start = torch.cuda.Event(enable_timing=True)
                        preprocess_end = torch.cuda.Event(enable_timing=True)
                        act_start = torch.cuda.Event(enable_timing=True)
                        act_end = torch.cuda.Event(enable_timing=True)
                        sim_start = torch.cuda.Event(enable_timing=True)
                        sim_end = torch.cuda.Event(enable_timing=True)
                        preprocess_start.record(timing_stream)
                    processed = _preprocess_manifeel_batch_gpu(
                        obs, first_images, stats_gpu, cfg, visual_streams
                    )
                    if profile_gpu:
                        preprocess_end.record(timing_stream)
                    if bool(getattr(cfg.evaluate, "show_policy_input_view", False)):
                        debug_images = _gpu_policy_input_debug(obs, first_images, cfg, visual_streams)
                        if _maybe_show_policy_inputs(debug_images, visual_streams, cfg):
                            cv2.destroyWindow("policy_input_rgbs")
                            return success_tracker

                    if profile_gpu:
                        act_start.record(timing_stream)
                    all_actions = model.get_action(processed)
                    if profile_gpu:
                        act_end.record(timing_stream)
                    expected_shape = (batch_size, chunk_size, action_dim)
                    if tuple(all_actions.shape) != expected_shape:
                        raise RuntimeError(
                            f"ACT batch action shape must be {expected_shape}, got {tuple(all_actions.shape)}."
                        )
                    all_time_actions[:, timestep, timestep:timestep + chunk_size] = all_actions
                    action_history = all_time_actions[:, :, timestep]
                    populated = torch.all(action_history != 0, dim=-1)
                    weights = torch.exp(
                        -0.01 * torch.arange(max_timesteps, device=device, dtype=action_history.dtype)
                    ).unsqueeze(0) * populated.to(action_history.dtype)
                    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
                    raw_actions = (action_history * weights.unsqueeze(-1)).sum(dim=1)
                    raw_actions = raw_actions * active.unsqueeze(-1).to(raw_actions.dtype)
                    actions = raw_actions * stats_gpu["action_std"] + stats_gpu["action_mean"]
                    if profile_gpu:
                        sim_start.record(timing_stream)
                    obs, step_success, done, _ = env.step_batch_torch(actions)
                    if profile_gpu:
                        sim_end.record(timing_stream)
                        # Querying elapsed time is deferred until the wave
                        # ends so profiling does not synchronize every step.
                        timing_events["preprocess"].append((preprocess_start, preprocess_end))
                        timing_events["act"].append((act_start, act_end))
                        timing_events["sim_and_modalities"].append((sim_start, sim_end))
                    final_success |= step_success & active
                    active &= ~done
                    if not bool(active.any()):
                        break

                # This is the sole regular device→host copy in the fast path.
                for success in final_success[:tracked].detach().cpu().tolist():
                    success_tracker.update({"success": {"final_success": bool(success)}})
                completed += tracked
                progress.update(tracked)
                rates = success_tracker.get_success_rates()
                progress.set_postfix({key: f"{value * 100:.1f}%" for key, value in rates.items()})

    if profile_gpu:
        torch.cuda.synchronize(device)
        timing_ms = {
            name: sum(start.elapsed_time(end) for start, end in pairs)
            for name, pairs in timing_events.items()
        }
        total_ms = sum(timing_ms.values())
        print(
            "[ACT GPU eval timing] "
            + ", ".join(f"{name}={value / 1000.0:.2f}s" for name, value in timing_ms.items())
            + f", accounted_total={total_ms / 1000.0:.2f}s"
        )

    if bool(getattr(cfg.evaluate, "show_policy_input_view", False)) and not _POLICY_INPUT_VIEW_DISABLED:
        cv2.destroyWindow("policy_input_rgbs")
    return success_tracker


def test(
    model,
    env,
    stats,
    cfg,
    model_type,
    device,
    visual_streams,
    site_map,
    rgbs_params,
    robot_mask=None,
    object_mask=None,
    depth_params=None,
    fingertip_site_ids=None,
    xyz_params=None,
    fingertip_xyz_mask=None,
    tangent_params=None,
):
    """Run RGB-S simulation evaluation for ACT/VitacFormer."""
    if model_type not in {"act", "vitacformer"}:
        raise ValueError(f"evaluate_rgbs.py only supports act/vitacformer, got {model_type}")

    if _is_manifeel_env(env) and bool(getattr(env, "gpu_observation_pipeline", False)):
        return _test_manifeel_batch_gpu(
            model, env, stats, cfg, model_type, device, visual_streams, site_map, rgbs_params,
            robot_mask, object_mask, depth_params, fingertip_site_ids, xyz_params,
            fingertip_xyz_mask, tangent_params,
        )
    if _is_manifeel_env(env) and int(getattr(env, "num_envs", 1)) > 1:
        return _test_manifeel_batch(
            model, env, stats, cfg, model_type, device, visual_streams, site_map, rgbs_params,
            robot_mask, object_mask, depth_params, fingertip_site_ids, xyz_params,
            fingertip_xyz_mask, tangent_params,
        )

    max_timesteps = int(env.max_step)
    chunk_size = int(cfg.model.chunk_size)
    action_dim = env.get_action_dim()

    success_tracker = SuccessTracker()
    model.eval()

    with torch.no_grad():
        for episode in tqdm(range(cfg.evaluate.num_episodes)):
            obs = env.reset()
            first_images = {k: v.copy() for k, v in obs["images"].items()}
            first_visual_cache = {}
            if bool(getattr(cfg.data, "use_low_freq_image", False)):
                first_visual_cache = _build_first_visual_cache(
                    env,
                    first_images,
                    obs,
                    visual_streams,
                    site_map,
                    rgbs_params,
                    robot_mask,
                    object_mask,
                    depth_params,
                    fingertip_site_ids,
                    xyz_params,
                    fingertip_xyz_mask,
                    tangent_params,
                )
            all_time_actions = torch.zeros(
                [max_timesteps, max_timesteps + chunk_size, action_dim],
                device=device,
            )

            with torch.inference_mode():
                for t in range(max_timesteps):
                    obs_processed, rgbs_images = _prepare_policy_input(
                        env,
                        obs,
                        obs["images"],
                        first_images,
                        stats,
                        cfg,
                        model_type,
                        device,
                        visual_streams,
                        site_map,
                        rgbs_params,
                        robot_mask,
                        object_mask,
                        depth_params,
                        fingertip_site_ids,
                        xyz_params,
                        fingertip_xyz_mask,
                        tangent_params,
                        first_visual_cache,
                    )
                    if _maybe_show_policy_inputs(rgbs_images, visual_streams, cfg):
                        cv2.destroyWindow("policy_input_rgbs")
                        return success_tracker

                    all_actions = model.get_action(obs_processed)
                    all_time_actions[[t], t:t + chunk_size] = all_actions

                    actions_for_curr_step = all_time_actions[:, t]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    k = 0.01
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights).to(device).unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)

                    raw_action = raw_action.squeeze(0).cpu().numpy()
                    action = denormalize_action(
                        raw_action,
                        stats["action_mean"],
                        stats["action_std"],
                    )

                    obs, reward, done, info = env.step(action)
                    if done:
                        break

            success_tracker.update(info)
            success_rates = success_tracker.get_success_rates()
            tqdm.write(
                f"Episode {episode + 1}/{cfg.evaluate.num_episodes} Success Rates: "
                + ", ".join([f"{k}: {v * 100:.2f}%" for k, v in success_rates.items()])
            )

    if bool(getattr(cfg.evaluate, "show_policy_input_view", False)) and not _POLICY_INPUT_VIEW_DISABLED:
        cv2.destroyWindow("policy_input_rgbs")
    return success_tracker


def run_simulation_evaluation(
    model: torch.nn.Module,
    env,
    stats: Dict,
    cfg: DictConfig,
    model_type: str,
    device: torch.device,
    num_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """Small API-compatible wrapper for scheduled evaluation callers."""
    eval_episodes = num_episodes if num_episodes is not None else cfg.evaluate.num_episodes
    original_num_episodes = cfg.evaluate.num_episodes
    cfg.evaluate.num_episodes = eval_episodes

    eval_seed = OmegaConf.select(cfg, "evaluate.env.seed", default=cfg.evaluate.seed)
    reset_evaluation_random_state(env, eval_seed)

    visual_streams = _resolve_visual_streams(cfg)
    rgbs_params = None
    tangent_params = None
    depth_params = None
    fingertip_site_ids = None
    xyz_params = None
    fingertip_xyz_mask = None
    site_map = None
    # These masks are only meaningful for legacy MuJoCo robot_only /
    # object_only visual streams. ManiFeel does not render those streams, but
    # test() has a shared signature, so always provide explicit None values.
    robot_mask = None
    object_mask = None
    if not _is_manifeel_env(env):
        if visual_inputs.uses_saliency(visual_streams):
            _ensure_rgbs_dependencies()
            rgbs_params = _load_rgbs_params(cfg)
        if visual_inputs.uses_tangent_saliency(visual_streams):
            _ensure_tangent_saliency_dependencies()
            tangent_params = _load_tangent_saliency_params(cfg)
        if visual_inputs.uses_saliency(visual_streams) or visual_inputs.uses_tangent_saliency(visual_streams):
            site_map = (
                visual_modalities.build_touch_site_map(env.model)
                if visual_inputs.uses_tangent_saliency(visual_streams)
                else rgbs_saliency.build_touch_site_map(env.model)
            )
        if visual_inputs.uses_depth(visual_streams):
            _ensure_depth_dependencies()
            depth_params = _load_depth_params(cfg)
            if visual_inputs.uses_fingertip_depth(visual_streams):
                fingertip_site_ids = depth_helpers.fingertip_site_ids(env.model)
        if visual_inputs.uses_xyz(visual_streams):
            _ensure_xyz_dependencies()
            xyz_params = _load_xyz_params(cfg)
            fingertip_xyz_mask = _build_fingertip_xyz_mask(cfg, env, xyz_params, visual_streams)
        robot_mask = _build_robot_only_mask(cfg, env, visual_streams)
        object_mask = _build_object_only_mask(cfg, env, visual_streams)
    success_tracker = test(
        model,
        env,
        stats,
        cfg,
        model_type,
        device,
        visual_streams,
        site_map,
        rgbs_params,
        robot_mask,
        object_mask,
        depth_params,
        fingertip_site_ids,
        xyz_params,
        fingertip_xyz_mask,
        tangent_params,
    )

    cfg.evaluate.num_episodes = original_num_episodes
    return success_tracker.get_success_rates()


@hydra.main(version_base=None, config_name="config", config_path="conf")
def main(cfg: DictConfig):
    print("=" * 80)
    print("RGB-S Evaluation Configuration:")
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)

    visual_streams = _resolve_visual_streams(cfg)

    set_seed(cfg.evaluate.seed)
    requested_device = (
        cfg.training.device
        if "training" in cfg and "device" in cfg.training
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = get_device(requested_device)

    checkpoint_dir = os.path.dirname(cfg.evaluate.checkpoint_path)
    stats_path = os.path.join(checkpoint_dir, "normalization_stats.npz")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Normalization stats not found: {stats_path}")
    stats = np.load(stats_path)

    env = instantiate(cfg.evaluate.env)
    env.reset()

    state_dim = _policy_state_dim(env, cfg)
    if _include_charger_pose_in_state(cfg):
        state_dim += CHARGER_POSE_STATE_DIM
        print(f"[state] appending charger_pose to policy state: state_dim={state_dim}")

    from Imitation.utils.model_config import setup_model_config_evaluate

    model_type = setup_model_config_evaluate(cfg, env, state_dim)
    if model_type not in {"act", "vitacformer"}:
        raise ValueError(f"evaluate_rgbs.py only supports act/vitacformer, got {model_type}")
    image_channels = _image_channels_for_streams(visual_streams)
    OmegaConf.update(cfg, "model.image_channels", image_channels, force_add=True)

    rgbs_params = None
    tangent_params = None
    depth_params = None
    fingertip_site_ids = None
    xyz_params = None
    fingertip_xyz_mask = None
    if not _is_manifeel_env(env):
        if visual_inputs.uses_saliency(visual_streams):
            _ensure_rgbs_dependencies()
            rgbs_params = _load_rgbs_params(cfg)
            print(
                "[rgbs] "
                f"sigma={rgbs_params['sigma']} "
                f"force_threshold={rgbs_params['force_threshold']} "
                f"clip_value={rgbs_params['clip_value']}"
            )
        if visual_inputs.uses_tangent_saliency(visual_streams):
            _ensure_tangent_saliency_dependencies()
            tangent_params = _load_tangent_saliency_params(cfg)
            print(
                "[tangent-saliency] "
                f"sigma={tangent_params['sigma']} "
                f"force_threshold={tangent_params['force_threshold']} "
                f"clip_value={tangent_params['clip_value']}"
            )
        if visual_inputs.uses_depth(visual_streams):
            _ensure_depth_dependencies()
            depth_params = _load_depth_params(cfg)
            print(
                "[depth] "
                f"near={depth_params['near']} "
                f"far={depth_params['far']} "
                f"fingertip_sigma={depth_params['fingertip_sigma']}"
            )
        if visual_inputs.uses_xyz(visual_streams):
            _ensure_xyz_dependencies()
            xyz_params = _load_xyz_params(cfg)
            print(
                "[xyz] "
                f"near={xyz_params['near']} "
                f"far={xyz_params['far']} "
                f"fingertip_geom_source={xyz_params['fingertip_geom_source']}"
            )

    model = instantiate(cfg.model)
    model = model.to(device)
    checkpoint = load_checkpoint(model, None, cfg.evaluate.checkpoint_path, device)
    model.eval()

    site_map = None
    robot_mask = object_mask = None
    if not _is_manifeel_env(env):
        if visual_inputs.uses_saliency(visual_streams) or visual_inputs.uses_tangent_saliency(visual_streams):
            site_map = (
                visual_modalities.build_touch_site_map(env.model)
                if visual_inputs.uses_tangent_saliency(visual_streams)
                else rgbs_saliency.build_touch_site_map(env.model)
            )
        if visual_inputs.uses_fingertip_depth(visual_streams):
            fingertip_site_ids = depth_helpers.fingertip_site_ids(env.model)
        if visual_inputs.uses_xyz(visual_streams):
            fingertip_xyz_mask = _build_fingertip_xyz_mask(cfg, env, xyz_params, visual_streams)
        robot_mask = _build_robot_only_mask(cfg, env, visual_streams)
        object_mask = _build_object_only_mask(cfg, env, visual_streams)
    print(
        f"[visual] mode={getattr(cfg.data, 'visual_input_mode', 'rgb')} "
        f"streams={list(cfg.data.camera_names)} image_channels={cfg.model.image_channels}"
    )
    if site_map is not None:
        print(f"[rgbs] touch_sites={len(site_map)}")
    if fingertip_xyz_mask is not None:
        print(f"[xyz] fingertip_geoms={int(fingertip_xyz_mask.sum())}")
    if robot_mask is not None:
        print(f"[rgbs] robot_only_geoms={int(robot_mask.sum())}")
    if object_mask is not None:
        print(f"[rgbs] object_only_geoms={int(object_mask.sum())}")

    success_tracker = test(
        model,
        env,
        stats,
        cfg,
        model_type,
        device,
        visual_streams,
        site_map,
        rgbs_params,
        robot_mask,
        object_mask,
        depth_params,
        fingertip_site_ids,
        xyz_params,
        fingertip_xyz_mask,
        tangent_params,
    )

    print(f"Loaded checkpoint: {cfg.evaluate.checkpoint_path}")
    print(f"Trained epoch: {checkpoint['epoch']}")
    if success_tracker.has_data():
        success_tracker.print_summary()


if __name__ == "__main__":
    main()
