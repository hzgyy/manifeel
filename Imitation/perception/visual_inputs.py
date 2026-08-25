from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

try:
    import h5py
except ImportError:  # ManiFeel Zarr-only environments need not install h5py.
    h5py = None
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class ComponentSpec:
    kind: str
    time: str = "live"


@dataclass(frozen=True)
class StreamSpec:
    name: str
    base_camera: str
    components: Tuple[ComponentSpec, ...]

    @property
    def channel_count(self) -> int:
        return sum(component_channels(component.kind) for component in self.components)


FINGERTIP_SUFFIX = "_fingertips"
SALIENCY_SUFFIX = "_saliency"
TANGENT_SALIENCY_SUFFIX = "_tangent"
ROBOT_ONLY_SUFFIX = "_robot_only"
OBJECT_ONLY_SUFFIX = "_object_only"
DEPTH_SUFFIX = "_depth"

COMPONENT_CHANNELS = {
    "rgb": 3,
    "saliency": 1,
    "saliency_rgb": 3,
    # ManiFeel stores the RGB-S tactile projection as
    # [normal, shear_x, shear_y].  Unlike an RGB image, shear is signed and
    # must therefore bypass ImageNet normalization.
    "tactile_saliency": 3,
    "tangent_saliency": 2,
    "scene_depth": 1,
    "scene_depth_rgb": 3,
    "fingertip_depth": 1,
    "fingertip_depth_rgb": 3,
    "scene_xyz": 3,
    "fingertip_xyz": 3,
    "robot_only": 3,
    "object_only": 3,
    "zero1": 1,
    "zero3": 3,
}

DEFAULT_COMPONENT_TIME = {
    "rgb": "visual",
    "scene_depth": "visual",
    "scene_depth_rgb": "visual",
    "scene_xyz": "visual",
    "saliency": "live",
    "saliency_rgb": "live",
    "tactile_saliency": "live",
    "tangent_saliency": "live",
    "fingertip_depth": "live",
    "fingertip_depth_rgb": "live",
    "fingertip_xyz": "live",
    "robot_only": "live",
    "object_only": "live",
    "zero1": "live",
    "zero3": "live",
}

LEGACY_FIELDS = {
    "depth_input_mode": "none",
    "spatial_input_mode": "none",
    "use_rgbs_saliency": False,
    "use_rgbs_robot_only": False,
    "use_rgbs_object_only": False,
    "use_saliency_as_camera": False,
}


def component_channels(kind: str) -> int:
    if kind not in COMPONENT_CHANNELS:
        raise ValueError(f"Unsupported visual component: {kind}")
    return COMPONENT_CHANNELS[kind]


def _component(kind: str, time: Optional[str] = None) -> ComponentSpec:
    if kind not in COMPONENT_CHANNELS:
        raise ValueError(f"Unsupported visual component: {kind}")
    resolved_time = time or DEFAULT_COMPONENT_TIME[kind]
    if resolved_time not in {"visual", "live"}:
        raise ValueError(f"Unsupported component time '{resolved_time}' for {kind}")
    return ComponentSpec(kind=kind, time=resolved_time)


def _stream(name: str, base_camera: str, components: Sequence[str]) -> StreamSpec:
    return StreamSpec(
        name=name,
        base_camera=base_camera,
        components=tuple(_component(kind) for kind in components),
    )


def _default_base_camera(data_cfg: DictConfig) -> str:
    base_camera = getattr(data_cfg, "visual_base_camera", None)
    if base_camera:
        return str(base_camera)
    camera_names = getattr(data_cfg, "camera_names", None)
    if camera_names:
        return str(camera_names[0])
    return "third_person_cam1"


def _reject_legacy_visual_config(data_cfg: DictConfig) -> None:
    enabled = []
    for field, default in LEGACY_FIELDS.items():
        value = getattr(data_cfg, field, default)
        if isinstance(default, bool):
            if bool(value) != default:
                enabled.append(field)
        else:
            if str(value or default) != default:
                enabled.append(field)
    if enabled:
        raise ValueError(
            "Legacy visual input fields are no longer supported in the RGB-S path. "
            f"Use data.visual_input_mode / data.visual_streams instead. Legacy fields set: {enabled}"
        )


def preset_streams(mode: str, base_camera: str) -> List[StreamSpec]:
    """Return stream specs for supported named visual-input experiments."""
    b = base_camera
    presets = {
        "rgb": [_stream(b, b, ["rgb"])],
        "rgb_saliency": [_stream(b, b, ["rgb", "saliency"])],
        "rgb_fingertip_depth": [_stream(b, b, ["rgb", "fingertip_depth"])],
        "rgbs_saliency_tangent": [_stream(b, b, ["rgb", "saliency", "tangent_saliency"])],
        "rgbs_robot_only": [_stream(b, b, ["rgb", "robot_only"])],
        "rgbs_object_only": [_stream(b, b, ["rgb", "object_only"])],
        "rgbs_robot_object": [_stream(b, b, ["rgb", "robot_only", "object_only"])],
        "rgbs_saliency_robot": [_stream(b, b, ["rgb", "saliency", "robot_only"])],
        "rgbs_saliency_object": [_stream(b, b, ["rgb", "saliency", "object_only"])],
        "rgbs_saliency_robot_object": [
            _stream(b, b, ["rgb", "saliency", "robot_only", "object_only"])
        ],
        "saliency_as_camera": [
            _stream(b, b, ["rgb"]),
            _stream(f"{b}{SALIENCY_SUFFIX}", b, ["saliency_rgb"]),
        ],
        "rgb_saliency_robot_object_cameras": [
            _stream(b, b, ["rgb"]),
            _stream(f"{b}{SALIENCY_SUFFIX}", b, ["saliency_rgb"]),
            _stream(f"{b}{ROBOT_ONLY_SUFFIX}", b, ["robot_only"]),
            _stream(f"{b}{OBJECT_ONLY_SUFFIX}", b, ["object_only"]),
        ],
        "depth_camera_fingertip_saliency": [
            _stream(f"{b}{DEPTH_SUFFIX}", b, ["scene_depth_rgb", "zero1"]),
            _stream(f"{b}{FINGERTIP_SUFFIX}", b, ["fingertip_depth_rgb", "saliency"]),
        ],
        "rgb_depth_fingertip_saliency": [
            _stream(b, b, ["rgb", "scene_depth"]),
            _stream(f"{b}{FINGERTIP_SUFFIX}", b, ["fingertip_depth_rgb", "saliency"]),
        ],
        "rgb_fingertip_saliency_single": [
            _stream(b, b, ["rgb", "fingertip_depth", "saliency"])
        ],
        "depth_single_stream": [
            _stream(b, b, ["rgb", "scene_depth", "fingertip_depth", "saliency"])
        ],
        "depth_single_stream_tangent": [
            _stream(b, b, ["rgb", "fingertip_depth", "saliency","tangent_saliency"])
        ],
        "xyz_two_stream": [
            _stream(b, b, ["rgb", "scene_xyz", "zero1"]),
            _stream(f"{b}{FINGERTIP_SUFFIX}", b, ["zero3", "fingertip_xyz", "saliency"]),
        ],
        "xyz_single_stream": [
            _stream(b, b, ["rgb", "scene_xyz", "fingertip_xyz", "saliency"])
        ],
        "rgb_depth_saliency_triple": [
            _stream(b, b, ["rgb"]),
            _stream(f"{b}{DEPTH_SUFFIX}", b, ["scene_depth_rgb"]),
            _stream(f"{b}{SALIENCY_SUFFIX}", b, ["saliency_rgb"]),
        ],
        "depth_single_no_rgb": [
            _stream(b, b, ["zero3", "scene_depth", "fingertip_depth", "saliency"])
        ],
        "depth_single_no_scene_depth": [
            _stream(b, b, ["rgb", "zero1", "fingertip_depth", "saliency"])
        ],
        "depth_single_no_fingertip_depth": [
            _stream(b, b, ["rgb", "scene_depth", "zero1", "saliency"])
        ],
        "depth_single_no_saliency": [
            _stream(b, b, ["rgb", "scene_depth", "fingertip_depth", "zero1"])
        ],
        "depth_single_static_only": [
            _stream(b, b, ["rgb", "scene_depth", "zero1", "zero1"])
        ],
        "depth_single_live_only": [
            _stream(b, b, ["zero3", "zero1", "fingertip_depth", "saliency"])
        ],
        "depth_single_fingertip_only": [
            _stream(b, b, ["zero3", "zero1", "fingertip_depth", "zero1"])
        ],
        "depth_single_saliency_only": [
            _stream(b, b, ["zero3", "zero1", "zero1", "saliency"])
        ],
    }
    if mode not in presets:
        raise ValueError(
            f"Unsupported data.visual_input_mode: {mode}. "
            f"Available presets: {sorted(presets)} or use visual_input_mode=custom."
        )
    return presets[mode]


def parse_visual_streams(spec: str) -> List[StreamSpec]:
    """Parse 'stream=base:comp@time+comp;...' custom stream specs."""
    if not spec:
        raise ValueError("data.visual_input_mode=custom requires data.visual_streams.")
    streams = []
    for stream_text in str(spec).split(";"):
        stream_text = stream_text.strip()
        if not stream_text:
            continue
        if "=" not in stream_text or ":" not in stream_text:
            raise ValueError(f"Invalid visual stream spec: {stream_text}")
        name, rest = stream_text.split("=", 1)
        base_camera, components_text = rest.split(":", 1)
        components = []
        for token in components_text.split("+"):
            token = token.strip()
            if not token:
                continue
            if "@" in token:
                kind, time = token.split("@", 1)
                components.append(_component(kind.strip(), time.strip()))
            else:
                components.append(_component(token))
        if not components:
            raise ValueError(f"Visual stream {name} has no components.")
        streams.append(
            StreamSpec(
                name=name.strip(),
                base_camera=base_camera.strip(),
                components=tuple(components),
            )
        )
    if not streams:
        raise ValueError("No visual streams parsed from data.visual_streams.")
    return streams


def validate_streams(streams: Sequence[StreamSpec]) -> None:
    if not streams:
        raise ValueError("At least one visual stream is required.")
    channel_counts = {stream.channel_count for stream in streams}
    if len(channel_counts) != 1:
        detail = {stream.name: stream.channel_count for stream in streams}
        raise ValueError(
            "All visual streams must have the same channel count because current "
            f"ACT/VitacFormer code stacks streams into one tensor. Got: {detail}"
        )


def resolve_visual_streams(data_cfg: DictConfig) -> List[StreamSpec]:
    """Resolve visual input config and mirror stream names into data.camera_names."""
    _reject_legacy_visual_config(data_cfg)
    mode = str(getattr(data_cfg, "visual_input_mode", "rgb") or "rgb")
    base_camera = _default_base_camera(data_cfg)
    if mode == "custom":
        streams = parse_visual_streams(str(getattr(data_cfg, "visual_streams", "")))
    else:
        streams = preset_streams(mode, base_camera)
    validate_streams(streams)
    OmegaConf.update(data_cfg, "visual_base_camera", base_camera, force_add=True)
    OmegaConf.update(data_cfg, "camera_names", [stream.name for stream in streams], force_add=True)
    OmegaConf.update(data_cfg, "image_channels", streams[0].channel_count, force_add=True)
    return streams


def stream_names(streams: Sequence[StreamSpec]) -> List[str]:
    return [stream.name for stream in streams]


def image_channels(streams: Sequence[StreamSpec]) -> int:
    validate_streams(streams)
    return streams[0].channel_count


def uses_component(streams: Sequence[StreamSpec], kinds: Union[Iterable[str], str]) -> bool:
    if isinstance(kinds, str):
        kinds = {kinds}
    else:
        kinds = set(kinds)
    return any(component.kind in kinds for stream in streams for component in stream.components)


def uses_saliency(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, {"saliency", "saliency_rgb"})


def uses_tactile_saliency(streams: Sequence[StreamSpec]) -> bool:
    """Whether a ManiFeel three-channel tactile saliency map is requested."""
    return uses_component(streams, "tactile_saliency")


def uses_tangent_saliency(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, "tangent_saliency")


def uses_depth(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, {"scene_depth", "scene_depth_rgb", "fingertip_depth", "fingertip_depth_rgb"})


def uses_fingertip_depth(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, {"fingertip_depth", "fingertip_depth_rgb"})


def uses_xyz(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, {"scene_xyz", "fingertip_xyz"})


def uses_fingertip_xyz(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, "fingertip_xyz")


def uses_robot_only(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, "robot_only")


def uses_object_only(streams: Sequence[StreamSpec]) -> bool:
    return uses_component(streams, "object_only")


def image_size_hw(image_size) -> Tuple[int, int]:
    if isinstance(image_size, int):
        return int(image_size), int(image_size)
    values = list(image_size)
    if len(values) == 1:
        return int(values[0]), int(values[0])
    return int(values[0]), int(values[1])


def load_xyz_ranges(hdf5_path: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    if h5py is None:
        raise ImportError("load_xyz_ranges requires h5py (not needed for ManiFeel Zarr inputs).")
    with h5py.File(hdf5_path, "r") as f:
        ranges = {}
        for name in ("scene", "fingertip"):
            min_key = f"xyz_{name}_min"
            max_key = f"xyz_{name}_max"
            if min_key not in f.attrs or max_key not in f.attrs:
                raise KeyError(f"{hdf5_path} missing attrs {min_key}/{max_key}")
            ranges[name] = (
                np.asarray(f.attrs[min_key], dtype=np.float32),
                np.asarray(f.attrs[max_key], dtype=np.float32),
            )
    return ranges


def normalize_xyz_map(xyz: np.ndarray, xyz_range: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float32)
    valid = np.any(xyz != 0.0, axis=-1, keepdims=True)
    xyz_min, xyz_max = xyz_range
    scale = np.maximum(np.asarray(xyz_max) - np.asarray(xyz_min), 1e-6)
    xyz = np.clip((xyz - xyz_min) / scale, 0.0, 1.0)
    return np.where(valid, xyz, 0.0).astype(np.float32)


def scalar_map_to_tensor(image: np.ndarray, resize) -> torch.Tensor:
    image = np.asarray(image, dtype=np.float32)
    image = np.clip(np.squeeze(image), 0.0, 1.0)
    image = torch.from_numpy(image).unsqueeze(0)
    return resize(image)


def signed_tangent_map_to_tensor(image: np.ndarray, resize) -> torch.Tensor:
    """Convert an HWC two-channel signed tangent map without losing its sign."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 2:
        raise ValueError(f"Expected signed tangent map [H,W,2], got {image.shape}")
    image = np.clip(image, -1.0, 1.0)
    return resize(torch.from_numpy(np.transpose(image, (2, 0, 1))))


def tactile_saliency_map_to_tensor(image: np.ndarray, resize) -> torch.Tensor:
    """Keep ManiFeel normal/shear saliency semantics while resizing HWC maps."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected tactile saliency [H,W,3], got {image.shape}")
    output = image.copy()
    output[..., 0] = np.clip(output[..., 0], 0.0, 1.0)
    output[..., 1:] = np.clip(output[..., 1:], -1.0, 1.0)
    return resize(torch.from_numpy(np.transpose(output, (2, 0, 1))))


def map_to_tensor(image: np.ndarray, resize) -> torch.Tensor:
    image = np.asarray(image, dtype=np.float32)
    image = np.clip(image, 0.0, 1.0)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3:
        raise ValueError(f"Expected map [H,W,C], got {image.shape}")
    image = torch.from_numpy(np.transpose(image, (2, 0, 1)))
    return resize(image)


def zero_tensor(channels: int, image_size) -> torch.Tensor:
    height, width = image_size_hw(image_size)
    return torch.zeros((channels, height, width), dtype=torch.float32)


def hdf5_component_key(component: ComponentSpec, stream: StreamSpec) -> Optional[str]:
    base = stream.base_camera
    kind = component.kind
    if kind == "rgb":
        return f"obs/images/{base}"
    if kind in {"saliency", "saliency_rgb"}:
        return f"obs/saliency/{base}"
    if kind == "tactile_saliency":
        raise ValueError("tactile_saliency is a ManiFeel Zarr-only component.")
    if kind == "tangent_saliency":
        return f"obs/saliency/{base}{TANGENT_SALIENCY_SUFFIX}"
    if kind in {"scene_depth", "scene_depth_rgb"}:
        return f"obs/depth/{base}"
    if kind in {"fingertip_depth", "fingertip_depth_rgb"}:
        return f"obs/depth/{base}{FINGERTIP_SUFFIX}"
    if kind == "scene_xyz":
        return f"obs/xyz/{base}"
    if kind == "fingertip_xyz":
        return f"obs/xyz/{base}{FINGERTIP_SUFFIX}"
    if kind == "robot_only":
        return f"obs/images/{base}{ROBOT_ONLY_SUFFIX}"
    if kind == "object_only":
        return f"obs/images/{base}{OBJECT_ONLY_SUFFIX}"
    if kind.startswith("zero"):
        return None
    raise ValueError(f"Unsupported visual component: {kind}")


def _component_timestep(component: ComponentSpec, visual_t: int, live_t: int) -> int:
    return visual_t if component.time == "visual" else live_t


def build_hdf5_stream_tensor(
    ep,
    stream: StreamSpec,
    visual_t: int,
    live_t: int,
    image_transform,
    map_resize,
    xyz_ranges: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray]]],
    image_size,
) -> torch.Tensor:
    channels = []
    for component in stream.components:
        kind = component.kind
        if kind == "zero1":
            channels.append(zero_tensor(1, image_size))
            continue
        if kind == "zero3":
            channels.append(zero_tensor(3, image_size))
            continue
        key = hdf5_component_key(component, stream)
        if key not in ep:
            raise KeyError(f"{ep.name} missing {key}")
        t = _component_timestep(component, visual_t, live_t)
        if kind in {"rgb", "robot_only", "object_only"}:
            channels.append(image_transform(ep[key][t]))
        elif kind in {"saliency", "scene_depth", "fingertip_depth"}:
            channels.append(scalar_map_to_tensor(ep[key][t], map_resize))
        elif kind == "tangent_saliency":
            channels.append(signed_tangent_map_to_tensor(ep[key][t], map_resize))
        elif kind == "tactile_saliency":
            channels.append(tactile_saliency_map_to_tensor(ep[key][t], map_resize))
        elif kind in {"saliency_rgb", "scene_depth_rgb", "fingertip_depth_rgb"}:
            channels.append(scalar_map_to_tensor(ep[key][t], map_resize).repeat(3, 1, 1))
        elif kind in {"scene_xyz", "fingertip_xyz"}:
            if xyz_ranges is None:
                raise RuntimeError("XYZ ranges were not initialized.")
            range_name = "scene" if kind == "scene_xyz" else "fingertip"
            xyz = normalize_xyz_map(ep[key][t].astype(np.float32), xyz_ranges[range_name])
            channels.append(map_to_tensor(xyz, map_resize))
        else:
            raise ValueError(f"Unsupported visual component: {kind}")
    return torch.cat(channels, dim=0)


def manifeel_zarr_component_key(component: ComponentSpec, stream: StreamSpec) -> Optional[str]:
    """Map the supported ManiFeel front-camera components to Zarr data keys."""
    if stream.base_camera != "front":
        raise ValueError(
            "ManiFeel ACT currently supports only the front camera, "
            f"got base_camera={stream.base_camera!r}."
        )
    keys = {
        "rgb": "front",
        "scene_depth": "front_scene_depth",
        "scene_depth_rgb": "front_scene_depth",
        "fingertip_depth": "front_fingertip_depth",
        "fingertip_depth_rgb": "front_fingertip_depth",
        "tactile_saliency": "front_tactile_saliency",
    }
    if component.kind.startswith("zero"):
        return None
    if component.kind not in keys:
        raise ValueError(
            f"Visual component {component.kind!r} is not available in ManiFeel Zarr. "
            "Supported components: rgb, scene_depth, fingertip_depth, tactile_saliency."
        )
    return keys[component.kind]


def required_manifeel_zarr_keys(streams: Sequence[StreamSpec]) -> Set[str]:
    """Return all Zarr data keys required by a ManiFeel visual specification."""
    keys = set()
    for stream in streams:
        for component in stream.components:
            key = manifeel_zarr_component_key(component, stream)
            if key is not None:
                keys.add(key)
    return keys


def build_manifeel_zarr_stream_tensor(
    data,
    stream: StreamSpec,
    visual_t: int,
    live_t: int,
    image_transform,
    map_resize,
    image_size,
) -> torch.Tensor:
    """Build one ACT stream directly from ManiFeel's flat ``data/`` Zarr group."""
    channels = []
    for component in stream.components:
        kind = component.kind
        if kind == "zero1":
            channels.append(zero_tensor(1, image_size))
            continue
        if kind == "zero3":
            channels.append(zero_tensor(3, image_size))
            continue
        key = manifeel_zarr_component_key(component, stream)
        if key not in data:
            raise KeyError(f"ManiFeel Zarr data group is missing {key!r}")
        timestep = _component_timestep(component, visual_t, live_t)
        image = data[key][timestep]
        if kind == "rgb":
            channels.append(image_transform(image))
        elif kind in {"scene_depth", "fingertip_depth"}:
            channels.append(scalar_map_to_tensor(image, map_resize))
        elif kind in {"scene_depth_rgb", "fingertip_depth_rgb"}:
            channels.append(scalar_map_to_tensor(image, map_resize).repeat(3, 1, 1))
        elif kind == "tactile_saliency":
            channels.append(tactile_saliency_map_to_tensor(image, map_resize))
        else:  # kept explicit so future additions cannot silently change semantics.
            raise ValueError(f"Unsupported ManiFeel Zarr component: {kind}")
    return torch.cat(channels, dim=0)


def build_stream_tensor_from_components(
    item: Mapping[str, np.ndarray],
    stream: StreamSpec,
    image_transform,
    map_resize,
    image_size,
) -> torch.Tensor:
    channels = []
    for component in stream.components:
        kind = component.kind
        if kind == "zero1":
            channels.append(zero_tensor(1, image_size))
        elif kind == "zero3":
            channels.append(zero_tensor(3, image_size))
        elif kind in {"rgb", "robot_only", "object_only"}:
            channels.append(image_transform(item[kind]))
        elif kind in {"saliency", "scene_depth", "fingertip_depth"}:
            channels.append(scalar_map_to_tensor(item[kind], map_resize))
        elif kind == "tangent_saliency":
            channels.append(signed_tangent_map_to_tensor(item[kind], map_resize))
        elif kind == "tactile_saliency":
            channels.append(tactile_saliency_map_to_tensor(item[kind], map_resize))
        elif kind in {"saliency_rgb", "scene_depth_rgb", "fingertip_depth_rgb"}:
            channels.append(scalar_map_to_tensor(item[kind], map_resize).repeat(3, 1, 1))
        elif kind in {"scene_xyz", "fingertip_xyz"}:
            channels.append(map_to_tensor(item[kind], map_resize))
        else:
            raise ValueError(f"Unsupported visual component: {kind}")
    return torch.cat(channels, dim=0)


def debug_component_order(streams: Sequence[StreamSpec]) -> List[str]:
    order = []
    for stream in streams:
        for component in stream.components:
            if component.kind.startswith("zero"):
                continue
            if component.kind not in order:
                order.append(component.kind)
    return order
