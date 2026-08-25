#!/usr/bin/env python3
"""Play front RGB, depth, tactile saliency, and TacFF stored in a Zarr dataset.

Examples:
    python scripts/visualize_usb_front_modalities.py
    python scripts/visualize_usb_front_modalities.py --modalities depth saliency tacff --episodes 0
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import zarr

from manifeel.utils.shear_tactile_viz_utils import visualize_tactile_shear_image


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "usb_quan_Aug05"
WINDOW_NAME = "USB front modalities"


class VisualizationError(RuntimeError):
    """Raised for invalid visualization inputs."""


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Zarr dataset directory.")
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=("rgb", "depth", "saliency", "tacff"),
        default=["rgb"],
        help="Panels to display. Default: rgb.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default=None,
        help="Zero-based episode indices. Default: all episodes.",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Playback frame rate. Default: 30.")
    parser.add_argument("--scale", type=float, default=1.0, help="Window scale. Default: 1.0.")
    args = parser.parse_args()
    if args.fps <= 0 or args.scale <= 0:
        parser.error("--fps and --scale must be positive")
    args.modalities = list(dict.fromkeys(args.modalities))
    return args


def _validate_dataset(dataset_path: Path, modalities: Sequence[str]):
    if not dataset_path.is_dir():
        raise VisualizationError(f"dataset directory does not exist: {dataset_path}")
    root = zarr.open(str(dataset_path), mode="r")
    if "data" not in root or "meta" not in root or "episode_ends" not in root["meta"]:
        raise VisualizationError("dataset must contain data/ and meta/episode_ends")
    data = root["data"]
    required = ["front"]
    if "saliency" in modalities:
        required.append("front_tactile_saliency")
    if "tacff" in modalities:
        required.append("tactile_force_field_right")
    missing = [key for key in required if key not in data]
    if missing:
        raise VisualizationError(f"missing required data array(s): {', '.join(missing)}")
    if "depth" in modalities and not any(
        key in data for key in ("front_fingertip_depth", "front_scene_depth")
    ):
        raise VisualizationError(
            "--modalities depth requires data/front_fingertip_depth or data/front_scene_depth"
        )

    front = data["front"]
    if front.ndim != 4 or front.shape[-1] != 3:
        raise VisualizationError(f"data/front must have shape (T,H,W,3), got {front.shape}")
    frame_count, height, width = front.shape[:3]
    expected = {
        "front_fingertip_depth": (frame_count, height, width, 1),
        "front_tactile_saliency": (frame_count, height, width, 3),
        "tactile_force_field_right": (frame_count, 10, 14, 3),
    }
    for key in required[1:]:
        if tuple(data[key].shape) != expected[key]:
            raise VisualizationError(f"data/{key} must have shape {expected[key]}, got {data[key].shape}")
    for key in ("front_fingertip_depth", "front_scene_depth"):
        if key in data and tuple(data[key].shape) != (frame_count, height, width, 1):
            raise VisualizationError(
                f"data/{key} must have shape {(frame_count, height, width, 1)}, got {data[key].shape}"
            )

    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if episode_ends.ndim != 1 or len(episode_ends) == 0 or episode_ends[-1] != frame_count:
        raise VisualizationError("meta/episode_ends must be a non-empty 1D array ending at T")
    if np.any(episode_ends <= 0) or np.any(np.diff(episode_ends) <= 0):
        raise VisualizationError("meta/episode_ends must be strictly increasing positive frame indices")
    return data, episode_ends


def _episode_indices(requested: Iterable[int] | None, count: int) -> list[int]:
    indices = list(range(count)) if requested is None else list(dict.fromkeys(requested))
    invalid = [index for index in indices if index < 0 or index >= count]
    if invalid:
        raise VisualizationError(f"episode index out of range 0..{count - 1}: {invalid}")
    return indices


def _to_bgr(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype == np.uint8:
        rgb = image
    else:
        values = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        rgb = np.clip(values * (255.0 if values.max() <= 1.5 else 1.0), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _label(image: np.ndarray, title: str) -> np.ndarray:
    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (min(labeled.shape[1], 210), 22), (0, 0, 0), thickness=-1)
    cv2.putText(labeled, title, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return labeled


def _depth_panels(depth: np.ndarray, front_bgr: np.ndarray, name: str) -> list[tuple[str, np.ndarray]]:
    value = np.clip(np.asarray(depth, dtype=np.float32).squeeze(-1), 0.0, 1.0)
    gray = (value * 255.0).astype(np.uint8)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    return [
        (name, gray_bgr),
        (f"{name} + front RGB", cv2.addWeighted(front_bgr, 0.5, colored, 0.5, 0.0)),
    ]


def _normal_color(normal: np.ndarray) -> np.ndarray:
    output = np.zeros((*normal.shape, 3), dtype=np.uint8)
    output[..., 1] = (np.clip(normal, 0.0, 1.0) * 255.0).astype(np.uint8)
    return output


def _signed_color(values: np.ndarray, positive_bgr: tuple[int, int, int], negative_bgr: tuple[int, int, int]) -> np.ndarray:
    values = np.clip(values, -1.0, 1.0)
    output = np.zeros((*values.shape, 3), dtype=np.float32)
    positive, negative = np.maximum(values, 0.0), np.maximum(-values, 0.0)
    output += positive[..., None] * np.asarray(positive_bgr, dtype=np.float32)
    output += negative[..., None] * np.asarray(negative_bgr, dtype=np.float32)
    return output.astype(np.uint8)


def _saliency_panels(saliency: np.ndarray, front_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    values = np.asarray(saliency, dtype=np.float32)
    normal = np.clip(values[..., 0], 0.0, 1.0)
    shear_x = np.clip(values[..., 1], -1.0, 1.0)
    shear_y = np.clip(values[..., 2], -1.0, 1.0)
    normal_color = _normal_color(normal)
    x_color = _signed_color(shear_x, positive_bgr=(0, 0, 255), negative_bgr=(255, 0, 0))
    y_color = _signed_color(shear_y, positive_bgr=(0, 255, 255), negative_bgr=(255, 255, 0))
    composite = np.clip(
        normal_color.astype(np.int16) + x_color.astype(np.int16) + y_color.astype(np.int16), 0, 255
    ).astype(np.uint8)
    return [
        ("normal (green)", normal_color),
        ("shear-x (-blue / +red)", x_color),
        ("shear-y (-cyan / +yellow)", y_color),
        ("saliency + front RGB", cv2.addWeighted(front_bgr, 0.5, composite, 0.5, 0.0)),
    ]


def _tacff_panel(force_field: np.ndarray, height: int, width: int) -> np.ndarray:
    """Match the TacFF orientation and arrow visualization used by eval videos."""
    force = np.asarray(force_field, dtype=np.float32)
    image = visualize_tactile_shear_image(force[..., 0], force[..., 1:])
    image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    image = cv2.flip(image, 1)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


def _compose_frame(data, frame_index: int, modalities: Sequence[str]) -> np.ndarray:
    front_bgr = _to_bgr(data["front"][frame_index])
    height, width = front_bgr.shape[:2]
    panels: list[tuple[str, np.ndarray]] = []
    if "rgb" in modalities:
        panels.append(("front RGB", front_bgr))
    if "depth" in modalities:
        if "front_fingertip_depth" in data:
            panels.extend(_depth_panels(
                data["front_fingertip_depth"][frame_index], front_bgr, "fingertip depth"
            ))
        if "front_scene_depth" in data:
            panels.extend(_depth_panels(
                data["front_scene_depth"][frame_index], front_bgr, "scene depth"
            ))
    if "saliency" in modalities:
        panels.extend(_saliency_panels(data["front_tactile_saliency"][frame_index], front_bgr))
    if "tacff" in modalities:
        panels.append(("right TacFF", _tacff_panel(data["tactile_force_field_right"][frame_index], height, width)))
    if not panels:
        raise VisualizationError("at least one modality is required")

    columns = 1 if len(panels) == 1 else min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, (title, panel) in enumerate(panels):
        row, column = divmod(index, columns)
        canvas[row * height:(row + 1) * height, column * width:(column + 1) * width] = _label(panel, title)
    return canvas


def _show(dataset_data, episode_ends: np.ndarray, episodes: Sequence[int], modalities: Sequence[str], fps: float, scale: float) -> None:
    if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise VisualizationError("no graphical display found; run from an X11/Wayland desktop session")
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    except cv2.error as error:
        raise VisualizationError("OpenCV could not open a GUI window; check X11/Wayland forwarding") from error

    delay_ms = max(1, int(round(1000.0 / fps)))
    paused = False
    try:
        for episode in episodes:
            start = 0 if episode == 0 else int(episode_ends[episode - 1])
            end = int(episode_ends[episode])
            for frame_index in range(start, end):
                frame = _compose_frame(dataset_data, frame_index, modalities)
                if scale != 1.0:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                relative_frame = frame_index - start + 1
                cv2.setWindowTitle(
                    WINDOW_NAME,
                    f"{WINDOW_NAME} | episode {episode} | frame {relative_frame}/{end - start} | Space pause, q/Esc quit",
                )
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(0 if paused else delay_ms) & 0xFF
                if key in (ord("q"), 27):
                    return
                if key == ord(" "):
                    paused = not paused
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    args = _parse_args()
    data, episode_ends = _validate_dataset(_path(args.dataset), args.modalities)
    episodes = _episode_indices(args.episodes, len(episode_ends))
    print(
        f"[visualize-modalities] episodes={episodes} modalities={args.modalities}; "
        "controls: Space=pause/resume, q/Esc=quit",
        flush=True,
    )
    _show(data, episode_ends, episodes, args.modalities, args.fps, args.scale)


if __name__ == "__main__":
    try:
        main()
    except (VisualizationError, FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"[visualize-modalities] error: {error}") from error
