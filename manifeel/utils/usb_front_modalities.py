"""Shared offline/runtime renderer for USB front fingertip depth and saliency."""

from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_triangle import RayMeshIntersector
from urdfpy import URDF


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_CONFIG = REPO_ROOT / "manifeel" / "config" / "task" / "TacSLTaskUSB.yaml"
DEFAULT_URDF = REPO_ROOT.parent / "manifeel-isaacgymenvs" / "assets" / "tacsl" / "urdf" / "tacsl_franka_gelsight_r15.urdf"
EPSILON = 1e-8


class USBModalityError(RuntimeError):
    """Raised when the USB front modality renderer cannot be configured."""


def transform(position: Iterable[float], quaternion_xyzw: Iterable[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def normalize_inverse_depth(depth: np.ndarray | float, near: float = 0.1,
                            far: float = 2.0) -> np.ndarray | float:
    """Encode positive camera Z depth like the USB fingertip-depth modality."""
    if near <= 0.0 or far <= near:
        raise USBModalityError("require 0 < near < far for inverse-depth encoding")
    values = np.asarray(depth, dtype=np.float32)
    clipped = np.clip(values, near, far)
    encoded = (1.0 / clipped - 1.0 / far) / (1.0 / near - 1.0 / far)
    return float(encoded) if values.ndim == 0 else encoded.astype(np.float32, copy=False)


def force_limits(force_array, percentile: float = 99.5) -> Tuple[float, float, float]:
    """Return normal-positive and shear-absolute percentile limits."""
    normal_values, shear_x_values, shear_y_values = [], [], []
    step = max(1, force_array.chunks[0]) if hasattr(force_array, "chunks") else len(force_array)
    for start in range(0, len(force_array), step):
        chunk = np.asarray(force_array[start:start + step], dtype=np.float32)
        normal_values.append(np.maximum(chunk[..., 0], 0.0).reshape(-1))
        shear_x_values.append(np.abs(chunk[..., 1]).reshape(-1))
        shear_y_values.append(np.abs(chunk[..., 2]).reshape(-1))
    return tuple(max(float(np.percentile(np.concatenate(values), percentile)), EPSILON)
                 for values in (normal_values, shear_x_values, shear_y_values))


class USBFrontModalityRenderer:
    """Render USB front modalities from recorded midpoint pose and right force field."""

    def __init__(
        self,
        task_config: str | Path = DEFAULT_TASK_CONFIG,
        urdf: str | Path = DEFAULT_URDF,
        force_limits_value: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        gripper_width: float | None = None,
        rows: int = 10,
        cols: int = 14,
        near: float = 0.1,
        far: float = 2.0,
        fingertip_sigma: float = 4.0,
        sigma_min: float = 4.0,
        sigma_max: float = 12.0,
        normal_gamma: float = 1.0,
        shear_gamma: float = 1.0,
        contact_threshold: float = 0.0,
    ):
        self.task_config = Path(task_config)
        self.urdf = Path(urdf)
        with self.task_config.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        camera = next((item for item in config["env"].get("camera_configs", []) if item.get("name") == "front"), None)
        if camera is None or camera.get("is_body_camera"):
            raise USBModalityError("USB task config requires a fixed front camera")
        self.height, self.width = (int(value) for value in camera["image_size"])
        focal = self.width / (2.0 * math.tan(math.radians(float(camera["horizontal_fov"])) / 2.0))
        self.camera_from_world = np.linalg.inv(transform(*camera["camera_pose"]))
        self.fx = self.fy = focal
        self.cx, self.cy = (self.width - 1) / 2.0, (self.height - 1) / 2.0
        self.gripper_width = float(config["env"]["franka_close_gripper_width"] if gripper_width is None else gripper_width)
        self.rows, self.cols = rows, cols
        self.near, self.far = near, far
        self.fingertip_sigma, self.sigma_min, self.sigma_max = fingertip_sigma, sigma_min, sigma_max
        self.normal_gamma, self.shear_gamma = normal_gamma, shear_gamma
        self.contact_threshold = contact_threshold
        self.force_limits = tuple(float(value) for value in force_limits_value)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="urdfpy")
            robot = URDF.load(str(self.urdf))
        links = ("panda_fingertip_centered", "elastomer_right", "elastomer_tip_left", "elastomer_tip_right")
        missing = [name for name in links if name not in robot.link_map]
        if missing:
            raise USBModalityError(f"URDF is missing USB links: {', '.join(missing)}")
        fk = robot.link_fk(cfg={"panda_finger_joint1": self.gripper_width, "panda_finger_joint2": self.gripper_width})
        centered = fk[robot.link_map["panda_fingertip_centered"]]
        centered_from_world = np.linalg.inv(centered)
        self.relative_links = {name: centered_from_world @ fk[robot.link_map[name]] for name in links[1:]}
        self.taxels_local = self._generate_right_taxels(robot)

    def _generate_right_taxels(self, robot: URDF) -> np.ndarray:
        mesh = robot.link_map["elastomer_right"].visuals[0].geometry.mesh.meshes[0]
        dimensions = np.diff(mesh.bounds, axis=0).squeeze()
        slim_axis = int(np.argmin(dimensions))
        tip_in_elastomer = np.linalg.inv(self.relative_links["elastomer_right"]) @ self.relative_links["elastomer_tip_right"]
        plane_axes = [axis for axis in range(3) if axis != slim_axis]
        spacing = float(np.min((dimensions[plane_axes] - 0.006) / (np.asarray((self.rows, self.cols)) + 1.0)))
        center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
        values, index = [], 0
        for axis in range(3):
            if axis == slim_axis:
                values.append([np.sign(tip_in_elastomer[axis, 3])])
            else:
                divisions = (self.rows, self.cols)[index]
                values.append(np.linspace(center[axis] - spacing * (divisions + 1.0) / 2.0,
                                          center[axis] + spacing * (divisions + 1.0) / 2.0,
                                          divisions + 2)[1:-1])
                index += 1
        origins = np.asarray(list(itertools.product(*values)), dtype=np.float64)
        direction = np.zeros(3, dtype=np.float64)
        direction[slim_axis] = -np.sign(tip_in_elastomer[slim_axis, 3])
        _, ray_indices, locations = RayMeshIntersector(mesh).intersects_id(
            origins, np.tile(direction, (len(origins), 1)), return_locations=True, multiple_hits=False)
        if len(ray_indices) != self.rows * self.cols:
            raise USBModalityError(f"taxel generation found {len(ray_indices)}, expected {self.rows * self.cols}")
        return locations[ray_indices.argsort()].astype(np.float32)

    def _project(self, points_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        points_camera = transform_points(self.camera_from_world, points_world)
        depth = points_camera[:, 0]
        valid = depth > EPSILON
        pixels = np.full((len(points_world), 2), np.nan, dtype=np.float32)
        pixels[valid, 0] = self.cx - self.fx * points_camera[valid, 1] / depth[valid]
        pixels[valid, 1] = self.cy - self.fy * points_camera[valid, 2] / depth[valid]
        return pixels, depth.astype(np.float32), valid

    def project_frame(self, state: np.ndarray) -> Dict[str, np.ndarray]:
        pose = np.asarray(state, dtype=np.float64)
        if pose.shape != (7,) or np.linalg.norm(pose[3:]) <= EPSILON:
            raise USBModalityError("state must be a valid [x,y,z,qx,qy,qz,qw] pose")
        world_from_centered = transform(pose[:3], pose[3:])
        world_from_elastomer = world_from_centered @ self.relative_links["elastomer_right"]
        taxels_world = transform_points(world_from_elastomer, self.taxels_local)
        tip_world = np.stack([
            (world_from_centered @ self.relative_links["elastomer_tip_left"])[:3, 3],
            (world_from_centered @ self.relative_links["elastomer_tip_right"])[:3, 3],
        ])
        taxel_pixels, _, taxel_valid = self._project(taxels_world)
        tip_pixels, tip_depths, tip_valid = self._project(tip_world)
        return {"taxel_pixels": taxel_pixels, "taxel_valid": taxel_valid,
                "tip_pixels": tip_pixels, "tip_depths": tip_depths, "tip_valid": tip_valid}

    @staticmethod
    def _draw_max(canvas: np.ndarray, u: float, v: float, value: float, sigma: float, signed: bool = False) -> None:
        radius = int(math.ceil(3.0 * sigma))
        x0, x1 = max(0, int(math.floor(u)) - radius), min(canvas.shape[1], int(math.floor(u)) + radius + 1)
        y0, y1 = max(0, int(math.floor(v)) - radius), min(canvas.shape[0], int(math.floor(v)) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            return
        xs, ys = np.arange(x0, x1, dtype=np.float32) - u, np.arange(y0, y1, dtype=np.float32) - v
        response = value * np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
        patch = canvas[y0:y1, x0:x1]
        if signed:
            np.copyto(patch, response, where=np.abs(response) > np.abs(patch))
        else:
            np.maximum(patch, response, out=patch)

    def render_frame(self, state: np.ndarray, force_field: np.ndarray | None = None,
                     include_depth: bool = True, include_saliency: bool = True) -> Dict[str, np.ndarray]:
        geometry = self.project_frame(state)
        output: Dict[str, np.ndarray] = {}
        if include_depth:
            depth = np.zeros((self.height, self.width), dtype=np.float32)
            for pixel, point_depth, valid in zip(geometry["tip_pixels"], geometry["tip_depths"], geometry["tip_valid"]):
                if valid:
                    value = normalize_inverse_depth(float(point_depth), self.near, self.far)
                    self._draw_max(depth, float(pixel[0]), float(pixel[1]), value, self.fingertip_sigma)
            output["front_fingertip_depth"] = depth[..., None]
        if include_saliency:
            if force_field is None or np.asarray(force_field).shape != (self.rows, self.cols, 3):
                raise USBModalityError(f"force field must have shape ({self.rows},{self.cols},3)")
            saliency = np.zeros((self.height, self.width, 3), dtype=np.float32)
            force = np.asarray(force_field, dtype=np.float32).reshape(-1, 3)
            normal_force = np.maximum(force[:, 0], 0.0)
            contact = normal_force > self.contact_threshold
            normal = np.tanh(self.normal_gamma * normal_force / self.force_limits[0])
            shear_x = np.tanh(self.shear_gamma * force[:, 1] / self.force_limits[1])
            shear_y = np.tanh(self.shear_gamma * force[:, 2] / self.force_limits[2])
            sigma = self.sigma_min + normal * (self.sigma_max - self.sigma_min)
            for index, (pixel, valid) in enumerate(zip(geometry["taxel_pixels"], geometry["taxel_valid"])):
                if not valid or not contact[index]:
                    continue
                u, v = float(pixel[0]), float(pixel[1])
                if not (-3 * sigma[index] <= u < self.width + 3 * sigma[index] and -3 * sigma[index] <= v < self.height + 3 * sigma[index]):
                    continue
                self._draw_max(saliency[..., 0], u, v, float(normal[index]), float(sigma[index]))
                if shear_x[index] != 0:
                    self._draw_max(saliency[..., 1], u, v, float(shear_x[index]), float(sigma[index]), signed=True)
                if shear_y[index] != 0:
                    self._draw_max(saliency[..., 2], u, v, float(shear_y[index]), float(sigma[index]), signed=True)
            output["front_tactile_saliency"] = saliency
        output.update(geometry)
        return output

    def render_batch(self, states: np.ndarray, force_fields: np.ndarray | None = None,
                     include_depth: bool = True, include_saliency: bool = True) -> Dict[str, np.ndarray]:
        states = np.asarray(states)
        if states.ndim != 2 or states.shape[1] != 7:
            raise USBModalityError("states must have shape (N,7)")
        if include_saliency and (force_fields is None or np.asarray(force_fields).shape != (len(states), self.rows, self.cols, 3)):
            raise USBModalityError(f"force_fields must have shape (N,{self.rows},{self.cols},3)")
        rendered = [self.render_frame(state, None if force_fields is None else force_fields[index], include_depth, include_saliency)
                    for index, state in enumerate(states)]
        result: Dict[str, np.ndarray] = {}
        for key in ("front_fingertip_depth", "front_tactile_saliency"):
            if key in rendered[0]:
                result[key] = np.stack([item[key] for item in rendered])
        return result


class TorchUSBFrontModalityRenderer:
    """CUDA implementation of :class:`USBFrontModalityRenderer`.

    Geometry/URDF parsing deliberately remains in the CPU renderer.  This
    class only copies its fixed constants once and keeps the per-step FK,
    projection and Gaussian splats on the supplied torch device.
    """

    def __init__(self, cpu_renderer: USBFrontModalityRenderer):
        # Do not import torch at module import time: Isaac Gym requires its
        # modules to be imported before torch in several entrypoints.
        import torch

        self.torch = torch
        self.height, self.width = cpu_renderer.height, cpu_renderer.width
        self.fx, self.fy = cpu_renderer.fx, cpu_renderer.fy
        self.cx, self.cy = cpu_renderer.cx, cpu_renderer.cy
        self.rows, self.cols = cpu_renderer.rows, cpu_renderer.cols
        self.near, self.far = cpu_renderer.near, cpu_renderer.far
        self.fingertip_sigma = cpu_renderer.fingertip_sigma
        self.sigma_min, self.sigma_max = cpu_renderer.sigma_min, cpu_renderer.sigma_max
        self.normal_gamma, self.shear_gamma = cpu_renderer.normal_gamma, cpu_renderer.shear_gamma
        self.contact_threshold = cpu_renderer.contact_threshold
        self._constants_np = {
            "camera_from_world": cpu_renderer.camera_from_world.astype(np.float32),
            "elastomer_right": cpu_renderer.relative_links["elastomer_right"].astype(np.float32),
            "elastomer_tip_left": cpu_renderer.relative_links["elastomer_tip_left"].astype(np.float32),
            "elastomer_tip_right": cpu_renderer.relative_links["elastomer_tip_right"].astype(np.float32),
            "taxels_local": cpu_renderer.taxels_local.astype(np.float32),
            "force_limits": np.asarray(cpu_renderer.force_limits, dtype=np.float32),
        }
        self._constants = {}

    def _get_constants(self, device, dtype):
        key = (str(device), str(dtype))
        if key not in self._constants:
            self._constants[key] = {
                name: self.torch.as_tensor(value, device=device, dtype=dtype)
                for name, value in self._constants_np.items()
            }
        return self._constants[key]

    @staticmethod
    def _quat_to_matrix(quat):
        """Convert batched xyzw quaternions to rotation matrices."""
        q = quat / quat.square().sum(dim=-1, keepdim=True).clamp_min(EPSILON).sqrt()
        x, y, z, w = q.unbind(dim=-1)
        matrix = quat.new_empty((quat.shape[0], 3, 3))
        matrix[:, 0, 0] = 1 - 2 * (y * y + z * z)
        matrix[:, 0, 1] = 2 * (x * y - z * w)
        matrix[:, 0, 2] = 2 * (x * z + y * w)
        matrix[:, 1, 0] = 2 * (x * y + z * w)
        matrix[:, 1, 1] = 1 - 2 * (x * x + z * z)
        matrix[:, 1, 2] = 2 * (y * z - x * w)
        matrix[:, 2, 0] = 2 * (x * z - y * w)
        matrix[:, 2, 1] = 2 * (y * z + x * w)
        matrix[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return matrix

    @staticmethod
    def _transform_points(rotation, translation, points):
        return points @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)

    def _project(self, points_world, constants):
        camera = constants["camera_from_world"]
        points_camera = points_world @ camera[:3, :3].transpose(0, 1) + camera[:3, 3]
        depth = points_camera[..., 0]
        valid = self.torch.isfinite(depth) & (depth > EPSILON)
        u = self.cx - self.fx * points_camera[..., 1] / depth.clamp_min(EPSILON)
        v = self.cy - self.fy * points_camera[..., 2] / depth.clamp_min(EPSILON)
        return u, v, depth, valid

    def _splat(self, u, v, values, sigma, valid, signed=False):
        """Batch Gaussian max splat without allocating N×taxels×H×W."""
        torch = self.torch
        n, points = values.shape
        device, dtype = values.device, values.dtype
        canvas_size = n * self.height * self.width
        positive = torch.zeros(canvas_size, device=device, dtype=dtype)
        negative = torch.zeros_like(positive) if signed else None
        max_radius = int(math.ceil(3.0 * self.sigma_max))
        offsets = torch.arange(-max_radius, max_radius + 1, device=device)
        oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
        batch_base = torch.arange(n, device=device).view(n, 1, 1, 1) * (self.height * self.width)

        # Chunks bound temporary index/response tensors for the 140 taxels.
        for start in range(0, points, 16):
            stop = min(points, start + 16)
            uu, vv = u[:, start:stop], v[:, start:stop]
            vvld = valid[:, start:stop]
            radius = torch.ceil(3.0 * sigma[:, start:stop]).to(torch.long)
            center_x = torch.floor(torch.nan_to_num(uu, nan=0.0)).to(torch.long)
            center_y = torch.floor(torch.nan_to_num(vv, nan=0.0)).to(torch.long)
            xx = center_x[..., None, None] + ox
            yy = center_y[..., None, None] + oy
            inside = ((xx >= 0) & (xx < self.width) & (yy >= 0) & (yy < self.height)
                      & (ox.abs() <= radius[..., None, None])
                      & (oy.abs() <= radius[..., None, None])
                      & vvld[..., None, None])
            distance_sq = (xx.to(dtype) - uu[..., None, None]).square() + (yy.to(dtype) - vv[..., None, None]).square()
            response = values[:, start:stop, None, None] * torch.exp(
                -distance_sq / (2.0 * sigma[:, start:stop, None, None].square().clamp_min(EPSILON))
            )
            response = torch.where(inside, response, torch.zeros_like(response))
            indices = batch_base + yy.clamp(0, self.height - 1) * self.width + xx.clamp(0, self.width - 1)
            positive.scatter_reduce_(0, indices.reshape(-1), response.clamp_min(0).reshape(-1),
                                     reduce="amax", include_self=True)
            if signed:
                negative.scatter_reduce_(0, indices.reshape(-1), (-response).clamp_min(0).reshape(-1),
                                         reduce="amax", include_self=True)
        output = positive.reshape(n, self.height, self.width)
        if signed:
            output = torch.where(positive.reshape_as(output) >= negative.reshape_as(output), output,
                                 -negative.reshape_as(output))
        return output

    def render_batch(self, states, force_fields=None, include_depth=True, include_saliency=True):
        """Render CHW tensors from ``states[N,7]`` and ``force_fields[N,10,14,3]``."""
        torch = self.torch
        if states.ndim != 2 or states.shape[1] != 7:
            raise USBModalityError("states must have shape (N,7)")
        if include_saliency and (force_fields is None or tuple(force_fields.shape[1:]) != (self.rows, self.cols, 3)):
            raise USBModalityError(f"force_fields must have shape (N,{self.rows},{self.cols},3)")
        constants = self._get_constants(states.device, states.dtype)
        rotation = self._quat_to_matrix(states[:, 3:])
        position = states[:, :3]

        rel_elastomer = constants["elastomer_right"]
        elastomer_rotation = rotation @ rel_elastomer[:3, :3]
        elastomer_position = position + (rotation @ rel_elastomer[:3, 3].view(1, 3, 1)).squeeze(-1)
        taxels_world = self._transform_points(elastomer_rotation, elastomer_position, constants["taxels_local"])
        tips = []
        for name in ("elastomer_tip_left", "elastomer_tip_right"):
            relative = constants[name]
            tips.append(position + (rotation @ relative[:3, 3].view(1, 3, 1)).squeeze(-1))
        tips_world = torch.stack(tips, dim=1)
        taxel_u, taxel_v, _, taxel_valid = self._project(taxels_world, constants)
        tip_u, tip_v, tip_depth, tip_valid = self._project(tips_world, constants)

        output = {}
        if include_depth:
            clipped = tip_depth.clamp(self.near, self.far)
            tip_value = (1.0 / clipped - 1.0 / self.far) / (1.0 / self.near - 1.0 / self.far)
            sigma = torch.full_like(tip_value, self.fingertip_sigma)
            output["front_fingertip_depth"] = self._splat(tip_u, tip_v, tip_value, sigma, tip_valid).unsqueeze(1)
        if include_saliency:
            force = force_fields.reshape(states.shape[0], -1, 3).to(dtype=states.dtype)
            limits = constants["force_limits"]
            normal_force = force[..., 0].clamp_min(0.0)
            contact = normal_force > self.contact_threshold
            normal = torch.tanh(self.normal_gamma * normal_force / limits[0])
            shear_x = torch.tanh(self.shear_gamma * force[..., 1] / limits[1])
            shear_y = torch.tanh(self.shear_gamma * force[..., 2] / limits[2])
            sigma = self.sigma_min + normal * (self.sigma_max - self.sigma_min)
            output["front_tactile_saliency"] = torch.stack((
                self._splat(taxel_u, taxel_v, normal, sigma, taxel_valid & contact),
                self._splat(taxel_u, taxel_v, shear_x, sigma, taxel_valid & contact, signed=True),
                self._splat(taxel_u, taxel_v, shear_y, sigma, taxel_valid & contact, signed=True),
            ), dim=1)
        return output
