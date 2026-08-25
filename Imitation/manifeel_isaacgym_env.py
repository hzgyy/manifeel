"""Small ACT-facing adapter around ManiFeel's Isaac Gym USB wrapper.

It intentionally exposes the subset of the legacy MuJoCo environment API used
by ``evaluate_rgbs.py``.  The ACT evaluator therefore keeps its action
chunking and temporal ensembling logic unchanged.
"""

# Must precede visual_inputs (which imports torch). This module is only used
# by the ManiFeel eval target, so making Isaac Gym a hard dependency here does
# not affect legacy MuJoCo targets.
import isaacgym  # noqa: F401

from pathlib import Path
from typing import Dict
from contextlib import contextmanager

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from Imitation.perception.visual_inputs import (
    parse_visual_streams,
    uses_component,
    uses_tactile_saliency,
)


class _ManifeelEnvView:
    """One vectorized Isaac Gym environment as an ACT visual-input source."""

    is_manifeel_isaacgym = True

    def __init__(self, parent, index: int):
        self._parent = parent
        self._index = index

    def get_action_dim(self) -> int:
        return self._parent.get_action_dim()

    def get_visual_component(self, kind: str, base_camera: str, rgb_images=None) -> np.ndarray:
        return self._parent.get_visual_component_at(kind, base_camera, self._index)


class ManifeelIsaacGymEnv:
    """ACT-facing USB environment with optional Isaac Gym vectorization."""

    is_manifeel_isaacgym = True

    def __init__(
        self,
        dataset_path: str,
        visual_streams: str,
        isaacgym_cfg_name: str = "isaacgym_config_usb.yaml",
        isaacgym_overrides=None,
        seed: int = 42,
        max_steps: int = 300,
        use_viewer: bool = False,
        num_envs: int = 1,
        gpu_observation_pipeline: bool = True,
        prune_unused_cameras: bool = True,
        profile_gpu_pipeline: bool = False,
    ):
        # Isaac Gym itself is imported by the entrypoints before torch.  Import
        # the wrapper lazily so legacy MuJoCo-only workflows need not load it.
        from manifeel.envs.vistac_isaacgym_multiple_env_wrapper import MultipleIsaacEnvWrapper

        self.dataset_path = str(dataset_path)
        self.visual_streams = parse_visual_streams(str(visual_streams))
        self.max_step = int(max_steps)
        self.num_envs = int(num_envs)
        self.gpu_observation_pipeline = bool(gpu_observation_pipeline)
        self.prune_unused_cameras = bool(prune_unused_cameras)
        self.profile_gpu_pipeline = bool(profile_gpu_pipeline)
        if self.num_envs < 1:
            raise ValueError(f"evaluate.env.num_envs must be positive, got {self.num_envs}.")
        if use_viewer and self.num_envs != 1:
            raise ValueError(
                "Isaac Gym viewer is supported only with evaluate.env.num_envs=1. "
                "Use headless parallel evaluation, or set num_envs=1 for interactive debugging."
            )
        self._seed_value = int(seed)
        self._episode_success = np.zeros(self.num_envs, dtype=bool)
        self._latest_raw_obs = None

        if isinstance(isaacgym_overrides, str):
            raise ValueError(
                "evaluate.env.isaacgym_overrides must be a YAML list of strings, not one string. "
                'Use ["sim_device=cuda:0","rl_device=cuda:0","graphics_device_id=0"].'
            )
        # TacSL constructors perform their own hydra.compose(...) calls for
        # base/task/asset configs. Keep ManiFeel's config tree active through
        # *both* the top-level compose and MultipleIsaacEnvWrapper creation.
        with self._manifeel_hydra_context():
            cfg = compose(
                config_name=str(isaacgym_cfg_name),
                overrides=list(isaacgym_overrides or []),
            )
            OmegaConf.set_struct(cfg, False)
            cfg.num_envs = self.num_envs
            cfg.headless = not bool(use_viewer)
            cfg.force_render = True
            cfg.capture_video = False
            cfg.shape_meta = OmegaConf.create(self._shape_meta())
            if self.prune_unused_cameras:
                self._prune_regular_cameras(cfg)
            self._wrapper = MultipleIsaacEnvWrapper(
                cfg,
                modality_dataset_path=self.dataset_path,
                # The evaluator itself owns the first-frame cache so @visual
                # and @live components can coexist in one stream.
                initial_rgb_frame=False,
            )
        self.seed(self._seed_value)

    @staticmethod
    def _prune_regular_cameras(cfg) -> None:
        """Keep front only; tactile force-field physics remains untouched."""
        cameras = cfg.task.env.camera_configs
        front = [camera for camera in cameras if camera.name == "front"]
        if len(front) != 1:
            raise ValueError("ManiFeel ACT GPU eval requires exactly one regular front camera.")
        cfg.task.env.camera_configs = OmegaConf.create(front)
        # Camera observation buffers are allocated from obsDims even if their
        # camera actor was removed. Retain proprioception and the right force
        # field (needed by tactile saliency), drop only unused image buffers.
        for key in (
            "side", "wrist", "wrist_2", "client",
            "left_tactile_camera_taxim", "right_tactile_camera_taxim",
        ):
            if key in cfg.task.env.obsDims:
                del cfg.task.env.obsDims[key]
        # TacSL's RGB tactile cameras are unrelated to its SDF-based force
        # field. Disabling them avoids two additional render passes while
        # ``use_shear_force`` continues to produce tactile_force_field_right.
        cfg.task.env.use_isaac_gym_tactile = False

    @staticmethod
    @contextmanager
    def _manifeel_hydra_context():
        """Temporarily make all nested TacSL Hydra composes use ManiFeel."""
        config_dir = Path(__file__).resolve().parents[1] / "manifeel" / "config"
        # ACT's outer @hydra.main owns GlobalHydra, whereas this composition
        # must use ManiFeel's independent config tree. Temporarily install the
        # latter, then restore the exact outer Hydra instance so evaluation can
        # continue to use its own configuration afterwards.
        global_hydra = GlobalHydra.instance()
        outer_hydra = global_hydra.hydra if global_hydra.is_initialized() else None
        if outer_hydra is not None:
            global_hydra.clear()
        try:
            with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
                yield
        finally:
            if outer_hydra is not None:
                # initialize_config_dir restores the singleton state it saw on
                # entry (None here). Fetch the current singleton again before
                # restoring ACT's outer instance.
                restored_global_hydra = GlobalHydra.instance()
                if restored_global_hydra.is_initialized():
                    restored_global_hydra.clear()
                restored_global_hydra.initialize(outer_hydra)

    def _shape_meta(self) -> Dict:
        obs = {
            "front": {"shape": [3, 256, 256], "type": "rgb"},
            "state": {"shape": [7], "type": "low_dim"},
        }
        if uses_component(self.visual_streams, {"scene_depth", "scene_depth_rgb"}):
            obs["front_scene_depth"] = {"shape": [1, 256, 256], "type": "rgb"}
        if uses_component(self.visual_streams, {"fingertip_depth", "fingertip_depth_rgb"}):
            obs["front_fingertip_depth"] = {"shape": [1, 256, 256], "type": "rgb"}
        if uses_tactile_saliency(self.visual_streams):
            obs["front_tactile_saliency"] = {"shape": [3, 256, 256], "type": "rgb"}
        return {"obs": obs, "action": {"shape": [6]}}

    def seed(self, seed: int = None):
        if seed is not None:
            self._seed_value = int(seed)
        self._wrapper.seed(self._seed_value)
        return self._seed_value

    def get_state_dim(self) -> int:
        return 7

    def get_action_dim(self) -> int:
        return 6

    @staticmethod
    def _to_hwc(chw: np.ndarray) -> np.ndarray:
        array = np.asarray(chw, dtype=np.float32)
        if array.ndim != 3:
            raise ValueError(f"Expected CHW observation, got {array.shape}")
        return np.moveaxis(array, 0, -1)

    @staticmethod
    def _to_batched_hwc(chw: np.ndarray) -> np.ndarray:
        array = np.asarray(chw, dtype=np.float32)
        if array.ndim != 4:
            raise ValueError(f"Expected NCHW observation, got {array.shape}")
        return np.moveaxis(array, 1, -1)

    @staticmethod
    def _component_key(kind: str) -> str:
        key_by_kind = {
            "rgb": "front",
            "scene_depth": "front_scene_depth",
            "scene_depth_rgb": "front_scene_depth",
            "fingertip_depth": "front_fingertip_depth",
            "fingertip_depth_rgb": "front_fingertip_depth",
            "tactile_saliency": "front_tactile_saliency",
        }
        if kind not in key_by_kind:
            raise ValueError(f"Unsupported ManiFeel ACT visual component: {kind}")
        return key_by_kind[kind]

    def _adapt_batch_observation(self, raw_obs: Dict) -> Dict:
        self._latest_raw_obs = raw_obs
        if "front" not in raw_obs or "state" not in raw_obs:
            raise KeyError("ManiFeel Isaac Gym observation must contain front and state.")
        state = np.asarray(raw_obs["state"], dtype=np.float32)
        front = self._to_batched_hwc(raw_obs["front"])
        if state.shape[0] != self.num_envs or front.shape[0] != self.num_envs:
            raise RuntimeError(
                f"Isaac Gym batch size mismatch: expected {self.num_envs}, "
                f"got state={state.shape}, front={front.shape}."
            )
        return {"state": state, "images": {"front": front}}

    def _adapt_observation(self, raw_obs: Dict) -> Dict:
        batch = self._adapt_batch_observation(raw_obs)
        return {
            "state": batch["state"][0],
            "images": {"front": batch["images"]["front"][0]},
        }

    def reset(self) -> Dict:
        self._episode_success.fill(False)
        # Preserve the legacy setup API used before test() dispatches to the
        # vectorized evaluator. For num_envs>1 this resets every environment
        # but exposes env000 only; evaluation itself uses reset_batch().
        return self._adapt_observation(self._wrapper.reset())

    def reset_batch(self) -> Dict:
        self._episode_success.fill(False)
        return self._adapt_batch_observation(self._wrapper.reset())

    def _adapt_batch_observation_torch(self, raw_obs: Dict) -> Dict:
        import torch

        self._latest_raw_obs = raw_obs
        if "front" not in raw_obs or "state" not in raw_obs:
            raise KeyError("ManiFeel Isaac Gym observation must contain front and state.")
        state = raw_obs["state"].to(dtype=torch.float32)
        images = {}
        for key, value in raw_obs.items():
            if key == "state" or not isinstance(value, torch.Tensor):
                continue
            if value.ndim == 4:
                images[key] = value.to(dtype=torch.float32)
        if state.shape[0] != self.num_envs or images["front"].shape[0] != self.num_envs:
            raise RuntimeError("Isaac Gym GPU batch size does not match evaluate.env.num_envs.")
        return {"state": state, "images": images}

    def reset_batch_torch(self) -> Dict:
        if not self.gpu_observation_pipeline:
            raise RuntimeError("GPU observation path is disabled in evaluate.env.")
        self._episode_success.fill(False)
        return self._adapt_batch_observation_torch(self._wrapper.reset_torch())

    def step(self, action):
        if self.num_envs != 1:
            raise RuntimeError("Use step_batch() when evaluate.env.num_envs > 1.")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.get_action_dim():
            raise ValueError(f"ACT emitted {action.size} action values; ManiFeel USB requires 6.")
        raw_obs, reward, done, _ = self._wrapper.step(action[None, :])
        success = bool(np.asarray(reward).reshape(-1)[0] > 0.5)
        self._episode_success[0] |= success
        terminal = bool(np.asarray(done).reshape(-1)[0])
        info = {"success": {"final_success": bool(self._episode_success[0])}}
        return self._adapt_observation(raw_obs), float(success), terminal, info

    def step_batch(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        expected_shape = (self.num_envs, self.get_action_dim())
        if actions.shape != expected_shape:
            raise ValueError(f"ACT batch action shape must be {expected_shape}, got {actions.shape}.")
        raw_obs, reward, done, _ = self._wrapper.step(actions)
        success = np.asarray(reward, dtype=np.float32).reshape(self.num_envs) > 0.5
        self._episode_success |= success
        return (
            self._adapt_batch_observation(raw_obs),
            success,
            np.asarray(done, dtype=bool).reshape(self.num_envs),
            {"success": {"final_success": self._episode_success.copy()}},
        )

    def step_batch_torch(self, actions):
        """CUDA action/observation vector API used by the optimized ACT loop."""
        import torch

        if not self.gpu_observation_pipeline:
            raise RuntimeError("GPU observation path is disabled in evaluate.env.")
        if not isinstance(actions, torch.Tensor):
            raise TypeError("step_batch_torch expects a CUDA action tensor")
        expected_shape = (self.num_envs, self.get_action_dim())
        if tuple(actions.shape) != expected_shape:
            raise ValueError(f"ACT batch action shape must be {expected_shape}, got {tuple(actions.shape)}.")
        raw_obs, reward, done, _ = self._wrapper.step_torch(actions)
        success = reward > 0.5
        return self._adapt_batch_observation_torch(raw_obs), success, done, {}

    def get_visual_component(self, kind: str, base_camera: str, rgb_images=None) -> np.ndarray:
        """Return a current raw HWC visual component for ``evaluate_rgbs.py``."""
        return self.get_visual_component_at(kind, base_camera, 0)

    def get_visual_component_at(self, kind: str, base_camera: str, index: int) -> np.ndarray:
        if base_camera != "front":
            raise ValueError(f"ManiFeel USB adapter exposes only front, got {base_camera!r}.")
        if self._latest_raw_obs is None:
            raise RuntimeError("Call reset() before requesting visual components.")
        if not 0 <= int(index) < self.num_envs:
            raise IndexError(f"Environment index {index} is outside [0, {self.num_envs}).")
        key = self._component_key(kind)
        if key not in self._latest_raw_obs:
            raise KeyError(f"Current Isaac Gym observation is missing {key!r}.")
        return self._to_hwc(self._latest_raw_obs[key][index])

    def get_env_view(self, index: int) -> _ManifeelEnvView:
        if not 0 <= int(index) < self.num_envs:
            raise IndexError(f"Environment index {index} is outside [0, {self.num_envs}).")
        return _ManifeelEnvView(self, int(index))

    def close(self):
        # ManiFeel's wrapper currently owns no explicit close implementation.
        return None
