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


class ManifeelIsaacGymEnv:
    """Single USB environment using ManiFeel's native observation generators."""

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
    ):
        # Isaac Gym itself is imported by the entrypoints before torch.  Import
        # the wrapper lazily so legacy MuJoCo-only workflows need not load it.
        from manifeel.envs.vistac_isaacgym_multiple_env_wrapper import MultipleIsaacEnvWrapper

        self.dataset_path = str(dataset_path)
        self.visual_streams = parse_visual_streams(str(visual_streams))
        self.max_step = int(max_steps)
        self._seed_value = int(seed)
        self._episode_success = False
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
            cfg.num_envs = 1
            cfg.headless = not bool(use_viewer)
            cfg.force_render = True
            cfg.capture_video = False
            cfg.shape_meta = OmegaConf.create(self._shape_meta())
            self._wrapper = MultipleIsaacEnvWrapper(
                cfg,
                modality_dataset_path=self.dataset_path,
                # The evaluator itself owns the first-frame cache so @visual
                # and @live components can coexist in one stream.
                initial_rgb_frame=False,
            )
        self.seed(self._seed_value)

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

    def _adapt_observation(self, raw_obs: Dict) -> Dict:
        self._latest_raw_obs = raw_obs
        if "front" not in raw_obs or "state" not in raw_obs:
            raise KeyError("ManiFeel Isaac Gym observation must contain front and state.")
        return {
            "state": np.asarray(raw_obs["state"][0], dtype=np.float32),
            "images": {"front": self._to_hwc(raw_obs["front"][0])},
        }

    def reset(self) -> Dict:
        self._episode_success = False
        return self._adapt_observation(self._wrapper.reset())

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.get_action_dim():
            raise ValueError(f"ACT emitted {action.size} action values; ManiFeel USB requires 6.")
        raw_obs, reward, done, _ = self._wrapper.step(action[None, :])
        success = bool(np.asarray(reward).reshape(-1)[0] > 0.5)
        self._episode_success = self._episode_success or success
        terminal = bool(np.asarray(done).reshape(-1)[0])
        info = {"success": {"final_success": self._episode_success}}
        return self._adapt_observation(raw_obs), float(success), terminal, info

    def get_visual_component(self, kind: str, base_camera: str, rgb_images=None) -> np.ndarray:
        """Return a current raw HWC visual component for ``evaluate_rgbs.py``."""
        if base_camera != "front":
            raise ValueError(f"ManiFeel USB adapter exposes only front, got {base_camera!r}.")
        if self._latest_raw_obs is None:
            raise RuntimeError("Call reset() before requesting visual components.")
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
        key = key_by_kind[kind]
        if key not in self._latest_raw_obs:
            raise KeyError(f"Current Isaac Gym observation is missing {key!r}.")
        return self._to_hwc(self._latest_raw_obs[key][0])

    def close(self):
        # ManiFeel's wrapper currently owns no explicit close implementation.
        return None
