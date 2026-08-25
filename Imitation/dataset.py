try:
    import h5py
except ImportError:  # HDF5 support remains optional for ManiFeel-only installs.
    h5py = None
import numpy as np
import torch
import random
import os
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from typing import Dict, List, Tuple
from omegaconf import DictConfig
from Imitation.misc import process_tactile_observation, should_normalize_tactile
from Imitation.perception.state_inputs import (
    infer_qpos_dim_from_hdf5_episode,
    normalize_state_input_mode,
    select_proprio_state,
)
from Imitation.perception.visual_inputs import (
    build_hdf5_stream_tensor,
    build_manifeel_zarr_stream_tensor,
    load_xyz_ranges,
    required_manifeel_zarr_keys,
    resolve_visual_streams,
    stream_names,
    uses_xyz,
)


def seed_dataloader_worker(worker_id: int):
    """Seed numpy/random in each worker from PyTorch's DataLoader worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ChargerAssemblyDataset(Dataset):
    def __init__(
        self,
        hdf5_path: str,
        episode_ids: List[int],
        cfg: DictConfig,
        chunk_size: int,
        num_tac_queries: int = 0,
        compute_stats: bool = False
    ):
        self.hdf5_path = hdf5_path
        self.episode_ids = episode_ids
        self.cfg = cfg
        self.num_tac_queries = num_tac_queries
        if self.cfg.tactile_mode != "average":
            raise ValueError(f"Unsupported tactile_mode: {self.cfg.tactile_mode}")

        # Action chunk and observation history settings
        self.chunk_size = chunk_size
        self.obs_history_len = getattr(cfg, 'obs_history_len', 1)
        self.pad_before = getattr(cfg, 'pad_before', True)
        self.pad_after = getattr(cfg, 'pad_after', True)

        #use low-freq image obs setting
        self.use_low_freq_image = getattr(cfg, 'use_low_freq_image', False)
        self.image_update_interval = int(getattr(cfg, 'image_update_interval', 1))
        self.image_update_offset = int(getattr(cfg, 'image_update_offset', 0))
        if self.image_update_interval <= 0:
            raise ValueError(f"image_update_interval must be positive, got {self.image_update_interval}")
        self.include_charger_pose_in_state = getattr(cfg, 'include_charger_pose_in_state', False)
        self.state_input_mode = normalize_state_input_mode(getattr(cfg, 'state_input_mode', 'full'))
        self.qpos_dim = None
        # Visual stream definitions live in Imitation/perception/visual_inputs.py.
        self.visual_streams = resolve_visual_streams(cfg)
        self.visual_stream_names = stream_names(self.visual_streams)
        self.use_rgb_reconstruction_aux = bool(getattr(cfg, 'use_rgb_reconstruction_aux', False))
        self.rgb_reconstruction_loss_mode = str(getattr(cfg, 'rgb_reconstruction_loss_mode', 'uniform'))
        self.rgb_reconstruction_size = int(getattr(cfg, 'rgb_reconstruction_size', 56))
        if self.rgb_reconstruction_loss_mode not in {'uniform', 'saliency_weighted'}:
            raise ValueError(
                "data.rgb_reconstruction_loss_mode must be 'uniform' or 'saliency_weighted', "
                f"got {self.rgb_reconstruction_loss_mode}"
            )
        if self.rgb_reconstruction_size <= 0:
            raise ValueError(f"data.rgb_reconstruction_size must be positive, got {self.rgb_reconstruction_size}")
        self.rgb_reconstruction_camera = self.visual_streams[0].base_camera if self.visual_streams else "third_person_cam1"

        # Create index: (episode_id, timestep, episode_length)
        self.index = []
        self.episode_lengths = {}

        with h5py.File(hdf5_path, 'r') as f:
            for ep_id in episode_ids:
                ep_name = f"episode_{ep_id:06d}"
                if ep_name not in f:
                    print(f"Warning: {ep_name} not found in {hdf5_path}")
                    continue

                ep_length = f[ep_name]['action'].shape[0]
                self.episode_lengths[ep_id] = ep_length
                ep_qpos_dim = infer_qpos_dim_from_hdf5_episode(f[ep_name])
                if self.qpos_dim is None:
                    self.qpos_dim = ep_qpos_dim
                elif self.qpos_dim != ep_qpos_dim:
                    raise ValueError(
                        f"Inconsistent qpos/action dim: expected {self.qpos_dim}, but {ep_name} has {ep_qpos_dim}."
                    )

                # Determine valid timesteps based on padding strategy
                start_t = 0 if self.pad_before else self.obs_history_len - 1
                end_t = ep_length if self.pad_after else ep_length - self.chunk_size + 1

                for t in range(start_t, end_t):
                    self.index.append((ep_id, t, ep_length))

        print(f"Dataset loaded: {len(self.index)} samples from {len(episode_ids)} episodes")
        print(f"Action chunk size: {self.chunk_size}, Obs history length: {self.obs_history_len}")
        print(f"State input mode: {self.state_input_mode}, qpos dim: {self.qpos_dim}")

        # Image preprocessing
        self.image_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(cfg.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.saliency_resize = transforms.Resize(cfg.image_size)
        self.rgb_reconstruction_rgb_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize([self.rgb_reconstruction_size, self.rgb_reconstruction_size]),
            transforms.ToTensor(),
        ])
        self.rgb_reconstruction_map_resize = transforms.Resize(
            [self.rgb_reconstruction_size, self.rgb_reconstruction_size]
        )
        self.xyz_ranges = None
        if uses_xyz(self.visual_streams):
            self.xyz_ranges = load_xyz_ranges(hdf5_path)

        # Normalization stats
        self.state_mean = None
        self.state_std = None
        self.action_mean = None
        self.action_std = None
        self.tac_mean = None
        self.tac_std = None

        if compute_stats:
            self._compute_normalization_stats()

    def _load_rgb_reconstruction_targets(self, ep, timestep: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load current-frame low-resolution RGB target and optional saliency weights."""
        rgb_key = f"obs/images/{self.rgb_reconstruction_camera}"
        if rgb_key not in ep:
            raise KeyError(f"{ep.name} missing {rgb_key} for RGB reconstruction auxiliary task.")
        rgb = self.rgb_reconstruction_rgb_transform(ep[rgb_key][timestep])

        saliency_key = f"obs/saliency/{self.rgb_reconstruction_camera}"
        if self.rgb_reconstruction_loss_mode == "saliency_weighted" and saliency_key not in ep:
            raise KeyError(
                f"{ep.name} missing {saliency_key}. "
                "rgb_reconstruction_loss_mode=saliency_weighted requires tactile saliency maps."
            )
        if saliency_key in ep:
            saliency = ep[saliency_key][timestep].astype(np.float32)
            saliency = np.clip(np.squeeze(saliency), 0.0, 1.0)
            saliency = torch.from_numpy(saliency).unsqueeze(0)
            saliency = self.rgb_reconstruction_map_resize(saliency)
        else:
            saliency = torch.zeros(
                (1, self.rgb_reconstruction_size, self.rgb_reconstruction_size),
                dtype=torch.float32,
            )
        return rgb, saliency
    def _load_states(self, ep) -> np.ndarray:
        """Load proprioception state, optionally appending per-frame charger pose."""
        raw_states = ep['obs/state'][:].astype(np.float32)
        states = select_proprio_state(raw_states, self.state_input_mode, self.qpos_dim)
        if self.include_charger_pose_in_state:
            if 'info/charger_pose' not in ep:
                raise KeyError(f"{ep.name} missing info/charger_pose")
            charger_poses = ep['info/charger_pose'][:].astype(np.float32)
            if charger_poses.shape[0] != raw_states.shape[0]:
                raise ValueError(
                    f"{ep.name} obs/state and info/charger_pose length mismatch: "
                    f"{raw_states.shape[0]} vs {charger_poses.shape[0]}"
                )
            states = np.concatenate([states, charger_poses], axis=-1)
        return states

    def _load_state(self, ep, t: int) -> np.ndarray:
        """Load one state frame with the same layout used for normalization."""
        raw_state = ep['obs/state'][t].astype(np.float32)
        state = select_proprio_state(raw_state, self.state_input_mode, self.qpos_dim)
        if self.include_charger_pose_in_state:
            if 'info/charger_pose' not in ep:
                raise KeyError(f"{ep.name} missing info/charger_pose")
            charger_pose = ep['info/charger_pose'][t].astype(np.float32)
            state = np.concatenate([state, charger_pose], axis=-1)
        return state

    def _is_low_freq_stream(self, stream_name: str) -> bool:
        if not self.use_low_freq_image:
            return False
        return bool(self.visual_stream_names) and stream_name == self.visual_stream_names[0]

    def _image_timestep(self, t: int, stream_name: str) -> int:
        if self._is_low_freq_stream(stream_name):
            return 0
        if t < self.image_update_offset:
            return 0
        return ((t - self.image_update_offset) // self.image_update_interval) * self.image_update_interval + self.image_update_offset

    def _compute_normalization_stats(self):
        """Compute mean and std for state and action"""
        print("Computing normalization stats...")

        states = []
        actions = []
        tacs = []

        with h5py.File(self.hdf5_path, 'r') as f:
            for ep_id in self.episode_ids:
                ep_name = f"episode_{ep_id:06d}"
                if ep_name not in f:
                    continue

                states.append(self._load_states(f[ep_name]))
                actions.append(f[ep_name]['action'][:])

                raw_tactile = f[ep_name]['obs/tactile'][:]
                processed_tactile = np.array([self._process_tactile(t) for t in raw_tactile])
                tacs.append(processed_tactile)

        states = np.concatenate(states, axis=0)
        actions = np.concatenate(actions, axis=0)
        tacs = np.concatenate(tacs, axis=0)

        self.state_mean = states.mean(axis=0).astype(np.float32)
        self.state_std = states.std(axis=0).astype(np.float32)
        self.state_std = np.clip(self.state_std, 1e-2, None).astype(np.float32)

        self.action_mean = actions.mean(axis=0).astype(np.float32)
        self.action_std = actions.std(axis=0).astype(np.float32)
        self.action_std = np.clip(self.action_std, 1e-2, None).astype(np.float32)

        self.tac_mean = tacs.mean(axis=0).astype(np.float32)
        self.tac_std = tacs.std(axis=0).astype(np.float32)
        self.tac_std = np.clip(self.tac_std, 1e-2, None).astype(np.float32)

        print(f"State Shape: {states.shape}, Action Shape: {actions.shape}, Tactile Shape: {tacs.shape}")

    def set_normalization_stats(self, state_mean, state_std, action_mean, action_std, tac_mean, tac_std):
        """Set normalization stats from outside"""
        self.state_mean = state_mean
        self.state_std = state_std
        self.action_mean = action_mean
        self.action_std = action_std
        self.tac_mean = tac_mean
        self.tac_std = tac_std

    def _process_tactile(self, tactile_data: np.ndarray) -> np.ndarray:
        """Process tactile data according to the data config."""
        return process_tactile_observation(tactile_data, self.cfg)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_id, timestep, ep_length = self.index[idx]
        ep_name = f"episode_{ep_id:06d}"

        sample = {}

        with h5py.File(self.hdf5_path, 'r') as f:
            ep = f[ep_name]

            # ========== Load observation history ==========
            # Get observation timesteps: [t - obs_history_len + 1, ..., t]
            obs_timesteps = []
            for i in range(self.obs_history_len):
                t = timestep - self.obs_history_len + 1 + i
                # Clamp to episode boundaries
                t = max(0, min(t, ep_length - 1))
                obs_timesteps.append(t)
            
            # Load state history
            states = []
            for t in obs_timesteps:
                state = self._load_state(ep, t)
                if self.cfg.normalize_state and self.state_mean is not None:
                    state = (state - self.state_mean) / self.state_std
                states.append(state)
            # Stack: (obs_history_len, state_dim)
            sample['state'] = torch.from_numpy(np.stack(states, axis=0))

            # Load image history
            image_history = []
            for t in obs_timesteps:
                images = []
                for stream in self.visual_streams:
                    visual_t = self._image_timestep(t, stream.name)
                    images.append(
                        build_hdf5_stream_tensor(
                            ep,
                            stream,
                            visual_t,
                            t,
                            self.image_transform,
                            self.saliency_resize,
                            self.xyz_ranges,
                            self.cfg.image_size,
                        )
                    )
                if images:
                    # Stack cameras: (num_cams, C, H, W)
                    image_history.append(torch.stack(images, dim=0))
            if image_history:
                # Stack time: (obs_history_len, num_cams, C, H, W)
                sample['images'] = torch.stack(image_history, dim=0)

            # Load tactile history
            tactiles = []
            for t in obs_timesteps:
                tactile = ep['obs/tactile'][t].astype(np.float32)
                tactile = self._process_tactile(tactile)
                if self.cfg.normalize_state and should_normalize_tactile(self.cfg) and self.tac_mean is not None:
                    tactile = (tactile - self.tac_mean) / self.tac_std
                tactiles.append(tactile)
            # Stack: (obs_history_len, tactile_dim)
            sample['tactile'] = torch.from_numpy(np.stack(tactiles, axis=0))

            # Load future tactile when prediction is enabled.
            if self.num_tac_queries > 0:
                raw_tactile_next_timesteps = []
                for i in range(1, self.num_tac_queries + 1):  # Start from t+1
                    raw_tactile_next_timesteps.append(timestep + i)

                tactile_next_is_pad = torch.tensor(
                    [t_next >= ep_length for t_next in raw_tactile_next_timesteps],
                    dtype=torch.bool,
                )
                tactile_next_timesteps = [
                    max(0, min(t_next, ep_length - 1))
                    for t_next in raw_tactile_next_timesteps
                ]

                tactiles_next = []
                for t in tactile_next_timesteps:
                    tactile_next = ep['obs/tactile'][t].astype(np.float32)
                    tactile_next = self._process_tactile(tactile_next)
                    if self.cfg.normalize_state and should_normalize_tactile(self.cfg) and self.tac_mean is not None:
                        tactile_next = (tactile_next - self.tac_mean) / self.tac_std
                    tactiles_next.append(tactile_next)

                # Stack: (num_tac_queries, tactile_dim)
                sample['tactile_next'] = torch.from_numpy(np.stack(tactiles_next, axis=0))
                sample['tactile_next_is_pad'] = tactile_next_is_pad

            if self.use_rgb_reconstruction_aux:
                rgb_target, rgb_saliency = self._load_rgb_reconstruction_targets(ep, timestep)
                sample['rgb_reconstruction_target'] = rgb_target
                sample['rgb_reconstruction_saliency'] = rgb_saliency
            # ========== Load action chunk ==========
            # Get action timesteps: [t, t+1, ..., t+chunk_size-1]
            raw_action_timesteps = []
            for i in range(self.chunk_size):
                raw_action_timesteps.append(timestep + i)

            action_timesteps = [
                max(0, min(t, ep_length - 1))
                for t in raw_action_timesteps
            ]

            actions = []
            for t in action_timesteps:
                action = ep['action'][t].astype(np.float32)
                if self.cfg.normalize_action and self.action_mean is not None:
                    action = (action - self.action_mean) / self.action_std
                actions.append(action)

            # Stack: (chunk_size, action_dim)
            sample['action'] = torch.from_numpy(np.stack(actions, axis=0))

            # Optional: Add padding mask to indicate padded actions.
            # True for padded positions, False for valid positions.
            is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
            for i, t in enumerate(raw_action_timesteps):
                if t >= ep_length:
                    is_pad[i] = True
            sample['is_pad'] = is_pad

        return sample


class ManifeelZarrDataset(Dataset):
    """ACT dataset adapter for ManiFeel's flat ``data/`` Zarr layout.

    The sampling contract deliberately mirrors :class:`ChargerAssemblyDataset`:
    one state/image history, a padded future action chunk, and the same
    low-frequency visual schedule.  Only storage and visual-key mapping differ.
    """

    def __init__(
        self,
        zarr_path: str,
        episode_ids: List[int],
        cfg: DictConfig,
        chunk_size: int,
        num_tac_queries: int = 0,
        compute_stats: bool = False,
    ):
        self.zarr_path = str(zarr_path)
        self.episode_ids = episode_ids
        self.cfg = cfg
        self.chunk_size = int(chunk_size)
        self.num_tac_queries = int(num_tac_queries)
        self.obs_history_len = int(getattr(cfg, "obs_history_len", 1))
        self.pad_before = bool(getattr(cfg, "pad_before", True))
        self.pad_after = bool(getattr(cfg, "pad_after", True))
        trim_final_steps = getattr(cfg, "trim_final_steps", 0)
        if isinstance(trim_final_steps, bool) or int(trim_final_steps) != trim_final_steps:
            raise ValueError("data.trim_final_steps must be a non-negative integer.")
        self.trim_final_steps = int(trim_final_steps)
        if self.trim_final_steps < 0:
            raise ValueError("data.trim_final_steps must be a non-negative integer.")
        self.use_low_freq_image = bool(getattr(cfg, "use_low_freq_image", False))
        self.image_update_interval = int(getattr(cfg, "image_update_interval", 1))
        self.image_update_offset = int(getattr(cfg, "image_update_offset", 0))
        self.state_input_mode = normalize_state_input_mode(getattr(cfg, "state_input_mode", "full"))
        self.include_tactile_force_field = bool(getattr(cfg, "include_tactile_force_field", False))
        self.use_rgb_reconstruction_aux = bool(getattr(cfg, "use_rgb_reconstruction_aux", False))
        self.rgb_reconstruction_loss_mode = str(getattr(cfg, "rgb_reconstruction_loss_mode", "uniform"))
        self.rgb_reconstruction_size = int(getattr(cfg, "rgb_reconstruction_size", 56))
        if self.image_update_interval <= 0:
            raise ValueError("image_update_interval must be positive")
        if self.state_input_mode != "full":
            raise ValueError("ManiFeel USB ACT currently supports data.state_input_mode=full only.")
        if bool(getattr(cfg, "include_charger_pose_in_state", False)):
            raise ValueError("ManiFeel Zarr does not contain the Charger pose field used by this option.")
        if self.num_tac_queries and not self.include_tactile_force_field:
            raise ValueError("num_tac_queries requires data.include_tactile_force_field=true.")
        if self.rgb_reconstruction_loss_mode not in {"uniform", "saliency_weighted"}:
            raise ValueError("rgb_reconstruction_loss_mode must be 'uniform' or 'saliency_weighted'.")

        self.visual_streams = resolve_visual_streams(cfg)
        self.visual_stream_names = stream_names(self.visual_streams)
        self._zarr_root = None
        root = self._open_root()
        if "data" not in root or "meta" not in root or "episode_ends" not in root["meta"]:
            raise ValueError(f"{self.zarr_path} is not a ManiFeel Zarr dataset with meta/episode_ends.")
        data = root["data"]
        required_keys = {"state", "action"} | required_manifeel_zarr_keys(self.visual_streams)
        if self.include_tactile_force_field:
            required_keys.add("tactile_force_field_right")
        if self.use_rgb_reconstruction_aux:
            required_keys.add("front")
            if self.rgb_reconstruction_loss_mode == "saliency_weighted":
                required_keys.add("front_tactile_saliency")
        missing = sorted(key for key in required_keys if key not in data)
        if missing:
            raise KeyError(
                "ManiFeel Zarr is missing data/" + ", data/".join(missing)
                + ". Generate the requested visual modalities before ACT training."
            )

        self.episode_ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
        if self.episode_ends.ndim != 1 or len(self.episode_ends) == 0:
            raise ValueError("meta/episode_ends must be a non-empty one-dimensional array.")
        total_steps = int(self.episode_ends[-1])
        if data["state"].shape[0] != total_steps or data["action"].shape[0] != total_steps:
            raise ValueError("state/action length does not match meta/episode_ends.")
        self.qpos_dim = int(data["state"].shape[-1])
        self.episode_lengths = {}
        self.original_episode_lengths = {}
        self.index = []
        raw_sample_count = 0
        for ep_id in episode_ids:
            if ep_id < 0 or ep_id >= len(self.episode_ends):
                raise IndexError(f"Episode {ep_id} is outside [0, {len(self.episode_ends) - 1}].")
            start, end = self._episode_bounds(ep_id)
            original_ep_length = end - start
            ep_length = original_ep_length - self.trim_final_steps
            if ep_length <= 0:
                raise ValueError(
                    f"data.trim_final_steps={self.trim_final_steps} removes every step from "
                    f"episode {ep_id} (length={original_ep_length})."
                )
            self.original_episode_lengths[ep_id] = original_ep_length
            self.episode_lengths[ep_id] = ep_length
            start_t = 0 if self.pad_before else self.obs_history_len - 1
            raw_end_t = original_ep_length if self.pad_after else original_ep_length - self.chunk_size + 1
            raw_sample_count += max(0, raw_end_t - start_t)
            end_t = ep_length if self.pad_after else ep_length - self.chunk_size + 1
            for timestep in range(start_t, max(start_t, end_t)):
                self.index.append((ep_id, timestep, ep_length))

        print(f"ManiFeel Zarr dataset loaded: {len(self.index)} samples from {len(episode_ids)} episodes")
        if self.trim_final_steps:
            print(
                f"Trimmed final {self.trim_final_steps} step(s) per episode: "
                f"{raw_sample_count} -> {len(self.index)} effective samples"
            )
        print(f"Action chunk size: {self.chunk_size}, Obs history length: {self.obs_history_len}")
        print(f"Visual streams: {self.visual_stream_names}, state dim: {self.qpos_dim}")

        self.image_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(cfg.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.map_resize = transforms.Resize(cfg.image_size)
        self.rgb_reconstruction_rgb_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize([self.rgb_reconstruction_size, self.rgb_reconstruction_size]),
            transforms.ToTensor(),
        ])
        self.rgb_reconstruction_map_resize = transforms.Resize(
            [self.rgb_reconstruction_size, self.rgb_reconstruction_size]
        )
        self.state_mean = self.state_std = None
        self.action_mean = self.action_std = None
        self.tac_mean = self.tac_std = None
        if compute_stats:
            self._compute_normalization_stats()

    def _open_root(self):
        # zarr groups are opened lazily in DataLoader workers instead of being
        # serialized from the parent process.
        if self._zarr_root is None:
            import zarr
            self._zarr_root = zarr.open(self.zarr_path, mode="r")
        return self._zarr_root

    def _episode_bounds(self, ep_id: int) -> Tuple[int, int]:
        end = int(self.episode_ends[ep_id])
        start = 0 if ep_id == 0 else int(self.episode_ends[ep_id - 1])
        return start, end

    def _is_low_freq_stream(self, stream_name: str) -> bool:
        return self.use_low_freq_image and bool(self.visual_stream_names) and stream_name == self.visual_stream_names[0]

    def _image_timestep(self, timestep: int, stream_name: str) -> int:
        if self._is_low_freq_stream(stream_name) or timestep < self.image_update_offset:
            return 0
        return ((timestep - self.image_update_offset) // self.image_update_interval) * self.image_update_interval + self.image_update_offset

    def _state_at(self, data, global_timestep: int) -> np.ndarray:
        return np.asarray(data["state"][global_timestep], dtype=np.float32)

    def _tactile_at(self, data, global_timestep: int) -> np.ndarray:
        return np.asarray(data["tactile_force_field_right"][global_timestep], dtype=np.float32).reshape(-1)

    def _compute_normalization_stats(self):
        print("Computing ManiFeel Zarr normalization stats...")
        data = self._open_root()["data"]
        states, actions, tactiles = [], [], []
        for ep_id in self.episode_ids:
            start, _ = self._episode_bounds(ep_id)
            end = start + self.episode_lengths[ep_id]
            states.append(np.asarray(data["state"][start:end], dtype=np.float32))
            actions.append(np.asarray(data["action"][start:end], dtype=np.float32))
            if self.include_tactile_force_field:
                tactiles.append(np.asarray(data["tactile_force_field_right"][start:end], dtype=np.float32).reshape(end - start, -1))
        states = np.concatenate(states, axis=0)
        actions = np.concatenate(actions, axis=0)
        self.state_mean = states.mean(axis=0).astype(np.float32)
        self.state_std = np.clip(states.std(axis=0), 1e-2, None).astype(np.float32)
        self.action_mean = actions.mean(axis=0).astype(np.float32)
        self.action_std = np.clip(actions.std(axis=0), 1e-2, None).astype(np.float32)
        if tactiles:
            tactile_values = np.concatenate(tactiles, axis=0)
            self.tac_mean = tactile_values.mean(axis=0).astype(np.float32)
            self.tac_std = np.clip(tactile_values.std(axis=0), 1e-2, None).astype(np.float32)
        print(f"State shape: {states.shape}, action shape: {actions.shape}")

    def set_normalization_stats(self, state_mean, state_std, action_mean, action_std, tac_mean=None, tac_std=None):
        self.state_mean, self.state_std = state_mean, state_std
        self.action_mean, self.action_std = action_mean, action_std
        self.tac_mean, self.tac_std = tac_mean, tac_std

    def __len__(self):
        return len(self.index)

    def _load_rgb_reconstruction_targets(self, data, global_timestep: int):
        rgb = self.rgb_reconstruction_rgb_transform(data["front"][global_timestep])
        if self.rgb_reconstruction_loss_mode == "saliency_weighted":
            saliency = np.asarray(data["front_tactile_saliency"][global_timestep], dtype=np.float32)[..., 0]
            saliency = self.rgb_reconstruction_map_resize(torch.from_numpy(np.clip(saliency, 0.0, 1.0)).unsqueeze(0))
        else:
            saliency = torch.zeros((1, self.rgb_reconstruction_size, self.rgb_reconstruction_size), dtype=torch.float32)
        return rgb, saliency

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_id, timestep, ep_length = self.index[idx]
        ep_start, _ = self._episode_bounds(ep_id)
        data = self._open_root()["data"]
        obs_timesteps = [max(0, min(timestep - self.obs_history_len + 1 + i, ep_length - 1)) for i in range(self.obs_history_len)]
        sample = {}
        states, image_history = [], []
        tactiles = []
        for local_t in obs_timesteps:
            global_t = ep_start + local_t
            state = self._state_at(data, global_t)
            if bool(self.cfg.normalize_state) and self.state_mean is not None:
                state = (state - self.state_mean) / self.state_std
            states.append(state)
            streams = []
            for stream in self.visual_streams:
                visual_t = ep_start + self._image_timestep(local_t, stream.name)
                streams.append(build_manifeel_zarr_stream_tensor(
                    data, stream, visual_t, global_t, self.image_transform, self.map_resize, self.cfg.image_size
                ))
            image_history.append(torch.stack(streams, dim=0))
            if self.include_tactile_force_field:
                tactile = self._tactile_at(data, global_t)
                if bool(self.cfg.normalize_state) and self.tac_mean is not None:
                    tactile = (tactile - self.tac_mean) / self.tac_std
                tactiles.append(tactile)
        sample["state"] = torch.from_numpy(np.stack(states, axis=0))
        sample["images"] = torch.stack(image_history, dim=0)
        if self.include_tactile_force_field:
            sample["tactile"] = torch.from_numpy(np.stack(tactiles, axis=0))

        raw_action_timesteps = [timestep + i for i in range(self.chunk_size)]
        actions = []
        for local_t in raw_action_timesteps:
            action = np.asarray(data["action"][ep_start + max(0, min(local_t, ep_length - 1))], dtype=np.float32)
            if bool(self.cfg.normalize_action) and self.action_mean is not None:
                action = (action - self.action_mean) / self.action_std
            actions.append(action)
        sample["action"] = torch.from_numpy(np.stack(actions, axis=0))
        sample["is_pad"] = torch.tensor([t >= ep_length for t in raw_action_timesteps], dtype=torch.bool)

        if self.num_tac_queries:
            future = []
            future_pad = []
            for local_t in range(timestep + 1, timestep + self.num_tac_queries + 1):
                future_pad.append(local_t >= ep_length)
                tactile = self._tactile_at(data, ep_start + max(0, min(local_t, ep_length - 1)))
                if bool(self.cfg.normalize_state) and self.tac_mean is not None:
                    tactile = (tactile - self.tac_mean) / self.tac_std
                future.append(tactile)
            sample["tactile_next"] = torch.from_numpy(np.stack(future, axis=0))
            sample["tactile_next_is_pad"] = torch.tensor(future_pad, dtype=torch.bool)
        if self.use_rgb_reconstruction_aux:
            rgb, saliency = self._load_rgb_reconstruction_targets(data, ep_start + timestep)
            sample["rgb_reconstruction_target"] = rgb
            sample["rgb_reconstruction_saliency"] = saliency
        return sample


def create_dataloaders(
    cfg: DictConfig,
    chunk_size: int,
    num_tac_queries: int = 0,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    Create train and val dataloaders.

    Args:
        cfg: Data Config
        chunk_size: Action chunk size shared with the policy model
        num_tac_queries: Future tactile prediction horizon from model config
        batch_size
        num_workers

    Returns:
        train_loader, val_loader, stats_dict
    """
    dataset_format = str(getattr(cfg, "dataset_format", "hdf5")).lower()
    if dataset_format == "hdf5":
        if h5py is None:
            raise ImportError("data.dataset_format=hdf5 requires h5py. Use manifeel_zarr for ManiFeel datasets.")
        with h5py.File(cfg.dataset_path, 'r') as f:
            all_episode_ids = sorted([int(k.split('_')[-1]) for k in f.keys() if k.startswith('episode_')])
        dataset_cls = ChargerAssemblyDataset
    elif dataset_format == "manifeel_zarr":
        import zarr
        root = zarr.open(str(cfg.dataset_path), mode="r")
        if "meta" not in root or "episode_ends" not in root["meta"]:
            raise ValueError(f"{cfg.dataset_path} is missing meta/episode_ends.")
        all_episode_ids = list(range(len(root["meta"]["episode_ends"])))
        dataset_cls = ManifeelZarrDataset
    else:
        raise ValueError("data.dataset_format must be 'hdf5' or 'manifeel_zarr', " f"got {dataset_format!r}")

    print(f"{len(all_episode_ids)} episodes in {cfg.dataset_path}")

    dataloader_seed = int(getattr(cfg, 'dataloader_seed', getattr(cfg, 'shuffle_seed', 42)))
    print(f"DataLoader generator seed: {dataloader_seed}")

    shuffle_episodes = getattr(cfg, 'shuffle_episodes', False)
    shuffle_seed = getattr(cfg, 'shuffle_seed', 42)
    if shuffle_episodes:
        rng = np.random.default_rng(shuffle_seed)
        rng.shuffle(all_episode_ids)
        print(f"Shuffled episode ids before split with seed={shuffle_seed}")

    # Split dataset
    num_episodes = len(all_episode_ids)
    num_train = int(num_episodes * cfg.train_ratio)
    num_val = int(num_episodes * cfg.val_ratio)
    remaining = num_episodes - num_train - num_val

    if remaining < 0:
        raise ValueError(
            f"Invalid split ratios: train_ratio + val_ratio exceeds 1.0 "
            f"({cfg.train_ratio} + {cfg.val_ratio})"
        )

    # With simulation-based evaluation, all non-train episodes belong to val.
    if remaining > 0:
        print(f"Merging {remaining} leftover episodes into val split because test split is disabled")
    num_val += remaining

    train_ids = all_episode_ids[:num_train]
    val_ids = all_episode_ids[num_train:num_train + num_val]

    print(f"Train={len(train_ids)}, Val={len(val_ids)}")

    # Create datasets
    train_dataset = dataset_cls(
        cfg.dataset_path, train_ids, cfg, chunk_size=chunk_size,
        num_tac_queries=num_tac_queries, compute_stats=True
    )
    val_dataset = dataset_cls(
        cfg.dataset_path, val_ids, cfg, chunk_size=chunk_size,
        num_tac_queries=num_tac_queries, compute_stats=False
    )

    # Share normalization stats
    val_dataset.set_normalization_stats(
        train_dataset.state_mean, train_dataset.state_std,
        train_dataset.action_mean, train_dataset.action_std,
        train_dataset.tac_mean, train_dataset.tac_std
    )

    # Create dataloaders
    train_generator = torch.Generator()
    train_generator.manual_seed(dataloader_seed)
    val_generator = torch.Generator()
    val_generator.manual_seed(dataloader_seed + 1)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=seed_dataloader_worker, generator=train_generator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=seed_dataloader_worker, generator=val_generator
    )

    # Return normalization stats
    stats = {
        'state_mean': train_dataset.state_mean,
        'state_std': train_dataset.state_std,
        'action_mean': train_dataset.action_mean,
        'action_std': train_dataset.action_std,
        'tac_mean': train_dataset.tac_mean,
        'tac_std': train_dataset.tac_std,
    }

    return train_loader, val_loader, stats
