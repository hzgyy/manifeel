from gym import spaces

import isaacgym
# import isaacgymenvs
# from isaacgymenvs.utils.utils import set_seed
from isaacgymenvs.tasks.tacsl.tacsl_task_insertion import TacSLTaskInsertion
from isaacgymenvs.tasks.tacsl.tacsl_task_gear import TacSLTaskGear
from isaacgymenvs.tasks.tacsl.tacsl_task_USB import TacSLTaskUSB
from isaacgymenvs.tasks.tacsl.tacsl_task_power import TacSLTaskPowerInsertion
from isaacgymenvs.tasks.tacsl.tacsl_task_bolt_nut import TacSLTaskBoltNut
from isaacgymenvs.tasks.tacsl.tacsl_task_bulb import TacSLTaskBulb
from isaacgymenvs.tasks.tacsl.tacsl_task_peg_reorientation import TacSLTaskPegReorientation
from isaacgymenvs.tasks.tacsl.tacsl_task_object_search import TacSLTaskObjectSearch
from isaacgymenvs.tasks.tacsl.tacsl_task_ball_sorting import TacSLTaskBallSorting

from isaacgymenvs.utils.reformat import omegaconf_to_dict

from manifeel.utils.shear_tactile_viz_utils import visualize_tactile_shear_image, visualize_penetration_depth
from manifeel.utils.usb_front_modalities import (
    DEFAULT_TASK_CONFIG,
    DEFAULT_URDF,
    USBFrontModalityRenderer,
    TorchUSBFrontModalityRenderer,
    USBModalityError,
    normalize_inverse_depth,
)

import torch
import numpy as np
import cv2
import random
import os
import json
import zarr
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf

# Mappings from strings to environments
isaacgym_task_map = {
    "TacSLTaskInsertion": TacSLTaskInsertion,
    "TacSLTaskUSB": TacSLTaskUSB,
    "TacSLTaskGear": TacSLTaskGear,
    "TacSLTaskPowerInsertion": TacSLTaskPowerInsertion,
    "TacSLTaskPegReorientation": TacSLTaskPegReorientation,
    "TacSLTaskBoltNut": TacSLTaskBoltNut,
    "TacSLTaskBulb": TacSLTaskBulb,
    "TacSLTaskObjectSearch": TacSLTaskObjectSearch,
    "TacSLTaskBallSorting": TacSLTaskBallSorting,
}

class MultipleIsaacEnvWrapper():

    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}

    def __init__(self, cfg, modality_dataset_path=None, initial_rgb_frame=False):
        self.cfg = cfg
        self.render_cache = []
        self.initial_rgb_frame = initial_rgb_frame
        self._initial_front_rgb = None
        self._initial_front_scene_depth = None
        self._scene_depth_requested = 'front_scene_depth' in self.cfg['shape_meta']['obs']
        if self._scene_depth_requested:
            self._add_front_scene_depth_camera(self.cfg)
        self._start_task(self.cfg)
        if self._scene_depth_requested:
            # TacSL keeps all camera tensors in this opt-in cache.  Scene
            # depth is model-only, so it intentionally stays out of obsDims.
            self.envs._capture_replay_camera_images = True
        self.light_factor = self.cfg.light_factor

        # obtain task observation keys from the shape_meta
        shape_meta = self.cfg['shape_meta']
        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)
        
        self.task_obs_keys = rgb_keys + lowdim_keys 
        # Exclude tactile keys from rgb_keys
        tactile_rgb_obs_keys = [
                                # 'tactile_force_field_left', \
                                # 'tactile_force_field_right', \
                                'tactile_depth_left', \
                                'tactile_depth_right', \
                                ]
        self.vision_obs_keys = [key for key in rgb_keys if key not in tactile_rgb_obs_keys]
        # add side view for better visualization
        if 'client' not in self.vision_obs_keys:
            self.vision_obs_keys.append('client')
        # if 'wrist' not in self.vision_obs_keys:
        #     self.vision_obs_keys.append('wrist')
        # this case handles tactile-only setting
        if not self.vision_obs_keys:
            self.vision_obs_keys = ['front', 'side']
        self.usb_front_renderer = self._create_usb_front_renderer(modality_dataset_path)
        self.usb_front_torch_renderer = (
            TorchUSBFrontModalityRenderer(self.usb_front_renderer)
            if self.usb_front_renderer is not None else None
        )

    @staticmethod
    def _add_front_scene_depth_camera(cfg):
        """Add a depth camera matching front RGB without changing tracked Gym YAML."""
        OmegaConf.set_struct(cfg, False)
        cameras = cfg.task.env.camera_configs
        existing = next((camera for camera in cameras if camera.name == 'front_scene_depth'), None)
        if existing is not None:
            if existing.image_type != 'depth':
                raise ValueError("front_scene_depth camera must use image_type='depth'")
            return
        front = next((camera for camera in cameras if camera.name == 'front'), None)
        if front is None:
            raise ValueError("front_scene_depth requires a front camera in the Isaac Gym config")
        depth_camera = OmegaConf.create(OmegaConf.to_container(front, resolve=True))
        depth_camera.name = 'front_scene_depth'
        depth_camera.image_type = 'depth'
        cameras.append(depth_camera)

    def _create_usb_front_renderer(self, dataset_path):
        requested = {"front_fingertip_depth", "front_tactile_saliency"} & set(self.task_obs_keys)
        if not requested:
            return None
        if not dataset_path:
            raise ValueError("RGB-S runtime modalities require env_runner.dataset_path")
        root = zarr.open(str(dataset_path), mode='r')
        metadata_raw = root.attrs.get("front_visual_modalities")
        if metadata_raw is None:
            raise ValueError("dataset lacks front_visual_modalities metadata; run augment_usb_front_modalities.py first")
        metadata = json.loads(metadata_raw)
        limits = metadata["force_limits"]
        task_config = metadata.get("task_config")
        urdf = metadata.get("urdf")
        try:
            return USBFrontModalityRenderer(
                task_config=task_config if task_config and Path(task_config).is_file() else DEFAULT_TASK_CONFIG,
                urdf=urdf if urdf and Path(urdf).is_file() else DEFAULT_URDF,
                force_limits_value=(limits["normal"], limits["shear_x"], limits["shear_y"]),
                gripper_width=metadata["gripper_width"],
                rows=metadata["taxel_grid"][0],
                cols=metadata["taxel_grid"][1],
                near=metadata["depth_near"],
                far=metadata["depth_far"],
                fingertip_sigma=metadata["fingertip_sigma"],
                sigma_min=metadata["sigma_min"],
                sigma_max=metadata["sigma_max"],
                normal_gamma=metadata["normal_gamma"],
                shear_gamma=metadata["shear_gamma"],
                contact_threshold=metadata["contact_threshold"],
            )
        except (KeyError, USBModalityError) as error:
            raise ValueError(f"invalid front_visual_modalities metadata: {error}") from error

    @property
    def observation_space(self):
        obs_space = self.envs.observation_space
        obs_space = self._update_observation_space(obs_space)
        return obs_space
    
    @property
    def action_space(self):
        return self.envs.action_space

    @property
    def num_acts(self) -> int:
        """Get the number of actions in the environment."""
        return self.envs.num_actions

    @property
    def num_obs(self) -> int:
        """Get the number of observations in the environment."""
        return self.envs.num_observations

    @property
    def num_envs(self) -> int:
        """Get the number of environments."""
        return self.envs.num_environments

    def _start_task(self, cfg):
        rl_device = cfg.rl_device
        sim_device = cfg.sim_device
        graphics_device_id = cfg.graphics_device_id
        headless = cfg.headless
        virtual_screen_capture = cfg.capture_video
        force_render = cfg.force_render

        cfg_task = cfg['task']
        cfg_dict = omegaconf_to_dict(cfg_task)

        task_name = cfg_dict['name'] #e.g., TacSLTaskUSB

        self.envs = isaacgym_task_map[task_name](cfg=cfg_dict,
                                       rl_device=rl_device,
                                       sim_device=sim_device,
                                       graphics_device_id=graphics_device_id,
                                       headless=headless,
                                       virtual_screen_capture=virtual_screen_capture,
                                       force_render=force_render,
                                       )

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0,25536)
        # global rank of the GPU
        global_rank = 0
        # sets seed. if seed is -1 will pick a random one
        seed = set_seed(seed, torch_deterministic=self.cfg.torch_deterministic, rank=global_rank)
        # seed = set_seed(seed)
        self._seed = seed
        
    def step(self, actions):
        actions = torch.from_numpy(actions).to(dtype=torch.float32)
        obs, reward, reset, info = self.envs.step(actions)
        
        obs = self._transform_obs_data(obs['obs'])
        self.render_cache = obs
        obs = self._apply_obs_by_keys(obs)

        reset = reset.cpu().numpy()
        # reward = reward.cpu().numpy()
        reward = np.copy(reset)
        info = {key: value.cpu().numpy() for key, value in info.items() if isinstance(value, torch.Tensor)}

        return obs, reward, reset, info

    def step_torch(self, actions):
        """Step Isaac Gym without materializing observations/actions on CPU.

        This is intentionally separate from ``step``: training, video and
        legacy runners retain their established NumPy behavior.
        """
        if not isinstance(actions, torch.Tensor):
            raise TypeError("step_torch expects a CUDA torch.Tensor action batch")
        actions = actions.to(device=self.envs.device, dtype=torch.float32)
        obs, _, reset, info = self.envs.step(actions)
        transformed = self._transform_obs_torch(obs['obs'])
        # Existing ACT success semantics use the task reset/success signal.
        return self._apply_obs_by_keys_torch(transformed), reset.float(), reset.bool(), info

    def reset(self):
        self.envs.reset_idx(torch.arange(self.num_envs))
        self.envs.compute_observations()
        obs = self.envs.reset()
        obs = self._transform_obs_data(obs['obs'])
        self.render_cache = obs
        if self.initial_rgb_frame and 'front' in obs:
            self._initial_front_rgb = obs['front'].copy()
        else:
            self._initial_front_rgb = None
        if self.initial_rgb_frame and 'front_scene_depth' in obs:
            self._initial_front_scene_depth = obs['front_scene_depth'].copy()
        else:
            self._initial_front_scene_depth = None
        obs = self._apply_obs_by_keys(obs)
        return obs

    def reset_torch(self):
        """Reset and return only policy observations as CUDA tensors."""
        device = torch.device(self.envs.device)
        self.envs.reset_idx(torch.arange(self.num_envs, device=device, dtype=torch.long))
        self.envs.compute_observations()
        obs = self.envs.reset()
        return self._apply_obs_by_keys_torch(self._transform_obs_torch(obs['obs']))
    
    def render(self, mode="rgb_array"):
        if self.render_cache is None:
            raise RuntimeError('Must run reset or step before render.')
        img_list = []

        # If 'client' is available, compute the target size (height, width)
        target_shape = None
        if 'client' in self.vision_obs_keys:
            target_shape = self.render_cache['client'].shape[2:4]  # (H, W)

        for obs_view in self.vision_obs_keys:
            imgs = self.render_cache[obs_view]  # (num_envs, 3, H, W)
            # print(f"✅rendering view: {obs_view}, imgs shape: {imgs.shape}")
            
            if obs_view in ['tactile_force_field_left', 'tactile_force_field_right'] and target_shape is not None:
                resized_imgs = []
                for img in imgs:
                    # img: (3, 10, 14)
                    img = np.moveaxis(img, 0, -1) # (H, W, 3)
                    # print(f"✅shear_img shape before: {img.shape}")

                    # visualize tactile force field as RGB image
                    shear_img = visualize_tactile_shear_image(
                        img[..., 0],
                        img[..., 1:])
                    shear_img = (shear_img * 255).astype(np.uint8) # (H, W, 3)
                    shear_img = shear_img[:, :, ::-1] # swap BGR to RGB
                    shear_img = cv2.rotate(shear_img, cv2.ROTATE_90_CLOCKWISE)
                    shear_img = cv2.flip(shear_img, 1)
                    # print(f"✅shear_img shape after: {shear_img.shape}")

                    # cv2.resize expects size as (width, height)
                    resized_img = cv2.resize(shear_img, (target_shape[1], target_shape[0]))
                    resized_imgs.append(resized_img)
                imgs = np.stack(resized_imgs, axis=0)
                img_list.append(imgs)
            else:
                imgs = self._visualize_observation_for_render(obs_view, imgs)
                imgs = np.moveaxis(imgs, 1, -1)      # (num_envs, H, W, 3)
                imgs = (np.clip(imgs, 0, 1) * 255).astype(np.uint8)

                # For tactile camera views, if target_shape is defined, resize each image in the batch
                if obs_view in ['left_tactile_camera_taxim', 'right_tactile_camera_taxim'] and target_shape is not None:
                    resized_imgs = []
                    for img in imgs:
                        # cv2.resize expects size as (width, height)
                        resized_img = cv2.resize(img, (target_shape[1], target_shape[0]))
                        resized_imgs.append(resized_img)
                    imgs = np.stack(resized_imgs, axis=0)

                img_list.append(imgs)

        return np.concatenate(img_list, axis=2)

    @staticmethod
    def _visualize_observation_for_render(key, images):
        """Convert model-only image observations to displayable RGB tensors."""
        if key == 'front_tactile_saliency':
            normal = np.clip(images[:, 0], 0, 1)
            shear_x = np.clip(images[:, 1], -1, 1)
            shear_y = np.clip(images[:, 2], -1, 1)
            return np.stack([
                np.maximum(np.maximum(shear_x, 0), np.maximum(shear_y, 0)),
                np.maximum(normal, np.abs(shear_y)),
                np.maximum(np.maximum(-shear_x, 0), np.maximum(-shear_y, 0)),
            ], axis=1)
        if images.shape[1] == 1:
            return np.repeat(np.clip(images, 0, 1), 3, axis=1)
        return images


    def _transform_obs_data(self, obs):
        tf_obs = dict()
        for key, value in obs.items():
            # Squeeze singleton dimensions
            tf_obs[key] = value.cpu().numpy()

            # Check if the last dimension has size 3
            # check if it is the image data
            # (num_envs, H, W, 3) -> (num_envs, 3, H, W)
            if len(tf_obs[key].shape) >= 3 and tf_obs[key].shape[-1] == 3:
                tf_obs[key] = np.moveaxis(tf_obs[key], -1, 1)
                if key in ["front", "side", "wrist", "wrist_2", "client"]:
                    tf_obs[key] = self.light_condition(tf_obs[key], factor=self.light_factor)

        assert all(key in tf_obs for key in ('ee_pos', 'ee_quat')), \
                    "Keys 'ee_pos' and 'ee_quat' are missing in tf_obs"
        
        ee_pos = tf_obs['ee_pos']
        ee_quat = tf_obs['ee_quat']
        state = np.concatenate([ee_pos, ee_quat], axis=1)  # Shape: [2, 6]
        tf_obs['state'] = state
        if self._scene_depth_requested:
            images = getattr(self.envs, '_last_camera_images', None)
            if images is None or 'front_scene_depth' not in images:
                raise RuntimeError('front_scene_depth camera image was not captured by Isaac Gym')
            raw_depth = images['front_scene_depth'].detach().cpu().numpy()
            valid = np.isfinite(raw_depth) & (raw_depth > 0.0)
            scene_depth = np.zeros_like(raw_depth, dtype=np.float32)
            if np.any(valid):
                scene_depth[valid] = normalize_inverse_depth(raw_depth[valid])
            tf_obs['front_scene_depth'] = scene_depth[:, None]
        if self.usb_front_renderer is not None:
            include_depth = 'front_fingertip_depth' in self.task_obs_keys
            include_saliency = 'front_tactile_saliency' in self.task_obs_keys
            force_fields = None
            if include_saliency:
                if 'tactile_force_field_right' not in tf_obs:
                    raise RuntimeError('RGB-S saliency requires tactile_force_field_right from Isaac Gym')
                force_fields = np.moveaxis(tf_obs['tactile_force_field_right'], 1, -1)
            rendered = self.usb_front_renderer.render_batch(
                state,
                force_fields=force_fields,
                include_depth=include_depth,
                include_saliency=include_saliency,
            )
            for key, value in rendered.items():
                tf_obs[key] = np.moveaxis(value, -1, 1)

        return tf_obs

    def _transform_obs_torch(self, obs):
        """GPU-only counterpart of ``_transform_obs_data`` for ACT eval."""
        required = set(self.task_obs_keys) | {"ee_pos", "ee_quat"}
        if self.usb_front_torch_renderer is not None:
            required.add("tactile_force_field_right")
        tf_obs = {}
        for key in required:
            if key not in obs:
                continue
            value = obs[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Isaac Gym observation {key!r} is not a torch tensor")
            if value.ndim >= 3 and value.shape[-1] == 3:
                value = value.movedim(-1, 1)
                if key in {"front", "side", "wrist", "wrist_2", "client"}:
                    value = value.mul(self.light_factor).clamp(0.0, 1.0)
            tf_obs[key] = value
        if "ee_pos" not in tf_obs or "ee_quat" not in tf_obs:
            raise KeyError("Isaac Gym GPU observation is missing ee_pos or ee_quat")
        tf_obs["state"] = torch.cat((tf_obs["ee_pos"], tf_obs["ee_quat"]), dim=1)
        if self._scene_depth_requested:
            images = getattr(self.envs, '_last_camera_images', None)
            if images is None or 'front_scene_depth' not in images:
                raise RuntimeError('front_scene_depth camera image was not captured by Isaac Gym')
            raw_depth = images['front_scene_depth'].to(dtype=tf_obs['state'].dtype)
            valid = torch.isfinite(raw_depth) & (raw_depth > 0.0)
            clipped = raw_depth.clamp(0.1, 2.0)
            encoded = (1.0 / clipped - 1.0 / 2.0) / (1.0 / 0.1 - 1.0 / 2.0)
            tf_obs['front_scene_depth'] = torch.where(valid, encoded, torch.zeros_like(encoded)).unsqueeze(1)
        if self.usb_front_torch_renderer is not None:
            include_depth = 'front_fingertip_depth' in self.task_obs_keys
            include_saliency = 'front_tactile_saliency' in self.task_obs_keys
            force_fields = None
            if include_saliency:
                if 'tactile_force_field_right' not in tf_obs:
                    raise RuntimeError('RGB-S saliency requires tactile_force_field_right from Isaac Gym')
                force_fields = tf_obs['tactile_force_field_right']
                if force_fields.ndim != 4 or force_fields.shape[-1] != 3:
                    # _transform_obs_data moves NHWC force fields to NCHW;
                    # the GPU renderer consumes the native NHWC tensor.
                    force_fields = obs['tactile_force_field_right']
            tf_obs.update(self.usb_front_torch_renderer.render_batch(
                tf_obs['state'], force_fields=force_fields,
                include_depth=include_depth, include_saliency=include_saliency,
            ))
        return tf_obs

    def _apply_obs_by_keys(self, obs):
        task_obs = {key: obs[key] for key in self.task_obs_keys if key in obs}
        if self._initial_front_rgb is not None and 'front' in task_obs:
            task_obs['front'] = self._initial_front_rgb
        if self._initial_front_scene_depth is not None and 'front_scene_depth' in task_obs:
            task_obs['front_scene_depth'] = self._initial_front_scene_depth
        return task_obs

    def _apply_obs_by_keys_torch(self, obs):
        return {key: obs[key] for key in self.task_obs_keys if key in obs}

    def _update_observation_space(self, observation_space):
        updated_observation_space = {}
        for key, space in observation_space.spaces.items():
            if key in self.task_obs_keys: 
                if isinstance(space, spaces.Box):
                    # Check if the shape ends with (W, H, 3) and modify to (3, W, H)
                    if len(space.shape) == 3 and space.shape[-1] == 3:
                        updated_observation_space[key] = spaces.Box(
                            low=np.float32(-np.inf), high=np.float32(np.inf), 
                            shape=(3, space.shape[0], space.shape[1]), 
                            dtype=space.dtype
                        )
                    else:
                        # Keep the original space for non-image data
                        updated_observation_space[key] = space
                else:
                    # Keep the original space for non-Box types
                    updated_observation_space[key] = space

        # Some visual modalities are generated in _transform_obs_data rather
        # than supplied by Isaac Gym. They still must be declared here because
        # MultiStepWrapper uses observation_space to decide which keys to stack.
        for key, attr in self.cfg['shape_meta']['obs'].items():
            if attr.get('type', 'low_dim') == 'rgb' and key in self.task_obs_keys and key not in updated_observation_space:
                updated_observation_space[key] = spaces.Box(
                    low=np.float32(-np.inf), high=np.float32(np.inf),
                    shape=tuple(attr['shape']), dtype=np.float32
                )

        if 'state' in self.task_obs_keys:
            updated_observation_space['state'] = spaces.Box(
                            low=np.float32(-np.inf), high=np.float32(np.inf), 
                            shape=(7,), 
                            dtype=np.float32
                        )

        # Return the updated Dict observation space
        return spaces.Dict(updated_observation_space)

    def light_condition(self, image, factor=0.5):
        if image.dtype in [np.float32, np.float64]:
            darkened = np.clip(image * factor, 0, 1)
        else:        
            darkened = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return darkened

    def close(self):
        pass
        # return self.envs.close()

def get_isaacgym_env(cfg):
    rl_device = cfg.rl_device
    sim_device = cfg.sim_device
    graphics_device_id = cfg.graphics_device_id
    headless = cfg.headless
    virtual_screen_capture = cfg.capture_video
    force_render = cfg.force_render

    cfg_task = cfg['task']
    cfg_dict = omegaconf_to_dict(cfg_task)

    env = TacSLTaskInsertion(cfg=cfg_dict,
                            rl_device=rl_device,
                            sim_device=sim_device,
                            graphics_device_id=graphics_device_id,
                            headless=headless,
                            virtual_screen_capture=virtual_screen_capture,
                            force_render=force_render,
                                    )
    return env

def set_seed(seed, torch_deterministic=False, rank=0):
    """ set seed across modules """
    if seed == -1 and torch_deterministic:
        seed = 42 + rank
    elif seed == -1:
        seed = np.random.randint(0, 10000)
    else:
        seed = seed + rank

    print("Setting seed: {}".format(seed))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return seed

if __name__ == '__main__':
    @hydra.main(version_base="1.1", 
                config_path="../config", 
                config_name="isaacgym_config")
    def main(cfg: DictConfig):
        # env = get_isaacgym_env(cfg)
        # Pass the config explicitly
        wrapped_env = MultipleIsaacEnvWrapper(cfg)
        print("Observation space is", wrapped_env.observation_space)
        print("Action space is", wrapped_env.action_space)
        num_envs = wrapped_env.num_envs
        
        wrapped_env.seed(0)
        _ = wrapped_env.reset()
        
        for _ in range(5):
            random_actions = 2.0 * np.random.rand(num_envs, wrapped_env.action_space.shape[0]) - 1.0
            obs, reward, reset, _ = wrapped_env.step(random_actions)
            tactile_rgb_image = obs['left_tactile_camera_taxim']
            state = obs['state']
            print(obs.keys())
            print(tactile_rgb_image.shape, state.shape)

    main()
