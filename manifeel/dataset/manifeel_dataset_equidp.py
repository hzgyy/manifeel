from typing import Dict
import torch
import numpy as np
import os
import copy
import cv2

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.normalize_util import get_image_range_normalizer

class ManifeelDataset(BaseImageDataset):
    def __init__(self,
            shape_meta: dict,
            zarr_path: str, 
            horizon = 1,
            pad_before = 0,
            pad_after = 0,
            n_obs_steps=2,
            seed=42,
            val_ratio = 0.0,
            max_train_episodes=None,
            initial_rgb_frame=False,
            auxiliary_rgb_reconstruction=None,
            ):
        
        print('Data path:', zarr_path)
        assert os.path.isdir(zarr_path)
        
        print(f"pad_before={pad_before}, pad_after={pad_after}, horizon={horizon}")

        super().__init__()

        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)

        print("rgb_keys", rgb_keys)
        print("lowdim_keys", lowdim_keys)

        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k obs from images
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps

        #TODO: Remove "_img" suffix from the camera view in upcoming demo data
        auxiliary_config = dict(auxiliary_rgb_reconstruction or {})
        self.auxiliary_rgb_reconstruction = bool(auxiliary_config.get('enabled', False))
        self.auxiliary_rgb_target_key = 'front'
        self.auxiliary_fingertip_depth_key = 'front_fingertip_depth'

        available_data_keys = self._zarr_data_keys(zarr_path)
        data_keys = rgb_keys + lowdim_keys
        if self.auxiliary_rgb_reconstruction:
            missing_observations = [
                key for key in (self.auxiliary_rgb_target_key, self.auxiliary_fingertip_depth_key)
                if key not in available_data_keys
            ]
            if missing_observations:
                raise ValueError(
                    'auxiliary RGB reconstruction requires dataset data/'
                    + ', data/'.join(missing_observations)
                    + '. Generate front_fingertip_depth with scripts/augment_usb_front_modalities.py.'
                )
            data_keys.extend((self.auxiliary_rgb_target_key, self.auxiliary_fingertip_depth_key))
        data_keys.append('action')
        data_keys = list(dict.fromkeys(data_keys))
        missing_data_keys = [key for key in data_keys if key not in available_data_keys]
        if missing_data_keys:
            raise ValueError(
                'dataset is missing required data/' + ', data/'.join(missing_data_keys)
                + '. Generate the requested visual modalities before training.'
            )
        
        print("data_keys", data_keys)
    
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=data_keys)

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer= self.replay_buffer, 
            sequence_length= horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)
        
        self.train_mask = train_mask
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.initial_rgb_frame = initial_rgb_frame

    @staticmethod
    def _zarr_data_keys(zarr_path):
        import zarr
        return set(zarr.open(zarr_path, mode='r')['data'].keys())

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        
        # normalizer for action and state
        data = {
            'action': self.replay_buffer['action'],
            'state': self.replay_buffer['state']
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        
        # normalizer for image
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    @staticmethod
    def _resize_image_sequence(image_seq, target_shape):
        target_h, target_w = target_shape[1], target_shape[2]
        resized = np.array([
            cv2.resize(image, (target_w, target_h))
            for image in image_seq
        ], dtype=np.float32)
        # OpenCV drops a trailing singleton channel for (H,W,1) depth maps.
        if resized.ndim == 3:
            resized = resized[..., None]
        return np.moveaxis(resized, -1, 1)

    def _sample_to_data(self, sample):     
        # print(f"🚀 Inside _sample_to_data()")
        # print(f"✅ sample keys: {sample.keys()}")

        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:
            if key in self.shape_meta['obs']:
           
                image_seq = sample[key] # horizon, H, W, C, np.float32 [0, 1]
                
                target_shape = self.shape_meta['obs'][key]['shape']
                obs_dict[key] = self._resize_image_sequence(image_seq, target_shape)[T_slice]
                
                # delete to save RAM
                del sample[key]

        for key in self.lowdim_keys:
            obs_dict[key] = sample[key][T_slice].astype(np.float32) # (horizon, 7)
            # delete to save RAM
            del sample[key]

        data = {
            'obs': obs_dict,
            'action': sample['action'].astype(np.float32) # T, 6
        }

        # print(f"[degug1] Data structure: {data.keys()}")
        # print(f"[degug2] obs keys: {data['obs'].keys()}") 
        return data
    
    def _use_episode_initial_visuals(self, sample, idx: int) -> None:
        """Freeze front RGB and scene depth to their source episode's first frame."""
        if not self.initial_rgb_frame:
            return

        sample_start = int(self.sampler.indices[idx, 0])
        episode_idx = int(np.searchsorted(self.replay_buffer.episode_ends, sample_start, side='right'))
        episode_start = 0 if episode_idx == 0 else int(self.replay_buffer.episode_ends[episode_idx - 1])
        for key in ('front', 'front_scene_depth'):
            if key in sample and key in self.replay_buffer:
                first_frame = self.replay_buffer[key][episode_start]
                sample[key] = np.broadcast_to(first_frame, sample[key].shape).copy()

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        auxiliary = None
        if self.auxiliary_rgb_reconstruction:
            # Preserve the actual current RGB before initial_rgb_frame may replace policy input.
            auxiliary = {
                'front_rgb_target': sample[self.auxiliary_rgb_target_key].copy(),
                'front_fingertip_depth': sample[self.auxiliary_fingertip_depth_key].copy(),
            }
        self._use_episode_initial_visuals(sample, idx)

        data = self._sample_to_data(sample)
        if auxiliary is not None:
            front_shape = self.shape_meta['obs'].get('front', {}).get('shape')
            if front_shape is None:
                raise ValueError('auxiliary RGB reconstruction requires a front observation in shape_meta')
            T_slice = slice(self.n_obs_steps)
            data['aux'] = {
                'front_rgb_target': self._resize_image_sequence(auxiliary['front_rgb_target'], front_shape)[T_slice],
                'front_fingertip_depth': self._resize_image_sequence(auxiliary['front_fingertip_depth'], front_shape)[T_slice],
            }
        torch_data = dict_apply(data, torch.from_numpy)

        # print(f"🔍 obs_dict keys before return: {torch_data['obs'].keys()}")

        return torch_data

if __name__=='__main__':
    import hydra
    from omegaconf import OmegaConf
    import pathlib

    # allows arbitrary python code execution in configs using the ${eval:''} resolver
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    @hydra.main(
        version_base=None,
        config_path=str(pathlib.Path(__file__).resolve().parents[1].joinpath('config')),
        config_name='train_diffusion_workspace.yaml'
    )
    def main(cfg: OmegaConf):
        OmegaConf.resolve(cfg)
        # configure dataset
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)

        print("🚀Dataset length: ", len(dataset))

        for test_id in range(0, 10):
            side_img = dataset[test_id]['obs']['wrist']
            state = dataset[test_id]['obs']['state']
            action = dataset[test_id]['action']
            print("Obs shapes: ", side_img.shape, state.shape)
            print("Img Obs range: ",torch.min(side_img), torch.max(side_img))
            print("Action shape: ", action.shape)
            print("✅Action range: ", torch.min(action), torch.max(action))
        print("Finished")

        # normalizer = dataset.get_normalizer()
        # print(normalizer)

        # from matplotlib import pyplot as plt
        # normalizer = dataset.get_normalizer()
        # nactions = normalizer['action'].normalize(dataset.replay_buffer['action'])
        # diff = np.diff(nactions, axis=0)
        # dists = np.linalg.norm(np.diff(nactions, axis=0), axis=-1)

    main()
