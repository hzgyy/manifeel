"""
Model configuration utilities for train and evaluate scripts
"""
from omegaconf import OmegaConf

NUM_FINGERS = 5  # Number of fingertips for tactile sensing


def determine_model_type(cfg):
    """
    Determine model type from _target_ string

    Args:
        cfg: Hydra config object

    Returns:
        model_type: str, one of 'act', 'vitacformer', 'dp'
    """
    target = cfg.model._target_.lower()
    if 'diffusion' in target or '.dp.' in target:
        return 'dp'
    if 'vitacformer' in target:
        return 'vitacformer'
    if 'detr' in target or 'act' in target:
        return 'act'
    raise ValueError(f"Unsupported model type in _target_: {cfg.model._target_}")


def setup_model_config_train(cfg, sample_batch):
    """
    Setup model configuration for training

    Args:
        cfg: Hydra config object
        sample_batch: Sample batch from dataloader

    Returns:
        model_type: str
    """
    model_type = determine_model_type(cfg)
    image_channels = sample_batch['images'].shape[-3] if 'images' in sample_batch else 3
    OmegaConf.update(cfg, "model.image_channels", int(image_channels), force_add=True)

    if model_type == 'act':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = sample_batch['state'].shape[-1]
        cfg.model.action_dim = sample_batch['action'].shape[-1]

    elif model_type == 'vitacformer':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = sample_batch['state'].shape[-1]
        cfg.model.action_dim = sample_batch['action'].shape[-1]
        cfg.model.tactile_dim = sample_batch['tactile'].shape[-1]

    elif model_type == 'dp':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = sample_batch['state'].shape[-1]
        cfg.model.action_dim = sample_batch['action'].shape[-1]
        cfg.model.tactile_dim = sample_batch['tactile'].shape[-1]

    return model_type


def setup_model_config_evaluate(cfg, env, state_dim):
    """
    Setup model configuration for evaluation

    Args:
        cfg: Hydra config object
        env: Environment instance
        state_dim: State dimension of the environment

    Returns:
        model_type: str
    """
    model_type = determine_model_type(cfg)

    if model_type == 'act':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = state_dim
        cfg.model.action_dim = env.get_action_dim()

    elif model_type == 'vitacformer':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = state_dim
        cfg.model.action_dim = env.get_action_dim()
        cfg.model.tactile_dim = NUM_FINGERS

    elif model_type == 'dp':
        cfg.model.camera_names = cfg.data.camera_names
        cfg.model.state_dim = state_dim
        cfg.model.action_dim = env.get_action_dim()
        cfg.model.tactile_dim = NUM_FINGERS

    return model_type
