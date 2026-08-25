"""
Training utility functions for model training pipeline.

This module contains helper functions for:
- Setting up training components (model, optimizer, scheduler, loss)
- Setting up evaluation environment
- Setting up training infrastructure (wandb, checkpoint manager, early stopping)
- Saving training artifacts (normalization stats, config)
- Printing training summaries
- Running scheduled evaluations
"""

import os
import numpy as np
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate

from Imitation.misc import EarlyStopping, print_model_summary
from Imitation.utils.checkpoint_manager import CheckpointManager
# from Imitation.evaluate import run_simulation_evaluation
# from Imitation.evaluate_fullfil import run_simulation_evaluation
from Imitation.evaluate_rgbs import run_simulation_evaluation
from Imitation.utils.wandb_logger import WandbLogger


def get_model_config_sample_batch(train_loader):
    """Build a one-sample batch for model shape inference without consuming the loader."""
    dataset = getattr(train_loader, "dataset", None)
    if dataset is None or len(dataset) == 0:
        raise ValueError("Cannot infer model config from an empty train dataset.")

    sample = dataset[0]
    sample_batch = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            sample_batch[key] = value.unsqueeze(0)
        else:
            sample_batch[key] = value

    if hasattr(dataset, "index") and dataset.index:
        ep_id, timestep, _ = dataset.index[0]
        print(
            "Model config sample source: "
            f"train_dataset[0] (episode={ep_id}, timestep={timestep})"
        )
    else:
        print("Model config sample source: train_dataset[0]")

    return sample_batch


def setup_training_components(cfg, train_loader, device):
    """
    Setup model, optimizer, scheduler, and loss function.

    Args:
        cfg: Hydra config object
        train_loader: Training data loader
        device: torch device

    Returns:
        tuple: (model, optimizer, scheduler, criterion, model_type)
    """
    # Infer dimensions without creating a DataLoader iterator. Creating an
    # iterator consumes the DataLoader generator and changes the first training
    # epoch's shuffled order.
    sample_batch = get_model_config_sample_batch(train_loader)

    # Setup model configuration
    from Imitation.utils.model_config import setup_model_config_train
    model_type = setup_model_config_train(cfg, sample_batch)

    # Create model
    model = instantiate(cfg.model)
    model = model.to(device)
    print_model_summary(model)

    # Create optimizer
    optimizer = instantiate(cfg.training.optimizer, params=model.parameters())

    # Create scheduler
    if 'T_max' in cfg.training.scheduler:
        cfg.training.scheduler.T_max = cfg.training.num_epochs
    scheduler = instantiate(cfg.training.scheduler, optimizer=optimizer)

    # Create loss function
    criterion = instantiate(cfg.training.loss)

    return model, optimizer, scheduler, criterion, model_type


def setup_evaluation_environment(cfg):
    """
    Setup evaluation environment.

    Args:
        cfg: Hydra config object

    Returns:
        Evaluation environment instance
    """
    print("\nCreating evaluation environment...")
    eval_env = instantiate(cfg.evaluate.env)
    eval_env.reset()
    return eval_env


def setup_training_infrastructure(cfg, output_dir):
    """
    Setup training infrastructure including wandb, checkpoint manager, and early stopping.

    Args:
        cfg: Hydra config object
        output_dir: Output directory path

    Returns:
        tuple: (logger, checkpoint_manager, early_stopping, checkpoint_dir)
    """
    # Create wandb logger
    logger = WandbLogger(cfg.wandb, cfg, output_dir)

    # Create checkpoint directory
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Initialize CheckpointManager for Top-K checkpoints
    checkpoint_manager = CheckpointManager(
        save_dir=checkpoint_dir,
        top_k=cfg.training.top_k_checkpoints,
        bottom_k=cfg.training.bottom_k_checkpoints,
        primary_metric=cfg.training.primary_metric
    )

    # Initialize early stopping
    early_stopping = EarlyStopping(
        patience=cfg.training.early_stopping_patience,
        mode=cfg.training.early_stopping_mode
    )

    return logger, checkpoint_manager, early_stopping, checkpoint_dir


def save_training_artifacts(checkpoint_dir, stats, cfg):
    """
    Save normalization statistics and configuration file.

    Args:
        checkpoint_dir: Directory to save artifacts
        stats: Dictionary containing normalization statistics
        cfg: Hydra config object
    """
    # Save normalization stats
    stats_path = os.path.join(checkpoint_dir, 'normalization_stats.npz')
    np.savez(
        stats_path,
        state_mean=stats['state_mean'],
        state_std=stats['state_std'],
        action_mean=stats['action_mean'],
        action_std=stats['action_std'],
        # ACT on ManiFeel image-only observations has no independent tactile
        # vector. Keep stable numeric keys for legacy readers without writing
        # object arrays that require allow_pickle=True to load.
        tac_mean=np.asarray([] if stats['tac_mean'] is None else stats['tac_mean'], dtype=np.float32),
        tac_std=np.asarray([] if stats['tac_std'] is None else stats['tac_std'], dtype=np.float32),
    )
    print(f"\nSaved normalization stats to {stats_path}")

    # Save config
    config_path = os.path.join(checkpoint_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        OmegaConf.save(cfg, f)
    print(f"Config saved to {config_path}")


def print_training_summary(best_success_rate, checkpoint_manager):
    """
    Print final training summary including best checkpoint information.

    Args:
        best_success_rate: Best success rate achieved during training
        checkpoint_manager: CheckpointManager instance
    """
    print("\n" + "="*80)
    print("Training completed!")
    print(f"Best success rate: {best_success_rate*100:.2f}%")

    # Print best checkpoint
    best_checkpoint = checkpoint_manager.get_best_checkpoint()
    if best_checkpoint:
        print(f"\nBest checkpoint:")
        print(f"  Epoch: {best_checkpoint['epoch']}")
        if 'global_step' in best_checkpoint:
            print(f"  Global step: {best_checkpoint['global_step']}")
        print(f"  Success rate: {best_checkpoint['success_rate']*100:.2f}%")
        print(f"  Path: {best_checkpoint['checkpoint_filename']}")

    # Print all retained high-performing checkpoints
    all_checkpoints = checkpoint_manager.get_all_checkpoints()
    if all_checkpoints:
        top_count = min(checkpoint_manager.top_k, len(all_checkpoints))
        if top_count > 0:
            print(f"\nTop-{top_count} checkpoints:")
            for i, ckpt in enumerate(all_checkpoints[:top_count], 1):
                step_suffix = ""
                if 'global_step' in ckpt:
                    step_suffix = f", Step {ckpt['global_step']}"
                print(f"  {i}. Epoch {ckpt['epoch']}{step_suffix}: {ckpt['success_rate']*100:.2f}%")

        bottom_count = min(checkpoint_manager.bottom_k, len(all_checkpoints) - top_count)
        if bottom_count > 0:
            print(f"\nBottom-{bottom_count} checkpoints:")
            bottom_checkpoints = all_checkpoints[-bottom_count:]
            for i, ckpt in enumerate(bottom_checkpoints, 1):
                step_suffix = ""
                if 'global_step' in ckpt:
                    step_suffix = f", Step {ckpt['global_step']}"
                print(f"  {i}. Epoch {ckpt['epoch']}{step_suffix}: {ckpt['success_rate']*100:.2f}%")
    print("="*80)


def run_scheduled_evaluation(
    model, eval_env, stats, cfg, model_type, device,
    epoch, global_step, logger, checkpoint_manager, train_loss,
    step_type, step, num_episodes=None, force_checkpoint=False
):
    """
    Run simulation evaluation for a scheduled training checkpoint and handle checkpoint saving.

    Args:
        model: Model to evaluate
        eval_env: Evaluation environment
        stats: Normalization statistics
        cfg: Hydra config object
        model_type: Model type string
        device: torch device
        epoch: Current epoch number
        global_step: Current global step number
        logger: Wandb logger
        checkpoint_manager: CheckpointManager instance
        train_loss: Training loss for this epoch
        step_type: Wandb step axis type ('epoch' or 'global_step')
        step: Wandb step value
        num_episodes: Number of episodes to evaluate with
        force_checkpoint: Save this checkpoint outside Top-K/Bottom-K retention.

    Returns:
        tuple: (success_rates dict, primary_success_rate, saved boolean)
    """
    metric_prefix = 'Epoch' if step_type == 'epoch' else 'Step'
    trigger_name = 'epoch' if step_type == 'epoch' else 'global step'

    print(f"\n{'='*80}")
    print(f"Running simulation evaluation at {trigger_name} {step}...")
    print(f"{'='*80}")

    # Run simulation evaluation
    success_rates = run_simulation_evaluation(
        model=model,
        env=eval_env,
        stats=stats,
        cfg=cfg,
        model_type=model_type,
        device=device,
        num_episodes=num_episodes if num_episodes is not None else cfg.training.num_eval_episodes
    )

    # Get primary success rate for checkpoint ranking
    if checkpoint_manager.primary_metric is None:
        # Auto-detect primary metric from first evaluation
        primary_metric = list(success_rates.keys())[0]
        checkpoint_manager.primary_metric = primary_metric

    primary_success_rate = success_rates.get(
        checkpoint_manager.primary_metric,
        list(success_rates.values())[0]
    )

    # Print success rates
    print(f"\nSuccess Rates:")
    for metric, rate in success_rates.items():
        marker = " (primary)" if metric == checkpoint_manager.primary_metric else ""
        print(f"  {metric}: {rate*100:.2f}%{marker}")

    # Log evaluation metrics to wandb
    logger.log_metrics(
        {f'{metric_prefix}/Simulation/{metric}': rate for metric, rate in success_rates.items()},
        step_type=step_type,
        step=step
    )

    # Final-window evaluations retain every checkpoint for later comparison.
    saved = checkpoint_manager.add_checkpoint(
        epoch=epoch,
        global_step=global_step,
        success_rate=primary_success_rate,
        success_metrics=success_rates,
        model=model,
        optimizer=None,  # optimizer not needed for evaluation
        train_loss=train_loss,
        force_keep=force_checkpoint,
    )

    return success_rates, primary_success_rate, saved
