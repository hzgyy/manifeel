import os, sys
import time
sys.path.append(os.getcwd())

try:
    from envs.utils.mujoco_rendering import configure_mujoco_rendering
    configure_mujoco_rendering()
except ImportError:
    # ManiFeel training has no MuJoCo dependency.
    pass

# Keep ManiFeel scheduled evaluation legal: Isaac Gym's extension must load
# before torch.  MuJoCo-only installations continue when Isaac Gym is absent.
try:
    import isaacgym  # noqa: F401
except ImportError:
    isaacgym = None

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import torch
from tqdm import tqdm

from Imitation.dataset import create_dataloaders
from Imitation.misc import set_seed, get_device, AverageMeter
from Imitation.utils.model_config import determine_model_type
from Imitation.utils.training_utils import (
    setup_training_components,
    setup_evaluation_environment,
    setup_training_infrastructure,
    save_training_artifacts,
    print_training_summary,
    run_scheduled_evaluation
)


def move_batch_to_device(batch, device):
    """Move batch tensors to specified device."""
    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(device)
    return batch


def synchronize_device(device):
    """Synchronize CUDA kernels before timing GPU inference."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def log_training_step(logger, global_step, batch_idx, loss, loss_scalar, log_freq):
    """Log training metrics to wandb."""
    if batch_idx % log_freq == 0:
        metrics = {'Step/Train/Loss': loss.item()}
        metric_name_map = {
            'base_loss': 'BaseLoss',
            'finger_loss': 'FingerLoss',
        }
        for key in loss_scalar.keys():
            metric_name = metric_name_map.get(key, key)
            metrics[f'Step/Train/{metric_name}'] = loss_scalar[key].item()
        logger.log_metrics(metrics, step_type='global_step', step=global_step)


def train_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    epoch,
    logger,
    log_freq=10,
    grad_clip=None,
    on_batch_end=None,
):
    """Train model for one epoch."""
    model.train()

    losses = AverageMeter()
    base_losses = AverageMeter()
    finger_losses = AverageMeter()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    num_batches = len(train_loader)
    last_global_step = epoch * num_batches
    should_stop = False

    for batch_idx, batch in enumerate(pbar):
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad()
        loss, loss_scalar = model.compute_loss(batch, criterion)
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Update metrics
        losses.update(loss.item(), batch['action'].size(0))
        base_losses.update(loss_scalar['base_loss'], batch['action'].size(0))
        finger_losses.update(loss_scalar['finger_loss'], batch['action'].size(0))

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'base': f'{base_losses.avg:.4f}',
            'finger': f'{finger_losses.avg:.4f}'
        })

        # Log to wandb
        global_step = epoch * num_batches + batch_idx + 1
        last_global_step = global_step
        log_training_step(logger, global_step, batch_idx, loss, loss_scalar, log_freq)

        if on_batch_end is not None:
            should_stop = on_batch_end(global_step=global_step, train_loss=losses.avg)
            if should_stop:
                break

    return losses.avg, base_losses.avg, finger_losses.avg, should_stop, last_global_step


def validate_epoch(model, val_loader, criterion, device, epoch):
    """Run validation for one epoch."""
    model.eval()

    losses = AverageMeter()
    base_losses = AverageMeter()
    finger_losses = AverageMeter()
    total_inference_time = 0.0
    total_timed_samples = 0
    num_timed_batches = 0

    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")

    with torch.no_grad():
        for batch in pbar:
            batch = move_batch_to_device(batch, device)

            synchronize_device(device)
            start_time = time.perf_counter()
            loss, loss_scalar = model.compute_loss(batch, criterion)
            synchronize_device(device)
            elapsed_time = time.perf_counter() - start_time

            batch_size = batch['action'].size(0)
            losses.update(loss.item(), batch_size)
            base_losses.update(loss_scalar['base_loss'], batch_size)
            finger_losses.update(loss_scalar['finger_loss'], batch_size)
            total_inference_time += elapsed_time
            total_timed_samples += batch_size
            num_timed_batches += 1

            samples_per_sec = batch_size / elapsed_time if elapsed_time > 0 else 0.0

            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'base': f'{base_losses.avg:.4f}',
                'finger': f'{finger_losses.avg:.4f}',
                'val_ips': f'{samples_per_sec:.1f}'
            })

    speed_metrics = {
        'samples_per_sec': total_timed_samples / total_inference_time if total_inference_time > 0 else 0.0,
        'batches_per_sec': num_timed_batches / total_inference_time if total_inference_time > 0 else 0.0,
        'latency_ms_per_batch': (total_inference_time / num_timed_batches) * 1000 if num_timed_batches > 0 else 0.0,
        'latency_ms_per_sample': (total_inference_time / total_timed_samples) * 1000 if total_timed_samples > 0 else 0.0,
        'timed_samples': total_timed_samples,
        'timed_batches': num_timed_batches,
    }

    return losses.avg, base_losses.avg, finger_losses.avg, speed_metrics


def run_training_loop(
    cfg, model, train_loader, val_loader, optimizer, scheduler, criterion, device,
    logger, eval_env, stats, model_type, checkpoint_manager, early_stopping
):
    """
    Run the main training loop.

    Args:
        cfg: Hydra config object
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        criterion: Loss function
        device: torch device
        logger: Wandb logger
        eval_env: Evaluation environment
        stats: Normalization statistics
        model_type: Model type string
        checkpoint_manager: CheckpointManager instance
        early_stopping: EarlyStopping instance

    Returns:
        float: Best success rate achieved during training
    """
    eval_mode = cfg.training.eval_mode
    eval_interval = cfg.training.eval_interval
    eval_last_n_epochs = int(cfg.training.eval_last_n_epochs)
    num_eval_episodes = cfg.training.num_eval_episodes

    if eval_mode not in {'epoch', 'step'}:
        raise ValueError(f"Unsupported training.eval_mode: {eval_mode}")
    if eval_interval <= 0:
        raise ValueError("training.eval_interval must be a positive integer.")
    if eval_last_n_epochs < 0:
        raise ValueError("training.eval_last_n_epochs must be non-negative.")
    if eval_last_n_epochs > 0 and eval_mode != 'epoch':
        raise ValueError(
            "training.eval_last_n_epochs is only supported when training.eval_mode='epoch'."
        )

    final_eval_start_epoch = max(0, cfg.training.num_epochs - eval_last_n_epochs)

    best_success_rate = 0.0
    last_eval_marker = None
    last_global_step = 0
    should_stop_training = False
    last_epoch = -1

    def maybe_run_evaluation(
        epoch,
        global_step,
        train_loss,
        step_type,
        step,
        force=False,
        force_checkpoint=False,
    ):
        nonlocal best_success_rate, last_eval_marker, should_stop_training

        eval_marker = (step_type, step)
        if not force and last_eval_marker == eval_marker:
            return

        _, primary_success_rate, saved = run_scheduled_evaluation(
            model=model,
            eval_env=eval_env,
            stats=stats,
            cfg=cfg,
            model_type=model_type,
            device=device,
            epoch=epoch,
            global_step=global_step,
            logger=logger,
            checkpoint_manager=checkpoint_manager,
            train_loss=train_loss,
            step_type=step_type,
            step=step,
            num_episodes=num_eval_episodes,
            force_checkpoint=force_checkpoint,
        )

        metric_prefix = 'Epoch' if step_type == 'epoch' else 'Step'
        logger.log_metrics(
            {f'{metric_prefix}/Simulation/PrimarySuccessRate': primary_success_rate},
            step_type=step_type,
            step=step
        )

        last_eval_marker = eval_marker

        if saved and primary_success_rate > best_success_rate:
            best_success_rate = primary_success_rate
            print(f"New best success rate: {best_success_rate*100:.2f}%")

        if early_stopping(primary_success_rate):
            print(f"\nEarly stopping triggered at {step_type} {step}")
            should_stop_training = True

    for epoch in range(cfg.training.num_epochs):
        last_epoch = epoch

        def on_batch_end(global_step, train_loss):
            nonlocal last_global_step
            last_global_step = global_step

            if eval_mode != 'step':
                return False
            if global_step % eval_interval != 0:
                return False

            maybe_run_evaluation(
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                step_type='global_step',
                step=global_step,
            )
            return should_stop_training

        # Training
        train_loss, train_base_loss, train_finger_loss, stopped_mid_epoch, epoch_last_global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, logger,
            log_freq=cfg.training.log_freq,
            grad_clip=cfg.training.grad_clip,
            on_batch_end=on_batch_end,
        )
        last_global_step = max(last_global_step, epoch_last_global_step)

        if stopped_mid_epoch:
            break

        val_loss, val_base_loss, val_finger_loss, val_speed_metrics = validate_epoch(
            model, val_loader, criterion, device, epoch
        )

        # Log epoch metrics to wandb
        logger.log_metrics(
            {
                'Epoch/Loss/Train': train_loss,
                'Epoch/Loss/TrainBase': train_base_loss,
                'Epoch/Loss/TrainFinger': train_finger_loss,
                'Epoch/Loss/Val': val_loss,
                'Epoch/Loss/ValBase': val_base_loss,
                'Epoch/Loss/ValFinger': val_finger_loss,
                'Epoch/Speed/ValSamplesPerSec': val_speed_metrics['samples_per_sec'],
                'Epoch/Speed/ValBatchesPerSec': val_speed_metrics['batches_per_sec'],
                'Epoch/Speed/ValLatencyMsPerBatch': val_speed_metrics['latency_ms_per_batch'],
                'Epoch/Speed/ValLatencyMsPerSample': val_speed_metrics['latency_ms_per_sample'],
                'Epoch/Speed/ValTimedSamples': val_speed_metrics['timed_samples'],
                'Epoch/Speed/ValTimedBatches': val_speed_metrics['timed_batches'],
                'Epoch/LR': optimizer.param_groups[0]['lr'],
            },
            step_type='epoch',
            step=epoch
        )

        # Print epoch summary
        print(f"\nEpoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f} (Base: {train_base_loss:.4f}, Finger: {train_finger_loss:.4f})")
        print(f"  Val Loss: {val_loss:.4f} (Base: {val_base_loss:.4f}, Finger: {val_finger_loss:.4f})")
        print(
            f"  Val Speed: {val_speed_metrics['samples_per_sec']:.2f} samples/s, "
            f"{val_speed_metrics['latency_ms_per_batch']:.2f} ms/batch, "
            f"{val_speed_metrics['latency_ms_per_sample']:.2f} ms/sample"
        )
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        in_final_eval_window = (
            eval_last_n_epochs == 0 or epoch >= final_eval_start_epoch
        )
        if (
            eval_mode == 'epoch'
            and in_final_eval_window
            and (epoch + 1) % eval_interval == 0
        ):
            maybe_run_evaluation(
                epoch=epoch,
                global_step=last_global_step,
                train_loss=train_loss,
                step_type='epoch',
                step=epoch,
                force_checkpoint=eval_last_n_epochs > 0,
            )
            if should_stop_training:
                break

        # Update learning rate
        if scheduler is not None:
            scheduler.step()

    if cfg.training.final_eval and last_epoch >= 0 and not should_stop_training:
        final_step_type = 'epoch' if eval_mode == 'epoch' else 'global_step'
        final_step = last_epoch if eval_mode == 'epoch' else last_global_step
        maybe_run_evaluation(
            epoch=last_epoch,
            global_step=last_global_step,
            train_loss=train_loss,
            step_type=final_step_type,
            step=final_step,
            force_checkpoint=eval_last_n_epochs > 0,
        )

    return best_success_rate


@hydra.main(version_base=None, config_name="config", config_path="conf")
def main(cfg: DictConfig):
    """Main training function."""
    # Print configuration
    print("=" * 80)
    print("Config:")
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)

    # Set random seed
    set_seed(cfg.seed)

    # Get device
    device = get_device(cfg.training.device)

    model_type = determine_model_type(cfg)
    num_tac_queries = cfg.model.num_tac_queries if model_type == 'vitacformer' else 0
    if model_type == 'act' and bool(OmegaConf.select(cfg, "model.use_rgb_reconstruction_aux", default=False)):
        OmegaConf.update(cfg, "data.use_rgb_reconstruction_aux", True, force_add=True)
        OmegaConf.update(
            cfg,
            "data.rgb_reconstruction_loss_mode",
            OmegaConf.select(cfg, "model.rgb_reconstruction_loss_mode", default="uniform"),
            force_add=True,
        )
        OmegaConf.update(
            cfg,
            "data.rgb_reconstruction_size",
            int(OmegaConf.select(cfg, "model.rgb_reconstruction_size", default=56)),
            force_add=True,
        )

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, stats = create_dataloaders(
        cfg=cfg.data,
        chunk_size=cfg.model.chunk_size,
        num_tac_queries=num_tac_queries,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers
    )

    # Setup training components
    model, optimizer, scheduler, criterion, model_type = setup_training_components(
        cfg, train_loader, device
    )

    # Get Hydra's output directory
    output_dir = HydraConfig.get().runtime.output_dir

    # Setup training infrastructure
    logger, checkpoint_manager, early_stopping, checkpoint_dir = setup_training_infrastructure(
        cfg, output_dir
    )

    # Setup evaluation environment
    eval_env = setup_evaluation_environment(cfg)

    # Save training artifacts
    save_training_artifacts(checkpoint_dir, stats, cfg)

    # Print training info
    print(f"\nStarting training for {cfg.training.num_epochs} epochs...")
    print(f"Output directory: {output_dir}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print(f"Evaluation mode: {cfg.training.eval_mode}")
    print(f"Evaluation interval: every {cfg.training.eval_interval} {cfg.training.eval_mode}(s)")
    if cfg.training.eval_last_n_epochs > 0:
        first_epoch = max(1, cfg.training.num_epochs - cfg.training.eval_last_n_epochs + 1)
        print(
            "Evaluation window: "
            f"final {cfg.training.eval_last_n_epochs} epochs "
            f"(epochs {first_epoch}-{cfg.training.num_epochs}); checkpoints are force-kept"
        )
    else:
        print("Evaluation window: full training run")
    print(f"Episodes per evaluation: {cfg.training.num_eval_episodes}")
    print(f"Final evaluation enabled: {cfg.training.final_eval}")

    # Run training loop
    best_success_rate = run_training_loop(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        logger=logger,
        eval_env=eval_env,
        stats=stats,
        model_type=model_type,
        checkpoint_manager=checkpoint_manager,
        early_stopping=early_stopping
    )

    # Close wandb logger
    logger.close()

    # Print final summary
    print_training_summary(best_success_rate, checkpoint_manager)


if __name__ == "__main__":
    main()
