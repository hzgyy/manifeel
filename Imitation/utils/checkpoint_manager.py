"""
Checkpoint management utility for training with high/low success-rate tracking.

This module provides CheckpointManager class to manage model checkpoints based on
success rates from simulation evaluation, keeping the top-K best performing
checkpoints and optionally the bottom-K worst performing checkpoints.
"""

import os
import json
import torch
from typing import Dict, List, Optional, Any
from collections import OrderedDict


class CheckpointManager:
    """Manage high/low model checkpoints based on success rates.

    This manager maintains a list of saved checkpoints sorted by success rate,
    preserving the top-K highest-scoring checkpoints and optionally the bottom-K
    lowest-scoring checkpoints.

    Attributes:
        save_dir: Directory to save checkpoints
        top_k: Number of best checkpoints to keep
        bottom_k: Number of worst checkpoints to keep
        primary_metric: Name of the primary success metric for ranking
        checkpoints: List of checkpoint metadata dicts, sorted by success rate (descending)
    """

    def __init__(
        self,
        save_dir: str,
        top_k: int = 5,
        bottom_k: int = 0,
        primary_metric: Optional[str] = None
    ):
        """Initialize checkpoint manager.

        Args:
            save_dir: Directory to save checkpoints
            top_k: Number of best checkpoints to keep (default: 5)
            bottom_k: Number of worst checkpoints to keep (default: 0)
            primary_metric: Name of primary success metric for ranking.
                          If None, will be auto-detected from first checkpoint.
        """
        self.save_dir = save_dir
        self.top_k = top_k
        self.bottom_k = bottom_k
        self.primary_metric = primary_metric
        self.checkpoints: List[Dict[str, Any]] = []
        self.metadata_path = os.path.join(save_dir, 'checkpoint_metadata.json')

        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

        # Load existing metadata if available
        self._load_metadata()

    def should_save(self, success_rate: float) -> bool:
        """Check if a checkpoint with given success rate should be saved.

        Args:
            success_rate: Success rate of the checkpoint

        Returns:
            True if checkpoint should be saved into the kept high/low bands
        """
        managed_checkpoints = [
            checkpoint for checkpoint in self.checkpoints
            if not checkpoint.get('force_keep', False)
        ]
        keep_count = self.top_k + self.bottom_k
        if keep_count <= 0:
            return False

        # Always save until the retention set is filled.
        if len(managed_checkpoints) < keep_count:
            return True

        top_boundary = (
            managed_checkpoints[self.top_k - 1]['success_rate']
            if self.top_k > 0 else None
        )
        bottom_boundary_index = len(managed_checkpoints) - self.bottom_k
        bottom_boundary = (
            managed_checkpoints[bottom_boundary_index]['success_rate']
            if self.bottom_k > 0 else None
        )

        qualifies_top = top_boundary is not None and success_rate > top_boundary
        qualifies_bottom = bottom_boundary is not None and success_rate < bottom_boundary
        return qualifies_top or qualifies_bottom

    def _prune_checkpoints(self) -> None:
        """Keep only the configured high/low retention bands and delete the rest."""
        forced_checkpoints = [
            checkpoint for checkpoint in self.checkpoints
            if checkpoint.get('force_keep', False)
        ]
        managed_checkpoints = [
            checkpoint for checkpoint in self.checkpoints
            if not checkpoint.get('force_keep', False)
        ]
        keep_count = self.top_k + self.bottom_k
        if keep_count <= 0:
            removed_checkpoints = managed_checkpoints
            self.checkpoints = forced_checkpoints
            for checkpoint in removed_checkpoints:
                self._cleanup_old_checkpoint(checkpoint)
            return

        if len(managed_checkpoints) <= keep_count:
            return

        kept_indices = set()
        if self.top_k > 0:
            kept_indices.update(range(min(self.top_k, len(managed_checkpoints))))
        if self.bottom_k > 0:
            start_index = max(len(managed_checkpoints) - self.bottom_k, 0)
            kept_indices.update(range(start_index, len(managed_checkpoints)))

        removed_checkpoints = [
            checkpoint for index, checkpoint in enumerate(managed_checkpoints)
            if index not in kept_indices
        ]
        kept_checkpoints = [
            checkpoint for index, checkpoint in enumerate(managed_checkpoints)
            if index in kept_indices
        ]
        self.checkpoints = sorted(
            forced_checkpoints + kept_checkpoints,
            key=lambda checkpoint: checkpoint['success_rate'],
            reverse=True,
        )

        for checkpoint in removed_checkpoints:
            self._cleanup_old_checkpoint(checkpoint)

    @staticmethod
    def _format_success_rate(success_rate: float) -> str:
        """Format success rate for checkpoint filenames without truncating precision."""
        return str(success_rate)

    def add_checkpoint(
        self,
        epoch: int,
        global_step: Optional[int],
        success_rate: float,
        success_metrics: Dict[str, float],
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        train_loss: Optional[float] = None,
        force_keep: bool = False,
    ) -> bool:
        """Add a new checkpoint and manage the retained high/low lists.

        Args:
            epoch: Training epoch number
            global_step: Training global step when checkpoint is evaluated
            success_rate: Primary success rate for ranking
            success_metrics: Dictionary of all success metrics
            model: Model to save
            optimizer: Optimizer to save (optional)
            train_loss: Training loss at this epoch (optional, for logging)
            force_keep: Save and retain this checkpoint outside Top-K/Bottom-K.

        Returns:
            True if checkpoint was saved, False otherwise
        """
        # Auto-detect primary metric from first checkpoint if not set
        if self.primary_metric is None and success_metrics:
            # Use the first metric as primary by default
            self.primary_metric = list(success_metrics.keys())[0]
            print(f"Auto-detected primary metric: {self.primary_metric}")

        # Check if this checkpoint belongs to the configured retention bands.
        if not force_keep and not self.should_save(success_rate):
            return False

        # Create checkpoint filename
        formatted_success_rate = self._format_success_rate(success_rate)
        checkpoint_name_parts = [f"epoch_{epoch}"]
        if global_step is not None:
            checkpoint_name_parts.append(f"step_{global_step}")
        checkpoint_name_parts.append(f"success_{formatted_success_rate}")
        checkpoint_filename = "_".join(checkpoint_name_parts) + ".pth"
        checkpoint_path = os.path.join(self.save_dir, checkpoint_filename)

        # Save checkpoint
        checkpoint_dict = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'success_rate': success_rate,
            'success_metrics': success_metrics,
        }
        if global_step is not None:
            checkpoint_dict['global_step'] = global_step
        if optimizer is not None:
            checkpoint_dict['optimizer_state_dict'] = optimizer.state_dict()
        if train_loss is not None:
            checkpoint_dict['train_loss'] = train_loss

        torch.save(checkpoint_dict, checkpoint_path)

        # Create metadata entry
        metadata = {
            'epoch': epoch,
            'success_rate': success_rate,
            'success_metrics': success_metrics,
            'checkpoint_path': checkpoint_path,
            'checkpoint_filename': checkpoint_filename,
        }
        if global_step is not None:
            metadata['global_step'] = global_step
        if train_loss is not None:
            metadata['train_loss'] = train_loss
        if force_keep:
            metadata['force_keep'] = True

        # Add to list and sort by success rate (descending)
        self.checkpoints.append(metadata)
        self.checkpoints.sort(key=lambda x: x['success_rate'], reverse=True)

        # Remove checkpoints outside the retained high/low bands.
        self._prune_checkpoints()

        # Save updated metadata
        self._save_metadata()

        print(f"Saved checkpoint: {checkpoint_filename} (success_rate: {formatted_success_rate})")
        return True

    def get_best_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Get metadata of the best checkpoint.

        Returns:
            Dictionary containing best checkpoint metadata, or None if no checkpoints
        """
        if not self.checkpoints:
            return None
        return self.checkpoints[0]

    def get_all_checkpoints(self) -> List[Dict[str, Any]]:
        """Get metadata of all checkpoints sorted by success rate.

        Returns:
            List of checkpoint metadata dicts, sorted by success rate (descending)
        """
        return self.checkpoints.copy()

    def _load_metadata(self) -> None:
        """Load checkpoint metadata from disk."""
        if not os.path.exists(self.metadata_path):
            return

        try:
            with open(self.metadata_path, 'r') as f:
                data = json.load(f)
                self.checkpoints = data.get('checkpoints', [])
                if 'primary_metric' in data and self.primary_metric is None:
                    self.primary_metric = data['primary_metric']
        except Exception as e:
            print(f"Warning: Failed to load checkpoint metadata: {e}")
            self.checkpoints = []

    def _save_metadata(self) -> None:
        """Save checkpoint metadata to disk."""
        data = {
            'primary_metric': self.primary_metric,
            'top_k': self.top_k,
            'bottom_k': self.bottom_k,
            'checkpoints': self.checkpoints,
        }
        try:
            with open(self.metadata_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save checkpoint metadata: {e}")

    def _cleanup_old_checkpoint(self, checkpoint_metadata: Dict[str, Any]) -> None:
        """Remove old checkpoint file from disk.

        Args:
            checkpoint_metadata: Metadata dict of checkpoint to remove
        """
        checkpoint_path = checkpoint_metadata.get('checkpoint_path')
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                os.remove(checkpoint_path)
                print(f"Removed old checkpoint: {checkpoint_metadata.get('checkpoint_filename')}")
            except Exception as e:
                print(f"Warning: Failed to remove checkpoint {checkpoint_path}: {e}")
