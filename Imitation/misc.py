"""
Utility functions for imitation learning
"""
from omegaconf import DictConfig
import torch
import numpy as np
import random
import os
from typing import Dict, Optional
import torchvision.transforms as transforms
from collections import OrderedDict


TACTILE_DIMS = {
    "thumb": 120,  # 10x12 sensor array
    "index": 120,  # 10x12 sensor array
    "mid": 120,    # 10x12 sensor array
    "ring": 120,   # 10x12 sensor array
    "pinky": 120,  # 10x12 sensor array
}

# Finger order (matches the order used in data collection)
FINGER_ORDER = ["thumb", "index", "mid", "ring", "pinky"]

# Total tactile dimension when flattened
TOTAL_TACTILE_DIM = sum(TACTILE_DIMS[f] for f in FINGER_ORDER)  # 600

# Number of fingertips
NUM_FINGERS = len(FINGER_ORDER) 


def average_tactile_per_finger(tactile: np.ndarray) -> np.ndarray:
    """Average flattened tactile data into one value per fingertip."""
    tactile = np.asarray(tactile, dtype=np.float32).reshape(-1)
    if tactile.size != TOTAL_TACTILE_DIM:
        raise ValueError(
            f"Expected flattened tactile dim {TOTAL_TACTILE_DIM}, got {tactile.size}."
        )

    tactile_per_finger = []
    start_idx = 0
    for finger in FINGER_ORDER:
        dim = TACTILE_DIMS[finger]
        finger_data = tactile[start_idx:start_idx + dim]
        tactile_per_finger.append(finger_data.mean())
        start_idx += dim
    return np.array(tactile_per_finger, dtype=np.float32)


def process_tactile_observation(tactile: np.ndarray, cfg: DictConfig) -> np.ndarray:
    """Convert raw tactile readings to the representation requested by config."""
    if cfg.tactile_mode != "average":
        raise ValueError(f"Unsupported tactile_mode: {cfg.tactile_mode}")

    tactile_per_finger = average_tactile_per_finger(tactile)
    tactile_representation = getattr(cfg, 'tactile_representation', 'continuous')

    if tactile_representation == "continuous":
        return tactile_per_finger

    if tactile_representation == "binary":
        tac_threshold = getattr(cfg, 'tac_threshold', None)
        if tac_threshold is None:
            raise ValueError("data.tac_threshold must be set when tactile_representation is binary.")
        return (tactile_per_finger >= float(tac_threshold)).astype(np.float32)

    raise ValueError(f"Unsupported tactile_representation: {tactile_representation}")


def should_normalize_tactile(cfg: DictConfig) -> bool:
    """Keep binary tactile as 0/1 while preserving legacy continuous normalization."""
    return getattr(cfg, 'tactile_representation', 'continuous') == "continuous"


def set_seed(
    seed: int,
    deterministic_algorithms: bool = True,
    deterministic_warn_only: bool = True,
    disable_tf32: bool = True
):
    """Set random seed and CUDA reproducibility controls."""
    if deterministic_algorithms:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")

    if deterministic_algorithms and hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=deterministic_warn_only)

    print(f"Random seed: {seed}")
    print(
        "CUDA reproducibility: "
        f"cudnn.deterministic={torch.backends.cudnn.deterministic}, "
        f"cudnn.benchmark={torch.backends.cudnn.benchmark}, "
        f"cuda.matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}, "
        f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}"
    )
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        print(
            "Torch deterministic algorithms: "
            f"{torch.are_deterministic_algorithms_enabled()} "
            f"(warn_only={deterministic_warn_only})"
        )


def get_device(device_str: str = "cuda") -> torch.device:
    """Get torch device"""
    requested = str(device_str)
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested {requested}, but CUDA is unavailable.")
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested {requested}, but only {torch.cuda.device_count()} CUDA devices are visible.")
        index = 0 if device.index is None else device.index
        print(f"Using GPU {requested}: {torch.cuda.get_device_name(index)}")
        return device
    if requested != "cpu":
        raise ValueError(f"Unsupported device {requested!r}; use cpu, cuda, or cuda:<index>.")
    print("Using CPU")
    return torch.device("cpu")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    stats: Dict,
    save_path: str,
    best: bool = False,
    base_loss: Optional[float] = None,
    finger_loss: Optional[float] = None
):
    """Save model checkpoint with loss information in filename"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stats': stats
    }

    # Build filename suffix with loss information
    loss_suffix = ""
    if base_loss is not None and finger_loss is not None:
        loss_suffix = f"_base{base_loss:.4f}_finger{finger_loss:.4f}"

    # Save best model separately
    if best:
        save_dir = os.path.dirname(save_path)

        # Remove old best checkpoint files
        for old_file in os.listdir(save_dir):
            if old_file.startswith('best') and old_file.endswith('.pth'):
                old_path = os.path.join(save_dir, old_file)
                os.remove(old_path)
                print(f"  Removed old best checkpoint: {old_path}")

        best_filename = f'best{loss_suffix}.pth'
        best_path = os.path.join(save_dir, best_filename)
        torch.save(checkpoint, best_path)
        print(f"  Best model saved to {best_path}")
    else:
        # Modify regular checkpoint filename to include loss info
        save_dir = os.path.dirname(save_path)
        base_filename = os.path.basename(save_path)
        name_without_ext = os.path.splitext(base_filename)[0]
        new_filename = f"{name_without_ext}{loss_suffix}.pth"
        new_save_path = os.path.join(save_dir, new_filename)
        torch.save(checkpoint, new_save_path)
        print(f"  Checkpoint saved to {new_save_path}")
        


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    checkpoint_path: str,
    device: torch.device
) -> Dict:
    """Load model checkpoint"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Resuming from epoch {checkpoint['epoch']}")

    return checkpoint


class AverageMeter:
    """Compute and store the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""

    def __init__(self, patience: int = 10, min_delta: float = 0, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' or 'max'
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        """
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False


def denormalize_action(
    action: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray
) -> np.ndarray:
    """Denormalize action from normalized space"""
    return action * action_std + action_mean

def preprocess_perceptual(
    obs: Dict,
    stats: Dict,
    cfg: DictConfig,
    device: torch.device,
    include_tactile: bool = False
) -> Dict:
    """Normalize observation dict"""

    processed_obs = OrderedDict()
    normalized_rgb = OrderedDict()

    state = obs['state']
    normalized_state = (state - stats['state_mean']) / stats['state_std']
    processed_obs['state'] = torch.from_numpy(normalized_state).float().unsqueeze(0).to(device)

    if include_tactile:
        if 'tactile' not in obs:
            raise KeyError("VitacFormer evaluation requires obs['tactile'].")
        tactile = process_tactile_observation(obs['tactile'], cfg)
        if should_normalize_tactile(cfg):
            tactile = (tactile - stats['tac_mean']) / stats['tac_std']
        processed_obs['tactile'] = torch.from_numpy(tactile).float().unsqueeze(0).to(device)

    # obs['images'] is dict of (H, W, 3) numpy arrays
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(cfg.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    for camera_name in cfg.camera_names:
        if camera_name not in obs['images']:
            raise KeyError(f"Missing camera observation: {camera_name}")
        normalized_rgb[camera_name] = transform(obs['images'][camera_name])

    # Stack images along batch dimension
    processed_obs['images'] = torch.stack(list(normalized_rgb.values()), dim=0).unsqueeze(0).to(device)  # [1, num_cameras, 3, H, W]

    return processed_obs

def count_parameters(model: torch.nn.Module) -> int:
    """Count number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: torch.nn.Module):
    """Print model summary"""
    print("=" * 80)
    print("Model Summary")
    print("=" * 80)
    print(model)
    print("=" * 80)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print("=" * 80)
