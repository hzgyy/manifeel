#!/usr/bin/env bash
# Run ManiFeel experiments directly from an already activated Conda environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run.sh [--dry-run] [--force] <train|eval> <profile.yaml>

Examples:
  conda activate /path/to/miniforge/envs/manifeel
  bash scripts/run.sh train scripts/configs/local/usb_vision.yaml
  bash scripts/run.sh eval scripts/configs/local/usb_vision.yaml
  bash scripts/run.sh --dry-run train scripts/configs/local/usb_vision.yaml

Options:
  --dry-run  Print the command after validating the YAML, without running it.
  --force    Replace an existing evaluation output directory (eval only).
EOF
}

dry_run=false
force=false
positionals=()
for argument in "$@"; do
    case "$argument" in
        --dry-run) dry_run=true ;;
        --force) force=true ;;
        -h|--help) usage; exit 0 ;;
        *) positionals+=("$argument") ;;
    esac
done

if [[ ${#positionals[@]} -ne 2 ]]; then
    usage >&2
    exit 2
fi

action="${positionals[0]}"
profile="${positionals[1]}"
if [[ "$action" != "train" && "$action" != "eval" ]]; then
    echo "Error: action must be 'train' or 'eval', got '$action'." >&2
    exit 2
fi
if [[ "$force" == true && "$action" != "eval" ]]; then
    echo "Error: --force is only valid with the eval action." >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "$repo_root"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "Error: no Conda environment is active." >&2
    echo "Activate the ManiFeel environment first, then run this command again:" >&2
    echo "  conda activate /path/to/miniforge/envs/manifeel" >&2
    exit 1
fi

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if ! python -c 'import isaacgym, hydra, omegaconf, torch, diffusion_policy, manifeel' >/dev/null 2>&1; then
    echo "Error: the active Conda environment is not a complete ManiFeel environment." >&2
    echo "Expected imports: isaacgym, hydra, omegaconf, torch, diffusion_policy, manifeel." >&2
    echo "Active CONDA_PREFIX: ${CONDA_PREFIX}" >&2
    exit 1
fi

command=(python "${script_dir}/launch.py" "$action" --profile "$profile")
if [[ "$dry_run" == true ]]; then
    command+=(--dry-run)
fi
if [[ "$force" == true ]]; then
    command+=(--force)
fi
exec "${command[@]}"
