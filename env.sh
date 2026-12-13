#!/usr/bin/env bash
# Source from bash; keep runtime files inside this project on the shared account.
export PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export REC_R1_ENV="$PROJECT_DIR/.conda/envs/rec-r1"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
export XDG_CONFIG_HOME="$PROJECT_DIR/.config"
export XDG_DATA_HOME="$PROJECT_DIR/.local/share"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export CONDA_PKGS_DIRS="$XDG_CACHE_HOME/conda/pkgs"
export CONDA_ENVS_PATH="$PROJECT_DIR/.conda/envs"
export CONDA_REGISTER_ENVS=false
export CONDA_AUTO_UPDATE_CONDA=false
export CONDA_NUMBER_CHANNEL_NOTICES=0
export CONDA_REPORT_ERRORS=false
export TMPDIR="$PROJECT_DIR/tmp"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
# Optional machine-specific paths, kept in this project rather than ~/.bashrc.
if [[ -f "$PROJECT_DIR/env.local.sh" ]]; then
  source "$PROJECT_DIR/env.local.sh"
fi
export RAY_TMPDIR="${REC_R1_RAY_TMPDIR:-$TMPDIR/ray}"
export WANDB_DIR="$PROJECT_DIR/logs/wandb"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_CONFIG_DIR="$XDG_CONFIG_HOME/wandb"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" \
  "$CONDA_ENVS_PATH" "$TMPDIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
  "$PROJECT_DIR/logs" "$PROJECT_DIR/outputs"
