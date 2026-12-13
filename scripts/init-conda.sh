#!/usr/bin/env bash
# Source from the project environment before calling "conda activate".
if [[ -n "${REC_R1_CONDA_SH:-}" ]]; then
  source "$REC_R1_CONDA_SH" || return 1
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh" || return 1
else
  printf 'Install Conda or set REC_R1_CONDA_SH to its etc/profile.d/conda.sh path.\n' >&2
  return 1
fi
