#!/usr/bin/env bash
# Use the checked Linux x86_64 wheel for the pinned Python and PyTorch stack.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source ./activate.sh
trap 'status=$?; printf "%s\n" "$status" > "$PROJECT_DIR/logs/setup-flash-attn.exit"' EXIT
wheel="$PROJECT_DIR/.cache/wheels/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
if [[ "${REC_R1_BUILD_FLASH_ATTN:-0}" == 1 ]]; then
  # On a shared cluster, compile only inside a compute allocation.
  export MAX_JOBS="${MAX_JOBS:-${SLURM_CPUS_PER_TASK:-2}}"
  python -m pip install flash-attn==2.6.3 --no-build-isolation --timeout 120 --retries 5
else
  mkdir -p "$(dirname "$wheel")"
  if [[ ! -f "$wheel" ]]; then
    curl --fail --location --retry 2 --connect-timeout 15 --output "$wheel.partial" \
      "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/${wheel##*/}"
    printf '%s  %s\n' 237ef9c6157db394e1ddde4ba609a21ebb98382377a27041edc09318801a6f24 "$wheel.partial" | sha256sum --check
    mv "$wheel.partial" "$wheel"
  fi
  printf '%s  %s\n' 237ef9c6157db394e1ddde4ba609a21ebb98382377a27041edc09318801a6f24 "$wheel" | sha256sum --check
  python -m pip install "$wheel"
fi
python -m pip check
python -m pip freeze > "$PROJECT_DIR/logs/requirements-installed.txt"
printf 'FLASH_ATTN_READY\n'
