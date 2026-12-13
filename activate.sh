#!/usr/bin/env bash
# Usage in Bash: source ./activate.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"
source "$PROJECT_DIR/scripts/init-conda.sh" || return 1
conda activate "$REC_R1_ENV"
