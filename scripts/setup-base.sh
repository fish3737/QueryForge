#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source ./env.sh
trap 'status=$?; printf "%s\n" "$status" > "$PROJECT_DIR/logs/setup-base.exit"' EXIT
source ./scripts/init-conda.sh
conda --version
if [[ ! -x "$REC_R1_ENV/bin/python" ]]; then
  conda create --prefix "$REC_R1_ENV" --override-channels \
    -c https://conda.anaconda.org/conda-forge --no-default-packages \
    python=3.10 openjdk=21 pip -y
fi
conda activate "$REC_R1_ENV"
python -c 'import sys; assert sys.version_info[:2] == (3, 10); print(sys.executable); print(sys.version)'
java -version
python run.py check
python checks/smoke_core.py
printf 'BASE_ENV_READY\n'
