#!/usr/bin/env bash
# Install the pinned training/retrieval stack into the project environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source ./activate.sh
package_index="${REC_R1_PIP_INDEX:-https://pypi.org/simple}"
trap 'status=$?; printf "%s\n" "$status" > "$PROJECT_DIR/logs/setup-training.exit"' EXIT
python -m pip install --only-binary=:all: pip==24.3.1 setuptools==75.6.0 wheel==0.45.1 packaging ninja --index-url "$package_index"
python -m pip install --only-binary=:all: -r requirements-data.txt --index-url "$package_index"
python -m pip install --only-binary=:all: --no-deps torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121 --timeout 120 --retries 5
# Resolve ordinary dependencies from PyPI, not the PyTorch wheel mirror.
mkdir -p "$PROJECT_DIR/.cache/wheels"
python -m pip download --no-deps --only-binary=:all: pyserini==0.40.0 \
  --index-url "$package_index" --dest "$PROJECT_DIR/.cache/wheels"
python scripts/patch-pyserini-wheel.py
python -m pip install --no-deps --force-reinstall "$PROJECT_DIR/.cache/wheels/pyserini-0.40.0+recr1.1-py3-none-any.whl"
# Outlines 0.0.x needs the original airport data package, no longer on PyPI.
if [[ ! -f "$PROJECT_DIR/.cache/wheels/pyairports-2.1.1-py3-none-any.whl" ]]; then
  mkdir -p "$PROJECT_DIR/.cache/sources"
  archive="$PROJECT_DIR/.cache/sources/pyairports-9699eae8c6b03c97239018dea92e01daa8594936.tar.gz"
  if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 2 --connect-timeout 15 --max-time 120 \
      -o "$archive" https://codeload.github.com/NICTA/pyairports/tar.gz/9699eae8c6b03c97239018dea92e01daa8594936
  fi
  printf '%s  %s\n' ecb950793408684c90e09314a62fc35f6247dd6a7b20b0ee3051b77dc2cde74a "$archive" | sha256sum --check
  python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$PROJECT_DIR/.cache/wheels" \
    "$archive"
fi
python -m pip install --no-deps "$PROJECT_DIR/.cache/wheels/pyairports-2.1.1-py3-none-any.whl"
python -m pip install --prefer-binary -r requirements.txt torchvision==0.19.0 \
  --only-binary=:all: --no-binary=antlr4-python3-runtime \
  --find-links "$PROJECT_DIR/.cache/wheels" --index-url "$package_index" \
  --report "$PROJECT_DIR/logs/pip-install-report.json" --timeout 60 --retries 3
python -m pip install -e . --no-deps
python -m pip check
python checks/smoke_core.py
python checks/smoke_kl.py
python -m pip freeze > "$PROJECT_DIR/logs/requirements-installed.txt"
printf 'TRAINING_DEPENDENCIES_READY\n'
