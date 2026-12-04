#!/usr/bin/env bash
# Install offline-frame-fixer on the Dell Pro Precision GB10 (ARM64, NVIDIA GB10, DGX OS / Ubuntu).
#   git clone https://github.com/balderasmx2/offline-frame-fixer ~/offline-frame-fixer
#   bash ~/offline-frame-fixer/scripts/install_gb10.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v ffmpeg >/dev/null || sudo apt-get install -y ffmpeg
# --copies: real python binary inside .venv. Perplexity's sandbox refused to exec the default symlink
# ("bad interpreter: Permission denied"). An existing venv can be converted in place with:
#   rm .venv/bin/python .venv/bin/python3 .venv/bin/python3.*; python3 -m venv --upgrade --copies .venv
python3 -m venv --copies .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e '.[test]'
# PyTorch with CUDA for ARM64 (sbsa). If this index has no wheel for your Python, try cu128, or plain `pip install torch`.
.venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu130 || .venv/bin/pip install -q torch torchvision
VENV="$PWD/.venv" bash scripts/get_rife.sh
.venv/bin/frame-fixer doctor
