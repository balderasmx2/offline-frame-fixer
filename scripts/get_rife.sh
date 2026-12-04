#!/usr/bin/env bash
# Set up Practical-RIFE (hzwer, MIT) for offline-frame-fixer. Run once, with internet; after that it is offline.
#   bash scripts/get_rife.sh [TARGET_DIR]        (default ~/Practical-RIFE)
set -euo pipefail
DEST="${1:-$HOME/Practical-RIFE}"
VENV="${VENV:-$HOME/offline-frame-fixer/.venv}"
[ -d "$DEST/.git" ] || git clone --depth 1 https://github.com/hzwer/Practical-RIFE "$DEST"
mkdir -p "$DEST/train_log"
if [ ! -f "$DEST/train_log/flownet.pkl" ]; then
  # RIFE v4.25 weights (Google Drive id from the Practical-RIFE README)
  "$VENV/bin/pip" install -q gdown
  "$VENV/bin/gdown" 1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg -O /tmp/rife425.zip
  rm -rf /tmp/rife425 && mkdir /tmp/rife425 && unzip -q /tmp/rife425.zip -d /tmp/rife425
  # the zip holds a train_log folder with flownet.pkl and the model .py files
  src=$(dirname "$(find /tmp/rife425 -name flownet.pkl | head -1)")
  find "$src" -maxdepth 1 -type f -exec cp {} "$DEST/train_log/" \;
fi
ls "$DEST/train_log"
echo "RIFE ready in $DEST. Check with: $VENV/bin/frame-fixer doctor"
