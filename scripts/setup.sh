#!/usr/bin/env bash
# Run in a dedicated Python environment. No downloads of other source trees.
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit("This installer targets Python 3.11. See docs/setup.md for manual builds.")
PY
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
bash scripts/build.sh
python -m blockwise.check
