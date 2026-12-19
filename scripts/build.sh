#!/usr/bin/env bash
# Build into the checkout. The Mini and original 3DGS renderers have the same
# module name, so installing both into site-packages would overwrite one of them.
set -euo pipefail
cd "$(dirname "$0")/.."
export MAX_JOBS="${MAX_JOBS:-4}"
if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
command -v nvcc >/dev/null || { echo "Set CUDA_HOME to a CUDA toolkit with nvcc." >&2; exit 1; }
python - <<'PY'
import torch
import os
if torch.version.cuda is None:
    raise SystemExit("Install a CUDA build of PyTorch.")
if not torch.cuda.is_available() and not os.getenv("TORCH_CUDA_ARCH_LIST"):
    raise SystemExit("Expose a GPU or set TORCH_CUDA_ARCH_LIST for an offline build.")
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
PY
for module in knn ssim rasterizer rasterizer_ms rasterizer_gs; do
    echo "Building $module"
    (cd "extensions/$module" && python setup.py build_ext --inplace)
done
