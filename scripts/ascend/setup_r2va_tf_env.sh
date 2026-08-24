#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASCEND_ENV="${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

export USE_TF="${USE_TF:-0}"
export TRANSFORMERS_NO_TF="${TRANSFORMERS_NO_TF:-1}"
export TOKENIZERS_PARALLELISM=false
export PIP_DISABLE_PIP_VERSION_CHECK="${PIP_DISABLE_PIP_VERSION_CHECK:-1}"

if [[ ! -f "${ASCEND_ENV}" ]]; then
  echo "Ascend environment script not found: ${ASCEND_ENV}" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${ASCEND_ENV}"

python - <<'PY'
try:
    import torch
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise SystemExit(
        "torch/torch_npu is missing. Run the MiniMax-H3 Ascend base setup first; "
        "do not install CUDA torch wheels in this environment."
    ) from exc

if not torch.npu.is_available():
    raise SystemExit("torch_npu is installed but no NPU is visible")
print(
    f"Ascend base OK: torch={torch.__version__}, "
    f"torch_npu={torch_npu.__version__}, npus={torch.npu.device_count()}"
)
PY

PIP_ARGS=(--user --upgrade --upgrade-strategy only-if-needed)
if python -m pip install --help 2>/dev/null | grep -q -- "--no-warn-conflicts"; then
  PIP_ARGS+=(--no-warn-conflicts)
fi
python -m pip install "${PIP_ARGS[@]}" \
  -r "${REPO_DIR}/requirements-ascend-training.txt"

python - <<'PY'
import importlib

required = (
    "accelerate",
    "einops",
    "peft",
    "safetensors",
    "tabulate",
    "yaml",
    "transformers",
    "diffusers",
)
for name in required:
    module = importlib.import_module(name)
    print(f"{name}={getattr(module, '__version__', 'installed')}")

import numpy
if numpy.__version__ != "1.26.4":
    raise SystemExit(
        f"numpy={numpy.__version__}; CANN 8.1.T10 training requires numpy==1.26.4"
    )
print("R2VA TF training dependencies OK")
PY

cat <<EOF

Environment setup complete.
Launch training from:
  ${REPO_DIR}
EOF
