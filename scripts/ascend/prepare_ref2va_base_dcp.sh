#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${SRC:-/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/model/MiniMax-H3/Ref2VA/transformer/model.safetensors.index.json}"
OUT="${OUT:-/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/model/MiniMax-H3/Ref2VA/transformer/raven_fsdp16.dcp}"
NPROC="${NPROC:-16}"
MASTER_PORT="${MASTER_PORT:-29490}"

if [[ -e "${OUT}/.metadata" ]]; then
  echo "Base DCP already complete: ${OUT}"
  exit 0
fi
if [[ -e "${OUT}" ]]; then
  echo "Refusing to overwrite incomplete output: ${OUT}" >&2
  exit 2
fi
if [[ ! -f "${SRC}" ]]; then
  echo "Released Ref2VA checkpoint index not found: ${SRC}" >&2
  exit 2
fi
python - "${SRC}" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1]).expanduser().resolve()
if src.name.endswith(".safetensors.index.json"):
    index = json.loads(src.read_text(encoding="utf-8"))
    shards = tuple(dict.fromkeys(index.get("weight_map", {}).values()))
    if not shards:
        raise SystemExit(f"Checkpoint index has no weight_map entries: {src}")
    missing = [src.parent / name for name in shards if not (src.parent / name).is_file()]
    if missing:
        preview = "\n  ".join(str(path) for path in missing[:5])
        raise SystemExit(
            f"Checkpoint index references {len(missing)} missing shard files:\n  {preview}"
        )
    print(f"Source checkpoint preflight OK: {len(shards)} shard files")
PY
if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
  exit 0
fi

python -c 'import safetensors.torch, torch.distributed.checkpoint'



cd "${REPO_DIR}"
exec torchrun \
  --standalone \
  --nproc_per_node "${NPROC}" \
  --master_port "${MASTER_PORT}" \
  projects/minimax_h3/tools/convert_to_dcp.py \
  --src "${SRC}" \
  --out "${OUT}" \
  --minimax-h3-dit
