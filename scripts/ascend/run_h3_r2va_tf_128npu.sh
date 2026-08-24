#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_DIR}/projects/minimax_h3/trials/tf/causal_minimax_h3_tf/minimax_h3_r2va_tf_lora_128npu.yaml}"
MANIFEST="${MANIFEST:-/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/data/down/latent-data-new/r2va_tf_manifest.jsonl}"
BASE_DCP="${BASE_DCP:-/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/model/MiniMax-H3/Ref2VA/transformer/raven_fsdp16.dcp}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/runs}"
ASCEND_ENV="${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

# Arnold can provide a worker-0 endpoint for multi-machine torchrun. Its port
# variable can be a comma-separated list; the first port is the default
# rendezvous port, matching Arnold's standard multi-node launcher example.
ARNOLD_RDZV_PORT=""
ARNOLD_TRAIN_PORT=""
if [[ -n "${ARNOLD_WORKER_0_PORT:-}" ]]; then
  IFS=, read -r ARNOLD_RDZV_PORT ARNOLD_TRAIN_PORT _ <<<"${ARNOLD_WORKER_0_PORT}"
fi
NNODES="${NNODES:-${ARNOLD_WORKER_NUM:-8}}"
NODE_RANK="${NODE_RANK:-${ARNOLD_ID:-}}"
MASTER_ADDR="${MASTER_ADDR:-${ARNOLD_WORKER_0_HOST:-}}"
MASTER_PORT="${MASTER_PORT:-${ARNOLD_RDZV_PORT:-29500}}"
TRAIN_PORT="${TRAIN_PORT:-${ARNOLD_TRAIN_PORT:-${MASTER_PORT}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${ARNOLD_WORKER_GPU:-16}}"
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
EXP_NAME="${EXP_NAME:-minimax_h3_r2va_tf_lora_${WORLD_SIZE}npu}"
RDZV_ID="${RDZV_ID:-${EXP_NAME}_${MASTER_PORT}_${TRAIN_PORT}}"
TRAINING_STEPS="${TRAINING_STEPS:-10000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-200}"
MAX_PACKED_ROWS="${MAX_PACKED_ROWS:-200000}"
MAX_SAMPLES_PER_BATCH="${MAX_SAMPLES_PER_BATCH:-16}"
DCP_AUTO_PREPARE="${DCP_AUTO_PREPARE:-1}"
DCP_WAIT_SECONDS="${DCP_WAIT_SECONDS:-7200}"
DCP_BUILD_NPROC="${DCP_BUILD_NPROC:-16}"

if [[ -z "${NODE_RANK}" ]]; then
  echo "Set NODE_RANK or launch inside Arnold with ARNOLD_ID." >&2
  exit 2
fi
if [[ -z "${MASTER_ADDR}" ]]; then
  echo "Set MASTER_ADDR or launch inside Arnold with ARNOLD_WORKER_0_HOST." >&2
  exit 2
fi

if [[ -f "${ASCEND_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${ASCEND_ENV}"
fi
if (( NNODES <= 0 || NPROC_PER_NODE != 16 )); then
  echo "This profile requires positive NNODES and NPROC_PER_NODE=16." >&2
  exit 2
fi
if (( WORLD_SIZE % 16 || WORLD_SIZE % 8 )); then
  echo "WORLD_SIZE=${WORLD_SIZE} must be divisible by FSDP shard size 16 and SP size 8." >&2
  exit 2
fi
if (( NODE_RANK < 0 || NODE_RANK >= NNODES )); then
  echo "NODE_RANK must be in [0, ${NNODES})." >&2
  exit 2
fi
if (( TRAINING_STEPS % 8 || SAVE_INTERVAL % 8 )); then
  echo "TRAINING_STEPS and SAVE_INTERVAL must be divisible by SP size 8." >&2
  exit 2
fi

# Keep IPv6 literals in the endpoint format torchrun expects. A DNS hostname
# is preferred when the platform is IPv6-only, because it avoids ambiguity
# between the address colon separators and the endpoint's port separator.
format_rdzv_endpoint() {
  local host="$1"
  local port="$2"
  if [[ "${host}" == \[*\] ]]; then
    printf '%s:%s' "${host}" "${port}"
  elif [[ "${host}" == *:* ]]; then
    printf '[%s]:%s' "${host}" "${port}"
  else
    printf '%s:%s' "${host}" "${port}"
  fi
}

RDZV_ENDPOINT="$(format_rdzv_endpoint "${MASTER_ADDR}" "${MASTER_PORT}")"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export USE_TF="${USE_TF:-0}"
export TRANSFORMERS_NO_TF="${TRANSFORMERS_NO_TF:-1}"
export MINIMAX_H3_TORCH_SDPA_BACKEND="${MINIMAX_H3_TORCH_SDPA_BACKEND:-auto}"
export PYTHONUNBUFFERED=1

HOSTNAME_FOR_LOG="$(hostname -f 2>/dev/null || hostname)"
echo "network_env: hostname=${HOSTNAME_FOR_LOG} node_rank=${NODE_RANK} master_addr=${MASTER_ADDR} rdzv_endpoint=${RDZV_ENDPOINT} hccl_if_ip=${HCCL_IF_IP:-unset} hccl_socket_ifname=${HCCL_SOCKET_IFNAME:-unset}"
if [[ -n "${HCCL_IF_IP:-}" && -n "${HCCL_SOCKET_IFNAME:-}" ]] && command -v ip >/dev/null 2>&1; then
  if ! ip addr show dev "${HCCL_SOCKET_IFNAME}" 2>/dev/null | grep -Fq "${HCCL_IF_IP}"; then
    echo "WARNING: HCCL_IF_IP=${HCCL_IF_IP} is not assigned to ${HCCL_SOCKET_IFNAME}; HCCL communicator initialization may fail." >&2
    ip -o addr show dev "${HCCL_SOCKET_IFNAME}" >&2 || true
  fi
fi

cd "${REPO_DIR}"

# DCP's .metadata is both the shard index and its completion marker. Do not
# overwrite an interrupted conversion: redirect it to a fresh sibling path.
if [[ ! -f "${BASE_DCP}/.metadata" && -e "${BASE_DCP}" ]]; then
  BASE_DCP="${BASE_DCP}.complete"
fi

if [[ ! -f "${BASE_DCP}/.metadata" ]]; then
  if [[ "${DCP_AUTO_PREPARE}" != "1" ]]; then
    echo "Base DCP is incomplete: ${BASE_DCP} (.metadata is missing)." >&2
    exit 2
  fi
  if (( NODE_RANK == 0 )); then
    if [[ -e "${BASE_DCP}" ]]; then
      echo "Refusing to overwrite incomplete auto-DCP output: ${BASE_DCP}" >&2
      echo "Remove it only after inspection, or set BASE_DCP to a new path." >&2
      exit 2
    fi
    echo "Base DCP missing; building it on node 0: ${BASE_DCP}"
    OUT="${BASE_DCP}" NPROC="${DCP_BUILD_NPROC}" \
      bash scripts/ascend/prepare_ref2va_base_dcp.sh
  else
    echo "Waiting for node 0 to finish base DCP: ${BASE_DCP}"
    deadline=$((SECONDS + DCP_WAIT_SECONDS))
    while [[ ! -f "${BASE_DCP}/.metadata" ]]; do
      if (( SECONDS >= deadline )); then
        echo "Timed out waiting ${DCP_WAIT_SECONDS}s for ${BASE_DCP}/.metadata" >&2
        exit 2
      fi
      sleep 10
    done
  fi
fi

CHECK_ARGS=(
  --config "${CONFIG}"
  --manifest "${MANIFEST}"
  --base-dcp "${BASE_DCP}"
  --min-devices "${NPROC_PER_NODE}"
)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  CHECK_ARGS+=(--files-only)
fi
python scripts/ascend/check_r2va_tf.py "${CHECK_ARGS[@]}"

DIST_ARGS=(
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --nproc_per_node "${NPROC_PER_NODE}"
  --rdzv_backend static
  --rdzv_endpoint "${RDZV_ENDPOINT}"
  --rdzv_id "${RDZV_ID}_preflight"
)
if [[ "${SKIP_HCCL_CHECK:-0}" != "1" ]]; then
  HCCL_CMD=(
    torchrun "${DIST_ARGS[@]}"
    scripts/ascend/check_hccl.py --group-size 8
  )
  echo "HCCL preflight starting: node_rank=${NODE_RANK}, rdzv_endpoint=${RDZV_ENDPOINT}, world_size=${WORLD_SIZE}"
  # #region debug-point B-D:hccl-preflight-start
  if [[ -f ".dbg/r2va-training-progress.env" ]]; then
    source ".dbg/r2va-training-progress.env"
    curl -fsS --connect-timeout 1 --max-time 2 \
      -H "Content-Type: application/json" \
      -d "{\"sessionId\":\"${DEBUG_SESSION_ID}\",\"runId\":\"pre-fix\",\"hypothesisId\":\"B\",\"location\":\"run_h3_r2va_tf_128npu.sh:hccl-start\",\"msg\":\"[DEBUG] HCCL preflight starting\",\"data\":{\"node_rank\":${NODE_RANK},\"rdzv_endpoint\":\"${RDZV_ENDPOINT}\"}}" \
      "${DEBUG_SERVER_URL}" >/dev/null 2>&1 || true
  fi
  # #endregion
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'HCCL preflight:'
    printf ' %q' "${HCCL_CMD[@]}"
    printf '\n'
  else
    # Rendezvous diagnostics cover only the lightweight HCCL preflight, not
    # the long-running training invocation.
    if [[ "${RDZV_DEBUG:-1}" == "1" ]]; then
      TORCH_CPP_LOG_LEVEL=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL "${HCCL_CMD[@]}"
    else
      "${HCCL_CMD[@]}"
    fi
  fi
  echo "HCCL preflight complete: node_rank=${NODE_RANK}"
  # #region debug-point B-D:hccl-preflight-complete
  if [[ -f ".dbg/r2va-training-progress.env" ]]; then
    source ".dbg/r2va-training-progress.env"
    curl -fsS --connect-timeout 1 --max-time 2 \
      -H "Content-Type: application/json" \
      -d "{\"sessionId\":\"${DEBUG_SESSION_ID}\",\"runId\":\"pre-fix\",\"hypothesisId\":\"D\",\"location\":\"run_h3_r2va_tf_128npu.sh:hccl-complete\",\"msg\":\"[DEBUG] HCCL preflight complete\",\"data\":{\"node_rank\":${NODE_RANK}}}" \
      "${DEBUG_SERVER_URL}" >/dev/null 2>&1 || true
  fi
  # #endregion
fi

TRAIN_RDZV_ENDPOINT="$(format_rdzv_endpoint "${MASTER_ADDR}" "${TRAIN_PORT}")"
CMD=(
  torchrun
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --nproc_per_node "${NPROC_PER_NODE}"
  --rdzv_backend static
  --rdzv_endpoint "${TRAIN_RDZV_ENDPOINT}"
  --rdzv_id "${RDZV_ID}_train"
  -m common.launch
  --config "${CONFIG}"
  data.args.manifest_path "${MANIFEST}"
  data.args.max_packed_rows "${MAX_PACKED_ROWS}"
  data.args.max_samples_per_batch "${MAX_SAMPLES_PER_BATCH}"
  models.backbone.placement.plugins.0.path "${BASE_DCP}"
  persistence.output_dir "${OUTPUT_DIR}"
  persistence.exp_name "${EXP_NAME}"
  engine.training_steps "${TRAINING_STEPS}"
  engine.save_interval "${SAVE_INTERVAL}"
  engine.save_start_step "${SAVE_INTERVAL}"
)
CMD+=("$@")

printf 'Launching:'
printf ' %q' "${CMD[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi
exec "${CMD[@]}"
