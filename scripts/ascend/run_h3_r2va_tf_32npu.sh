#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NNODES="${NNODES:-${ARNOLD_WORKER_NUM:-2}}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${ARNOLD_WORKER_GPU:-16}}"
export EXP_NAME="${EXP_NAME:-minimax_h3_r2va_tf_lora_32npu}"

exec "${SCRIPT_DIR}/run_h3_r2va_tf_128npu.sh" "$@"
