# RAVEN MiniMax-H3 Ref2VA TF Training on Ascend

This repository trains the causal Ref2VA teacher-forcing LoRA model on Ascend
NPUs. It is separate from the `H3/MiniMax-H3` diffusers inference repository.

## What This Training Adds

The MiniMax-H3 inference environment provides the Ascend-compatible base
runtime and H3 inference packages. This training repository additionally needs:

- `peft==0.17.1` for LoRA injection;
- `accelerate`, `einops`, `safetensors`, `tabulate`, and `PyYAML`;
- the same `numpy==1.26.4`, `transformers==4.57.6`, `diffusers==0.39.0`, and
  `huggingface_hub==0.36.2` versions used by the H3 Ascend setup.

Do not install CUDA `torch` or `torch-npu` wheels here. The server's CANN
matched packages must remain in place.

## Environment Setup

Run once on both 16-NPU nodes:

```bash
cd /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/RAVEN-main
bash scripts/ascend/setup_r2va_tf_env.sh
```

The script sources the Ascend environment, verifies `torch_npu`, installs the
training-only dependencies from `requirements-ascend-training.txt`, pins NumPy
to 1.26.4, and verifies imports. Set `PIP_INDEX_URL` before the command when
an internal PyPI mirror is required.

The following warnings are non-fatal when imports succeed:

- `RequestsDependencyWarning` for `urllib3` / `charset_normalizer`;
- Ascend toolkit owner mismatch warnings.

## Base DCP

The initial Ref2VA transformer is loaded as a PyTorch Distributed Checkpoint
(DCP). A valid DCP contains data files and `.metadata`; `.metadata` is the
shard index and completion marker.

The launch scripts automatically handle the first conversion:

1. node 0 converts the released Ref2VA safetensors with 16 CPU processes;
2. node 1 waits for `.metadata` on the shared `/mnt/bn` filesystem;
3. both nodes run the HCCL preflight and then train.

An existing incomplete `raven_fsdp16.dcp` directory is never overwritten. The
automatic conversion writes `raven_fsdp16.dcp.complete` instead. On success,
the node-0 log contains `wrote ... GiB across ... files` and the new directory
contains `.metadata`.

## 32-NPU Launch

The profile uses two 16-NPU nodes:

- sequence parallel size: 8;
- FSDP shard size: 16;
- total world size: 32;
- LoRA rank/alpha: 128/128;
- BF16 LoRA storage and BF16 forward;
- AdamW: `lr=1e-5`, `betas=(0.9, 0.99)`, `weight_decay=0`, `fused=true`.
- dynamic packed batch budget: `max_packed_rows=200000`,
  `max_samples_per_batch=16`.

The data loader excludes `latent_t=12` and `latent_t=17`, starts sampling at
`latent_t=22`, and caps `latent_t=102` at 30% probability.

## Arnold Multi-Node Launch

When running in an Arnold Trial that exposes worker topology, the launcher
automatically reads these platform-provided rendezvous settings:

- `ARNOLD_WORKER_0_HOST`: worker-0 address or hostname;
- `ARNOLD_WORKER_0_PORT`: comma-separated port list; the first port is used for
  HCCL preflight and the second port for training. If it has one value, that
  port is reused after the HCCL preflight has exited;
- `ARNOLD_WORKER_NUM`, `ARNOLD_ID`, and `ARNOLD_WORKER_GPU`: world topology.

Some interactive Trial WebShells do not expose the `ARNOLD_WORKER_*` topology
variables. In that case, set `NODE_RANK` and a node-0 hostname manually. The
launcher handles IPv6 literals by converting them to `[IPv6]:port`, but a
hostname is preferable on an IPv6-only Trial.

Use this same command on each Trial worker. `ARNOLD_ID` distinguishes node 0
from node 1:

```bash
cd /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/RAVEN-main
mkdir -p logs

nohup env \
  DCP_AUTO_PREPARE=1 \
  DCP_BUILD_NPROC=16 \
  DCP_WAIT_SECONDS=7200 \
  OUTPUT_DIR=/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/runs \
  EXP_NAME=r2va_tf_lora_bf16_32npu_200k \
  TRAINING_STEPS=200000 \
  SAVE_INTERVAL=200 \
  scripts/ascend/run_h3_r2va_tf_32npu.sh \
  > "logs/r2va_tf_32npu_node${ARNOLD_ID}.log" 2>&1 &
```

Before launching, verify the rendezvous values on both nodes:

```bash
cd /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/RAVEN-main

printf 'worker0_host=%s ports=%s workers=%s node_rank=%s gpus_per_node=%s\n' \
  "$ARNOLD_WORKER_0_HOST" "$ARNOLD_WORKER_0_PORT" "$ARNOLD_WORKER_NUM" \
  "$ARNOLD_ID" "$ARNOLD_WORKER_GPU"
getent ahostsv4 "$ARNOLD_WORKER_0_HOST"
```

The output must show the same reachable `worker0_host` on both nodes and
`workers=2`, `gpus_per_node=16`. The run saves at step 2 for the initial smoke
checkpoint/export test, then at steps 200, 400, and every subsequent 200 steps.
The normal `save_interval` stays divisible by sequence-parallel size 8.

## Manual IPv6 Trial Launch

For an IPv6-only WebShell without `ARNOLD_WORKER_*`, use node 0's hostname as
the rendezvous host. First, run this command on node 1 and confirm it resolves
the node-0 hostname:

```bash
getent ahostsv6 g340-cd51-4900-afeb-f04c-fee9-151a
```

Then launch node 0 and node 1 with their respective `NODE_RANK` values and the
same `MASTER_ADDR` hostname or bracketed IPv6 literal. The HCCL preflight runs
with distributed detail logs before model construction.

For the current node-0 IPv6 address
`2605:340:cd51:4900:9298:5eb5:8b28:443a`, use these two commands.
Use a fresh port pair for each retry. The commands below use `10231` for the
HCCL preflight and `10232` for the actual training rendezvous.

Before relaunching, check both nodes for stale processes and stop only the old
R2VA run PIDs:

```bash
ps -u "$USER" -o pid,ppid,stat,etime,cmd | grep -E 'torchrun|check_hccl.py|run_h3_r2va_tf_32npu.sh|common.launch' | grep -v grep
kill <old_pid_1> <old_pid_2> ...
rm -f logs/r2va_tf_32npu_node*.log
```

Node 0:

```bash
cd /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/RAVEN-main
mkdir -p logs

nohup env \
  NNODES=2 \
  NODE_RANK=0 \
  NPROC_PER_NODE=16 \
  MAX_PACKED_ROWS=200000 \
  MAX_SAMPLES_PER_BATCH=16 \
  MASTER_ADDR=[2605:340:cd51:4900:9298:5eb5:8b28:443a] \
  MASTER_PORT=10231 \
  TRAIN_PORT=10232 \
  RDZV_ID=r2va_tf_32npu_20260824_1422 \
  HCCL_IF_IP=2605:340:cd51:4900:9298:5eb5:8b28:443a \
  HCCL_SOCKET_IFNAME=eth0 \
  GLOO_SOCKET_IFNAME=eth0 \
  DCP_AUTO_PREPARE=1 \
  DCP_BUILD_NPROC=16 \
  DCP_WAIT_SECONDS=7200 \
  OUTPUT_DIR=/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/runs \
  EXP_NAME=r2va_tf_lora_bf16_32npu_200k \
  TRAINING_STEPS=200000 \
  SAVE_INTERVAL=200 \
  RDZV_DEBUG=1 \
  scripts/ascend/run_h3_r2va_tf_32npu.sh \
  > logs/r2va_tf_32npu_node0.log 2>&1 &
```

Node 1:

```bash
cd /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/RAVEN-main
mkdir -p logs

nohup env \
  NNODES=2 \
  NODE_RANK=1 \
  NPROC_PER_NODE=16 \
  MAX_PACKED_ROWS=200000 \
  MAX_SAMPLES_PER_BATCH=16 \
  MASTER_ADDR=[2605:340:cd51:4900:9298:5eb5:8b28:443a] \
  MASTER_PORT=10231 \
  TRAIN_PORT=10232 \
  RDZV_ID=r2va_tf_32npu_20260824_1422 \
  HCCL_IF_IP=2605:340:cd51:4900:2642:efed:84d0:5201 \
  HCCL_SOCKET_IFNAME=eth0 \
  GLOO_SOCKET_IFNAME=eth0 \
  DCP_AUTO_PREPARE=1 \
  DCP_BUILD_NPROC=16 \
  DCP_WAIT_SECONDS=7200 \
  OUTPUT_DIR=/mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/H3/RAVEN/runs \
  EXP_NAME=r2va_tf_lora_bf16_32npu_200k \
  TRAINING_STEPS=200000 \
  SAVE_INTERVAL=200 \
  RDZV_DEBUG=1 \
  scripts/ascend/run_h3_r2va_tf_32npu.sh \
  > logs/r2va_tf_32npu_node1.log 2>&1 &
```

## Monitoring

```bash
tail -f logs/r2va_tf_32npu_node0.log
tail -f logs/r2va_tf_32npu_node1.log
```

Useful expected messages:

```text
R2VA TF training dependencies OK
config_ok=...
HCCL collectives OK: world_size=32, ulysses_group_size=8
Training: iters 0 -> 200000 ...
STEP step=1/200000 loss_rank0=... step_time=... avg_step_time=... next_save=8 eta_to_save=...
```

`STEP` is emitted on global rank 0 for every optimizer step. `loss_rank0` is
the current rank-0 packed-batch loss; the existing 40-step metric table remains
the synchronized multi-rank metric summary. Step timing covers forward,
backward, and optimizer work. It intentionally does not add a new all-rank
loss-reduction collective every step.

If the preflight reports `peft: No module named 'peft'`, rerun
`bash scripts/ascend/setup_r2va_tf_env.sh` on both nodes and then restart the
two launch commands.
