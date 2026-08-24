# Debug Session: r2va-startup-stall
- **Status**: [OPEN]
- **Issue**: A 32-NPU R2VA TF run logs `Distributed initialized` on rank 0, then makes no visible training progress for over two minutes.
- **Debug Server**: Pending startup
- **Log File**: .dbg/trae-debug-log-r2va-startup-stall.ndjson

## Reproduction Steps
1. Launch the two-node, 16-NPU-per-node `run_h3_r2va_tf_32npu.sh` command.
2. Follow rank 0's training log after `Distributed initialized`.

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | One or more ranks fail to reach the post-distributed barrier. | High | Low | Rejected |
| B | The FSDP root owns both FP32 frozen base weights and BF16 LoRA weights. | High | Low | Confirmed |
| C | Manifest or DataLoader initialization blocks before the first step. | Medium | Medium | Rejected |
| D | Residual processes or NPU resource contention stall a worker. | Medium | Low | Rejected |
| E | The two nodes have inconsistent source or shared-checkpoint state. | Low | Low | Rejected |

## Log Evidence
- All 32 ranks logged `Training: iters 0 -> 200000` at 11:04:22.
- The first forward failed in `torch.distributed.fsdp._fsdp_param_group._init_mp_dtypes` with `{torch.float32, torch.bfloat16}`.
- The launch reached the new IPv6 rendezvous on both nodes.
- The placement log cast exactly 12 trainable tensors to BF16. MiniMax-H3 has 12 FP32 boundary base parameters, and PEFT contributes one LoRA A/B pair to each of the six owning modules.
- The targeted network collector is unavailable on the NPU nodes; the deterministic rank-consistent traceback and placement counts provide the confirming runtime evidence.
- The first post-fix attempt stopped before placement because the launcher overrides `plugins.0.path`; adding the FP32 plugin had moved the DCP plugin to index 1, so all ranks received the incomplete `.dcp` path.
- The corrected post-fix launch passed model placement and its first forward, then HCCL rejected the float64 loss-denominator all-reduce.
- The next launch completed eight optimizer steps and failed only when saving the first checkpoint: torch_npu cannot CPU-offload a state dict containing the root and nested-FSDP DTensors.

## Verification Conclusion
- Added `MiniMaxH3FP32ModulePlacement` to the TF trial. It pre-shards the six FP32 boundary LoRA wrappers with an FP32 policy, leaving the BF16 trunk adapters to the normal placement path.
- Updated the plugin's FP32-owner resolution to handle PEFT's `.base_layer` parameter namespace.
- Restored `ShardedDCPWeights` as plugin 0, so the existing launcher again injects `raven_fsdp16.dcp.complete`.
- Cast only the two scalar loss denominators to float32 before their HCCL all-reduce; local loss accumulation remains float64.
- NPU checkpoint handlers now keep native FSDP shards for DCP and the trainable-model handler requests only non-frozen parameters.
- Awaiting a two-node post-fix launch.

## 2026-08-24 14:22 HCCL Preflight Failure

### Observations
- Node 0 log starts with the current master IPv6 and `HCCL_IF_IP=2605:340:cd51:4900:9298:5eb5:8b28:443a`.
- The same node 0 log contains an immediate `EADDRINUSE` on port `10183`, then later HCCL failures from another set of ranks/PIDs.
- Node 1 connects to `[2605:340:cd51:4900:9298:5eb5:8b28:443a]:10183`, but its log stops during HCCL preflight without `HCCL collectives OK`.
- The failure is in `scripts/ascend/check_hccl.py` at `dist.all_gather_into_tensor`, before model construction.

### Current Hypotheses
| ID | Hypothesis | Evidence |
|----|------------|----------|
| F | A stale node-0 TCPStore/torchrun process remained on `10183`, and a new launch reused the same rendezvous endpoint. | Confirmed by `EADDRINUSE` and mixed PIDs in the same node0 log. |
| G | Reusing `MASTER_PORT` as `TRAIN_PORT` makes quick restarts fragile because preflight and training both bind the same port. | README commands currently set both to `10183`. |
| H | HCCL network binding is still wrong or the two selected hosts cannot establish device-level HCCL traffic. | Possible if a clean launch on fresh ports still fails at `HcclCommInitRootInfo`. |

### Next Action
- Use fresh, separate ports for preflight and training.
- Kill stale `torchrun`/`check_hccl.py`/`common.launch` processes on both physical nodes before relaunching.
- Remove old fixed log files before the new launch to avoid interleaved output from stale file descriptors.

### Applied Changes
- `scripts/ascend/run_h3_r2va_tf_128npu.sh` now accepts `RDZV_ID` and passes separate run IDs to the HCCL preflight and training `torchrun` calls.
- `README_ASCEND_R2VA_TRAINING.md` now uses `MASTER_PORT=10231`, `TRAIN_PORT=10232`, and `RDZV_ID=r2va_tf_32npu_20260824_1422`.
- The README now includes a required stale-process/log cleanup check before relaunch.

## 2026-08-24 14:50 Checkpoint Export API Failure

### Evidence
- Node 0 reached step 8 and completed DCP save:
  `Checkpoint step=8 complete`.
- The subsequent PEFT export failed in `common/plugin/export.py`:
  `TypeError: load() got an unexpected keyword argument 'no_dist'`.
- Therefore the checkpoint write path is working; the failure is in the
  post-save export hook and comes from a PyTorch DCP API mismatch.

### Applied Changes
- `common/plugin/export.py` now routes non-collective DCP load/save through a
  compatibility helper:
  - new torch builds: `dcp.load/save(..., no_dist=True)`
  - older builds: `dcp.load_state_dict/save_state_dict(..., no_dist=True)`
- The helper refuses to silently fall back to collective DCP when distributed is
  already initialized, avoiding a rank0-only export deadlock.
- `save_extra_steps` is changed from `[8]` to `[2]` for a faster smoke
  checkpoint/export test.
- `scripts/ascend/check_r2va_tf.py` now allows positive `save_extra_steps`
  without requiring them to be multiples of the SP size; normal
  `save_interval` still must be divisible by SP size.

### Verification
- `python -m py_compile common/plugin/export.py scripts/ascend/check_r2va_tf.py`
  passed.
- `python -m unittest tests.test_minimax_h3_r2va_data.R2VALatentDatasetTest`
  passed.
- `python scripts/ascend/check_r2va_tf.py --config projects/minimax_h3/trials/tf/causal_minimax_h3_tf/minimax_h3_r2va_tf_lora_128npu.yaml --base-dcp /mnt/bn/video-driven-avatar-vfm-nsfv41-hl/users/duanzixuan/model/MiniMax-H3/Ref2VA/transformer/raven_fsdp16.dcp.complete --files-only`
  passed and reported `save_extra_steps=[2]`.
