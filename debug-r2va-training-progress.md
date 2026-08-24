# Debug Session: r2va-training-progress
- **Status**: [OPEN]
- **Issue**: Determine the current two-node R2VA TF training state and add per-step
  progress reporting for loss, elapsed step time, and ETA to the next checkpoint.
- **Debug Server**: http://172.18.1.233:7777/event
- **Log File**: `.dbg/trae-debug-log-r2va-training-progress.ndjson`

## Reproduction Steps
1. Run the R2VA TF Ascend environment setup on both 16-NPU nodes.
2. Launch the 32-NPU training commands.
3. Inspect node 0 and node 1 logs.

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | A node still lacks a training dependency. | Medium | Low | Pending |
| B | Node 1 is waiting in DCP or distributed initialization. | Medium | Low | Pending |
| C | Training is running but the engine's logging cadence is not every step. | High | Low | Pending |
| D | HCCL, model loading, or data loading blocks before the first optimizer step. | Medium | Medium | Pending |
| E | The launch process has exited and the log is stale. | Medium | Low | Pending |

## Log Evidence
- `logs/r2va_tf_32npu_node0.log`: `runtime_ok=... devices:16` at
  2026-08-24 00:04:41, then no further output.
- `logs/r2va_tf_32npu_node1.log`: `runtime_ok=... devices:16` at
  2026-08-24 00:04:47, then no further output.
- Both logs were unchanged during a subsequent 15-second observation window.
- The configured `engine.log_interval` is 40, so the original engine would not
  print a metric table for every optimizer step.

## Verification Conclusion
- A: rejected for the current launch; both nodes passed the import/runtime
  preflight that previously failed on `peft`.
- C: confirmed by configuration inspection; normal metric output is every 40
  steps, not every step.
- B, D, and E: inconclusive. The launch reaches the hand-off to the HCCL
  preflight, but no post-handoff evidence is available yet.
- Both bracketed and bare IPv6 endpoints fail because the active `pt_elastic`
  TCPStore listens only on IPv4 in this image; direct node-0 IPv6 TCP
  connections are refused.

## Fix Applied
- The launcher now obtains worker topology and a worker-0 IPv4 rendezvous
  endpoint from Arnold (`ARNOLD_WORKER_*` / `ARNOLD_ID`), invokes `torchrun`
  with explicit `--rdzv_endpoint`, and rejects IPv6 endpoints before launch.
- When Arnold supplies two ports, the first is used for HCCL preflight and the
  second for training. A single supplied port is reused only after preflight
  exits.
- The training engine now writes a global-rank-0 `STEP` line every optimizer
  step with rank-0 loss, step duration, EMA duration, next checkpoint, and ETA.
- Pending user restart and post-fix HCCL/first-step evidence.

## Follow-up Evidence
- On node 0, a direct IPv6 connection to its own `2605:...:151a:29500` is refused.
- On node 1, a direct IPv6 connection to node 0's second `fdbd:...:0:1:29500` address is also refused.
- The `pt_elastic` listener observed on node 0 is IPv4 (`0.0.0.0:*`), while `hostname -I` shows only IPv6 addresses.
- Current conclusion: the static TCPStore rendezvous cannot serve the cluster IPv6 endpoint.
- Arnold endpoint dry-run passes: node 1 generates static rendezvous commands
  for `worker0-ipv4:first-port` (HCCL) and `worker0-ipv4:second-port` (train).
- Latest restart exited before `torchrun` on both nodes. Each log contains
  `Set MASTER_ADDR or launch inside Arnold with ARNOLD_WORKER_0_HOST.`;
  the interactive WebShell does not currently expose the required Arnold
  worker topology variables.
- Both Trial workers have only IPv6 global and bridge addresses. `ip -4 addr`
  contains only loopback and there is no IPv4 route. The node-0 hostname is
  `g340-cd51-4900-afeb-f04c-fee9-151a`.

## Follow-up Fix
- The launcher again accepts IPv6 and hostname endpoints, formatting literal
  IPv6 values as `[IPv6]:port`.
- A manual `NODE_RANK` / node-0 hostname fallback is documented for WebShells
  without Arnold topology variables.
- `TORCH_CPP_LOG_LEVEL=INFO` and `TORCH_DISTRIBUTED_DEBUG=DETAIL` apply only
  to HCCL preflight, so the next attempt reports TCPStore bind behavior before
  any model load.
