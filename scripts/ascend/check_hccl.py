#!/usr/bin/env python3
"""Check world collectives and the Ulysses HCCL groups before model loading."""

from __future__ import annotations

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--timeout-minutes", type=int, default=10)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size % args.group_size:
        raise RuntimeError("world size must be divisible by group size")

    torch.npu.set_device(local_rank)
    dist.init_process_group(
        backend="hccl",
        timeout=timedelta(minutes=args.timeout_minutes),
    )
    try:
        source = torch.tensor([rank], device=f"npu:{local_rank}", dtype=torch.int32)
        gathered = torch.empty(world_size, device=source.device, dtype=source.dtype)
        dist.all_gather_into_tensor(gathered, source)
        expected = torch.arange(world_size, device=source.device, dtype=source.dtype)
        if not torch.equal(gathered, expected):
            raise RuntimeError(f"world all_gather mismatch on rank {rank}")

        local_group = None
        group_start = 0
        for start in range(0, world_size, args.group_size):
            ranks = list(range(start, start + args.group_size))
            group = dist.new_group(ranks=ranks, backend="hccl")
            if rank in ranks:
                local_group = group
                group_start = start
        if local_group is None:
            raise RuntimeError(f"rank {rank} has no Ulysses group")

        local_group_rank = rank - group_start
        payload = (
            torch.arange(args.group_size, device=source.device, dtype=torch.int32)
            + rank * 100
        )
        exchanged = torch.empty_like(payload)
        dist.all_to_all_single(exchanged, payload, group=local_group)
        expected_exchange = (
            torch.arange(
                group_start,
                group_start + args.group_size,
                device=source.device,
                dtype=torch.int32,
            )
            * 100
            + local_group_rank
        )
        if not torch.equal(exchanged, expected_exchange):
            raise RuntimeError(f"group all_to_all mismatch on rank {rank}")
        dist.barrier()
        if rank == 0:
            print(
                f"HCCL collectives OK: world_size={world_size}, "
                f"ulysses_group_size={args.group_size}"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
