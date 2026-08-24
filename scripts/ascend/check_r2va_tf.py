#!/usr/bin/env python3
"""Fail-fast checks for Ref2VA causal TF training on Ascend."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]


def find_plugin(items, class_name):
    return next((item for item in items if item.get("class_name") == class_name), None)


def check_config(config_path: Path, manifest: Path | None, base_dcp: Path | None):
    sys.path.insert(0, str(REPO_DIR))
    from common.config import CfgNode

    config = CfgNode.from_file(config_path)
    if config.entry.class_name != "DiffusionFinetuning":
        raise RuntimeError("TF trial must use DiffusionFinetuning")
    if config.meta_model.class_name != "CausalMiniMaxH3TF":
        raise RuntimeError("TF trial must use CausalMiniMaxH3TF")
    if config.data.class_name != "CausalR2VALatentDataset":
        raise RuntimeError("TF trial must use CausalR2VALatentDataset")
    if list(config.distributed.up_size) != [8]:
        raise RuntimeError("R2VA TF trial must configure distributed.up_size=[8]")
    data_args = config.data.args
    if int(data_args.max_samples_per_batch) < 2:
        raise RuntimeError("max_samples_per_batch must be at least 2 to enable mixed-H/W packed batches")
    if int(data_args.sync_group_size) != 1:
        raise RuntimeError("sync_group_size must be 1 because SPDistForward broadcasts every rank-local batch")
    if int(data_args.max_packed_rows) <= 0:
        raise RuntimeError("max_packed_rows must be positive")
    longest_limit = float(data_args.get("max_longest_probability", 0.30))
    if not 0.0 < longest_limit <= 0.30:
        raise RuntimeError(
            "max_longest_probability must be in (0, 0.30] for the R2VA TF trial"
        )
    if int(data_args.get("min_sampled_latent_t", 0)) != 22:
        raise RuntimeError(
            "R2VA TF must exclude short clips with min_sampled_latent_t=22"
        )

    backbone = config.models.backbone
    if not bool(backbone.get("meta_init", False)):
        raise RuntimeError("backbone.meta_init must be true")
    if "weight" in backbone:
        raise RuntimeError("load the base DCP after FSDP; remove backbone.weight")
    fsdp = backbone.placement.fsdp
    if int(fsdp.shard_size) != 16 or bool(fsdp.get("cpu_offload", False)):
        raise RuntimeError("Ascend TF requires shard_size=16 and cpu_offload=false")
    if backbone.placement.get("weight_dtype") != "bfloat16":
        raise RuntimeError("R2VA TF LoRA must store trainable weights in bfloat16")
    if fsdp.get("weight_dtype_scope") != "trainable":
        raise RuntimeError(
            "R2VA TF must limit bfloat16 weight storage to trainable LoRA weights"
        )
    adapter = backbone.adapter
    if int(adapter.r) != 128 or int(adapter.lora_alpha) != 128:
        raise RuntimeError("R2VA TF must configure LoRA r=128 and lora_alpha=128")
    if bool(adapter.get("autocast_adapter_dtype", True)):
        raise RuntimeError(
            "R2VA TF BF16 LoRA must set autocast_adapter_dtype=false"
        )
    optimizer = backbone.optimizer[0]
    optimizer_args = optimizer.args
    if (
        optimizer.class_name != "AdamW"
        or float(optimizer_args.lr) != 1.0e-5
        or list(optimizer_args.betas) != [0.9, 0.99]
        or not bool(optimizer_args.get("fused", False))
    ):
        raise RuntimeError(
            "R2VA TF requires AdamW(lr=1e-5, betas=(0.9, 0.99), fused=true)"
        )
    loader = find_plugin(backbone.placement.get("plugins", []), "ShardedDCPWeights")
    if loader is None:
        raise RuntimeError("backbone placement requires ShardedDCPWeights")
    dcp_path = (base_dcp or Path(loader.path)).expanduser().resolve()
    if not (dcp_path / ".metadata").is_file():
        raise FileNotFoundError(f"incomplete base DCP: {dcp_path}")

    manifest_path = (manifest or Path(config.data.args.manifest_path)).expanduser().resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline()).get("_manifest")
    if not isinstance(header, dict):
        raise RuntimeError(f"{manifest_path}: missing _manifest header")
    if (header.get("schema"), header.get("version")) != (
        "minimax_h3_r2va_tf_manifest",
        1,
    ):
        raise RuntimeError(f"{manifest_path}: unsupported manifest")
    if int(header.get("num_records", 0)) <= 0:
        raise RuntimeError(f"{manifest_path}: manifest has no records")

    handler = config.persistence.checkpoint.handlers.get("models.backbone", {})
    if handler.get("class_name") != "TrainableModelHandler":
        raise RuntimeError("models.backbone must use TrainableModelHandler")
    exporter = find_plugin(config.persistence.get("plugins", []), "ExportPlugin")
    if exporter is None or exporter.get("content") != "peft":
        raise RuntimeError("persistence must export PEFT weights")
    save_interval = int(config.engine.save_interval)
    if save_interval <= 0 or save_interval % int(config.engine.up_size.train):
        raise RuntimeError("save_interval must be divisible by train up_size")
    extra_save_steps = [int(step) for step in config.engine.get("save_extra_steps", [])]
    if any(step <= 0 for step in extra_save_steps):
        raise RuntimeError("save_extra_steps must contain positive optimizer steps")
    print(
        f"config_ok={config_path} records={header['num_records']} "
        f"base_dcp={dcp_path} save_interval={save_interval} "
        f"save_extra_steps={extra_save_steps}"
    )


def check_runtime(min_devices: int):
    required = ["accelerate", "einops", "peft", "safetensors", "tabulate", "yaml"]
    failures = []
    for name in required:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        raise RuntimeError("dependency import failures:\n  " + "\n  ".join(failures))

    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available() or torch.npu.device_count() < min_devices:
        raise RuntimeError(
            f"expected {min_devices} visible NPUs, got {torch.npu.device_count()}"
        )
    torch.npu.set_device(0)
    q = torch.randn(
        (1, 2, 8, 64), device="npu:0", dtype=torch.bfloat16, requires_grad=True
    )
    torch.nn.functional.scaled_dot_product_attention(q, q, q).float().sum().backward()
    torch.npu.synchronize()
    print(
        f"runtime_ok=torch:{torch.__version__},torch_npu:{torch_npu.__version__},"
        f"devices:{torch.npu.device_count()},bf16_sdpa_backward:true"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--base-dcp", type=Path)
    parser.add_argument("--min-devices", type=int, default=16)
    parser.add_argument("--files-only", action="store_true")
    args = parser.parse_args()
    check_config(args.config.resolve(), args.manifest, args.base_dcp)
    if not args.files_only:
        check_runtime(args.min_devices)


if __name__ == "__main__":
    main()
