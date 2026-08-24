#!/usr/bin/env python3
"""Validate Ref2VA caches and write the compact manifest consumed by TF training."""

from __future__ import annotations

import argparse
import json
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "minimax_h3_r2va_tf_manifest"
VERSION = 1
REQUIRED_KEYS = {
    "target_video_latent",
    "target_audio_latent",
    "prompt_embeds",
    "text_token_tags",
}


def _tensor_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """Read safetensors metadata without importing torch or safetensors."""
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("truncated safetensors header length")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length <= 0 or header_length > 128 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length {header_length}")
        raw_header = handle.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError("truncated safetensors JSON header")
    header = json.loads(raw_header)
    return {
        key: tuple(int(value) for value in item["shape"])
        for key, item in header.items()
        if key != "__metadata__"
    }


def _without_batch(shape: tuple[int, ...], rank: int, label: str) -> tuple[int, ...]:
    if len(shape) != rank + 1 or shape[0] != 1:
        raise ValueError(f"{label} must be [1,...] rank {rank + 1}, got {shape}")
    return shape[1:]


def inspect_sample(dataset: str, sample_dir: Path) -> dict[str, Any]:
    meta_path = sample_dir / "meta.json"
    tensor_path = sample_dir / "tensors.safetensors"
    if not meta_path.is_file() or not tensor_path.is_file():
        raise ValueError("successful sample is missing meta.json or tensors.safetensors")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shapes = _tensor_shapes(tensor_path)
    keys = set(shapes)
    missing = sorted(REQUIRED_KEYS - keys)
    if missing:
        raise ValueError(f"missing tensors {missing}")
    ref_keys = sorted(
        (key for key in keys if key.startswith("ref_condition_latent_")),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    if not ref_keys:
        raise ValueError("no ref_condition_latent_* tensor")
    video_shape = _without_batch(
        shapes["target_video_latent"], 4, "target_video_latent"
    )
    audio_shape = shapes["target_audio_latent"]
    prompt_shape = _without_batch(shapes["prompt_embeds"], 2, "prompt_embeds")
    tag_shape = shapes["text_token_tags"]
    ref_shapes = [
        _without_batch(shapes[key], 4, key) for key in ref_keys
    ]

    channels, latent_t, latent_h, latent_w = video_shape
    if channels != 24 or latent_t < 2 or (latent_t - 2) % 5:
        raise ValueError(f"invalid target video shape {video_shape}")
    if latent_h % 2 or latent_w % 2:
        raise ValueError(f"target latent H/W must be divisible by 2: {video_shape}")
    if len(audio_shape) != 3 or audio_shape[:2] != (2, 32):
        raise ValueError(f"invalid target audio shape {audio_shape}")
    if len(prompt_shape) != 2 or prompt_shape[1] != 5120:
        raise ValueError(f"invalid prompt shape {prompt_shape}")
    if tag_shape != (prompt_shape[0],):
        raise ValueError(f"text_token_tags {tag_shape} != prompt length {prompt_shape[0]}")
    for key, shape in zip(ref_keys, ref_shapes, strict=True):
        if shape[0] != 24 or shape[1] <= 0 or shape[2] % 2 or shape[3] % 2:
            raise ValueError(f"invalid {key} shape {shape}")

    n = (latent_t - 2) // 5
    expected_frames = 17 * n + 5
    num_frames = int(meta["num_frames"])
    if num_frames != expected_frames:
        raise ValueError(
            f"meta num_frames={num_frames}, expected {expected_frames} from latent_t={latent_t}"
        )
    expected_audio_t = round(num_frames / float(meta["fps"]) * 40)
    if audio_shape[2] != expected_audio_t:
        raise ValueError(
            f"audio_t={audio_shape[2]}, expected {expected_audio_t} for {num_frames} frames"
        )
    return {
        "tensor_path": str(tensor_path.resolve()),
        "dataset": dataset,
        "uid": str(meta.get("uid", sample_dir.name)),
        "num_frames": num_frames,
        "video_shape": list(video_shape),
        "audio_shape": list(audio_shape),
        "prompt_shape": list(prompt_shape),
        "ref_keys": ref_keys,
        "ref_shapes": [list(shape) for shape in ref_shapes],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="Dataset name and cache root; pass once per dataset.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Report invalid successful samples and omit them instead of failing.",
    )
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    dataset_counts: Counter[str] = Counter()
    latent_t_counts: Counter[int] = Counter()
    frame_row_counts: Counter[int] = Counter()
    roots: dict[str, str] = {}
    for spec in args.dataset:
        if "=" not in spec:
            raise SystemExit(f"--dataset must be NAME=DIR, got {spec!r}")
        dataset, raw_root = spec.split("=", 1)
        root = Path(raw_root).expanduser().resolve()
        if not dataset or not root.is_dir():
            raise SystemExit(f"invalid dataset root: {spec!r}")
        roots[dataset] = str(root)
        for sample_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            if not (sample_dir / "_SUCCESS").is_file():
                continue
            try:
                record = inspect_sample(dataset, sample_dir)
            except Exception as exc:
                message = f"{sample_dir}: {type(exc).__name__}: {exc}"
                if not args.skip_invalid:
                    raise RuntimeError(message) from exc
                errors.append(message)
                continue
            records.append(record)
            dataset_counts[dataset] += 1
            latent_t_counts[record["video_shape"][1]] += 1
            shape = record["video_shape"]
            frame_row_counts[(shape[2] // 2) * (shape[3] // 2)] += 1

    if not records:
        raise SystemExit("no valid _SUCCESS samples found")
    records.sort(key=lambda item: (item["dataset"], item["uid"]))
    header = {
        "schema": SCHEMA,
        "version": VERSION,
        "num_records": len(records),
        "datasets": roots,
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "latent_t_counts": {
            str(key): value for key, value in sorted(latent_t_counts.items())
        },
        "frame_row_counts": {
            str(key): value for key, value in sorted(frame_row_counts.items())
        },
        "invalid_count": len(errors),
    }

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_manifest": header}, ensure_ascii=False) + "\n")
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, output)
    if errors:
        error_path = output.with_suffix(output.suffix + ".errors.txt")
        error_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
    print(json.dumps(header, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
