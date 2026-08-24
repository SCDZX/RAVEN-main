"""Stateful length-bucketed causal dataset for cached MiniMax-H3 Ref2VA latents."""

from __future__ import annotations

import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import IterableDataset, get_worker_info

from common.data import WorkerResumeContext, WorkerStateEnvelope, WorkerStateLoadError
from common.seed import yield_seed
from projects.minimax_h3.data.causal_text_only import (
    _AUDIO_CHANNELS,
    _audio_chunk_ranges,
    _video_chunk_ranges,
)
from projects.minimax_h3.modeling.packing import (
    minimax_h3_packed_sequence_ref2va_blocks,
)
from utils.flex_attn import _prepare_flex_attention_mask


_MANIFEST_SCHEMA = "minimax_h3_r2va_tf_manifest"
_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class _Record:
    tensor_path: str
    dataset: str
    uid: str
    num_frames: int
    video_shape: tuple[int, int, int, int]
    audio_shape: tuple[int, int, int]
    prompt_shape: tuple[int, int]
    ref_keys: tuple[str, ...]
    ref_shapes: tuple[tuple[int, int, int, int], ...]

    @property
    def latent_t(self) -> int:
        return self.video_shape[1]

    @property
    def frame_rows(self) -> int:
        return (self.video_shape[2] // 2) * (self.video_shape[3] // 2)


def _shape_without_batch(shape: Sequence[int], *, rank: int, name: str) -> tuple[int, ...]:
    shape = tuple(int(value) for value in shape)
    if len(shape) != rank + 1 or shape[0] != 1:
        raise ValueError(f"{name} must have shape [1,...] with rank {rank + 1}, got {shape}")
    return shape[1:]


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[_Record]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"R2VA manifest not found: {path}. Run projects/minimax_h3/tools/"
            "build_r2va_manifest.py before launching training."
        )
    records: list[_Record] = []
    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline()
        if not first:
            raise ValueError(f"empty R2VA manifest: {path}")
        header = json.loads(first).get("_manifest")
        if not isinstance(header, dict):
            raise ValueError(f"{path}: first JSONL row must contain _manifest")
        if (header.get("schema"), header.get("version")) != (
            _MANIFEST_SCHEMA,
            _MANIFEST_VERSION,
        ):
            raise ValueError(f"{path}: unsupported manifest schema/version: {header}")
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            raw = json.loads(line)
            try:
                records.append(
                    _Record(
                        tensor_path=str(raw["tensor_path"]),
                        dataset=str(raw["dataset"]),
                        uid=str(raw["uid"]),
                        num_frames=int(raw["num_frames"]),
                        video_shape=tuple(int(v) for v in raw["video_shape"]),
                        audio_shape=tuple(int(v) for v in raw["audio_shape"]),
                        prompt_shape=tuple(int(v) for v in raw["prompt_shape"]),
                        ref_keys=tuple(str(v) for v in raw["ref_keys"]),
                        ref_shapes=tuple(
                            tuple(int(v) for v in shape) for shape in raw["ref_shapes"]
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid record") from exc
    if not records:
        raise ValueError(f"{path}: manifest contains no records")
    return header, records


class CausalR2VALatentDataset(IterableDataset):
    """Read cached Ref2VA tensors and pack batches with one exact latent_t."""

    _STATE_SCHEMA = "jarvis_minimax_h3_causal_r2va_latent_worker"
    _STATE_VERSION = 1

    def __init__(
        self,
        seed: int,
        resume_context: WorkerResumeContext,
        *,
        manifest_path: str,
        max_packed_rows: int,
        max_samples_per_batch: int = 1,
        sink: int = 1,
        window_size: int | None = 2,
        sync_group_size: int = 1,
        bucket_temperature: float = 0.5,
        max_longest_probability: float = 0.30,
        min_sampled_latent_t: int | None = None,
        length_buckets: Sequence[dict[str, Any]] | None = None,
        required_frame_rows: int | None = 390,
    ) -> None:
        super().__init__()
        self.seed = int(seed)
        self.resume_context = resume_context
        self.sync_group_size = int(sync_group_size)
        self.max_packed_rows = int(max_packed_rows)
        self.max_samples_per_batch = int(max_samples_per_batch)
        self.sink = int(sink)
        self.window_size = None if window_size is None else int(window_size)
        self.bucket_temperature = float(bucket_temperature)
        self.max_longest_probability = float(max_longest_probability)
        self.min_sampled_latent_t = (
            None if min_sampled_latent_t is None else int(min_sampled_latent_t)
        )
        if self.sync_group_size <= 0:
            raise ValueError("sync_group_size must be positive")
        if self.max_packed_rows <= 0 or self.max_samples_per_batch <= 0:
            raise ValueError("max_packed_rows and max_samples_per_batch must be positive")
        if self.sink < 1:
            raise ValueError("sink must be at least 1 so the condition split stays visible")
        if not 0.0 <= self.bucket_temperature <= 1.0:
            raise ValueError("bucket_temperature must be in [0, 1]")
        if not 0.0 < self.max_longest_probability <= 1.0:
            raise ValueError("max_longest_probability must be in (0, 1]")
        if self.min_sampled_latent_t is not None and self.min_sampled_latent_t < 2:
            raise ValueError("min_sampled_latent_t must be at least 2")

        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.manifest_header, self.records = _load_manifest(self.manifest_path)
        expected_records = int(self.manifest_header.get("num_records", len(self.records)))
        if expected_records != len(self.records):
            raise ValueError(
                f"{self.manifest_path}: header declares {expected_records} records, "
                f"but {len(self.records)} were read"
            )

        self.by_latent_t: dict[int, list[_Record]] = {}
        for record in self.records:
            channels, latent_t, latent_h, latent_w = record.video_shape
            if channels != 24 or latent_t < 2 or (latent_t - 2) % 5:
                raise ValueError(f"{record.tensor_path}: invalid video shape {record.video_shape}")
            if latent_h % 2 or latent_w % 2:
                raise ValueError(f"{record.tensor_path}: latent H/W must be divisible by 2")
            if record.audio_shape[:2] != (2, 32):
                raise ValueError(f"{record.tensor_path}: invalid audio shape {record.audio_shape}")
            if record.prompt_shape[1] != 5120:
                raise ValueError(f"{record.tensor_path}: invalid prompt shape {record.prompt_shape}")
            if not record.ref_keys:
                raise ValueError(f"{record.tensor_path}: at least one reference latent is required")
            if required_frame_rows is not None and record.frame_rows != int(required_frame_rows):
                raise ValueError(
                    f"{record.tensor_path}: target has {record.frame_rows} rows/frame, "
                    f"expected {required_frame_rows}"
                )
            self.by_latent_t.setdefault(latent_t, []).append(record)

        self.excluded_latent_t: tuple[int, ...] = ()
        if self.min_sampled_latent_t is not None:
            self.excluded_latent_t = tuple(
                value
                for value in sorted(self.by_latent_t)
                if value < self.min_sampled_latent_t
            )
            self.by_latent_t = {
                value: records
                for value, records in self.by_latent_t.items()
                if value >= self.min_sampled_latent_t
            }
            if not self.by_latent_t:
                raise ValueError(
                    "min_sampled_latent_t excludes every manifest record"
                )

        default_buckets = (
            {"min_latent_t": 22, "max_latent_t": 37, "weight": 0.10},
            {"min_latent_t": 42, "max_latent_t": 57, "weight": 0.20},
            {"min_latent_t": 62, "max_latent_t": 77, "weight": 0.20},
            {"min_latent_t": 82, "max_latent_t": 97, "weight": 0.20},
            {"min_latent_t": 102, "max_latent_t": 102, "weight": 0.30},
        )
        raw_buckets = default_buckets if length_buckets is None else length_buckets
        self.length_buckets: list[tuple[tuple[int, ...], float]] = []
        covered: set[int] = set()
        for index, raw in enumerate(raw_buckets):
            lower = int(raw["min_latent_t"])
            upper = int(raw["max_latent_t"])
            weight = float(raw["weight"])
            if lower > upper or weight <= 0:
                raise ValueError(f"length_buckets[{index}] has invalid bounds/weight")
            values = tuple(value for value in sorted(self.by_latent_t) if lower <= value <= upper)
            overlap = covered.intersection(values)
            if overlap:
                raise ValueError(f"length_buckets overlap at latent_t={sorted(overlap)}")
            if values:
                self.length_buckets.append((values, weight))
                covered.update(values)
        missing = sorted(set(self.by_latent_t) - covered)
        if missing:
            raise ValueError(f"manifest latent_t values are not covered by length_buckets: {missing}")

        bucket_weight_sum = sum(weight for _, weight in self.length_buckets)
        self.latent_t_probabilities: dict[int, float] = {}
        for values, bucket_weight in self.length_buckets:
            within_weights = {
                value: len(self.by_latent_t[value]) ** self.bucket_temperature
                for value in values
            }
            within_weight_sum = sum(within_weights.values())
            for value, within_weight in within_weights.items():
                self.latent_t_probabilities[value] = (
                    bucket_weight
                    / bucket_weight_sum
                    * within_weight
                    / within_weight_sum
                )
        self.longest_latent_t = max(self.by_latent_t)
        longest_probability = self.latent_t_probabilities[self.longest_latent_t]
        if longest_probability > self.max_longest_probability + 1e-12:
            raise ValueError(
                f"configured probability for longest latent_t={self.longest_latent_t} is "
                f"{longest_probability:.6f}, above max_longest_probability="
                f"{self.max_longest_probability:.6f}"
            )

        self._decoded_worker_states: dict[int, tuple[int, int]] = {}
        for logical_id, snapshot in resume_context.committed_states.items():
            try:
                state = pickle.loads(snapshot)
                restored = (int(state["offset"]), int(state["batches"]))
            except (KeyError, TypeError, ValueError, pickle.UnpicklingError, EOFError) as exc:
                raise WorkerStateLoadError(
                    f"invalid R2VA dataset snapshot for worker {logical_id}"
                ) from exc
            if (
                state.get("schema"),
                state.get("version"),
                state.get("logical_worker_id"),
            ) != (self._STATE_SCHEMA, self._STATE_VERSION, logical_id):
                raise WorkerStateLoadError(
                    f"invalid R2VA dataset snapshot identity for worker {logical_id}"
                )
            self._decoded_worker_states[logical_id] = restored

    def _initial_worker_state(self, logical_worker_id: int) -> tuple[int, int]:
        return (
            self.seed
            + (self.resume_context.rank // self.sync_group_size)
            * (self.resume_context.num_workers or 1)
            + logical_worker_id,
            0,
        )

    def _encode_worker_state(
        self, logical_worker_id: int, offset: int, batches: int
    ) -> bytes:
        return pickle.dumps(
            {
                "schema": self._STATE_SCHEMA,
                "version": self._STATE_VERSION,
                "logical_worker_id": logical_worker_id,
                "offset": offset,
                "batches": batches,
            }
        )

    def initial_worker_snapshot(self, logical_worker_id: int) -> bytes:
        return self._encode_worker_state(
            logical_worker_id, *self._initial_worker_state(logical_worker_id)
        )

    def _choose_latent_t(self, rng: random.Random) -> int:
        values, _ = rng.choices(
            self.length_buckets,
            weights=[item[1] for item in self.length_buckets],
            k=1,
        )[0]
        return rng.choices(
            values,
            weights=[len(self.by_latent_t[value]) ** self.bucket_temperature for value in values],
            k=1,
        )[0]

    @staticmethod
    def _packed_rows(record: _Record) -> int:
        condition_rows = record.prompt_shape[0] + sum(
            shape[1] * (shape[2] // 2) * (shape[3] // 2)
            for shape in record.ref_shapes
        )
        video_ranges = _video_chunk_ranges(record.latent_t)
        audio_ranges = _audio_chunk_ranges(record.latent_t, record.audio_shape[2])
        target_rows = 0
        for chunk_index, ((video_start, video_stop), (audio_start, audio_stop)) in enumerate(
            zip(video_ranges, audio_ranges, strict=True)
        ):
            chunk_rows = (
                (video_stop - video_start) * record.frame_rows
                + (audio_stop - audio_start) * _AUDIO_CHANNELS
            )
            target_rows += chunk_rows * (1 if chunk_index == len(video_ranges) - 1 else 2)
        return condition_rows + target_rows

    def __iter__(self):
        worker_info = get_worker_info()
        physical_worker_id = worker_info.id if worker_info else 0
        physical_worker_count = worker_info.num_workers if worker_info else 1
        effective_workers = self.resume_context.num_workers or 1
        if physical_worker_count != effective_workers:
            raise ValueError(
                f"worker topology mismatch: expected {effective_workers}, "
                f"got {physical_worker_count}"
            )
        logical_worker_id = (
            physical_worker_id + self.resume_context.next_logical_worker_id
        ) % physical_worker_count
        offset, batches = self._decoded_worker_states.get(
            logical_worker_id, self._initial_worker_state(logical_worker_id)
        )

        while True:
            rng = random.Random(offset)
            latent_t = self._choose_latent_t(rng)
            records = self.by_latent_t[latent_t]
            selected_records: list[_Record] = []
            packed_rows = 0
            max_attempts = max(32, self.max_samples_per_batch * 8)
            candidate_records = rng.sample(
                records, k=min(len(records), max_attempts)
            )
            for candidate_record in candidate_records:
                candidate_rows = self._packed_rows(candidate_record)
                if candidate_rows > self.max_packed_rows:
                    continue
                if selected_records and packed_rows + candidate_rows > self.max_packed_rows:
                    continue
                selected_records.append(candidate_record)
                packed_rows += candidate_rows
                if len(selected_records) >= self.max_samples_per_batch:
                    break
            if not selected_records:
                raise RuntimeError(
                    f"no latent_t={latent_t} sample fits max_packed_rows="
                    f"{self.max_packed_rows}"
                )
            samples = [self._load_and_pack(record) for record in selected_records]
            loaded_rows = sum(int(sample["sample_lens"]) for sample in samples)
            if loaded_rows != packed_rows:
                raise RuntimeError(
                    f"manifest packed-row estimate changed: expected {packed_rows}, "
                    f"loaded {loaded_rows}"
                )

            offset = yield_seed(offset)
            batches += 1
            batch = {key: [sample[key] for sample in samples] for key in samples[0]}
            batch["bucket_latent_t"] = latent_t
            batch["bucket_packed_rows"] = packed_rows
            batch["bucket_num_samples"] = len(samples)
            batch["bucket_is_longest"] = int(latent_t == self.longest_latent_t)
            yield WorkerStateEnvelope(
                batch,
                logical_worker_id,
                self._encode_worker_state(logical_worker_id, offset, batches),
            )

    def _load_and_pack(self, record: _Record) -> dict[str, Any]:
        from safetensors import safe_open

        path = Path(record.tensor_path)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            video = handle.get_tensor("target_video_latent")
            audio = handle.get_tensor("target_audio_latent")
            prompt = handle.get_tensor("prompt_embeds")
            prompt_tags = handle.get_tensor("text_token_tags")
            references = [handle.get_tensor(key) for key in record.ref_keys]

        video = video.squeeze(0)
        prompt = prompt.squeeze(0)
        references = [tensor.squeeze(0) for tensor in references]
        if tuple(video.shape) != record.video_shape:
            raise ValueError(f"{path}: video shape changed since manifest creation")
        if tuple(audio.shape) != record.audio_shape:
            raise ValueError(f"{path}: audio shape changed since manifest creation")
        if tuple(prompt.shape) != record.prompt_shape:
            raise ValueError(f"{path}: prompt shape changed since manifest creation")
        if tuple(tuple(value.shape) for value in references) != record.ref_shapes:
            raise ValueError(f"{path}: reference shapes changed since manifest creation")
        if prompt_tags.ndim != 1 or prompt_tags.shape[0] != prompt.shape[0]:
            raise ValueError(f"{path}: prompt tags do not match prompt embeddings")
        return self._pack_sample(
            record=record,
            video=video,
            audio=audio,
            prompt=prompt,
            prompt_tags=prompt_tags.to(torch.long),
            references=references,
        )

    def _pack_sample(
        self,
        *,
        record: _Record,
        video: torch.Tensor,
        audio: torch.Tensor,
        prompt: torch.Tensor,
        prompt_tags: torch.Tensor,
        references: list[torch.Tensor],
    ) -> dict[str, Any]:
        _, latent_t, latent_h, latent_w = record.video_shape
        audio_t = record.audio_shape[2]
        text_len = record.prompt_shape[0]
        frame_rows = record.frame_rows
        ref_blocks = [
            {
                "kind": "image",
                "latent_t": shape[1],
                "latent_h": shape[2],
                "latent_w": shape[3],
            }
            for shape in record.ref_shapes
        ]
        native = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=text_len,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=audio_t,
            ref_blocks=ref_blocks,
        )
        native["token_tags"] = native["token_tags"].clone()
        native["token_tags"][:text_len] = prompt_tags

        ref_img_pos = native["img_pos"][~native["update_mask"]]
        target_img_pos = native["img_pos"][native["update_mask"]]
        target_audio_pos = native["audio_pos"][native["audio_update_mask"]]
        if target_audio_pos.numel() != audio_t * _AUDIO_CHANNELS:
            raise ValueError(f"{record.tensor_path}: target audio position count mismatch")
        if target_img_pos.numel() != latent_t * frame_rows:
            raise ValueError(f"{record.tensor_path}: target video position count mismatch")
        condition_len = int(target_audio_pos[0])
        expected_ref_rows = sum(
            shape[1] * (shape[2] // 2) * (shape[3] // 2)
            for shape in record.ref_shapes
        )
        if condition_len != text_len + expected_ref_rows:
            raise ValueError(f"{record.tensor_path}: condition row count mismatch")

        positions = [native["img_position_ids"][:condition_len]]
        tags = [native["token_tags"][:condition_len]]
        inverse = [torch.zeros(condition_len, dtype=torch.long)]
        split_lens = [condition_len]
        attn_modes = ["full"]
        text_pos = torch.arange(text_len, dtype=torch.long)
        img_pos_parts = [ref_img_pos]
        audio_pos_parts: list[torch.Tensor] = []
        cursor = condition_len

        video_ranges = _video_chunk_ranges(latent_t)
        audio_ranges = _audio_chunk_ranges(latent_t, audio_t)
        for chunk_index, ((video_start, video_stop), (audio_start, audio_stop)) in enumerate(
            zip(video_ranges, audio_ranges, strict=True)
        ):
            native_audio_indices = torch.cat(
                (
                    target_audio_pos[audio_start:audio_stop],
                    target_audio_pos[audio_t + audio_start : audio_t + audio_stop],
                )
            )
            native_video_indices = target_img_pos[
                video_start * frame_rows : video_stop * frame_rows
            ]
            audio_rows = int(native_audio_indices.numel())
            video_rows = int(native_video_indices.numel())
            chunk_rows = audio_rows + video_rows
            chunk_positions = torch.cat(
                (
                    native["img_position_ids"].index_select(0, native_audio_indices),
                    native["img_position_ids"].index_select(0, native_video_indices),
                ),
                dim=0,
            )
            chunk_tags = torch.cat(
                (
                    torch.full((audio_rows,), 2, dtype=torch.long),
                    torch.zeros(video_rows, dtype=torch.long),
                )
            )
            roles = ("noise",) if chunk_index == len(video_ranges) - 1 else ("noise", "full")
            for role in roles:
                split_lens.append(chunk_rows)
                attn_modes.append(role)
                positions.append(chunk_positions)
                tags.append(chunk_tags)
                inverse.append(
                    torch.full((chunk_rows,), 1 if role == "noise" else 0, dtype=torch.long)
                )
                audio_pos_parts.append(
                    torch.arange(cursor, cursor + audio_rows, dtype=torch.long)
                )
                img_pos_parts.append(
                    torch.arange(
                        cursor + audio_rows, cursor + chunk_rows, dtype=torch.long
                    )
                )
                cursor += chunk_rows

        q_ranges, k_ranges, attn_type_map, attn_workloads = _prepare_flex_attention_mask(
            split_lens,
            attn_modes,
            sink=self.sink,
            window_size=self.window_size,
        )
        return {
            "uid": record.uid,
            "dataset": record.dataset,
            "prompt_embeds": prompt,
            "text_lens": text_len,
            "condition_lens": condition_len,
            "reference_latents": references,
            "reference_shapes": list(record.ref_shapes),
            "video_latents": video,
            "audio_latents": audio,
            "latent_shapes": record.video_shape,
            "audio_shapes": record.audio_shape,
            "split_lens": split_lens,
            "attn_modes": attn_modes,
            "sample_lens": cursor,
            "seqlens": latent_t * frame_rows + audio_t * _AUDIO_CHANNELS,
            "position_ids": torch.cat(positions, dim=0),
            "token_tags": torch.cat(tags),
            "inverse_indices": torch.cat(inverse),
            "img_pos": torch.cat(img_pos_parts),
            "audio_pos": torch.cat(audio_pos_parts),
            "text_pos": text_pos,
            "img_pos_for_infer_output": torch.cat(img_pos_parts[1::2]),
            "q_ranges": q_ranges,
            "k_ranges": k_ranges,
            "attn_type_map": attn_type_map,
            "attn_workloads": attn_workloads,
            "sinks": self.sink,
            "window_sizes": self.window_size,
            "native": native,
        }


__all__ = ["CausalR2VALatentDataset"]
