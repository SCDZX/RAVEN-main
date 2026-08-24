from __future__ import annotations

import json
import random
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import torch
from torch import nn
from torch.distributed.checkpoint.planner import WriteItemType

from common.data import WorkerResumeContext
from common.persistence import CPUStagingSavePlanner, OptimizerHandler
from common.plugin import export as export_plugin
from common.plugin.trainable_checkpoint import TrainableModelHandler
from projects.minimax_h3.data.causal_r2va_latent import (
    CausalR2VALatentDataset,
    _Record,
)
from projects.minimax_h3.meta_models.causal_minimax_h3_base import (
    CausalMiniMaxH3Base,
)
from projects.minimax_h3.modeling.transformer.model import (
    _apply_rope_complex64,
    _apply_rope_cos_sin,
    _rope_cos_sin_cache,
)


def _record(uid: str, latent_t: int, h: int = 12, w: int = 8) -> dict:
    return {
        "tensor_path": f"/unused/{uid}/tensors.safetensors",
        "dataset": "synthetic",
        "uid": uid,
        "num_frames": 1,
        "video_shape": [24, latent_t, h, w],
        "audio_shape": [2, 32, 65],
        "prompt_shape": [3, 5120],
        "ref_keys": ["ref_condition_latent_0"],
        "ref_shapes": [[24, 2, 8, 8]],
    }


def _write_manifest(path: Path, records: list[dict]) -> None:
    header = {
        "schema": "minimax_h3_r2va_tf_manifest",
        "version": 1,
        "num_records": len(records),
    }
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_manifest": header}) + "\n")
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _resume_context() -> WorkerResumeContext:
    return WorkerResumeContext(
        rank=0,
        world_size=128,
        num_workers=0,
        next_logical_worker_id=0,
        committed_states={},
    )


class R2VALatentDatasetTest(unittest.TestCase):
    def test_rope_complex64_matches_neox_cos_sin(self) -> None:
        torch.manual_seed(11)
        x = torch.randn(7, 3, 10)
        freqs = torch.randn(7, 3)
        cos_half = torch.cos(freqs)
        sin_half = torch.sin(freqs)
        freqs_complex = torch.view_as_complex(
            torch.stack((cos_half, sin_half), dim=-1)
        ).to(torch.complex64)
        cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
        sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)

        expected = _apply_rope_cos_sin(x, cos, sin)
        actual = _apply_rope_complex64(x, freqs_complex)

        self.assertEqual(actual.dtype, x.dtype)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_rope_cache_preserves_cpu_cos_sin_layout(self) -> None:
        freqs = torch.randn(5, 6)
        cache = _rope_cos_sin_cache(freqs, dtype=torch.bfloat16)

        self.assertEqual(cache.dtype, torch.bfloat16)
        self.assertEqual(tuple(cache.shape), (5, 6))

    def test_dcp_export_load_uses_legacy_no_dist_api(self) -> None:
        state = {"models.backbone.weight": torch.empty(1)}
        reader = object()
        calls = []

        def legacy_load(state_dict, *, storage_reader=None):
            calls.append(("load", state_dict, storage_reader))

        def legacy_load_state_dict(state_dict, *, storage_reader=None, no_dist=False):
            calls.append(("load_state_dict", state_dict, storage_reader, no_dist))

        with mock.patch.object(export_plugin.dcp, "load", legacy_load), mock.patch.object(
            export_plugin.dcp, "load_state_dict", legacy_load_state_dict, create=True
        ):
            export_plugin._load_no_dist(state, reader)

        self.assertEqual(calls, [("load_state_dict", state, reader, True)])

    def test_npu_checkpoint_handlers_keep_native_shards(self) -> None:
        model = nn.Linear(2, 2)
        model.bias.requires_grad_(False)
        trainable_handler = TrainableModelHandler(
            "models.backbone", model, {}, {}
        )
        expected_model_state = {"weight": torch.ones_like(model.weight)}
        with mock.patch(
            "common.plugin.trainable_checkpoint.accelerator_type",
            return_value="npu",
        ), mock.patch(
            "common.plugin.trainable_checkpoint.get_model_state_dict",
            return_value=expected_model_state,
        ) as get_model_state_dict:
            self.assertEqual(trainable_handler.state_dict(), expected_model_state)
        options = get_model_state_dict.call_args.kwargs["options"]
        self.assertFalse(options.cpu_offload)
        self.assertTrue(options.ignore_frozen_params)

        optimizer = torch.optim.AdamW(model.parameters())
        optimizer_handler = OptimizerHandler(
            "optimizers.backbone",
            optimizer,
            {"models": {"backbone": model}},
            {},
        )
        with mock.patch(
            "common.persistence.accelerator_type",
            return_value="npu",
        ), mock.patch(
            "common.persistence.get_optimizer_state_dict",
            return_value={},
        ) as get_optimizer_state_dict:
            self.assertEqual(optimizer_handler.state_dict(), {})
        options = get_optimizer_state_dict.call_args.kwargs["options"]
        self.assertFalse(options.cpu_offload)

    def test_checkpoint_save_planner_stages_tensor_payloads(self) -> None:
        planner = CPUStagingSavePlanner()
        write_item = mock.Mock(type=WriteItemType.TENSOR)
        tensor = torch.ones(2, requires_grad=True)

        staged = planner.transform_object(write_item, tensor)

        self.assertEqual(staged.device.type, "cpu")
        self.assertFalse(staged.requires_grad)

    def test_loss_reduces_denominators_in_float32(self) -> None:
        base = object.__new__(CausalMiniMaxH3Base)
        base.chunk_wise_weighting = None
        base.audio_loss_weight = 0.5
        reduced = []
        modality_results = iter(
            (
                (
                    torch.tensor(12.0, dtype=torch.float64),
                    torch.tensor(4.0, dtype=torch.float64),
                ),
                (
                    torch.tensor(6.0, dtype=torch.float64),
                    torch.tensor(2.0, dtype=torch.float64),
                ),
            )
        )

        def reduce_modality(*_args, **_kwargs):
            return next(modality_results)

        class Meter:
            def put_scalar(self, *_args, **_kwargs) -> None:
                pass

        def capture_counts(tensor: torch.Tensor) -> None:
            reduced.append(tensor)

        base._reduce_modality = reduce_modality
        with mock.patch(
            "projects.minimax_h3.meta_models.causal_minimax_h3_base.all_reduce_sum",
            side_effect=capture_counts,
        ), mock.patch(
            "projects.minimax_h3.meta_models.causal_minimax_h3_base.get_running_average_meter",
            return_value=Meter(),
        ):
            loss = base._loss_fn([], [], inputs=object(), key_prefix="test")

        self.assertEqual(len(reduced), 1)
        self.assertEqual(reduced[0].dtype, torch.float32)
        self.assertTrue(torch.allclose(reduced[0], torch.tensor([4.0, 2.0])))
        self.assertAlmostEqual(float(loss), 4.5)

    def test_exact_t_batches_and_longest_probability_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            records = [
                _record(f"short-{index}", 12) for index in range(2)
            ] + [
                _record(f"middle-{index}", 42) for index in range(2)
            ] + [
                _record(f"long-{index}", 102) for index in range(2)
            ]
            _write_manifest(manifest, records)
            kwargs = {
                "seed": 7,
                "resume_context": _resume_context(),
                "manifest_path": str(manifest),
                "max_packed_rows": 1_000_000,
                "max_samples_per_batch": 2,
                "required_frame_rows": None,
                "length_buckets": [
                    {"min_latent_t": 12, "max_latent_t": 12, "weight": 0.35},
                    {"min_latent_t": 42, "max_latent_t": 42, "weight": 0.35},
                    {"min_latent_t": 102, "max_latent_t": 102, "weight": 0.30},
                ],
            }
            dataset = CausalR2VALatentDataset(
                **kwargs, max_longest_probability=0.30
            )
            self.assertAlmostEqual(dataset.latent_t_probabilities[102], 0.30)
            self.assertTrue(
                all(
                    dataset._choose_latent_t(random.Random(seed)) in {12, 42, 102}
                    for seed in range(100)
                )
            )

            dataset._load_and_pack = lambda record: {
                "latent_shapes": record.video_shape,
                "sample_lens": dataset._packed_rows(record),
            }
            envelope = next(iter(dataset))
            batch_t = envelope.batch["bucket_latent_t"]
            self.assertEqual(
                {shape[1] for shape in envelope.batch["latent_shapes"]},
                {batch_t},
            )
            self.assertEqual(envelope.batch["bucket_num_samples"], 2)
            self.assertEqual(
                envelope.batch["bucket_is_longest"], int(batch_t == 102)
            )

            with self.assertRaisesRegex(ValueError, "above max_longest_probability"):
                CausalR2VALatentDataset(
                    **kwargs, max_longest_probability=0.29
                )

    def test_mixed_hw_keeps_per_sample_rope(self) -> None:
        packer = object.__new__(CausalR2VALatentDataset)
        packer.sink = 1
        packer.window_size = 2

        def pack(uid: str, h: int, w: int, ref_h: int, ref_w: int):
            record = _Record(
                tensor_path=f"/unused/{uid}",
                dataset="synthetic",
                uid=uid,
                num_frames=39,
                video_shape=(24, 12, h, w),
                audio_shape=(2, 32, 65),
                prompt_shape=(3, 5120),
                ref_keys=("ref_condition_latent_0",),
                ref_shapes=((24, 2, ref_h, ref_w),),
            )
            return packer._pack_sample(
                record=record,
                video=torch.zeros(record.video_shape),
                audio=torch.zeros(record.audio_shape),
                prompt=torch.zeros(record.prompt_shape),
                prompt_tags=torch.ones(3, dtype=torch.long),
                references=[torch.zeros(record.ref_shapes[0])],
            )

        samples = [
            pack("landscape", 12, 8, 8, 8),
            pack("portrait", 16, 6, 6, 10),
        ]
        self.assertEqual({sample["latent_shapes"][1] for sample in samples}, {12})
        self.assertEqual(
            {
                sample["latent_shapes"][2] * sample["latent_shapes"][3]
                for sample in samples
            },
            {96},
        )

        batch = {
            key: [sample[key] for sample in samples]
            for key in samples[0]
        }
        base = object.__new__(CausalMiniMaxH3Base)
        inputs = base._build_inputs(batch, batch["prompt_embeds"])
        offsets = base._offsets(inputs.sample_lens)
        for offset, sample in zip(offsets, samples, strict=True):
            self.assertTrue(
                torch.equal(
                    inputs.position_ids[
                        offset : offset + sample["sample_lens"]
                    ],
                    sample["position_ids"],
                )
            )

        target_grids = []
        for sample in samples:
            native = sample["native"]
            target_positions = native["img_pos"][native["update_mask"]]
            target_grids.append(
                native["img_position_ids"].index_select(0, target_positions)[:24, 1:]
            )
        self.assertFalse(torch.equal(target_grids[0], target_grids[1]))


if __name__ == "__main__":
    unittest.main()
