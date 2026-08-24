"""DCP handler that saves only trainable model parameters."""

from __future__ import annotations

from typing import Any

from common.accelerator import accelerator_type
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)


class TrainableModelHandler:
    """Checkpoint LoRA/modules_to_save while reloading the frozen base normally."""

    def __init__(self, path: str, leaf: Any, tree: dict, args: dict):
        self.path = path
        self.leaf = leaf
        self.tree = tree
        self.args = args

    def _trainable_names(self) -> set[str]:
        names = {
            name
            for name, parameter in self.leaf.named_parameters()
            if parameter.requires_grad
        }
        if not names:
            raise ValueError(f"{self.path}: model has no trainable parameters")
        return names

    def state_dict(self) -> dict[str, Any]:
        state = get_model_state_dict(
            model=self.leaf,
            options=StateDictOptions(
                full_state_dict=False,
                # torch_npu cannot CPU-offload a state dict containing both
                # root and nested-FSDP DTensors. DCP writes the native shards.
                cpu_offload=accelerator_type() != "npu",
                ignore_frozen_params=True,
            ),
        )
        trainable = self._trainable_names()
        missing = sorted(trainable - set(state))
        if missing:
            raise KeyError(
                f"{self.path}: trainable parameters missing from model state dict: "
                f"{missing[:3]}"
            )
        return {name: tensor for name, tensor in state.items() if name in trainable}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        expected = self._trainable_names()
        if set(state_dict) != expected:
            missing = sorted(expected - set(state_dict))
            unexpected = sorted(set(state_dict) - expected)
            raise KeyError(
                f"{self.path}: trainable checkpoint mismatch; "
                f"missing={missing[:3]}, unexpected={unexpected[:3]}"
            )
        result = set_model_state_dict(
            model=self.leaf,
            model_state_dict=state_dict,
            options=StateDictOptions(
                full_state_dict=False,
                strict=False,
            ),
        )
        if result.unexpected_keys:
            raise KeyError(
                f"{self.path}: unexpected trainable keys: {result.unexpected_keys[:3]}"
            )


__all__ = ["TrainableModelHandler"]
