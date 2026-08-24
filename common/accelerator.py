"""Small CUDA/Ascend/CPU runtime abstraction."""

from __future__ import annotations

from typing import Any

import torch


_generator_factory: Any | None = None


def ensure_generator_type_compatibility() -> bool:
    """Keep torch-npu's Generator factory valid in runtime type annotations."""
    global _generator_factory
    current = torch.Generator
    if isinstance(current, type):
        return False
    if not callable(current):
        raise TypeError(f"torch.Generator must be a type or callable, got {current!r}")

    _generator_factory = current
    generator_base = getattr(torch._C, "Generator", None)

    class _GeneratorCompatMeta(type):
        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            del cls
            assert _generator_factory is not None
            return _generator_factory(*args, **kwargs)

        def __instancecheck__(cls, instance: Any) -> bool:
            del cls
            return generator_base is not None and isinstance(instance, generator_base)

        def __subclasscheck__(cls, subclass: type) -> bool:
            del cls
            return generator_base is not None and issubclass(subclass, generator_base)

    class Generator(metaclass=_GeneratorCompatMeta):
        pass

    Generator.__module__ = "torch"
    Generator.__qualname__ = "Generator"
    torch.Generator = Generator
    return True


def _load_torch_npu() -> bool:
    if not hasattr(torch, "npu"):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return False
    ensure_generator_type_compatibility()
    return hasattr(torch, "npu")


def npu_available() -> bool:
    return _load_torch_npu() and bool(torch.npu.is_available())


def accelerator_type() -> str:
    if npu_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def accelerator_module() -> Any | None:
    kind = accelerator_type()
    return getattr(torch, kind, None) if kind != "cpu" else None


def current_device() -> torch.device:
    kind = accelerator_type()
    if kind == "cpu":
        return torch.device("cpu")
    module = getattr(torch, kind)
    return torch.device(kind, module.current_device())


def set_device(index: int) -> torch.device:
    kind = accelerator_type()
    if kind == "cpu":
        return torch.device("cpu")
    device = torch.device(kind, int(index))
    getattr(torch, kind).set_device(device)
    return device


def is_initialized() -> bool:
    module = accelerator_module()
    if module is None:
        return False
    probe = getattr(module, "is_initialized", None)
    return bool(probe()) if callable(probe) else False


def distributed_backend() -> str:
    kind = accelerator_type()
    if kind == "npu":
        return "hccl"
    if kind == "cuda":
        return "cpu:gloo,cuda:nccl"
    return "gloo"


def synchronize() -> None:
    module = accelerator_module()
    if module is not None:
        module.synchronize()


def memory_snapshot() -> tuple[int, int, int] | None:
    module = accelerator_module()
    if module is None or not callable(getattr(module, "mem_get_info", None)):
        return None
    free, total = module.mem_get_info()
    stats = module.memory_stats() if callable(getattr(module, "memory_stats", None)) else {}
    retries = int(stats.get("num_alloc_retries", stats.get("num_alloc_retries.all", 0)))
    return int(free), int(total), retries


def memory_allocated_reserved() -> tuple[int, int] | None:
    module = accelerator_module()
    if module is None:
        return None
    if not callable(getattr(module, "memory_allocated", None)):
        return None
    return int(module.memory_allocated()), int(module.memory_reserved())


def manual_seed_all(seed: int) -> None:
    module = accelerator_module()
    if module is not None:
        module.manual_seed_all(seed)


def get_rng_state() -> torch.Tensor | None:
    module = accelerator_module()
    return module.get_rng_state() if module is not None else None


def set_rng_state(state: torch.Tensor) -> None:
    module = accelerator_module()
    if module is not None:
        module.set_rng_state(state)


def get_rng_state_all() -> list[torch.Tensor] | None:
    module = accelerator_module()
    if module is None:
        return None
    probe = getattr(module, "get_rng_state_all", None)
    if callable(probe):
        return probe()
    state = get_rng_state()
    return [state] if state is not None else None


def set_rng_state_all(states: list[torch.Tensor]) -> None:
    module = accelerator_module()
    if module is None:
        return
    setter = getattr(module, "set_rng_state_all", None)
    if callable(setter):
        setter(states)
    elif states:
        set_rng_state(states[0])


def make_generator(seed: int) -> torch.Generator | None:
    device = current_device()
    if device.type == "cpu":
        return None
    return torch.Generator(device=device).manual_seed(seed)
