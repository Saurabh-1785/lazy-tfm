# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The ``device`` parameter shared by the foundation-model backends."""

from __future__ import annotations

import dataclasses
import re
from typing import Any

__all__ = [
    "dedicated_memory_left",
    "free_memory",
    "has_dedicated_memory",
    "indexed",
    "is_auto",
    "memory_allowance",
    "release_host_memory",
    "release_memory",
    "resolve_device",
]

_DEVICE_PATTERN = re.compile(r"cpu|mps|cuda(:\d+)?")
"""The device strings accepted besides ``"auto"``, case-insensitively."""


def resolve_device(device: object = "auto") -> str:
    """Turns a ``device`` parameter into a concrete torch device string.

    ``"auto"`` picks CUDA when it is usable, then Apple's MPS, and falls back
    to CPU otherwise.
    Any other value names a device outright, so ``"cuda:1"`` works, and an
    explicit ``"cuda"`` (or ``"mps"``) on a machine without one raises rather
    than silently running a foundation model on the CPU for hours.

    Args:
        device: ``"auto"``, a torch device string such as ``"cpu"``,
            ``"cuda"``, ``"cuda:1"`` or ``"mps"`` (in any case), or a
            ``torch.device``.

    Returns:
        The torch device string to run on, in lower case.

    Raises:
        ValueError: If ``device`` is not one of those.
        RuntimeError: If the requested accelerator is unavailable.
    """
    if device is None or isinstance(device, bool):
        raise ValueError(
            f"device must be 'auto', 'cpu', 'cuda', 'cuda:<index>', 'mps' or "
            f"a torch.device, not {device!r}"
        )
    # A torch.device prints as its string form ("cuda:0"); str() also lets
    # this module check it without importing torch.
    if is_auto(device):
        return _auto()
    name = str(device).strip().lower()
    if not _DEVICE_PATTERN.fullmatch(name):
        raise ValueError(
            f"unknown device {device!r}: use 'auto', 'cpu', 'cuda', "
            "'cuda:<index>', 'mps' or a torch.device"
        )
    if name.startswith("cuda"):
        _check_cuda(name, device)
    elif name == "mps":
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if not torch.backends.mps.is_available():
            raise RuntimeError(
                f"device={device!r} requested but MPS is unavailable"
            )
    return name


def is_auto(device: object) -> bool:
    """Whether a ``device`` parameter is ``"auto"``, in any case or spacing.

    Args:
        device: A ``device`` parameter, as :func:`resolve_device` takes it.

    Returns:
        True if :func:`resolve_device` picks the device for ``device``.
    """
    return str(device).strip().lower() == "auto"


def release_memory(device: object) -> None:
    """Returns the memory PyTorch caches unused on a GPU to the system.

    On Apple silicon the GPU shares memory with the system, so memory
    PyTorch keeps cached slows the whole machine. Does nothing on a CPU.

    Args:
        device: A torch device, or its string form, such as ``"mps"``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    kind = torch.device(str(device)).type
    if kind == "cuda":
        torch.cuda.empty_cache()
    elif kind == "mps":
        torch.mps.empty_cache()


def release_host_memory(device: object) -> None:
    """Returns the pinned host memory PyTorch caches unused to the system.

    Page-locked host memory, which copies between the host and a GPU use,
    stays in PyTorch's cache after its tensors are freed, where the system
    can neither reuse nor page it out. Does nothing on a CPU, where no
    accelerator is available, with a torch that lacks
    ``torch.accelerator.empty_host_cache``, or when that call fails.

    Args:
        device: The torch device the memory served, or its string form.
    """
    if str(device).split(":", 1)[0] == "cpu":
        return  # Nothing is pinned; and torch may not be installed.
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    empty_host_cache = getattr(torch.accelerator, "empty_host_cache", None)
    is_available = getattr(torch.accelerator, "is_available", None)
    if empty_host_cache is None or is_available is None or not is_available():
        return
    try:
        empty_host_cache()
    except RuntimeError:
        # Returning memory is a courtesy to the system; a driver that
        # refuses it must not fail the fit or prediction that asked.
        pass


def indexed(device: str) -> str:
    """The device with its index, when it is the current CUDA device.

    ``"cuda"`` names the current CUDA device, so naming its index changes
    nothing but lets calls that refuse a bare ``"cuda"`` take it.

    Args:
        device: A resolved device, such as ``"cuda"`` or ``"cpu"``.

    Returns:
        ``"cuda:<index>"`` for ``"cuda"`` when CUDA is available, and
        ``device`` otherwise.
    """
    if device != "cuda":
        return device
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if not torch.cuda.is_available():
        return device
    return f"cuda:{torch.cuda.current_device()}"


def free_memory(device: object) -> int | None:
    """Free bytes on a GPU, or None on a CPU.

    On CUDA, at most the bytes this process may still allocate (memory
    held in a segment with a live block cannot be released): the device's free
    memory and the memory PyTorch holds unused, which its allocator reuses,
    within the cap that ``torch.cuda.set_per_process_memory_fraction`` sets,
    less what PyTorch has allocated. On MPS, the share of system memory
    Metal recommends for the GPU, less what PyTorch already holds there.

    Args:
        device: A torch device, or its string form, such as ``"cuda:0"``.

    Returns:
        The free bytes, or None when ``device`` is a CPU.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    gpu = torch.device(str(device))
    if gpu.type == "cuda":
        memory = _cuda_memory(gpu)
        return max(
            0,
            int(min(memory.free + memory.reserved, memory.allowance))
            - memory.allocated,
        )
    if gpu.type == "mps":
        return max(
            0,
            torch.mps.recommended_max_memory()
            - torch.mps.driver_allocated_memory(),
        )
    return None


def memory_allowance(device: object) -> int | None:
    """Bytes this process may hold on a GPU in all, or None on a CPU.

    Unlike :func:`free_memory`, it does not depend on what is allocated
    now, by this process or another. On CUDA, the device's memory times the
    fraction ``torch.cuda.set_per_process_memory_fraction`` sets (1 unless
    set); on MPS, the share of system memory Metal recommends for the GPU.

    Args:
        device: A torch device, or its string form, such as ``"cuda:0"``.

    Returns:
        The bytes, or None when ``device`` is a CPU.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    gpu = torch.device(str(device))
    if gpu.type == "cuda":
        return _cuda_memory(gpu).allowance
    if gpu.type == "mps":
        return int(torch.mps.recommended_max_memory())
    return None


def dedicated_memory_left(device: object) -> int | None:
    """Bytes this process may still allocate on a GPU with its own memory.

    The allowance (:func:`memory_allowance`) less what PyTorch has
    allocated in this process. Unlike :func:`free_memory`, it does not
    depend on what other processes hold, so a plan made from it is the
    same whoever else uses the GPU; an allocation it allows can still fail
    when they hold more than the rest of the device.

    Args:
        device: A torch device, or its string form, such as ``"cuda:0"``.

    Returns:
        The bytes on a CUDA GPU with memory of its own, or None on a CPU,
        on MPS and on an integrated CUDA GPU, which share the system's
        memory.
    """
    if not has_dedicated_memory(device):
        return None
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    memory = _cuda_memory(torch.device(str(device)))
    return max(0, memory.allowance - memory.allocated)


def has_dedicated_memory(device: object) -> bool:
    """Whether a device is a CUDA GPU with memory of its own.

    A CPU, MPS and an integrated CUDA GPU share the system's memory; so
    does a CUDA GPU whose properties do not say.

    Args:
        device: A torch device, or its string form, such as ``"cuda:0"``.

    Returns:
        True for a discrete CUDA GPU.
    """
    if str(device).split(":", 1)[0] != "cuda":
        return False
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    gpu = torch.device(str(device))
    index = torch.cuda.current_device() if gpu.index is None else gpu.index
    properties = torch.cuda.get_device_properties(index)
    return not getattr(properties, "is_integrated", True)


@dataclasses.dataclass(frozen=True)
class _CudaMemory:
    """One CUDA device's memory, in bytes, as this process sees it.

    Attributes:
        free: Free on the device, whoever holds the rest.
        allowance: The device's memory times this process's fraction.
        reserved: Held by PyTorch's allocator in this process.
        allocated: In live tensors of this process.
    """

    free: int
    allowance: int
    reserved: int
    allocated: int


def _cuda_memory(gpu: Any) -> _CudaMemory:
    """Reads a CUDA device's memory.

    Args:
        gpu: A ``torch.device`` of type ``"cuda"``; an index of None is
            the current device.

    Returns:
        The device's memory.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    # An index of None is the current device in each of these calls. The
    # guard restores the current device, which torch 2.9's
    # get_per_process_memory_fraction sets to the one it reads.
    with torch.cuda.device(gpu.index):
        free, total = torch.cuda.mem_get_info(gpu.index)
        fraction = torch.cuda.get_per_process_memory_fraction(gpu.index)
        reserved = torch.cuda.memory_reserved(gpu.index)
        allocated = torch.cuda.memory_allocated(gpu.index)
    return _CudaMemory(
        free=int(free),
        allowance=int(fraction * total),
        reserved=int(reserved),
        allocated=int(allocated),
    )


def _auto() -> str:
    """CUDA if usable, else MPS if usable, else CPU."""
    try:
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.
    except ImportError:  # pragma: no cover - torch is a backend extra
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _check_cuda(name: str, device: object) -> None:
    """Raises unless the CUDA device ``name`` exists."""
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r} requested but CUDA is unavailable"
        )
    _, _, index = name.partition(":")
    count = torch.cuda.device_count()
    if index and int(index) >= count:
        raise RuntimeError(
            f"device={device!r} requested but only {count} CUDA device(s) "
            "are visible"
        )
