# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The ``device`` parameter, resolved without touching a GPU."""

import contextlib
import pathlib
import types

import pytest

from lazy.models import _device

torch = pytest.importorskip("torch")


@pytest.fixture
def no_accelerator(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.fixture
def two_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)


def test_auto_falls_back_to_the_cpu(no_accelerator):
    assert _device.resolve_device("auto") == "cpu"


def test_auto_prefers_cuda(two_gpus):
    assert _device.resolve_device("auto") == "cuda"


def test_auto_takes_mps_when_cuda_is_missing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _device.resolve_device("auto") == "mps"


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", "cpu"),
        ("CPU", "cpu"),
        ("CUDA", "cuda"),
        ("cuda:1", "cuda:1"),
        (torch.device("cuda", 1), "cuda:1"),
        (torch.device("cpu"), "cpu"),
    ],
)
def test_strings_and_torch_devices_are_accepted(two_gpus, device, expected):
    assert _device.resolve_device(device) == expected


@pytest.mark.parametrize("device", [None, True, "gpu", "cuda1", "tpu", 0])
def test_an_unknown_device_is_named_in_a_value_error(device):
    with pytest.raises(ValueError, match="'auto', 'cpu', 'cuda'"):
        _device.resolve_device(device)


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_a_missing_accelerator_is_an_error(no_accelerator, device):
    with pytest.raises(RuntimeError, match="unavailable"):
        _device.resolve_device(device)


def test_a_cuda_index_beyond_the_visible_devices_is_an_error(two_gpus):
    with pytest.raises(RuntimeError, match="only 2 CUDA"):
        _device.resolve_device("cuda:2")


def test_release_memory_empties_the_cache_of_the_devices_kind(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(0))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(1))
    for device in ("cpu", "mps", torch.device("cuda", 1)):
        _device.release_memory(device)
    assert emptied == [1, 0]


def test_free_memory_on_mps_is_metals_share_less_what_torch_holds(
    monkeypatch,
):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 3)
    assert _device.free_memory("mps") == 7
    assert _device.free_memory("cpu") is None


def _cuda_memory(monkeypatch, *, free, total, fraction, reserved, allocated):
    """Makes torch.cuda report the given memory, in bytes, on any device.

    Returns:
        The device indices each call was given, in order, as a list of
        (name, index) pairs.
    """
    calls = []

    def answer(name, value):
        def call(index):
            calls.append((name, index))
            return value

        return call

    monkeypatch.setattr(
        torch.cuda, "device", lambda index: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", answer("mem_get_info", (free, total))
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_per_process_memory_fraction",
        answer("fraction", fraction),
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", answer("reserved", reserved)
    )
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", answer("allocated", allocated)
    )
    return calls


def test_free_memory_on_cuda_reads_the_device_it_is_given(monkeypatch):
    calls = _cuda_memory(
        monkeypatch,
        free=60,
        total=100,
        fraction=1.0,
        reserved=30,
        allocated=30,
    )
    _device.free_memory("cuda:1")
    assert {index for _, index in calls} == {1}
    assert len(calls) == 4
    calls.clear()
    _device.free_memory("cuda")
    assert {index for _, index in calls} == {None}


def test_free_memory_on_cuda_without_a_cap_is_the_devices_free_memory(
    monkeypatch,
):
    _cuda_memory(
        monkeypatch,
        free=60,
        total=100,
        fraction=1.0,
        reserved=30,
        allocated=30,
    )
    assert _device.free_memory("cuda:0") == 60
    assert _device.free_memory("cuda") == 60


def test_free_memory_on_cuda_is_bounded_by_the_per_process_cap(monkeypatch):
    # The cap is 25 of 100 bytes and torch has reserved 10 of them, so 15
    # more can be allocated although the device has 80 free.
    _cuda_memory(
        monkeypatch,
        free=80,
        total=100,
        fraction=0.25,
        reserved=10,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 15


def test_free_memory_on_cuda_counts_memory_torch_holds_unused(monkeypatch):
    # Torch reserves 40 bytes and uses 10; its allocator reuses the other
    # 30, which the device counts as taken.
    _cuda_memory(
        monkeypatch,
        free=20,
        total=100,
        fraction=1.0,
        reserved=40,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 50
    # Under a cap of 30 bytes, only 20 more can be allocated.
    _cuda_memory(
        monkeypatch,
        free=20,
        total=100,
        fraction=0.3,
        reserved=40,
        allocated=10,
    )
    assert _device.free_memory("cuda:0") == 20


def test_free_memory_on_cuda_is_never_negative_past_the_cap(monkeypatch):
    # A cap lowered after torch allocated beyond it leaves nothing free.
    _cuda_memory(
        monkeypatch,
        free=50,
        total=100,
        fraction=0.2,
        reserved=40,
        allocated=40,
    )
    assert _device.free_memory("cuda:0") == 0


def test_only_the_device_modules_call_torch_cuda():
    # A backend that frees or measures memory through torch.cuda does
    # nothing, or fails, on MPS; _device dispatches on the device's kind.
    package = pathlib.Path(_device.__file__).parents[1]
    allowed = {"_device.py", "_weights.py"}
    callers = sorted(
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path.name not in allowed and "torch.cuda." in path.read_text()
    )
    assert callers == []


def test_memory_allowance_on_cuda_is_the_process_cap_whatever_is_free(
    monkeypatch,
):
    for free, allocated in ((80, 10), (5, 90)):
        _cuda_memory(
            monkeypatch,
            free=free,
            total=100,
            fraction=0.25,
            reserved=allocated,
            allocated=allocated,
        )
        assert _device.memory_allowance("cuda:0") == 25


def test_memory_allowance_is_metals_share_on_mps_and_none_on_a_cpu(
    monkeypatch,
):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10)
    assert _device.memory_allowance("mps") == 10
    assert _device.memory_allowance("cpu") is None


def _host_cache(monkeypatch, *, available, fails=False):
    """Records calls to torch's ``empty_host_cache``.

    Returns:
        A list that gains an item per call.
    """
    emptied = []

    def empty_host_cache():
        emptied.append(1)
        if fails:
            raise RuntimeError(
                "Cannot access accelerator device when none is available."
            )

    monkeypatch.setattr(
        torch.accelerator, "empty_host_cache", empty_host_cache, raising=False
    )
    monkeypatch.setattr(
        torch.accelerator, "is_available", lambda: available, raising=False
    )
    return emptied


def test_release_host_memory_empties_pinned_memory_only_beside_a_gpu(
    monkeypatch,
):
    emptied = _host_cache(monkeypatch, available=True)
    _device.release_host_memory("cpu")
    assert not emptied
    _device.release_host_memory("cuda:1")
    _device.release_host_memory(torch.device("mps"))
    assert emptied == [1, 1]


def test_release_host_memory_skips_a_gpu_device_with_no_accelerator_here(
    monkeypatch,
):
    # As a test that fakes a CUDA device on a machine without one.
    emptied = _host_cache(monkeypatch, available=False)
    _device.release_host_memory("cuda:0")
    assert not emptied


def test_release_host_memory_survives_a_release_that_fails(monkeypatch):
    emptied = _host_cache(monkeypatch, available=True, fails=True)
    _device.release_host_memory("cuda:0")
    assert emptied == [1]


def test_release_host_memory_does_nothing_on_a_torch_without_the_call(
    monkeypatch,
):
    monkeypatch.delattr(torch.accelerator, "empty_host_cache", raising=False)
    _device.release_host_memory("cuda:0")


def _props(monkeypatch, **flags):
    """Makes torch.cuda report device properties with the given flags."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(**flags),
    )


def test_only_a_discrete_cuda_gpu_has_memory_of_its_own(monkeypatch):
    _props(monkeypatch, is_integrated=False)
    assert _device.has_dedicated_memory("cuda:0")
    assert _device.has_dedicated_memory("cuda")
    assert not _device.has_dedicated_memory("cpu")
    assert not _device.has_dedicated_memory("mps")
    _props(monkeypatch, is_integrated=True)
    assert not _device.has_dedicated_memory("cuda:0")
    # A device whose properties do not say shares the system's memory.
    _props(monkeypatch)
    assert not _device.has_dedicated_memory("cuda:0")


def test_dedicated_memory_left_ignores_what_other_processes_hold(monkeypatch):
    _props(monkeypatch, is_integrated=False)
    for free in (80, 5):
        _cuda_memory(
            monkeypatch,
            free=free,
            total=100,
            fraction=0.5,
            reserved=20,
            allocated=10,
        )
        assert _device.dedicated_memory_left("cuda:0") == 40
    assert _device.dedicated_memory_left("cpu") is None
    _props(monkeypatch, is_integrated=True)
    assert _device.dedicated_memory_left("cuda:0") is None
