"""Stream-value gates that remove host enqueue latency from timing.

The gate stalls the compute stream behind a device-side flag so that the start
event, the workload, and the end event are all enqueued before any of them run.
The host then releases the flag, so the start->end window measures accelerator
execution time without host enqueue latency. The wait lives on a private stream
that the compute stream waits on via an event, so the workload's own kernel
launches never block on the host.

CUDA drives ``cuStreamWaitValue32`` / ``cuStreamWriteValue32`` through the CUDA
driver. NPU drives ``aclrtValueWait`` / ``aclrtValueWrite`` through AscendCL.
Gates own dedicated streams and a flag tensor, so each one is built at most once
per device and reused across measured iterations.
"""
from __future__ import annotations

import threading

from probing.timing.backend import backend, dev_name

CUDA_METHOD = "cuda_event_wait_value32_ffi"
NPU_METHOD = "npu_event_value_wait_ascendcl"


def _stream_handle(stream) -> int:
    return int(stream.cuda_stream)


def _npu_stream_handle(stream) -> int:
    return int(stream.npu_stream)


class CudaStreamValueGate:
    """Stream-value gate backed by libcuda via ctypes FFI."""

    method = CUDA_METHOD

    def __init__(self, torch, device: int):
        if backend(torch) != "cuda":
            raise RuntimeError("CudaStreamValueGate requires the CUDA backend")
        self._torch = torch
        self._device = device
        self._flag = torch.empty((), device=dev_name(device), dtype=torch.int32)
        self._wait_stream = torch.cuda.Stream(device=device)
        self._release_stream = torch.cuda.Stream(device=device)
        self._block_event = None

        from probing.timing import _cuda_runtime_ffi

        self._runtime = _cuda_runtime_ffi.load()
        probe_stream = torch.cuda.Stream(device=device)
        if not self._runtime.can_use_stream_mem_ops(
            device, _stream_handle(probe_stream), int(self._flag.data_ptr())
        ):
            try:
                probe_stream.synchronize()
            except Exception:
                pass
            raise RuntimeError(
                f"cuda:{device} does not support CUDA driver stream memory operations"
            )
        probe_stream.synchronize()

    def reset(self, stream) -> None:
        with self._torch.cuda.device(self._device), self._torch.cuda.stream(stream):
            self._flag.zero_()
        # Keep the host-side release write ordered after the reset memset.
        stream.synchronize()

    def block(self, stream, value: int = 1) -> None:
        self._runtime.wait_value32(
            _stream_handle(self._wait_stream), int(self._flag.data_ptr()), int(value)
        )
        self._block_event = self._torch.cuda.Event()
        self._block_event.record(self._wait_stream)
        stream.wait_event(self._block_event)

    def release(self, value: int = 1) -> None:
        self._runtime.write_value32(
            _stream_handle(self._release_stream),
            int(self._flag.data_ptr()),
            int(value),
        )


class NpuStreamValueGate:
    """Stream-value gate backed by AscendCL via ctypes FFI."""

    method = NPU_METHOD

    def __init__(self, torch, device: int):
        if backend(torch) != "npu":
            raise RuntimeError("NpuStreamValueGate requires the NPU backend")
        self._torch = torch
        self._device = device
        self._flag = torch.empty((), device=dev_name(device), dtype=torch.int64)
        self._wait_stream = torch.npu.Stream(device=device)
        self._release_stream = torch.npu.Stream(device=device)
        self._block_event = None

        from probing.timing import _ascendcl_ffi

        self._runtime = _ascendcl_ffi.load()
        probe_stream = torch.npu.Stream(device=device)
        if not self._runtime.can_use_stream_value_ops(
            device, _npu_stream_handle(probe_stream), int(self._flag.data_ptr())
        ):
            try:
                probe_stream.synchronize()
            except Exception:
                pass
            raise RuntimeError(
                f"npu:{device} does not support AscendCL stream value operations"
            )
        probe_stream.synchronize()

    def reset(self, stream) -> None:
        with self._torch.npu.device(self._device), self._torch.npu.stream(stream):
            self._flag.zero_()
        # Keep the host-side release write ordered after the reset memset.
        stream.synchronize()

    def block(self, stream, value: int = 1) -> None:
        self._runtime.wait_value(
            _npu_stream_handle(self._wait_stream), int(self._flag.data_ptr()), int(value)
        )
        self._block_event = self._torch.npu.Event()
        self._block_event.record(self._wait_stream)
        stream.wait_event(self._block_event)

    def release(self, value: int = 1) -> None:
        self._runtime.write_value(
            _npu_stream_handle(self._release_stream),
            int(self._flag.data_ptr()),
            int(value),
        )


StreamValueGate = CudaStreamValueGate

_GATE_CACHE: dict = {}
_GATE_CACHE_LOCK = threading.Lock()


def _new_gate(torch, device: int):
    bk = backend(torch)
    if bk == "cuda":
        return CudaStreamValueGate(torch, device)
    if bk == "npu":
        return NpuStreamValueGate(torch, device)
    raise RuntimeError("stream-value timing requires CUDA or NPU backend")


def acquire_gate(torch, device: int):
    """Return a cached stream-value gate, building it at most once per device."""
    key = (backend(torch), int(device))
    with _GATE_CACHE_LOCK:
        gate = _GATE_CACHE.get(key)
        if gate is None:
            gate = _new_gate(torch, device)
            _GATE_CACHE[key] = gate
        return gate
