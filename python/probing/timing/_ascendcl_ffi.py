"""ctypes bridge for AscendCL stream value operations.

Used by the NPU stream-value gate. Loads ``libascendcl`` directly and exposes
``aclrtValueWait`` / ``aclrtValueWrite`` so the host can stall and release a
device-side flag without compiling an extension.
"""
from __future__ import annotations

import ctypes
import threading

_LOCK = threading.Lock()
_RUNTIME = None

ACL_SUCCESS = 0
ACL_STREAM_WAIT_VALUE_GEQ = 0
ACL_VALUE_WRITE_DEFAULT = 0


def _driver_library():
    """Load the AscendCL runtime library."""
    for name in ("libascendcl.so", "libascendcl.so.1"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("failed to load libascendcl.so")


def _symbol(handle, name: str):
    sym = getattr(handle, name, None)
    if sym is None:
        raise RuntimeError(f"{name} is not available in the AscendCL library")
    return sym


class AscendClRuntimeApi:
    """Small typed wrapper around the AscendCL runtime C ABI."""

    def __init__(self):
        self._lib = _driver_library()
        self._bind()

    def _bind(self) -> None:
        self._aclrt_get_last_error = getattr(self._lib, "aclGetRecentErrMsg", None)
        if self._aclrt_get_last_error is not None:
            self._aclrt_get_last_error.argtypes = []
            self._aclrt_get_last_error.restype = ctypes.c_char_p

        self._aclrt_set_device = _symbol(self._lib, "aclrtSetDevice")
        self._aclrt_set_device.argtypes = [ctypes.c_int32]
        self._aclrt_set_device.restype = ctypes.c_int

        self._aclrt_value_write = _symbol(self._lib, "aclrtValueWrite")
        self._aclrt_value_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self._aclrt_value_write.restype = ctypes.c_int

        self._aclrt_value_wait = _symbol(self._lib, "aclrtValueWait")
        self._aclrt_value_wait.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self._aclrt_value_wait.restype = ctypes.c_int

    def _check(self, result: int, op: str) -> None:
        if result == ACL_SUCCESS:
            return

        parts = [f"{op} failed", f"({result})"]
        if self._aclrt_get_last_error is not None:
            message = self._aclrt_get_last_error()
            if message:
                parts.append(message.decode("utf-8", "replace"))
        raise RuntimeError(": ".join(parts))

    def set_device(self, device: int) -> None:
        self._check(self._aclrt_set_device(int(device)), "aclrtSetDevice")

    def wait_value(self, stream_handle: int, ptr: int, value: int) -> None:
        self._check(
            self._aclrt_value_wait(
                ctypes.c_void_p(int(ptr)),
                ctypes.c_uint64(int(value)),
                ctypes.c_uint32(ACL_STREAM_WAIT_VALUE_GEQ),
                ctypes.c_void_p(int(stream_handle)),
            ),
            "aclrtValueWait",
        )

    def write_value(self, stream_handle: int, ptr: int, value: int) -> None:
        self._check(
            self._aclrt_value_write(
                ctypes.c_void_p(int(ptr)),
                ctypes.c_uint64(int(value)),
                ctypes.c_uint32(ACL_VALUE_WRITE_DEFAULT),
                ctypes.c_void_p(int(stream_handle)),
            ),
            "aclrtValueWrite",
        )

    def can_use_stream_value_ops(
        self,
        device: int,
        stream_handle: int,
        ptr: int,
    ) -> bool:
        """Probe stream value ops on a private stream.

        The write is queued before the wait, so an unsupported wait cannot leave
        the stream blocked forever.
        """
        try:
            self.set_device(device)
            self.write_value(stream_handle, ptr, 1)
            self.wait_value(stream_handle, ptr, 1)
        except RuntimeError:
            return False
        return True


def load() -> AscendClRuntimeApi:
    """Return a process-wide AscendCL runtime wrapper."""
    global _RUNTIME
    with _LOCK:
        if _RUNTIME is None:
            _RUNTIME = AscendClRuntimeApi()
        return _RUNTIME
