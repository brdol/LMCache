# SPDX-License-Identifier: Apache-2.0
"""Synchronous ctypes binding for the Hygon HyFile/XDS library.

Only the surface used by the XDS L2 adapter is bound. The library is loaded
lazily by :class:`HyFile`, so importing this module is safe on hosts without
HyFile. Hygon's ``libhyfile.so`` exposes the synchronous ``hipFileRead`` /
``hipFileWrite`` API (there is no stream-ordered variant), so callers must run
it on worker threads.
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from typing import Optional
import ctypes
import os

_DEFAULT_LIBRARY_PATHS = (
    "/opt/hyhal/lib/libhyfile.so",
    "/usr/lib/libhyfile.so",
    "/usr/local/lib/libhyfile.so",
)
_SUCCESS = 0
_HANDLE_TYPE_OPAQUE_FD = 1
_RDMA_REGISTER = 1
_ERROR_BASE = 5000


class HyFileError(RuntimeError):
    """Raised when the HyFile driver reports an operation failure."""

    def __init__(self, operation: str, error_code: int, hip_error: int = 0) -> None:
        self.operation = operation
        self.error_code = error_code
        self.hip_error = hip_error
        detail = f"{operation} failed: HyFile error={error_code}"
        if hip_error:
            detail += f", HIP error={hip_error}"
        super().__init__(detail)


class _HyFileError(ctypes.Structure):
    _fields_ = [("err", ctypes.c_int), ("hip_err", ctypes.c_int)]


class _HandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("handle", ctypes.c_void_p)]


class _Descr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _HandleUnion),
        ("fs_ops", ctypes.c_void_p),
    ]


def _check(error: _HyFileError, operation: str) -> None:
    if error.err != _SUCCESS:
        raise HyFileError(operation, error.err, error.hip_err)


class HyFile:
    """Thin owner of ``libhyfile.so`` and its fd/handle registry."""

    def __init__(self, library_path: Optional[str] = None) -> None:
        """Load the library.

        Args:
            library_path: Explicit ``libhyfile.so`` path. When omitted,
                ``LMCACHE_XDS_LIBRARY_PATH`` and the standard Hygon install
                paths are tried.

        Raises:
            FileNotFoundError: If no library can be found.
        """
        self._path = self._resolve_library_path(library_path)
        self._lib = ctypes.CDLL(self._path)
        self._fds: dict[int, int] = {}
        self._declare_signatures()

    @staticmethod
    def _resolve_library_path(library_path: Optional[str]) -> str:
        if library_path:
            path = Path(library_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"HyFile library does not exist: {path}"
                )
            return str(path)
        env_path = os.getenv("LMCACHE_XDS_LIBRARY_PATH")
        if env_path:
            path = Path(env_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"LMCACHE_XDS_LIBRARY_PATH does not exist: {path}"
                )
            return str(path)
        for candidate in _DEFAULT_LIBRARY_PATHS:
            if Path(candidate).is_file():
                return candidate
        raise FileNotFoundError(
            "Cannot find libhyfile.so; set library_path or "
            "LMCACHE_XDS_LIBRARY_PATH"
        )

    def _declare_signatures(self) -> None:
        lib = self._lib
        lib.hipFileDriverOpen.argtypes = []
        lib.hipFileDriverOpen.restype = _HyFileError
        lib.hipFileDriverClose_v2.argtypes = []
        lib.hipFileDriverClose_v2.restype = _HyFileError
        lib.hipFileHandleRegister.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_Descr),
        ]
        lib.hipFileHandleRegister.restype = _HyFileError
        lib.hipFileHandleDeregister.argtypes = [ctypes.c_void_p]
        lib.hipFileHandleDeregister.restype = None
        lib.hipFileBufRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.hipFileBufRegister.restype = _HyFileError
        lib.hipFileBufDeregister.argtypes = [ctypes.c_void_p]
        lib.hipFileBufDeregister.restype = _HyFileError
        lib.hipFileRead.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        ]
        lib.hipFileRead.restype = ctypes.c_ssize_t
        lib.hipFileWrite.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        ]
        lib.hipFileWrite.restype = ctypes.c_ssize_t

    def driver_open(self) -> None:
        """Open the process-global HyFile driver."""
        _check(self._lib.hipFileDriverOpen(), "hipFileDriverOpen")

    def driver_close(self) -> None:
        """Close the HyFile driver."""
        _check(self._lib.hipFileDriverClose_v2(), "hipFileDriverClose_v2")

    def buffer_register(self, base_pointer: int, size: int) -> None:
        """Register a device (or page-aligned host) buffer for DMA."""
        _check(
            self._lib.hipFileBufRegister(
                ctypes.c_void_p(base_pointer),
                ctypes.c_size_t(size),
                ctypes.c_int(_RDMA_REGISTER),
            ),
            "hipFileBufRegister",
        )

    def buffer_deregister(self, base_pointer: int) -> None:
        """Deregister a buffer previously passed to :meth:`buffer_register`."""
        _check(
            self._lib.hipFileBufDeregister(ctypes.c_void_p(base_pointer)),
            "hipFileBufDeregister",
        )

    def handle_register(self, path: str | Path) -> int:
        """Open ``path`` with ``O_DIRECT`` and register its handle.

        Args:
            path: File to register.

        Returns:
            The opaque ``hipFileHandle_t`` value.

        Raises:
            OSError: If the file cannot be opened.
            HyFileError: If handle registration fails.
        """
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        descr = _Descr()
        descr.type = _HANDLE_TYPE_OPAQUE_FD
        descr.handle.fd = fd
        descr.fs_ops = None
        handle = ctypes.c_void_p()
        try:
            _check(
                self._lib.hipFileHandleRegister(
                    ctypes.byref(handle), ctypes.byref(descr)
                ),
                "hipFileHandleRegister",
            )
        except BaseException:
            os.close(fd)
            raise
        if handle.value is None:
            os.close(fd)
            raise HyFileError("hipFileHandleRegister returned a null handle", 0)
        self._fds[handle.value] = fd
        return handle.value

    def handle_deregister(self, handle: int) -> None:
        """Deregister a handle and close the fd opened for it."""
        self._lib.hipFileHandleDeregister(ctypes.c_void_p(handle))
        fd = self._fds.pop(handle, None)
        if fd is not None:
            os.close(fd)

    def read(
        self,
        handle: int,
        base_pointer: int,
        size: int,
        file_offset: int = 0,
        device_offset: int = 0,
    ) -> int:
        """Read ``size`` bytes from the handle into the registered buffer.

        Returns:
            Bytes read. A short count is returned unchanged so the caller can
            treat it as a miss.
        """
        result = self._lib.hipFileRead(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(base_pointer),
            ctypes.c_size_t(size),
            ctypes.c_ulonglong(file_offset),
            ctypes.c_ulonglong(device_offset),
        )
        return self._check_io(result, "hipFileRead")

    def write(
        self,
        handle: int,
        base_pointer: int,
        size: int,
        file_offset: int = 0,
        device_offset: int = 0,
    ) -> int:
        """Write ``size`` bytes from the registered buffer to the handle."""
        result = self._lib.hipFileWrite(
            ctypes.c_void_p(handle),
            ctypes.c_void_p(base_pointer),
            ctypes.c_size_t(size),
            ctypes.c_ulonglong(file_offset),
            ctypes.c_ulonglong(device_offset),
        )
        return self._check_io(result, "hipFileWrite")

    @staticmethod
    def _check_io(result: int, operation: str) -> int:
        if result >= 0:
            return result
        code = abs(result)
        if code > _ERROR_BASE:
            raise HyFileError(operation, code)
        raise OSError(code, os.strerror(code))
