# SPDX-License-Identifier: Apache-2.0
"""XDS/ParaStor POSIX L2 adapter for the LMCache MP data path.

One file per ``ObjectKey`` with in-place overwrite and an optional HyFile
direct-read path. File naming and layout match ``fs_l2_adapter``.
"""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
    as_completed,
)
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Sequence
import asyncio
import ctypes
import os
import threading
import time

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.internal_api import L2AdapterListener
    from lmcache.v1.memory_management import MemoryObj

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.eviction import L2EvictionPolicy
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
    _filename_to_object_key,
    _object_key_to_filename,
    _readinto_full,
)

logger = init_logger(__name__)

_GIB = 1 << 30
_MAX_SUBDIRS = 65_536
_SCAN_WORKERS = 4
_SCAN_INFLIGHT = 512
_SCAN_CALLBACK_BATCH = 256
_ALIGNMENT = 4096
_DIRECT_SIZES_MAX = 4096
_DIRECT_READ_TIMEOUT_DEFAULT_S = 3
_DIRECT_READ_TIMEOUT_MAX_S = 24 * 60 * 60


class XDSL2AdapterConfig(L2AdapterConfigBase):
    """Configuration for the XDS/ParaStor adapter."""

    def __init__(
        self,
        base_path: str,
        mode: str = "local",
        use_odirect: bool = False,
        use_index: bool = True,
        subdir_levels: int = 0,
        subdir_chars: int = 0,
        max_capacity_gb: float = 0.0,
        num_workers: int = 32,
        direct_read: bool = False,
        direct_write: bool = False,
        direct_read_timeout_s: int = _DIRECT_READ_TIMEOUT_DEFAULT_S,
        library_path: Optional[str] = None,
        read_ahead_size: Optional[int] = None,
    ) -> None:
        """Initialize an XDS adapter config.

        Args:
            base_path: Root directory of the KV cache on the mounted storage.
            mode: ``"local"`` (index + eviction + scan) or ``"remote"``
                (storage-owned eviction, no index/scan).
            use_odirect: Use ``O_DIRECT`` for host reads and writes when the
                transfer length is block aligned.
            use_index: Consult the in-memory key index first in local lookup.
            subdir_levels: Number of fan-out directory levels (0-3).
            subdir_chars: Hex characters per fan-out level (0-3).
            max_capacity_gb: Local capacity limit in GiB; ``0`` means
                unbounded.
            num_workers: Worker threads for file I/O.
            direct_read: Request the HyFile direct-read path.
            direct_write: Direct-write configuration flag.
            direct_read_timeout_s: Direct-read deadline in whole seconds;
                must be in [1, 86400].
            library_path: Optional ``libhyfile.so`` override.
            read_ahead_size: Optional readahead probe size for host loads.
        """
        self.base_path = base_path
        self.mode = mode
        self.use_odirect = use_odirect
        self.use_index = use_index
        self.subdir_levels = subdir_levels
        self.subdir_chars = subdir_chars
        self.max_capacity_gb = max_capacity_gb
        self.num_workers = num_workers
        self.direct_read = direct_read
        self.direct_write = direct_write
        self.direct_read_timeout_s = direct_read_timeout_s
        self.library_path = library_path
        self.read_ahead_size = read_ahead_size

    @classmethod
    def from_dict(cls, d: dict) -> "XDSL2AdapterConfig":
        """Parse and validate an adapter JSON spec."""
        base_path = d.get("base_path")
        if not isinstance(base_path, str) or not base_path:
            raise ValueError("base_path must be a non-empty string")

        mode = d.get("mode", "local")
        if mode not in ("local", "remote"):
            raise ValueError("mode must be 'local' or 'remote'")

        def _bool(name: str, default: bool) -> bool:
            value = d.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")
            return value

        def _small_int(name: str, default: int) -> int:
            value = d.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if not 0 <= value <= 3:
                raise ValueError(f"{name} must be in [0, 3]")
            return value

        subdir_levels = _small_int("subdir_levels", 0)
        subdir_chars = _small_int("subdir_chars", 0)
        if subdir_levels == 0 and subdir_chars != 0:
            raise ValueError("subdir_chars must be 0 when subdir_levels is 0")
        if subdir_levels > 0 and subdir_chars == 0:
            raise ValueError("subdir_chars must be 1-3 when subdir_levels > 0")
        if 16 ** (subdir_levels * subdir_chars) > _MAX_SUBDIRS:
            raise ValueError(
                "16^(subdir_levels*subdir_chars) must not exceed "
                f"{_MAX_SUBDIRS}"
            )

        max_capacity_gb = d.get("max_capacity_gb", 0.0)
        if isinstance(max_capacity_gb, bool) or not isinstance(
            max_capacity_gb, (int, float)
        ):
            raise ValueError("max_capacity_gb must be a number")
        if max_capacity_gb < 0:
            raise ValueError("max_capacity_gb must be >= 0")

        num_workers = cls._validate_num_workers(d.get("num_workers", 32))

        direct_read_timeout_s = d.get(
            "direct_read_timeout_s", _DIRECT_READ_TIMEOUT_DEFAULT_S
        )
        if isinstance(direct_read_timeout_s, bool) or not isinstance(
            direct_read_timeout_s, int
        ):
            raise ValueError("direct_read_timeout_s must be an integer")
        if not 1 <= direct_read_timeout_s <= _DIRECT_READ_TIMEOUT_MAX_S:
            raise ValueError(
                "direct_read_timeout_s must be in [1, "
                f"{_DIRECT_READ_TIMEOUT_MAX_S}]"
            )

        library_path = d.get("library_path")
        if library_path is not None and not isinstance(library_path, str):
            raise ValueError("library_path must be a string")

        read_ahead_size = d.get("read_ahead_size")
        if read_ahead_size is not None:
            if (
                isinstance(read_ahead_size, bool)
                or not isinstance(read_ahead_size, int)
                or read_ahead_size <= 0
            ):
                raise ValueError("read_ahead_size must be a positive integer")

        return cls(
            base_path=base_path,
            mode=mode,
            use_odirect=_bool("use_odirect", False),
            use_index=_bool("use_index", True),
            subdir_levels=subdir_levels,
            subdir_chars=subdir_chars,
            max_capacity_gb=float(max_capacity_gb),
            num_workers=num_workers,
            direct_read=_bool("direct_read", False),
            direct_write=_bool("direct_write", False),
            direct_read_timeout_s=direct_read_timeout_s,
            library_path=library_path,
            read_ahead_size=read_ahead_size,
        )

    @classmethod
    def help(cls) -> str:
        """Return the configuration field help text."""
        return (
            "XDS/ParaStor L2 adapter config fields:\n"
            "- base_path (str, required): mounted KV cache directory\n"
            "- mode (str): 'local' (default) or 'remote'\n"
            "- use_odirect (bool): host I/O with O_DIRECT when aligned\n"
            "- use_index (bool): local lookup index (default true)\n"
            "- subdir_levels / subdir_chars (int): fan-out layout, 0-3 each\n"
            "- max_capacity_gb (float): local capacity cap, 0 = unbounded\n"
            "- num_workers (int): file I/O workers (default 32)\n"
            "- direct_read (bool): request HyFile GPU direct read\n"
            "- direct_write (bool): direct-write configuration flag\n"
            "- direct_read_timeout_s (int): whole-second direct-read deadline\n"
            "- library_path (str): optional libhyfile.so path\n"
            "- read_ahead_size (int): optional host readahead probe"
        )


class DirectReadRegistration:
    """A GPU bank registered with hipFile.

    The owning cache context keeps this token for the bank's lifetime and calls
    :meth:`close` before destroying the bank. The token does not keep the
    tensor alive; the context owns it.
    """

    __slots__ = (
        "base_ptr",
        "size",
        "owns_buffer",
        "_adapter",
        "_closed",
        "_lock",
    )

    def __init__(
        self,
        base_ptr: int,
        size: int,
        adapter: "XDSL2Adapter",
        owns_buffer: bool = True,
    ) -> None:
        self.base_ptr = base_ptr
        self.size = size
        self.owns_buffer = owns_buffer
        self._adapter = adapter
        self._closed = False
        self._lock = threading.Lock()

    def close(self) -> None:
        """Deregister the bank. Idempotent and safe from the context thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._adapter.deregister_direct_bank(self)


class XDSL2Adapter(FSL2Adapter):
    """POSIX L2 adapter with XDS write semantics and optional HyFile reads."""

    _DELETE_CONCURRENCY = 64

    def __init__(self, config: XDSL2AdapterConfig) -> None:
        """Initialize the XDS adapter.

        Args:
            config: Parsed XDS adapter configuration.

        Raises:
            ValueError: If a remote adapter carries an eviction config.
        """
        if config.mode == "remote":
            if getattr(config, "eviction_config", None) is not None:
                raise ValueError("eviction is not supported in remote mode")
            if config.max_capacity_gb > 0:
                logger.warning(
                    "XDS remote mode ignores max_capacity_gb=%s",
                    config.max_capacity_gb,
                )
            if config.use_index:
                logger.warning("XDS remote mode ignores use_index=true")
        if config.direct_write:
            logger.warning("XDS direct_write is not implemented; ignoring")

        self._xds_config = config
        self._mode = config.mode
        self._use_index = config.use_index and config.mode == "local"
        self._subdir_levels = config.subdir_levels
        self._subdir_chars = config.subdir_chars
        self._num_workers = config.num_workers
        self._io_window = config.num_workers
        self._key_sizes: dict[ObjectKey, int] = {}
        self._created_dirs: set[Path] = set()

        # Scan state. Mutated by the coordinator thread only for the stop /
        # in-progress flags; batches are applied on the adapter event loop.
        self._scan_thread: Optional[threading.Thread] = None
        self._scan_stop = threading.Event()
        self._scan_pool: Optional[ThreadPoolExecutor] = None
        self._scan_lock = threading.Lock()
        self._scan_in_progress = False
        self._scan_started_at = 0.0
        self._scan_finished_at = 0.0
        self._scan_duration = 0.0
        self._scan_entries = 0
        self._scan_bytes = 0
        self._scan_skipped = 0
        self._scan_error = ""

        self._direct_requested = config.direct_read
        self._direct_read_timeout_s = config.direct_read_timeout_s
        self._direct_read_active = False
        self._unaligned_read_ok = False
        self._driver_ready = False
        self._direct_failures = 0
        self._direct_reads = 0
        self._direct_timeouts = 0
        self._direct_banks: dict[int, int] = {}
        self._direct_lock = threading.Lock()
        # bank base -> registered ranges. Driver concurrency is per range:
        # disjoint ranges are safe, overlapping ones are rejected. Reads
        # address the range containing the target.
        self._direct_ranges: dict[int, list[tuple[int, int]]] = {}
        self._direct_inflight = threading.BoundedSemaphore(
            max(1, config.num_workers // 2)
        )
        # base_ptr -> number of still-running hipFileRead futures. A bank in
        # this map is not reusable until the count reaches zero.
        self._quarantined_banks: dict[int, int] = {}
        self._hyfile: Optional["_HyFile"] = None
        self._direct_sizes: OrderedDict[ObjectKey, int] = OrderedDict()
        self._direct_rank_available: dict[tuple[str, int, int], bool] = {}

        capacity = (
            int(config.max_capacity_gb * _GIB) if config.mode == "local" else 0
        )
        fs_config = FSL2AdapterConfig(
            base_path=config.base_path,
            relative_tmp_dir=None,
            read_ahead_size=config.read_ahead_size,
            use_odirect=config.use_odirect,
        )
        self._io_pool = ThreadPoolExecutor(
            max_workers=config.num_workers,
            thread_name_prefix="xds-io",
        )
        super().__init__(
            fs_config,
            max_capacity_bytes=capacity,
            io_pool=self._io_pool,
        )

        if self._direct_requested:
            self._init_direct_read()

        logger.info(
            "Initialized XDSL2Adapter mode=%s base_path=%s use_index=%s "
            "subdir=%dx%d num_workers=%d capacity=%d direct_requested=%s "
            "direct_active=%s",
            self._mode,
            self._base_path,
            self._use_index,
            self._subdir_levels,
            self._subdir_chars,
            self._num_workers,
            capacity,
            self._direct_requested,
            self._direct_read_active,
        )

    # ------------------------------------------------------------------
    # Path mapping
    # ------------------------------------------------------------------

    def _key_to_path(self, key: ObjectKey) -> Path:
        """Return the sharded path for ``key``."""
        name = _object_key_to_filename(key)
        if self._subdir_levels == 0:
            return self._base_path / name
        digest = key.chunk_hash.hex()
        chars = self._subdir_chars
        parts = [
            digest[i * chars : (i + 1) * chars]
            for i in range(self._subdir_levels)
        ]
        return self._base_path.joinpath(*parts, name)

    async def _ensure_dir(self, path: Path) -> None:
        """Create ``path`` once, retrying once after an external removal."""
        if path in self._created_dirs:
            return
        try:
            await self._loop.run_in_executor(
                self._io_pool, os.makedirs, path, 0o755, True
            )
        except FileNotFoundError:
            self._created_dirs.discard(path)
            await self._loop.run_in_executor(
                self._io_pool, os.makedirs, path, 0o755, True
            )
        self._created_dirs.add(path)

    # ------------------------------------------------------------------
    # Key table helpers (event loop thread only)
    # ------------------------------------------------------------------

    def _pop_key(self, key: ObjectKey) -> Optional[int]:
        """Remove and return the recorded size for ``key``."""
        return self._key_sizes.pop(key, None)

    def _contains_key(self, key: ObjectKey) -> bool:
        """Return whether ``key`` is in the local index."""
        return key in self._key_sizes

    def _commit_store(self, key: ObjectKey, size: int) -> None:
        """Record a successful store and update usage/LRU accounting."""
        old = self._key_sizes.get(key)
        try:
            if old is None:
                self._notify_keys_stored([key], [size])
            elif old == size:
                self._notify_keys_stored([key], [0])
            elif size > old:
                self._notify_keys_stored([key], [size - old])
        except Exception:
            logger.exception("XDS store accounting failed: %s", key)
        finally:
            if old is None or size != old:
                self._key_sizes[key] = size

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    @staticmethod
    def _unlink_quiet(path: Path) -> None:
        """Best-effort unlink used to clean up a failed write."""
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("XDS cleanup failed: %s", path, exc_info=True)

    @staticmethod
    def _buffer_address(buf: bytes | bytearray | memoryview) -> int:
        """Return the host address of ``buf``, or 0 when unavailable."""
        try:
            return ctypes.addressof(ctypes.c_char.from_buffer(buf))
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _odirect_ok(cls, buf: bytes | bytearray | memoryview, bs: int) -> bool:
        """O_DIRECT needs both the length and the address block aligned."""
        return (
            bs > 0
            and len(buf) % bs == 0
            and cls._buffer_address(buf) % bs == 0
        )

    @staticmethod
    def _write_all(fd: int, buf: memoryview) -> None:
        """Write the whole buffer, raising on a short write."""
        offset = 0
        while offset < len(buf):
            written = os.write(fd, buf[offset:])
            if written <= 0:
                raise OSError(f"short write at {offset}/{len(buf)}")
            offset += written

    def _write_ow_sync(self, path: Path, buf: bytes | memoryview) -> None:
        """Overwrite ``path`` with ``buf`` without ``O_TRUNC``.

        The file is opened without truncation, the full object is written, and
        only then is the length clamped with ``ftruncate``. This keeps the
        prefix intact if a concurrent writer is interrupted mid-file.

        Args:
            path: Final object path.
            buf: Object bytes.

        Raises:
            OSError: If open/write/truncate fails. A partially written target
                is unlinked on a best-effort basis.
        """
        view = memoryview(buf)
        do_odirect = self._use_odirect and self._odirect_ok(
            view, self._os_disk_bs
        )
        flags = os.O_CREAT | os.O_WRONLY
        if do_odirect:
            flags |= getattr(os, "O_DIRECT", 0)
        fd = os.open(path, flags, 0o644)
        try:
            if do_odirect:
                written = os.write(fd, view)
                if written != len(view):
                    raise OSError(f"short O_DIRECT write {written}/{len(view)}")
            else:
                self._write_all(fd, view)
            os.ftruncate(fd, len(view))
            os.close(fd)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            self._unlink_quiet(path)
            raise

    async def _execute_store(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: int,
    ) -> None:
        """Write all keys, allowing per-key failures and bounded parallelism."""
        sem = asyncio.Semaphore(self._io_window)

        async def _store_one(key: ObjectKey, obj: MemoryObj) -> tuple[ObjectKey, int]:
            async with sem:
                path = self._key_to_path(key)
                buf = obj.byte_array
                size = len(buf)
                await self._ensure_dir(path.parent)
                await self._loop.run_in_executor(
                    self._io_pool, self._write_ow_sync, path, buf
                )
                return key, size

        results = await asyncio.gather(
            *(_store_one(k, o) for k, o in zip(keys, objects, strict=True)),
            return_exceptions=True,
        )

        success = True
        bytes_written = 0
        for key, result in zip(keys, results, strict=True):
            if isinstance(result, BaseException):
                success = False
                logger.error("XDS store failed: %s", key, exc_info=result)
                continue
            stored_key, size = result
            bytes_written += size
            if self._mode == "local":
                self._commit_store(stored_key, size)

        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(
                success, bytes_written
            )
        self._store_efd.notify()

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    async def _execute_lookup(self, keys: list[ObjectKey], task_id: int) -> None:
        """Resolve keys from the index and stat the misses in parallel."""
        bitmap = Bitmap(len(keys))
        misses: list[tuple[int, ObjectKey]] = []
        for i, key in enumerate(keys):
            if (
                self._mode == "local"
                and self._use_index
                and self._contains_key(key)
            ):
                bitmap.set(i)
                continue
            misses.append((i, key))

        sem = asyncio.Semaphore(self._io_window)

        async def _stat_one(idx: int, key: ObjectKey) -> tuple[int, bool, int]:
            async with sem:
                path = self._key_to_path(key)
                try:
                    st = await asyncio.get_running_loop().run_in_executor(
                        self._io_pool, os.stat, path
                    )
                except FileNotFoundError:
                    return idx, False, 0
                except OSError:
                    logger.warning("XDS lookup stat failed: %s", path)
                    return idx, False, 0
                return idx, True, st.st_size

        results = await asyncio.gather(
            *(_stat_one(i, k) for i, k in misses), return_exceptions=True
        )
        for miss, result in zip(misses, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("XDS lookup failed: %s", miss[1], exc_info=result)
                continue
            idx, hit, size = result
            if not hit:
                continue
            bitmap.set(idx)
            # Remote lookup size hint for direct-read eligibility.
            if self._direct_read_active and self._mode == "remote":
                self._direct_sizes[miss[1]] = size
                self._direct_sizes.move_to_end(miss[1])
                while len(self._direct_sizes) > _DIRECT_SIZES_MAX:
                    self._direct_sizes.popitem(last=False)

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
        self._lookup_efd.notify()

    # ------------------------------------------------------------------
    # Load (host path)
    # ------------------------------------------------------------------

    def _read_one_sync(self, path: Path, buf: bytearray | memoryview) -> bool:
        """Read exactly ``len(buf)`` bytes; short reads are a miss."""
        expected = len(buf)
        try:
            if self._use_odirect and self._odirect_ok(buf, self._os_disk_bs):
                return self._read_with_odirect(path, buf) == expected
            with open(path, "rb", buffering=0) as f:
                return _readinto_full(f, buf) == expected
        except FileNotFoundError:
            return False
        except Exception:
            logger.exception("XDS load failed: %s", path)
            return False

    async def _execute_load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: int,
    ) -> None:
        """Load host buffers with one worker call per key."""
        bitmap = Bitmap(len(keys))
        sem = asyncio.Semaphore(self._io_window)

        async def _load_one(
            idx: int, key: ObjectKey, obj: MemoryObj
        ) -> tuple[int, bool]:
            async with sem:
                ok = await self._loop.run_in_executor(
                    self._io_pool,
                    self._read_one_sync,
                    self._key_to_path(key),
                    obj.byte_array,
                )
                return idx, ok

        results = await asyncio.gather(
            *(_load_one(i, k, o) for i, (k, o) in enumerate(zip(keys, objects))),
            return_exceptions=True,
        )
        loaded: list[ObjectKey] = []
        for key, result in zip(keys, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("XDS load failed: %s", key, exc_info=result)
                continue
            idx, ok = result
            if ok:
                bitmap.set(idx)
                loaded.append(key)
        if loaded:
            self._notify_keys_accessed(loaded)

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
        self._load_efd.notify()

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def _execute_delete(self, keys: list[ObjectKey]) -> None:
        """Unlink keys concurrently; account only what was in the table."""
        sem = asyncio.Semaphore(min(self._DELETE_CONCURRENCY, self._num_workers))

        async def _one(key: ObjectKey) -> None:
            path = self._key_to_path(key)
            missing = False
            async with sem:
                try:
                    await self._loop.run_in_executor(self._io_pool, os.unlink, path)
                except FileNotFoundError:
                    missing = True
                except OSError:
                    logger.exception("XDS delete failed: %s", path)
                    return

            if self._mode != "local":
                return
            size = self._pop_key(key)
            if size is not None:
                self._notify_keys_deleted([key], [size])
            elif missing:
                self._notify_keys_deleted([key], [0])

        await asyncio.gather(*(_one(k) for k in keys))

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete keys and wait for the completion (bounded by a timeout).

        The coroutine keeps running on timeout and performs its own
        notification; the timeout only prevents the caller from blocking
        forever.
        """
        if not keys:
            return
        coro = self._execute_delete(keys)
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()
            logger.warning("XDS delete after close; ignoring")
            return
        try:
            fut.result(timeout=30.0)
        except FuturesTimeoutError:
            logger.warning("XDS delete timed out; coroutine continues")
        except Exception:
            logger.exception("XDS delete failed")

    # ------------------------------------------------------------------
    # Startup scan
    # ------------------------------------------------------------------

    def register_listener(self, listener: L2AdapterListener) -> None:
        """Register a listener and start the scan when eviction is wired."""
        super().register_listener(listener)
        if (
            self._mode == "local"
            and isinstance(listener, L2EvictionPolicy)
            and self._scan_thread is None
        ):
            self._start_scan()

    def _start_scan(self) -> None:
        """Start the one-shot background scan (idempotent)."""
        with self._scan_lock:
            if self._scan_thread is not None:
                return
            self._scan_pool = ThreadPoolExecutor(
                max_workers=_SCAN_WORKERS,
                thread_name_prefix="xds-scan",
            )
            self._scan_in_progress = True
            self._scan_started_at = time.time()
            self._scan_stop.clear()
            self._scan_thread = threading.Thread(
                target=self._scan_loop,
                name="xds-scan-coordinator",
                daemon=True,
            )
            self._scan_thread.start()

    def _walk_entries(self) -> Iterator[tuple[Path, str]]:
        """Yield ``(path, filename)`` for every file below the base path."""
        for root, _dirs, files in os.walk(self._base_path):
            for name in files:
                yield Path(root) / name, name

    @staticmethod
    def _stat_one(path: Path) -> Optional[int]:
        """Return the file size, or ``None`` when it vanished."""
        try:
            return os.stat(path, follow_symlinks=False).st_size
        except FileNotFoundError:
            return None
        except Exception:
            logger.warning("XDS scan stat failed: %s", path, exc_info=True)
            return None

    def _submit_scan_batch(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Hand a batch back to the adapter event loop."""
        try:
            self._loop.call_soon_threadsafe(
                self._apply_scan_batch, keys[:], sizes[:]
            )
        except RuntimeError:
            self._scan_stop.set()

    def _collect_scan_results(
        self,
        pending: Mapping[Future, ObjectKey],
        batch_keys: list[ObjectKey],
        batch_sizes: list[int],
    ) -> None:
        """Drain completed stat futures and emit 256-key callback batches."""
        for fut in as_completed(pending):
            size = fut.result()
            if size is None:
                continue
            batch_keys.append(pending[fut])
            batch_sizes.append(size)
            if len(batch_keys) >= _SCAN_CALLBACK_BATCH:
                self._submit_scan_batch(batch_keys, batch_sizes)
                batch_keys.clear()
                batch_sizes.clear()

    def _scan_loop(self) -> None:
        """Walk the tree, stat files concurrently, and publish new keys."""
        started = time.monotonic()
        batch_keys: list[ObjectKey] = []
        batch_sizes: list[int] = []
        pending: dict[Future, ObjectKey] = {}
        pool = self._scan_pool
        try:
            for path, name in self._walk_entries():
                if self._scan_stop.is_set():
                    return
                key = _filename_to_object_key(name)
                if key is None:
                    continue
                if path != self._key_to_path(key):
                    self._scan_skipped += 1
                    continue
                if pool is None:
                    return
                pending[pool.submit(self._stat_one, path)] = key
                if len(pending) >= _SCAN_INFLIGHT:
                    self._collect_scan_results(
                        pending, batch_keys, batch_sizes
                    )
                    pending.clear()
            if pending:
                self._collect_scan_results(pending, batch_keys, batch_sizes)
                pending.clear()
            if batch_keys:
                self._submit_scan_batch(batch_keys, batch_sizes)
        except Exception:
            self._scan_error = "scan_failed"
            logger.exception("XDS startup scan failed")
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            self._scan_duration = time.monotonic() - started
            self._scan_finished_at = time.time()
            self._scan_in_progress = False
            logger.info(
                "XDS startup scan finished: %d entries, %d bytes, %d skipped "
                "in %.2fs",
                self._scan_entries,
                self._scan_bytes,
                self._scan_skipped,
                self._scan_duration,
            )

    def _apply_scan_batch(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Insert scanned keys on the event loop; notify only new ones."""
        for key, size in zip(keys, sizes, strict=True):
            if key in self._key_sizes:
                continue
            try:
                self._notify_keys_stored([key], [size])
            except Exception:
                self._scan_error = "notify_failed"
                logger.exception("XDS scan notify failed: %s", key)
            self._key_sizes.setdefault(key, size)
            self._scan_entries += 1
            self._scan_bytes += size

    # ------------------------------------------------------------------
    # Direct read
    # ------------------------------------------------------------------

    def _init_direct_read(self) -> None:
        """Open the HyFile driver and create the direct-read worker pool.

        The mount is probed when the first GPU bank is registered.
        """
        try:
            from lmcache.v1.gpu_connector._hyfile import HyFile

            hyfile = HyFile(self._xds_config.library_path)
            hyfile.driver_open()
            self._hyfile = hyfile
            self._driver_ready = True
            logger.info(
                "XDS HyFile driver ready on %s; direct read will be probed "
                "at first bank registration",
                self._base_path,
            )
        except Exception:
            logger.warning(
                "XDS HyFile driver unavailable; falling back to host I/O",
                exc_info=True,
            )
            self._driver_ready = False

    def _probe_direct_bank(self, base_ptr: int) -> None:
        """Verify handle registration and a read into a registered range.

        Args:
            base_ptr: Device base of a range that has just been registered.

        Raises:
            Exception: If the mount cannot register a handle or the read comes
                back short.
        """
        if self._hyfile is None:
            raise RuntimeError("HyFile driver is not open")
        probe = self._base_path / f".xds_direct_probe.{os.getpid()}.{id(self)}"
        size = _ALIGNMENT
        try:
            fd = os.open(probe, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.write(fd, b"\0" * size)
                os.fsync(fd)
            finally:
                os.close(fd)
            handle = self._hyfile.handle_register(probe)
            try:
                read = self._hyfile.read(handle, base_ptr, size, 0, 0)
            finally:
                self._hyfile.handle_deregister(handle)
            if read != size:
                raise OSError(f"direct probe short read {read}/{size}")
        finally:
            try:
                os.unlink(probe)
            except OSError:
                pass

    def _probe_unaligned_read(self, ranges: list[tuple[int, int]]) -> None:
        """Probe whether this mount accepts a non-4 KiB read length.

        The registered buffer range is 4 KiB aligned; the ``hipFileRead``
        length is the object's real size. If the mount rejects an unaligned
        length, unaligned object groups remain on the host path.

        Args:
            ranges: Registered ``(base, length)`` ranges for the bank.
        """
        if self._hyfile is None or self._unaligned_read_ok:
            return
        size = _ALIGNMENT + _ALIGNMENT // 2
        base_ptr = next(
            (base for base, length in ranges if length >= size), None
        )
        if base_ptr is None:
            logger.info(
                "XDS unaligned direct-read probe skipped on %s: no range >= %d",
                self._base_path,
                size,
            )
            return
        probe = (
            self._base_path
            / f".xds_direct_unaligned_probe.{os.getpid()}.{id(self)}"
        )
        try:
            fd = os.open(probe, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.write(fd, b"\0" * size)
                os.fsync(fd)
            finally:
                os.close(fd)
            handle = self._hyfile.handle_register(probe)
            try:
                read = self._hyfile.read(handle, base_ptr, size, 0, 0)
            finally:
                self._hyfile.handle_deregister(handle)
            if read != size:
                raise OSError(
                    f"direct unaligned probe short read {read}/{size}"
                )
            self._unaligned_read_ok = True
            logger.info(
                "XDS unaligned direct reads enabled on %s", self._base_path
            )
        except Exception:
            logger.warning(
                "XDS unaligned direct reads unavailable on %s; "
                "unaligned object groups will use host I/O",
                self._base_path,
                exc_info=True,
            )
        finally:
            try:
                os.unlink(probe)
            except OSError:
                pass

    @property
    def direct_read_active(self) -> bool:
        """Whether a bank probe has validated the direct-read path."""
        return self._direct_read_active

    def uses_l1_lease(self) -> bool:
        """XDS load/store resources use non-TTL L1 lease pins."""
        return True

    def set_direct_rank_available(
        self,
        model_name: str,
        world_size: int,
        kv_rank: int,
        available: bool,
    ) -> None:
        """Record per-rank direct-read availability from a GPU context."""
        self._direct_rank_available[(model_name, world_size, kv_rank)] = available

    def direct_rank_available(self, key: ObjectKey) -> bool:
        """Whether ``key``'s rank currently has a usable direct context."""
        rank = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
        return self._direct_rank_available.get(
            (key.model_name, rank, key.kv_rank), False
        )

    def supports_direct_read(self) -> bool:
        """Return whether direct reads were requested and the driver opened."""
        return self._direct_requested and self._driver_ready

    def filter_direct_readable(
        self,
        keys: Sequence[ObjectKey],
        group_layout_descs: Mapping[int, MemoryLayoutDesc],
    ) -> list[ObjectKey]:
        """Return keys whose expected size matches the stored file.

        Unaligned sizes require a successful mount probe.
        """
        if not self._direct_read_active:
            return []
        eligible: list[ObjectKey] = []
        for key in keys:
            if not self.direct_rank_available(key):
                continue
            desc = group_layout_descs.get(key.object_group_id)
            if desc is None:
                continue
            expected = sum(
                shape.numel() * dtype.itemsize
                for shape, dtype in zip(desc.shapes, desc.dtypes, strict=True)
            )
            if expected <= 0:
                continue
            known = self._key_sizes.get(key)
            if known is None and self._mode == "remote":
                known = self._direct_sizes.get(key)
            if known is None or known != expected:
                continue
            if expected % _ALIGNMENT != 0 and not self._unaligned_read_ok:
                continue
            eligible.append(key)
        return eligible

    @staticmethod
    def _normalize_ranges(
        base_ptr: int,
        size: int,
        ranges: Sequence[tuple[int, int]] | None,
    ) -> list[tuple[int, int]]:
        """Validate and return the bank's registered ranges.

        Args:
            base_ptr: Device base address of the bank.
            size: Bank size in bytes.
            ranges: ``(offset, length)`` ranges inside the bank, or None for
                the whole bank as one range.

        Returns:
            ``(absolute base, length)`` pairs.

        Raises:
            ValueError: If a range is empty, unaligned, out of the bank, or
                overlaps another range.
        """
        if ranges is None:
            pairs = [(0, size)]
        else:
            pairs = list(ranges)
        if not pairs:
            raise ValueError("direct bank has no registered ranges")
        absolute: list[tuple[int, int]] = []
        last_end = 0
        for offset, length in pairs:
            if length <= 0:
                raise ValueError(f"direct range length {length} is not positive")
            if offset < 0 or offset + length > size:
                raise ValueError(
                    f"direct range [{offset}, {offset + length}) is outside "
                    f"the bank (size {size})"
                )
            if offset < last_end:
                raise ValueError("direct ranges overlap")
            if offset % _ALIGNMENT != 0 or length % _ALIGNMENT != 0:
                raise ValueError(
                    f"direct range at offset {offset} length {length} is not "
                    "4 KiB aligned"
                )
            absolute.append((base_ptr + offset, length))
            last_end = offset + length
        return absolute

    def _first_probe_range(
        self, ranges: list[tuple[int, int]]
    ) -> int:
        """Return the base of the first registered range large enough to probe.

        Args:
            ranges: Registered ``(base, length)`` pairs.

        Returns:
            Base address to probe.

        Raises:
            RuntimeError: If no range holds one probe write (4 KiB).
        """
        for base, length in ranges:
            if length >= _ALIGNMENT:
                return base
        raise RuntimeError("no registered range is large enough to probe")

    def register_direct_bank(
        self,
        base_ptr: int,
        size: int,
        ranges: Sequence[tuple[int, int]] | None = None,
    ) -> DirectReadRegistration:
        """Register a GPU bank with hipFile, one range per direct target.

        Args:
            base_ptr: Device base address of the bank (4 KiB aligned).
            size: Bank size in bytes.
            ranges: ``(offset, length)`` ranges inside the bank; one per
                direct-read target. ``None`` registers the whole bank as a
                single range.

        Returns:
            A token that deregisters the bank when closed.

        Raises:
            RuntimeError: If the direct path is not active or registration
                fails.
            ValueError: If the ranges are invalid.
        """
        if not self.supports_direct_read() or self._hyfile is None:
            raise RuntimeError("direct read is not available")
        if base_ptr % _ALIGNMENT != 0:
            raise ValueError(
                f"direct bank base 0x{base_ptr:x} is not 4 KiB aligned"
            )
        absolute = self._normalize_ranges(base_ptr, size, ranges)
        with self._direct_lock:
            registered: list[int] = []
            try:
                for range_base, length in absolute:
                    self._hyfile.buffer_register(range_base, length)
                    registered.append(range_base)
                if not self._direct_read_active:
                    self._probe_direct_bank(
                        self._first_probe_range(absolute)
                    )
                    self._direct_read_active = True
                    logger.info(
                        "XDS direct read enabled on %s", self._base_path
                    )
                self._probe_unaligned_read(absolute)
            except Exception:
                for range_base in registered:
                    try:
                        self._hyfile.buffer_deregister(range_base)
                    except Exception:
                        logger.warning(
                            "XDS direct probe rollback failed", exc_info=True
                        )
                raise
            self._direct_banks[base_ptr] = size
            self._direct_ranges[base_ptr] = absolute
            logger.info(
                "XDS direct bank 0x%x registered as %d range(s), %d bytes",
                base_ptr,
                len(absolute),
                size,
            )
        return DirectReadRegistration(base_ptr, size, self)

    def adopt_direct_bank(
        self,
        base_ptr: int,
        size: int,
        ranges: Sequence[tuple[int, int]] | None = None,
    ) -> DirectReadRegistration:
        """Probe this adapter's mount for a bank registered elsewhere.

        Args:
            base_ptr: Device base address of the bank.
            size: Bank size in bytes.
            ranges: The ``(offset, length)`` ranges the owner registered.

        Returns:
            A token that releases this adapter's view of the bank.
        """
        if not self.supports_direct_read() or self._hyfile is None:
            raise RuntimeError("direct read is not available")
        absolute = self._normalize_ranges(base_ptr, size, ranges)
        with self._direct_lock:
            if base_ptr in self._quarantined_banks:
                raise RuntimeError("direct bank is quarantined")
            self._probe_direct_bank(self._first_probe_range(absolute))
            self._direct_read_active = True
            self._probe_unaligned_read(absolute)
            self._direct_banks[base_ptr] = size
            self._direct_ranges[base_ptr] = absolute
            logger.info(
                "XDS direct read enabled on %s (adopted bank 0x%x)",
                self._base_path,
                base_ptr,
            )
        return DirectReadRegistration(
            base_ptr, size, self, owns_buffer=False
        )

    def deregister_direct_bank(self, registration: DirectReadRegistration) -> None:
        """Deregister a bank previously returned by :meth:`register_direct_bank`."""
        with self._direct_lock:
            if registration.base_ptr not in self._direct_banks:
                return
            self._direct_banks.pop(registration.base_ptr, None)
            ranges = self._direct_ranges.pop(registration.base_ptr, [])
            if not self._direct_banks:
                self._direct_read_active = False
        if registration.owns_buffer and self._hyfile is not None:
            for range_base, _length in ranges:
                try:
                    self._hyfile.buffer_deregister(range_base)
                except Exception:
                    logger.warning(
                        "XDS direct range deregister failed: 0x%x",
                        range_base,
                        exc_info=True,
                    )

    def _locate_range(
        self, base_ptr: int, offset: int, size: int
    ) -> tuple[int, int]:
        """Find the registered range that holds a direct-read destination.

        Args:
            base_ptr: Bank base address.
            offset: Destination offset inside the bank.
            size: Destination length in bytes.

        Returns:
            ``(range base, offset inside the range)``.

        Raises:
            RuntimeError: If the destination is not covered by a registered
                range.
        """
        target = base_ptr + offset
        with self._direct_lock:
            ranges = self._direct_ranges.get(base_ptr)
            if ranges is None:
                bank_size = self._direct_banks.get(base_ptr)
                if bank_size is None:
                    raise RuntimeError(
                        f"direct bank 0x{base_ptr:x} is not registered"
                    )
                ranges = [(base_ptr, bank_size)]
        for range_base, length in ranges:
            if range_base <= target and target + size <= range_base + length:
                return range_base, target - range_base
        raise RuntimeError(
            f"direct target 0x{target:x}+{size} is not inside a registered "
            f"range of bank 0x{base_ptr:x}"
        )

    def direct_read(
        self,
        requests: Sequence[tuple[ObjectKey, int, int, int]],
    ) -> int:
        """Read objects straight into registered device memory.

        Args:
            requests: ``(key, device_base, device_offset, size)`` tuples. The
                device range must lie inside a bank registered with
                :meth:`register_direct_bank`.

        Returns:
            Number of bytes read successfully. Failures are counted and logged;
            the caller decides whether the retrieve fails.

        Raises:
            RuntimeError: If the direct path is not active.
        """
        if not self._direct_read_active or self._hyfile is None:
            raise RuntimeError("direct read is not active")

        with self._direct_lock:
            for _key, base, _offset, _size in requests:
                if base in self._quarantined_banks:
                    raise RuntimeError(
                        f"direct bank 0x{base:x} is quarantined"
                    )

        def _one(req: tuple[ObjectKey, int, int, int]) -> int:
            key, base, offset, size = req
            path = self._key_to_path(key)
            hyfile = self._hyfile
            try:
                if hyfile is None:
                    raise RuntimeError("HyFile driver is not open")
                range_base, range_offset = self._locate_range(
                    base, offset, size
                )
                handle = hyfile.handle_register(path)
                try:
                    read = hyfile.read(
                        handle,
                        range_base,
                        size,
                        file_offset=0,
                        device_offset=range_offset,
                    )
                finally:
                    hyfile.handle_deregister(handle)
                if read != size:
                    raise OSError(
                        f"direct short read {read}/{size} for {path}"
                    )
                return size
            except Exception:
                with self._direct_lock:
                    self._direct_failures += 1
                logger.warning("XDS direct read failed: %s", path, exc_info=True)
                raise
            finally:
                self._direct_inflight.release()

        futures: list[Future[int]] = []
        future_base: dict[Future[int], int] = {}
        for req in requests:
            if not self._direct_inflight.acquire(blocking=False):
                continue
            base = req[1]
            fut = self._io_pool.submit(_one, req)
            future_base[fut] = base
            fut.add_done_callback(
                lambda _f, b=base: self._on_direct_read_done(b)
            )
            futures.append(fut)

        if not futures:
            raise RuntimeError("direct read in-flight budget exhausted")

        total = 0
        try:
            for fut in as_completed(futures, timeout=self._direct_read_timeout_s):
                try:
                    total += fut.result()
                except Exception:
                    continue
        except FuturesTimeoutError:
            # Outstanding workers keep their banks out of the free pool.
            with self._direct_lock:
                self._direct_timeouts += 1
                for fut, base in future_base.items():
                    if fut.done():
                        continue
                    # One outstanding read quarantines the whole bank.
                    self._quarantined_banks[base] = (
                        self._quarantined_banks.get(base, 0) + 1
                    )
            logger.warning(
                "XDS direct read timed out after %ds; %d bank(s) quarantined",
                self._direct_read_timeout_s,
                len(set(future_base.values())),
            )
            raise RuntimeError("direct read timed out") from None
        with self._direct_lock:
            self._direct_reads += 1
        return total

    def _on_direct_read_done(self, base: int) -> None:
        """Release a quarantined bank when its last read future completes."""
        with self._direct_lock:
            pending = self._quarantined_banks.get(base)
            if pending is None:
                return
            pending -= 1
            if pending <= 0:
                self._quarantined_banks.pop(base, None)
            else:
                self._quarantined_banks[base] = pending

    def has_direct_bank(self, base: int) -> bool:
        """Whether this adapter registered or adopted ``base``."""
        with self._direct_lock:
            return base in self._direct_banks

    def direct_bank_available(self, base: int) -> bool:
        """Whether ``base`` may be used for a new direct read."""
        with self._direct_lock:
            return (
                self._direct_read_active
                and base in self._direct_banks
                and base not in self._quarantined_banks
            )

    # ------------------------------------------------------------------
    # Status / cleanup
    # ------------------------------------------------------------------

    def report_status(self) -> dict:
        """Return XDS adapter status for health and diagnostics."""
        usage = self.get_usage()
        with self._direct_lock:
            direct_banks = len(self._direct_banks)
            direct_ranges = sum(
                len(ranges) for ranges in self._direct_ranges.values()
            )
            direct_failures = self._direct_failures
            direct_reads = self._direct_reads
            direct_timeouts = self._direct_timeouts
            quarantined_banks = len(self._quarantined_banks)
        return {
            "is_healthy": self._loop_thread.is_alive(),
            "type": "XDSL2Adapter",
            "mode": self._mode,
            "base_path": str(self._base_path),
            "use_index": self._use_index,
            "use_odirect": self._use_odirect,
            "num_workers": self._num_workers,
            "key_table_size": len(self._key_sizes),
            "total_bytes": usage.total_bytes_used,
            "capacity_bytes": usage.total_capacity_bytes,
            "usage_fraction": usage.usage_fraction,
            "scan_in_progress": self._scan_in_progress,
            "scan_started_at": self._scan_started_at,
            "scan_finished_at": self._scan_finished_at,
            "scan_elapsed_ms": self._scan_duration * 1000.0,
            "scan_entries": self._scan_entries,
            "scan_bytes": self._scan_bytes,
            "scan_skipped_duplicates": self._scan_skipped,
            "last_scan_error": self._scan_error,
            "driver_ready": self._driver_ready,
            "direct_read_configured": self._direct_requested,
            "direct_read_active": self._direct_read_active,
            "direct_unaligned_read": self._unaligned_read_ok,
            "direct_banks": direct_banks,
            "direct_ranges": direct_ranges,
            "direct_reads": direct_reads,
            "direct_read_timeout_s": self._direct_read_timeout_s,
            "direct_failures": direct_failures,
            "direct_timeouts": direct_timeouts,
            "quarantined_banks": quarantined_banks,
        }

    def close(self) -> None:
        """Stop scanning, release direct state, then close the event loop."""
        self._scan_stop.set()
        scan_thread = self._scan_thread
        if scan_thread is not None:
            scan_thread.join(timeout=10.0)
            if scan_thread.is_alive():
                logger.warning("XDS scan thread did not stop within 10s")
        scan_pool = self._scan_pool
        if scan_pool is not None:
            scan_pool.shutdown(wait=False, cancel_futures=True)
            self._scan_pool = None

        with self._direct_lock:
            if self._direct_banks:
                logger.warning(
                    "XDS closing with %d registered direct bank(s); "
                    "leaving the HyFile driver open for process teardown",
                    len(self._direct_banks),
                )

        super().close()
        self._io_pool.shutdown(wait=False, cancel_futures=True)
        if self._hyfile is not None and not self._direct_banks:
            try:
                self._hyfile.driver_close()
            except Exception:
                logger.warning("XDS hyFile driver close failed", exc_info=True)
            self._hyfile = None
        logger.info("XDSL2Adapter closed")


register_l2_adapter_type("xds", XDSL2AdapterConfig)


def _create_xds_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[object]" = None,
) -> XDSL2Adapter:
    """Create an XDS adapter from its config."""
    if not isinstance(config, XDSL2AdapterConfig):
        raise TypeError("xds factory requires XDSL2AdapterConfig")
    return XDSL2Adapter(config)


register_l2_adapter_factory("xds", _create_xds_adapter)
