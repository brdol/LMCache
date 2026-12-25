# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the XDS/ParaStor L2 adapter.

These cover configuration, path sharding, the overwrite write primitive,
index/stat lookup, host load and delete accounting. Direct read needs a HyFile
mount and is exercised by the integration tests on the target host.
"""

# Standard
from pathlib import Path
import logging
import os
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    DirectReadPlan,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchCompletion,
)
from lmcache.v1.distributed.l2_adapters import xds_l2_adapter as xds_mod
from lmcache.v1.distributed.l2_adapters.xds_l2_adapter import (
    XDSL2Adapter,
    XDSL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager


class _Buf:
    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


class _Listener:
    def __init__(self) -> None:
        self.stored: list[tuple[ObjectKey, int]] = []
        self.deleted: list[ObjectKey] = []
        self.accessed: list[ObjectKey] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(zip(keys, sizes, strict=True))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.extend(keys)

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.extend(keys)


def _key(i: int = 1) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(4, "big"),
        model_name="llama",
        kv_rank=1 << 16,
        object_group_id=0,
    )


def _adapter(tmp_path: Path, **kwargs: object) -> XDSL2Adapter:
    config = XDSL2AdapterConfig(base_path=str(tmp_path), **kwargs)
    return XDSL2Adapter(config)


def _store(adp: XDSL2Adapter, items: list[tuple[ObjectKey, bytes]]) -> int:
    task_id = adp.submit_store_task(
        [k for k, _ in items], [_Buf(v) for _, v in items]
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        done = adp.pop_completed_store_tasks()
        if task_id in done:
            return int(done[task_id])
        time.sleep(0.005)
    raise AssertionError("store did not complete")


def _lookup(adp: XDSL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    task_id = adp.submit_lookup_and_lock_task(keys, {})
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_lookup_and_lock_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.005)
    raise AssertionError("lookup did not complete")


def _load(adp: XDSL2Adapter, keys: list[ObjectKey], bufs: list[bytes]) -> list[bool]:
    task_id = adp.submit_load_task(keys, [_Buf(b) for b in bufs])
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.005)
    raise AssertionError("load did not complete")


class TestConfig:
    def test_sharding_validated(self) -> None:
        XDSL2AdapterConfig.from_dict(
            {"base_path": "/x", "subdir_levels": 2, "subdir_chars": 2}
        )
        with pytest.raises(ValueError):
            XDSL2AdapterConfig.from_dict(
                {"base_path": "/x", "subdir_levels": 2, "subdir_chars": 3}
            )
        with pytest.raises(ValueError):
            XDSL2AdapterConfig.from_dict(
                {"base_path": "/x", "subdir_levels": 0, "subdir_chars": 1}
            )

    def test_direct_read_timeout_validation(self) -> None:
        config = XDSL2AdapterConfig.from_dict(
            {"base_path": "/x", "direct_read_timeout_s": 1800}
        )
        assert config.direct_read_timeout_s == 1800
        for bad in (0, -1, 1.5, True, 86401):
            with pytest.raises(ValueError):
                XDSL2AdapterConfig.from_dict(
                    {"base_path": "/x", "direct_read_timeout_s": bad}
                )

    def test_remote_rejects_eviction(self, tmp_path: Path) -> None:
        config = XDSL2AdapterConfig(base_path=str(tmp_path), mode="remote")
        config.eviction_config = object()  # type: ignore[assignment]
        with pytest.raises(ValueError):
            XDSL2Adapter(config)


class TestSharding:
    def test_path_is_sharded_and_reversible(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path, subdir_levels=2, subdir_chars=2)
        try:
            key = _key(0x12AB34CD)
            path = adp._key_to_path(key)
            assert path.parent == tmp_path / "12" / "ab"
            assert path.name.startswith("llama@")
        finally:
            adp.close()


class TestStore:
    def test_overwrite_does_not_truncate_before_write(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        try:
            key = _key()
            path = adp._key_to_path(key)
            path.write_bytes(b"Z" * 8192)
            assert _store(adp, [(key, b"A" * 4096)]) >= 0
            assert path.read_bytes() == b"A" * 4096
        finally:
            adp.close()

    def test_duplicate_store_counts_once(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        listener = _Listener()
        adp.register_listener(listener)  # type: ignore[arg-type]
        try:
            key = _key()
            _store(adp, [(key, b"x" * 100)])
            _store(adp, [(key, b"x" * 100)])
            assert adp.get_usage().total_bytes_used == 100
            assert listener.stored == [(key, 100), (key, 0)]
        finally:
            adp.close()

    def test_smaller_rewrite_only_updates_table(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        try:
            key = _key()
            _store(adp, [(key, b"x" * 100)])
            _store(adp, [(key, b"x" * 40)])
            # Over-counting is deliberate; the table tracks the real size.
            assert adp.get_usage().total_bytes_used == 100
            assert adp._key_sizes[key] == 40
        finally:
            adp.close()

    def test_failure_does_not_cancel_other_keys(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        try:
            bad = _key(2)
            bad_path = adp._key_to_path(bad)
            bad_path.parent.mkdir(parents=True, exist_ok=True)
            bad_path.mkdir()
            good = _key(3)
            assert _store(adp, [(bad, b"a" * 8), (good, b"b" * 8)]) < 0
            assert adp._contains_key(good)
        finally:
            adp.close()


class TestLookupLoadDelete:
    def test_index_and_stat_lookup(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        try:
            key = _key()
            _store(adp, [(key, b"payload")])
            assert _lookup(adp, [key, _key(9)]) == [True, False]
            assert _load(adp, [key, _key(9)], [b"\0" * 7, b"\0" * 7]) == [
                True,
                False,
            ]
        finally:
            adp.close()

    def test_use_index_false_still_stats(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path, use_index=False)
        try:
            key = _key()
            _store(adp, [(key, b"payload")])
            assert _lookup(adp, [key]) == [True]
        finally:
            adp.close()

    def test_delete_pops_size_and_notifies(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        listener = _Listener()
        adp.register_listener(listener)  # type: ignore[arg-type]
        try:
            key = _key()
            _store(adp, [(key, b"x" * 12)])
            adp.delete([key])
            assert listener.deleted == [key]
            assert adp.get_usage().total_bytes_used == 0
            assert not adp._key_to_path(key).exists()
        finally:
            adp.close()

    def test_delete_timeout_uses_futures_timeout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A futures timeout must not be logged as a generic delete failure."""

        class _FutureTimeout(Exception):
            pass

        class _FakeFuture:
            def result(self, timeout: float | None = None) -> None:
                raise _FutureTimeout()

        def _fake_run_coroutine_threadsafe(coro, loop):
            coro.close()
            return _FakeFuture()

        adp = _adapter(tmp_path)
        monkeypatch.setattr(xds_mod, "FuturesTimeoutError", _FutureTimeout)
        monkeypatch.setattr(
            xds_mod.asyncio,
            "run_coroutine_threadsafe",
            _fake_run_coroutine_threadsafe,
        )
        try:
            with caplog.at_level(logging.WARNING, logger=xds_mod.logger.name):
                adp.delete([_key()])
            messages = [record.getMessage() for record in caplog.records]
            assert any("timed out" in message for message in messages)
            assert not any("delete failed" in message for message in messages)
        finally:
            adp.close()

    def test_remote_keeps_no_table(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path, mode="remote", use_index=False)
        try:
            key = _key()
            _store(adp, [(key, b"x" * 12)])
            assert adp._key_sizes == {}
            assert adp.get_usage().total_bytes_used == 0
            assert _lookup(adp, [key]) == [True]
        finally:
            adp.close()

    def test_inactive_remote_direct_does_not_grow_size_cache(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path, mode="remote", use_index=False)
        try:
            key = _key()
            _store(adp, [(key, b"x" * 12)])
            assert _lookup(adp, [key]) == [True]
            assert not adp._direct_sizes
        finally:
            adp.close()


class TestScan:
    def test_eviction_listener_populates_index(self, tmp_path: Path) -> None:
        # First Party
        from lmcache.v1.distributed.eviction import L2EvictionPolicy
        from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
        from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
            _object_key_to_filename,
        )

        key = _key(7)
        (tmp_path / _object_key_to_filename(key)).write_bytes(b"x" * 33)
        (tmp_path / "not-a-key.data").write_bytes(b"ignored")
        adp = _adapter(tmp_path)
        try:
            adp.register_listener(L2EvictionPolicy(LRUEvictionPolicy()))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and adp._scan_in_progress:
                time.sleep(0.01)
            assert not adp._scan_in_progress
            assert adp._key_sizes[key] == 33
            assert adp.get_usage().total_bytes_used == 33
        finally:
            adp.close()

    def test_scan_flushes_final_partial_batch(self, tmp_path: Path) -> None:
        """The tail below the callback batch size must still reach the table."""
        # First Party
        from lmcache.v1.distributed.eviction import L2EvictionPolicy
        from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
        from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
            _object_key_to_filename,
        )

        keys = [_key(i) for i in range(1, 301)]
        for i, key in enumerate(keys, start=1):
            (tmp_path / _object_key_to_filename(key)).write_bytes(b"x" * i)

        adp = _adapter(tmp_path)
        try:
            adp.register_listener(L2EvictionPolicy(LRUEvictionPolicy()))
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and adp._scan_in_progress:
                time.sleep(0.01)
            assert not adp._scan_in_progress
            assert adp._scan_entries == len(keys)
            assert len(adp._key_sizes) == len(keys)
            assert adp.get_usage().total_bytes_used == sum(range(1, 301))
        finally:
            adp.close()


class TestDirectReadPlan:
    def test_plan_queries_and_completion(self) -> None:
        key = _key()
        plan = DirectReadPlan({0: frozenset([key])})
        assert plan.contains(key)
        assert plan.adapter_for(key) == 0
        assert plan.keys() == frozenset([key])
        assert bool(plan)

        completion = PrefetchCompletion(Bitmap(2), plan)
        assert completion.bitmap.popcount() == 0
        assert completion.direct_plan is plan

    def test_empty_plan_is_false(self) -> None:
        plan = DirectReadPlan()
        assert not plan
        assert plan.adapter_for(_key()) is None

    def test_filter_uses_packed_rank_capability(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        try:
            packed = ObjectKey.ComputeKVRank(2, 0, 2, 0)
            key = ObjectKey(
                chunk_hash=b"rankrank", model_name="m", kv_rank=packed
            )
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([4096])], dtypes=[torch.uint8]
            )
            adp._direct_read_active = True
            adp._key_sizes[key] = 4096
            adp.set_direct_rank_available("m", 2, packed, True)
            assert adp.filter_direct_readable([key], {0: layout}) == [key]
            adp.set_direct_rank_available("m", 2, packed, False)
            assert adp.filter_direct_readable([key], {0: layout}) == []
        finally:
            adp.close()

    def test_filter_allows_unaligned_size_only_after_probe(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        try:
            packed = ObjectKey.ComputeKVRank(2, 0, 2, 0)
            key = ObjectKey(
                chunk_hash=b"unaligned", model_name="m", kv_rank=packed
            )
            size = 29_747_200  # 4 KiB * 7262 + 2048
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([size])], dtypes=[torch.uint8]
            )
            adp._direct_read_active = True
            adp._key_sizes[key] = size
            adp.set_direct_rank_available("m", 2, packed, True)
            assert adp.filter_direct_readable([key], {0: layout}) == []
            adp._unaligned_read_ok = True
            assert adp.filter_direct_readable([key], {0: layout}) == [key]
        finally:
            adp.close()


class TestDirectBankRanges:
    def test_group_ranges_align_registration_length_only(self) -> None:
        # First Party
        from lmcache.v1.platform.cuda.cache_context import _DirectReadBanks

        class _FakeTensor:
            def __init__(self, size: int) -> None:
                self._size = size

            def numel(self) -> int:
                return self._size

        class _FakeTemp:
            max_batch_size = 1

            def __init__(self, sizes: list[int]) -> None:
                self._sizes = sizes

            def get_temp_object_group_buffer(self, batch_idx: int, gid: int):
                return _FakeTensor(self._sizes[gid])

        sizes = [29_747_200, 4_096]
        banks = _DirectReadBanks(
            _FakeTemp(sizes), len(sizes), torch.device("cpu")
        )
        ranges = banks.group_ranges()
        aligned0 = (sizes[0] + 4095) & ~4095
        assert ranges == [(0, aligned0), (aligned0, 4096)]
        assert banks.slot_size == aligned0 + 4096


class TestDirectBankAdoption:
    def test_second_adapter_adopts_without_reregistering_buffer(
        self, tmp_path: Path
    ) -> None:
        class _FakeHyFile:
            def __init__(self) -> None:
                self.buffer_registers: list[tuple[int, int]] = []
                self.buffer_deregisters: list[int] = []

            def handle_register(self, path: Path) -> int:
                return 7

            def handle_deregister(self, handle: int) -> None:
                return None

            def read(self, *args: object, **kwargs: object) -> int:
                return 4096

            def buffer_register(self, base: int, size: int) -> None:
                self.buffer_registers.append((base, size))

            def buffer_deregister(self, base: int) -> None:
                self.buffer_deregisters.append(base)

            def driver_close(self) -> None:
                return None

        fake = _FakeHyFile()
        first = _adapter(tmp_path)
        second = _adapter(tmp_path)
        base = 0x1000
        try:
            for adp in (first, second):
                adp._direct_requested = True
                adp._driver_ready = True
                adp._hyfile = fake  # type: ignore[assignment]

            owner = first.register_direct_bank(base, 4096)
            adopted = second.adopt_direct_bank(base, 4096)
            assert fake.buffer_registers == [(base, 4096)]
            assert adopted.owns_buffer is False
            assert first.direct_bank_available(base)
            assert second.direct_bank_available(base)

            owner.close()
            assert fake.buffer_deregisters == [base]
            adopted.close()
            assert fake.buffer_deregisters == [base]
        finally:
            first.close()
            second.close()

    def test_shared_bank_quarantine_blocks_reuse(self, tmp_path: Path) -> None:
        class _FakeHyFile:
            def handle_register(self, path: Path) -> int:
                return 7

            def handle_deregister(self, handle: int) -> None:
                return None

            def read(self, *args: object, **kwargs: object) -> int:
                return 4096

            def buffer_register(self, base: int, size: int) -> None:
                return None

            def buffer_deregister(self, base: int) -> None:
                return None

            def driver_close(self) -> None:
                return None

        fake = _FakeHyFile()
        first = _adapter(tmp_path)
        second = _adapter(tmp_path)
        base = 0x2000
        try:
            for adp in (first, second):
                adp._direct_requested = True
                adp._driver_ready = True
                adp._hyfile = fake  # type: ignore[assignment]
            first.register_direct_bank(base, 4096)
            second.adopt_direct_bank(base, 4096)

            manager = StorageManager.__new__(StorageManager)
            manager._adapters_lock = threading.Lock()
            manager._adapter_descriptors = {  # type: ignore[assignment]
                0: None,
                1: None,
            }
            manager._l2_adapters = {  # type: ignore[assignment]
                0: first,
                1: second,
            }
            assert manager.direct_bank_available(base)

            with first._direct_lock:
                first._quarantined_banks[base] = 1
            assert not manager.direct_bank_available(base)

            with first._direct_lock:
                first._quarantined_banks.clear()
            assert manager.direct_bank_available(base)
        finally:
            first.close()
            second.close()


class TestDirectTimeout:
    def test_timeout_quarantines_bank_until_read_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeHyFile:
            def __init__(self) -> None:
                self.started = threading.Event()
                self.release = threading.Event()

            def handle_register(self, path: Path) -> int:
                return 7

            def handle_deregister(self, handle: int) -> None:
                return None

            def read(self, *args: object, **kwargs: object) -> int:
                self.started.set()
                self.release.wait(5.0)
                return 4096

        fake = _FakeHyFile()
        adp = _adapter(tmp_path)
        try:
            adp._direct_read_active = True
            adp._hyfile = fake  # type: ignore[assignment]
            adp._direct_banks[0x1000] = 4096
            monkeypatch.setattr(adp, "_direct_read_timeout_s", 0.05)
            key = _key()
            with pytest.raises(RuntimeError):
                adp.direct_read([(key, 0x1000, 0, 4096)])
            assert fake.started.is_set()
            assert not adp.direct_bank_available(0x1000)
            fake.release.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if adp.direct_bank_available(0x1000):
                    break
                time.sleep(0.01)
            assert adp.direct_bank_available(0x1000)
        finally:
            fake.release.set()
            adp.close()

    def test_runtime_failure_does_not_quarantine_bank(
        self, tmp_path: Path
    ) -> None:
        class _FailingHyFile:
            def handle_register(self, path: Path) -> int:
                return 7

            def handle_deregister(self, handle: int) -> None:
                return None

            def read(self, *args: object, **kwargs: object) -> int:
                raise OSError("injected direct read failure")

        adp = _adapter(tmp_path)
        try:
            adp._direct_read_active = True
            adp._hyfile = _FailingHyFile()  # type: ignore[assignment]
            adp._direct_banks[0x1000] = 4096
            assert (
                adp.direct_read([(_key(), 0x1000, 0, 4096)]) == 0
            )
            assert adp.direct_bank_available(0x1000)
        finally:
            adp.close()



class TestDirectRanges:
    """A bank is registered as one range per direct-read target.

    The driver keeps its per-transfer bookkeeping per registered range, so
    concurrent transfers into one range corrupt each other while transfers
    into different ranges are independent. The adapter therefore registers
    every (slot, group) range of a bank separately and addresses the range
    that holds the destination; no lock is involved.
    """

    class _RecordingHyFile:
        def __init__(self) -> None:
            self.registered: list[tuple[int, int]] = []
            self.deregistered: list[int] = []
            self.reads: list[tuple[int, int, int]] = []
            self.fail_at = -1

        def buffer_register(self, base: int, length: int) -> None:
            if len(self.registered) == self.fail_at:
                raise RuntimeError("injected buffer_register failure")
            self.registered.append((base, length))

        def buffer_deregister(self, base: int) -> None:
            self.deregistered.append(base)

        def handle_register(self, path: Path) -> int:
            return 7

        def handle_deregister(self, handle: int) -> None:
            return None

        def read(
            self,
            handle: int,
            base: int,
            size: int,
            file_offset: int = 0,
            device_offset: int = 0,
        ) -> int:
            self.reads.append((base, size, device_offset))
            return size

    def test_register_registers_each_range_and_read_addresses_it(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        fake = self._RecordingHyFile()
        base = 0x10000
        ranges = [(0, 8192), (8192, 16384)]
        try:
            adp._direct_requested = True
            adp._driver_ready = True
            adp._hyfile = fake  # type: ignore[assignment]
            token = adp.register_direct_bank(base, 24576, ranges)
            assert fake.registered == [(base, 8192), (base + 8192, 16384)]
            assert adp._unaligned_read_ok

            # direct read into the second range: base=range base, offset 0
            assert adp.direct_read([(_key(), base, 8192, 4096)]) == 4096
            assert fake.reads[-1] == (base + 8192, 4096, 0)

            # direct read inside a range keeps the in-range offset
            assert adp.direct_read([(_key(), base, 8192 + 4096, 4096)]) == 4096
            assert fake.reads[-1] == (base + 8192, 4096, 4096)

            token.close()
            assert fake.deregistered == [base, base + 8192]
            assert not adp.direct_bank_available(base)
        finally:
            adp.close()

    def test_register_rolls_back_when_a_range_fails(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        fake = self._RecordingHyFile()
        fake.fail_at = 1
        try:
            adp._direct_requested = True
            adp._driver_ready = True
            adp._hyfile = fake  # type: ignore[assignment]
            with pytest.raises(RuntimeError):
                adp.register_direct_bank(
                    0x10000, 24576, [(0, 8192), (8192, 16384)]
                )
            assert fake.deregistered == [0x10000]
            assert not adp.direct_bank_available(0x10000)
        finally:
            adp.close()

    def test_register_rejects_overlapping_or_unaligned_ranges(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        adp._direct_requested = True
        adp._driver_ready = True
        adp._hyfile = self._RecordingHyFile()  # type: ignore[assignment]
        try:
            with pytest.raises(ValueError):
                adp.register_direct_bank(
                    0x10000, 8192, [(0, 8192), (4096, 4096)]
                )
            with pytest.raises(ValueError):
                adp.register_direct_bank(0x10000, 8192, [(0, 100)])
        finally:
            adp.close()

    def test_adopt_records_ranges_without_reregistering(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        fake = self._RecordingHyFile()
        base = 0x10000
        ranges = [(0, 8192), (8192, 16384)]
        try:
            adp._direct_requested = True
            adp._driver_ready = True
            adp._hyfile = fake  # type: ignore[assignment]
            adp.adopt_direct_bank(base, 24576, ranges)
            assert fake.registered == []
            assert adp.direct_read([(_key(), base, 8192, 4096)]) == 4096
            assert fake.reads[-1] == (base + 8192, 4096, 0)
        finally:
            adp.close()

    def test_read_outside_registered_ranges_fails(
        self, tmp_path: Path
    ) -> None:
        adp = _adapter(tmp_path)
        fake = self._RecordingHyFile()
        base = 0x10000
        try:
            adp._direct_requested = True
            adp._driver_ready = True
            adp._hyfile = fake  # type: ignore[assignment]
            adp.register_direct_bank(base, 16384, [(0, 8192), (8192, 8192)])
            fake.reads.clear()  # drop the registration probe read
            # request a range that crosses the two registrations
            assert adp.direct_read([(_key(), base, 4096, 8192)]) == 0
            assert adp._direct_failures == 1
            assert fake.reads == []
        finally:
            adp.close()


class TestClose:
    def test_delete_after_close_is_noop(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        adp.close()
        adp.delete([_key()])
