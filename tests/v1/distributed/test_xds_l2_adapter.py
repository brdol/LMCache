# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the XDS/ParaStor L2 adapter.

These cover configuration, path sharding, the overwrite write primitive,
index/stat lookup, host load and delete accounting. Direct read needs a HyFile
mount and is exercised by the integration tests on the target host.
"""

# Standard
from pathlib import Path
import os
import time

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    DirectReadPlan,
    ObjectKey,
    PrefetchCompletion,
)
from lmcache.v1.distributed.l2_adapters.xds_l2_adapter import (
    XDSL2Adapter,
    XDSL2AdapterConfig,
)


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


class TestClose:
    def test_delete_after_close_is_noop(self, tmp_path: Path) -> None:
        adp = _adapter(tmp_path)
        adp.close()
        adp.delete([_key()])
