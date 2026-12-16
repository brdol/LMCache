# XDS/ParaStor L2 adapter

`xds_l2_adapter.py` stores one `ObjectKey` per file on a POSIX mount and
optionally reads objects directly into GPU memory through Hygon HyFile.

## Configuration

```json
{
  "type": "xds",
  "mode": "local",
  "base_path": "/nvme/xds-l2",
  "use_odirect": true,
  "use_index": true,
  "subdir_levels": 0,
  "subdir_chars": 0,
  "max_capacity_gb": 220,
  "num_workers": 32,
  "direct_read": true,
  "library_path": "/opt/hyhal/lib/libhyfile.so"
}
```

* `mode=local` keeps an in-memory key index, runs a startup scan when an
  eviction listener is installed, and enforces `max_capacity_gb` through the
  normal L2 eviction controller.
* `mode=remote` keeps no index, performs no scan and owns no eviction; the
  storage product owns capacity. `eviction` is rejected in this mode.
* `subdir_levels * subdir_chars` fans files out under
  `16 ** (levels * chars)` directories, capped at 65,536.
* `direct_read` is a request. The mount is probed when the first GPU bank is
  registered; a failure leaves the host path active.

## Write primitive

The adapter never uses `O_TRUNC`. It opens `O_CREAT|O_WRONLY[|O_DIRECT]`,
writes the whole object, then calls `ftruncate(N)`. A concurrent writer can
therefore never leave a full-length file with a zeroed prefix. A failed write
unlinks the target on a best-effort basis; a short read is a miss.

## Key accounting

`_key_sizes` is mutated only on the adapter event loop. A new key adds its
size, a same-size rewrite adds zero (LRU touch only), a larger rewrite adds the
difference, and a smaller rewrite only updates the table. Deletes subtract the
size from the table entry; a delete of an untracked file emits a zero-size
notification to clear a stale LRU entry. Short files left by an interrupted
write are corrected by the next full store or by the startup scan.

## Direct read

Direct banks are allocated by `GPUCacheContext` independently of the host
temp buffer. Each bank has `max_batch_size` slots; each slot holds one chunk's
object groups at 4 KiB-aligned offsets. The bank count is a module-level
default/config constant, not hard-coded to two in read logic. The context
registers each bank with HyFile and owns the registration token; the adapter
only opens the driver and performs reads. `hipFileRead` shares `_io_pool` with
host I/O; a global in-flight cap (`num_workers // 2`) keeps direct from
starving host operations.

`PrefetchController` splits L2 load-plan keys into a `DirectReadPlan` when the
key's adapter and `kv_rank` context both have an active direct path and the
key's expected file size matches. The worker rank travels in
`LayoutHints.kv_rank` and is normalized to `ObjectKey.ComputeKVRank` on the
server; capability is tracked per `(model, world, packed_rank)`. Capability is per rank/context; there is no
model-wide all-or-nothing. Multiple direct-capable adapters are supported:
the buffer is registered once, each adapter probes its own mount, and the plan
routes each key to its winning adapter. Direct keys skip the L1 buffer/load.
At retrieve time the bank slot is filled either by `hipFileRead` (L2 key) or
H2D (L1 key), then `transfer_staged_object_group` scatters each kernel group
from its byte offset inside the object-group buffer. The bank's event is
queried before reuse.

Runtime direct-read failures (worker returned) fail the retrieve and leave the
bank reusable. A timeout/hang fails the retrieve without scatter and marks the
bank quarantined; it is not reused until all outstanding reads finish. A bank
may be adopted by several adapters, so the manager treats it as reusable only
when every adapter that holds it reports available; one adapter's quarantine
blocks the shared device buffer for all of them. A slow read that returns
before the deadline is a normal success. Only the initial bank probe can leave
`direct_read_active=false`.

## Error and timeout boundary

A host load/store timeout leaves the L1 object in an XDS lease/quarantine:
the object remains allocated and cannot be evicted, read or reused by another
request; the worker's late I/O may still touch it, so it must not be freed.
The lease is released when the worker completes, or stays until process exit
if it never does. XDS sets a non-TTL write pin for loads and a non-TTL read
pin for stores at reservation time; `is_key_evictable`, delete and clear all
respect the pins so a hung worker cannot have its buffer reused. Normal TTL remains for FS/FS Native; XDS leases are not
governed by it. The client control plane keeps its existing MQ timeout for
lookup; direct retrieve has its own deadline because `get_finished` has none.

Server shutdown and whole-instance restart need no complex quarantine: the
process reclaims banks and buffers. Per-instance unregister while the same
server keeps reusing GPU memory is not a supported scenario; use paired
restart.

## Tests

`tests/v1/distributed/test_xds_l2_adapter.py` covers config validation,
sharding, overwrite semantics, duplicate/short rewrites, index/stat lookup,
host load, delete accounting, remote mode and the eviction-listener scan.
HyFile direct read is validated on a real mount with a GPU bank probe.
