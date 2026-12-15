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

Two GPU banks of `max_batch_size` slots are allocated by `GPUCacheContext`.
Each slot holds one chunk's object groups at 4 KiB-aligned offsets. The
context registers each bank with HyFile and owns the registration token; the
adapter only opens the driver and performs reads.

`PrefetchController` splits L2 load-plan keys into a `DirectReadPlan` when the
adapter reports `direct_read_active` and the key's expected file size matches.
Direct keys skip the L1 buffer/load. At retrieve time the bank slot is filled
either by `hipFileRead` (L2 key) or H2D (L1 key), then
`transfer_staged_object_group` scatters each kernel group from its byte offset
inside the object-group buffer. The bank's event is queried before reuse.

Runtime direct-read failures fail the retrieve (the engine recomputes) and
increment `direct_failures`; they do not auto-disable the path. Only the
initial bank probe can leave `direct_read_active=false`.

## Tests

`tests/v1/distributed/test_xds_l2_adapter.py` covers config validation,
sharding, overwrite semantics, duplicate/short rewrites, index/stat lookup,
host load, delete accounting, remote mode and the eviction-listener scan.
HyFile direct read is validated on a real mount with a GPU bank probe.
