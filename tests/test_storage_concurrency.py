"""Exercise real OS locks across handles and across independently spawned Python processes."""

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from threading import Barrier

import pytest

from orpheus_catalog._storage import ContentAddressedStore, file_lock, try_lock


def test_lock_stays_on_the_same_inode_through_contention_timeout_and_errors(tmp_path):
    path = tmp_path / "shared.lock"
    path.write_bytes(b"do not truncate")
    first = path.stat()
    with file_lock(path, timeout=0):
        with try_lock(path) as again:
            assert not again
        with pytest.raises(TimeoutError, match="shared.lock"), file_lock(path, timeout=0.02):
            pytest.fail("a second handle acquired the same lock")
    with pytest.raises(RuntimeError, match="interrupted"), file_lock(path):
        raise RuntimeError("interrupted")
    with try_lock(path) as held:
        assert held
    assert os.path.samestat(first, path.stat())
    assert path.read_bytes() == b"do not truncate"
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"), file_lock(path, invalid):
            pytest.fail("invalid deadline")


def _key(n):
    return hashlib.sha256(str(n).encode()).hexdigest()


def test_busy_pruner_never_scans_or_blocks_puts(tmp_path, monkeypatch):
    store = ContentAddressedStore(tmp_path, max_entries=1)
    store.base.mkdir()
    lock = store.base / ".prune.lock"
    with file_lock(lock), monkeypatch.context() as patch:
        patch.setattr(store, "_entries", lambda: pytest.fail("a busy writer must not scan"))
        store.put_bytes(_key(0), b"old")
        store.put_bytes(_key(1), b"new")
        assert store.prune_lru() == 0
    assert len(store._entries()) == 2
    assert store.prune_lru() == 1
    assert lock.is_file() and len(store._entries()) == 1


_ready: Barrier | None = None


def _prepare(barrier):
    global _ready
    _ready = barrier


def _writer(root, offset):
    assert _ready is not None
    _ready.wait(timeout=60)
    store = ContentAddressedStore(root, max_entries=6)
    for i in range(24):
        # Shared keys as well as different keys. An entry may be evicted between put and get.
        n = (i + offset) % 11
        payload = bytes([n]) * 8192
        store.put_bytes(_key(n), payload)
        assert store.get_bytes(_key(n)) in (None, payload)
        store.prune_lru()
    return os.getpid()


def test_parallel_put_and_prune_keep_whole_verified_cache_entries(tmp_path):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=3, mp_context=context, initializer=_prepare, initargs=(context.Barrier(3),)
    ) as pool:
        pids = list(pool.map(_writer, [tmp_path] * 3, range(3)))
    assert len(set(pids)) == 3
    store = ContentAddressedStore(tmp_path, max_entries=6)
    store.prune_lru()
    entries = store._entries()
    assert 0 < len(entries) <= 6
    expected = {_key(n): bytes([n]) * 8192 for n in range(11)}
    for _, path in entries:
        raw = path.read_bytes()
        payload = expected[path.stem]
        digest = hashlib.sha256(path.name.encode("ascii") + b"\0" + payload).digest()
        assert raw == b"OCS1" + digest + payload
        assert store.get_bytes(path.stem) == payload
    assert not list(tmp_path.rglob("*.tmp"))
    assert (store.base / ".prune.lock").is_file()
