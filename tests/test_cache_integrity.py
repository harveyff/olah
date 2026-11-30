import asyncio
import pytest

from olah.cache.integrity import lfs_sha256_from_pathsinfo, normalize_sha256, verify_cache_sha256
from olah.cache.olah_cache import OlahCache

GOOD = "f3668ba4cccf1ca6a7eb84e888fb92c1cdc7204d472ba9db771e6fd3abf6b874"
BAD = "1e639b310945b23a88919e0fe96624bc64f30579b28a6f862022e49a4b00ce3e"


def test_normalize_sha256_accepts_hex_and_rejects_garbage():
    assert normalize_sha256(GOOD) == GOOD
    assert normalize_sha256(GOOD.upper()) == GOOD
    assert normalize_sha256("not-a-hash") is None


def test_lfs_sha256_from_pathsinfo_reads_lfs_oid():
    row = {
        "path": "model-00001-of-00048.safetensors",
        "size": 1059061856,
        "lfs": {"oid": GOOD, "size": 1059061856},
    }
    assert lfs_sha256_from_pathsinfo(row) == GOOD
    assert lfs_sha256_from_pathsinfo({"size": 1}) is None


@pytest.mark.asyncio
async def test_content_sha256_hashes_terminal_block_without_padding(tmp_path):
    cache = OlahCache.create(str(tmp_path / "cache"))
    payload = b"hello-olah-cache!!xx"
    assert len(payload) == 20
    cache.resize(len(payload))
    block = payload + b"\x00" * (cache._get_block_size() - len(payload))
    await cache.write_block(0, block)

    assert await cache.content_sha256() == __import__("hashlib").sha256(payload).hexdigest()
    cache.close()


@pytest.mark.asyncio
async def test_verify_cache_sha256_invalidates_on_mismatch(tmp_path):
    cache = OlahCache.create(str(tmp_path / "cache"))
    payload = b"hello-olah-cache!!xx"
    assert len(payload) == 20
    cache.resize(len(payload))
    block = payload + b"\x00" * (cache._get_block_size() - len(payload))
    await cache.write_block(0, block)

    ok = await verify_cache_sha256(cache, GOOD, save_path=str(tmp_path / "cache"))
    assert ok is False
    assert cache.has_block(0) is False
    cache.close()


@pytest.mark.asyncio
async def test_verify_cache_sha256_passes_when_hash_matches(tmp_path):
    cache = OlahCache.create(str(tmp_path / "cache"))
    payload = b"hello-olah-cache!!xx"
    assert len(payload) == 20
    cache.resize(len(payload))
    block = payload + b"\x00" * (cache._get_block_size() - len(payload))
    await cache.write_block(0, block)
    expected = __import__("hashlib").sha256(payload).hexdigest()

    ok = await verify_cache_sha256(cache, expected, save_path=str(tmp_path / "cache"))
    assert ok is True
    assert cache.has_block(0) is True
    cache.close()



async def _complete_cache(tmp_path, payload):
    cache = OlahCache.create(str(tmp_path / "cache"))
    cache.resize(len(payload))
    block = payload + b"\x00" * (cache._get_block_size() - len(payload))
    await cache.write_block(0, block)
    cache.close()
    return str(tmp_path / "cache")


async def _drain():
    import olah.cache.integrity as integrity

    while integrity._tasks:
        await asyncio.gather(*list(integrity._tasks))


@pytest.mark.asyncio
async def test_schedule_verify_runs_once_and_marks_the_file(tmp_path):
    import os
    import time

    from olah.cache.integrity import VERIFIED_MARKER, is_cache_verified, schedule_cache_sha256_verify

    payload = b"hello-olah-cache!!xx"
    expected = __import__("hashlib").sha256(payload).hexdigest()
    path = await _complete_cache(tmp_path, payload)
    time.sleep(0.01)

    assert schedule_cache_sha256_verify(path, expected) is True
    assert schedule_cache_sha256_verify(path, expected) is False, "one in flight per file"
    await _drain()
    assert os.path.exists(os.path.join(path, VERIFIED_MARKER))
    assert is_cache_verified(path, expected)
    assert schedule_cache_sha256_verify(path, expected) is False, "verified files are not rehashed"
    assert not is_cache_verified(path, GOOD), "a different sha is not covered by the marker"


@pytest.mark.asyncio
async def test_schedule_verify_reruns_after_a_block_is_rewritten(tmp_path):
    import os
    import time

    from olah.cache.integrity import is_cache_verified, schedule_cache_sha256_verify

    payload = b"hello-olah-cache!!xx"
    expected = __import__("hashlib").sha256(payload).hexdigest()
    path = await _complete_cache(tmp_path, payload)
    assert schedule_cache_sha256_verify(path, expected) is True
    await _drain()
    assert is_cache_verified(path, expected)

    later = time.time() + 5
    block = os.path.join(path, "blocks", sorted(os.listdir(os.path.join(path, "blocks")))[0])
    os.utime(block, (later, later))
    assert not is_cache_verified(path, expected)
    assert schedule_cache_sha256_verify(path, expected) is True
    await _drain()


@pytest.mark.asyncio
async def test_schedule_verify_invalidates_a_mismatch_in_the_background(tmp_path):
    from olah.cache.integrity import is_cache_verified, schedule_cache_sha256_verify

    path = await _complete_cache(tmp_path, b"hello-olah-cache!!xx")
    assert schedule_cache_sha256_verify(path, GOOD) is True
    await _drain()
    assert not is_cache_verified(path, GOOD)
    cache = OlahCache(path)
    assert cache.has_block(0) is False
    cache.close()


@pytest.mark.asyncio
async def test_hashing_does_not_block_the_event_loop(tmp_path):
    import time

    from olah.cache.integrity import schedule_cache_sha256_verify

    payload = b"x" * (3 * 1024 * 1024)
    expected = __import__("hashlib").sha256(payload).hexdigest()
    path = await _complete_cache(tmp_path, payload)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.get_running_loop().create_task(ticker())
    start = time.monotonic()
    schedule_cache_sha256_verify(path, expected)
    await _drain()
    task.cancel()
    assert ticks > 1, "the loop ran other work while the file was hashed"
    assert time.monotonic() - start < 10


@pytest.mark.asyncio
async def test_concurrent_write_block_same_index_does_not_deadlock(tmp_path):
    """Two coroutines writing the same block on the same event loop must not self-deadlock."""
    cache_path = str(tmp_path / "concurrent_cache")
    c0 = OlahCache.create(cache_path)
    block_size = c0._get_block_size()
    payload = b"A" * 64 + b"\x00" * (block_size - 64)
    c0.resize(64)
    c0.close()

    caches = [OlahCache(cache_path) for _ in range(4)]
    try:
        # Must complete quickly without deadlocking on the per-block write lock.
        await asyncio.wait_for(
            asyncio.gather(*(c.write_block(0, payload) for c in caches)),
            timeout=10,
        )
        # Concurrent overwrite + read must also never deadlock.
        await asyncio.wait_for(
            asyncio.gather(
                caches[0].write_block(0, payload, overwrite=True),
                caches[1].write_block(0, payload, overwrite=True),
                caches[2].read_block(0),
            ),
            timeout=10,
        )
        assert await caches[0].read_block(0) == payload
    finally:
        for c in caches:
            c.close()
