# coding=utf-8
# Copyright 2024 XiaHan
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import asyncio
import hashlib
import logging
import os
import re
import tempfile
from typing import Any, Dict, Optional, Set

logger = logging.getLogger(__name__)

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def normalize_sha256(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(normalized):
        return None
    return normalized


def lfs_sha256_from_pathsinfo(pathinfo: Dict[str, Any]) -> Optional[str]:
    """Return LFS blob SHA256 from a Hugging Face paths-info row, if present."""
    lfs = pathinfo.get("lfs")
    if not isinstance(lfs, dict):
        return None
    return normalize_sha256(lfs.get("oid"))


async def verify_cache_sha256(
    cache_file,
    expected_sha256: str,
    *,
    save_path: Optional[str] = None,
) -> bool:
    """
    Compare assembled cache content against the expected LFS SHA256.
    On mismatch, invalidate all cached blocks so the next request refetches.
    """
    expected = normalize_sha256(expected_sha256)
    if expected is None:
        return True
    if not cache_file.is_complete():
        return True

    actual = await cache_file.content_sha256()
    if actual == expected:
        logger.info(
            "Cache SHA256 verified for %s",
            save_path or cache_file.path,
        )
        return True

    logger.error(
        "Cache SHA256 mismatch for %s: expected=%s actual=%s — invalidating blocks",
        save_path or cache_file.path,
        expected,
        actual,
    )
    cache_file.invalidate_all_blocks(
        f"sha256 mismatch expected {expected} got {actual}"
    )
    return False


VERIFIED_MARKER = "sha256.verified"

_inflight: Set[str] = set()
_tasks: Set["asyncio.Task[None]"] = set()


def _newest_block_mtime(save_path: str) -> Optional[float]:
    blocks = os.path.join(save_path, "blocks")
    newest = None
    try:
        with os.scandir(blocks) as it:
            for entry in it:
                if not entry.name.startswith("block_"):
                    continue
                mtime = entry.stat().st_mtime
                if newest is None or mtime > newest:
                    newest = mtime
    except OSError:
        return None
    return newest


def is_cache_verified(save_path: str, expected_sha256: str) -> bool:
    """
    True when the marker names this sha and no block was written after it.
    A refetched block is newer than the marker, so it is verified again.
    """
    marker = os.path.join(save_path, VERIFIED_MARKER)
    try:
        with open(marker, "r", encoding="ascii") as f:
            recorded = f.read().strip()
        marker_mtime = os.path.getmtime(marker)
    except OSError:
        return False
    if recorded != expected_sha256:
        return False
    newest = _newest_block_mtime(save_path)
    return newest is not None and newest <= marker_mtime


def _write_verified_marker(save_path: str, expected_sha256: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=save_path, prefix=".sha256.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(expected_sha256)
        os.replace(tmp, os.path.join(save_path, VERIFIED_MARKER))
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


async def _verify_detached(save_path: str, expected: str) -> None:
    from olah.cache.olah_cache import OlahCache

    try:
        cache_file = OlahCache(save_path)
        try:
            if not cache_file.is_complete():
                return
            ok = await verify_cache_sha256(cache_file, expected, save_path=save_path)
        finally:
            cache_file.close()
        if ok:
            _write_verified_marker(save_path, expected)
    except Exception:
        logger.exception("Cache SHA256 verification failed to run for %s", save_path)
    finally:
        _inflight.discard(save_path)


def schedule_cache_sha256_verify(save_path: str, expected_sha256: Optional[str]) -> bool:
    """
    Verify a complete cache file in the background, once.

    The hash used to run at the end of the response body. The bytes had all
    been sent, but the response was not over until a multi-GB file was read
    back, and a keep-alive proxy queues the next request on that connection
    behind it. Returns whether a verification was started.
    """
    expected = normalize_sha256(expected_sha256)
    if expected is None or save_path in _inflight:
        return False
    if is_cache_verified(save_path, expected):
        return False
    _inflight.add(save_path)
    task = asyncio.get_running_loop().create_task(_verify_detached(save_path, expected))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return True
