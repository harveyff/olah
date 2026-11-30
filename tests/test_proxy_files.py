import hashlib
import importlib
import gzip
import json
import os
import sys
import types
from types import SimpleNamespace

import brotli
import httpx
import pytest
from fastapi import Request
from olah.proxy.result import ProxyResult, single_chunk_body


def _load_proxy_files_module():
    sys.modules.pop("olah.proxy.files", None)
    if "portalocker" not in sys.modules:
        portalocker_stub = types.ModuleType("portalocker")

        class _Lock:
            def __init__(self, *args, **kwargs):
                mode = args[1] if len(args) > 1 else kwargs.get("mode", "a+b")
                self._fh = open(args[0], mode)

            def __enter__(self):
                return self._fh

            def __exit__(self, exc_type, exc, tb):
                self._fh.close()
                return False

        portalocker_stub.Lock = _Lock
        portalocker_stub.LOCK_EX = 1
        portalocker_stub.LOCK_SH = 2
        sys.modules["portalocker"] = portalocker_stub

    return importlib.import_module("olah.proxy.files")


proxy_files = _load_proxy_files_module()


def _make_request(method="GET", headers=None, url_path="/demo/file.bin") -> Request:
    raw_headers = []
    for key, value in (headers or {}).items():
        raw_headers.append((key.lower().encode("ascii"), value.encode("ascii")))
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": url_path,
        "raw_path": url_path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18090),
    }
    return Request(scope)


def _make_app(tmp_path, offline=False):
    config = SimpleNamespace(
        offline=offline,
        hf_netloc="huggingface.co",
        hf_lfs_netloc="cdn-lfs.huggingface.co",
        repos_path=str(tmp_path / "repos"),
        hf_url_base=lambda: "https://huggingface.co",
        hf_lfs_url_base=lambda: "https://cdn-lfs.huggingface.co",
    )
    return SimpleNamespace(state=SimpleNamespace(app_settings=SimpleNamespace(config=config)))


def test_get_request_ranges_defaults_to_full_file_and_zero_length():
    assert proxy_files.get_request_ranges(5, None) == ("bytes", [(0, 5)], None)
    assert proxy_files.get_request_ranges(0, None) == ("bytes", [], None)


def test_get_contiguous_ranges_splits_cached_and_remote_segments():
    class FakeCache:
        def _get_block_size(self):
            return 4

        def _get_file_size(self):
            return 12

        def has_block(self, idx):
            return idx == 1

    assert proxy_files.get_contiguous_ranges(FakeCache(), 0, 12) == [
        ((0, 4), True),
        ((4, 8), False),
        ((8, 12), True),
    ]


def test_iter_block_bounded_ranges_splits_at_block_boundaries():
    assert proxy_files.iter_block_bounded_ranges(0, 10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert proxy_files.iter_block_bounded_ranges(6, 14, 4) == [(6, 8), (8, 12), (12, 14)]
    assert proxy_files.iter_block_bounded_ranges(0, 0, 4) == []


@pytest.mark.asyncio
async def test_file_realtime_stream_returns_invalid_data_error_on_bad_pathsinfo(monkeypatch, tmp_path):
    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body("not-json"),
        )

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fake_pathsinfo_generator)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="http://localhost/file.bin",
        request=_make_request(),
        method="GET",
        allow_cache=True,
        commit="main",
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 504
    assert result.headers["x-error-code"] == "ProxyInvalidData"
    assert body == [b""]


@pytest.mark.asyncio
async def test_file_realtime_stream_handles_empty_and_ambiguous_pathsinfo(monkeypatch, tmp_path):
    async def empty_pathsinfo(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body("[]"),
        )

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", empty_pathsinfo)

    async def collect_response():
        result = await proxy_files._file_realtime_stream(
            app=_make_app(tmp_path),
            repo_type="models",
            org="team",
            repo="demo",
            file_path="file.bin",
            save_path=str(tmp_path / "save"),
            head_path=str(tmp_path / "head"),
            url="http://localhost/file.bin",
            request=_make_request(),
            method="GET",
            allow_cache=True,
            commit="main",
        )
        body = [chunk async for chunk in result.body]
        return result.status_code, result.headers, body

    status, headers, _ = await collect_response()
    assert status == 404
    assert headers["x-error-code"] == "EntryNotFound"

    async def multiple_pathsinfo(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": 1}, {"size": 2}])),
        )

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", multiple_pathsinfo)

    status, headers, _ = await collect_response()
    assert status == 504
    assert headers["x-error-code"] == "ProxyTimeout"


@pytest.mark.asyncio
async def test_file_realtime_stream_builds_headers_and_streams_get_chunks(monkeypatch, tmp_path):
    captured = {}

    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": 10}])),
        )

    async def fake_resource_etag(hf_url, authorization=None, offline=False):
        captured["hf_url"] = hf_url
        captured["authorization"] = authorization
        captured["offline"] = offline
        return '"etag-123"'

    async def fake_file_chunk_get(**kwargs):
        captured["chunk_get"] = kwargs
        yield b"abc"
        yield b"def"

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fake_pathsinfo_generator)
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)
    monkeypatch.setattr(proxy_files, "_file_chunk_get", fake_file_chunk_get)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://mirror.example/file.bin?download=1",
        request=_make_request("GET", headers={"range": "bytes=2-5", "authorization": "Bearer t", "host": "mirror.example"}),
        method="GET",
        allow_cache=False,
        commit="abc123",
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 206
    assert result.headers["accept-ranges"] == "bytes"
    assert result.headers["content-length"] == "4"
    assert result.headers["content-range"] == "bytes 2-5/10"
    assert result.headers["etag"] == '"etag-123"'
    assert result.headers["x-repo-commit"] == "abc123"
    assert body == [b"abc", b"def"]
    assert captured["hf_url"] == "https://cdn-lfs.huggingface.co/file.bin?download=1"
    assert captured["authorization"] == "Bearer t"
    assert captured["chunk_get"]["headers"]["host"] == "cdn-lfs.huggingface.co"
    assert captured["chunk_get"]["allow_cache"] is False


@pytest.mark.asyncio
async def test_file_realtime_stream_answers_head_without_asking_upstream_again(monkeypatch, tmp_path):
    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": 3}])),
        )

    async def fake_resource_etag(*args, **kwargs):
        return '"etag-head"'

    def no_upstream_stream():
        raise AssertionError("a HEAD must not open an upstream stream")

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fake_pathsinfo_generator)
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)
    monkeypatch.setattr(proxy_files, "create_stream_client", no_upstream_stream)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://huggingface.co/team/demo/resolve/main/file.bin",
        request=_make_request("HEAD"),
        method="HEAD",
        allow_cache=True,
        commit="main",
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 200
    assert result.headers["content-length"] == "3"
    assert result.headers["accept-ranges"] == "bytes"
    assert "content-range" not in result.headers
    assert result.headers["etag"] == '"etag-head"'
    assert body == []


@pytest.mark.asyncio
async def test_file_realtime_stream_without_repo_context_uses_remote_metadata(monkeypatch, tmp_path):
    captured = {}

    async def fail_pathsinfo(*args, **kwargs):
        raise AssertionError("pathsinfo should not be used without repo context")

    async def fake_remote_file_metadata(app, hf_url, authorization, offline):
        captured["metadata"] = {
            "hf_url": hf_url,
            "authorization": authorization,
            "offline": offline,
        }
        return proxy_files.RemoteFileMetadata(file_size=6, etag='"cdn-etag"')

    async def fake_file_chunk_get(**kwargs):
        captured["chunk_get"] = kwargs
        yield b"hello!"

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fail_pathsinfo)
    monkeypatch.setattr(proxy_files, "_remote_file_metadata", fake_remote_file_metadata)
    monkeypatch.setattr(proxy_files, "_file_chunk_get", fake_file_chunk_get)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://mirror.example/team/demo/hash.bin",
        request=_make_request("GET", headers={"authorization": "Bearer t", "host": "mirror.example"}),
        method="GET",
        allow_cache=False,
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 200
    assert result.headers["accept-ranges"] == "bytes"
    assert result.headers["content-length"] == "6"
    assert result.headers["etag"] == '"cdn-etag"'
    assert body == [b"hello!"]
    assert captured["metadata"]["hf_url"] == "https://cdn-lfs.huggingface.co/team/demo/hash.bin"
    assert captured["chunk_get"]["headers"]["host"] == "cdn-lfs.huggingface.co"


@pytest.mark.asyncio
async def test_file_realtime_stream_returns_proxy_timeout_when_metadata_lookup_fails(monkeypatch, tmp_path):
    async def fake_remote_file_metadata(*args, **kwargs):
        return None

    monkeypatch.setattr(proxy_files, "_remote_file_metadata", fake_remote_file_metadata)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://mirror.example/team/demo/hash.bin",
        request=_make_request("GET", headers={"host": "mirror.example"}),
        method="GET",
        allow_cache=False,
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 504
    assert result.headers["x-error-code"] == "ProxyTimeout"
    assert body == [b""]


@pytest.mark.asyncio
async def test_cdn_and_lfs_generators_use_shared_stream_builder(monkeypatch, tmp_path):
    captured = []

    async def fake_file_realtime_stream(**kwargs):
        captured.append(kwargs)
        return ProxyResult(
            status_code=200,
            headers={"etag": '"ok"'},
            body=single_chunk_body(b""),
        )

    monkeypatch.setattr(proxy_files, "_file_realtime_stream", fake_file_realtime_stream)

    async def fake_check_cache_rules_hf(*args, **kwargs):
        return True

    monkeypatch.setattr(proxy_files, "check_cache_rules_hf", fake_check_cache_rules_hf)

    request = _make_request("GET", headers={"host": "mirror.example"}, url_path="/team/demo/hash.bin")
    app = _make_app(tmp_path)

    cdn_result = await proxy_files.cdn_file_get_generator(
        app=app,
        repo_type="models",
        org="team",
        repo="demo",
        file_hash="hash.bin",
        method="GET",
        request=request,
    )
    assert cdn_result.status_code == 200

    from olah.proxy import lfs as proxy_lfs

    monkeypatch.setattr(proxy_lfs, "_file_realtime_stream", fake_file_realtime_stream)
    lfs_result = await proxy_lfs.lfs_get_generator(
        app=app,
        dir1="aa",
        dir2="bb",
        hash_repo="repohash",
        hash_file="filehash",
        request=request,
    )
    assert lfs_result.status_code == 200

    assert captured[0]["url"] == "http://mirror.example/team/demo/hash.bin"
    assert captured[0].get("repo_type") is None
    assert captured[0]["allow_cache"] is True
    assert captured[1]["url"] == "http://mirror.example/team/demo/hash.bin"
    assert captured[1].get("repo_type") is None
    assert captured[1]["allow_cache"] is False


@pytest.mark.asyncio
async def test_file_realtime_stream_builds_multipart_response_for_multiple_ranges(monkeypatch, tmp_path):
    captured = []

    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": 8}])),
        )

    async def fake_resource_etag(*args, **kwargs):
        return '"etag-multi"'

    async def fake_file_chunk_get(**kwargs):
        captured.append(kwargs["headers"]["range"])
        if kwargs["headers"]["range"] == "bytes=0-1":
            yield b"AB"
        elif kwargs["headers"]["range"] == "bytes=4-5":
            yield b"EF"
        else:
            raise AssertionError(f"unexpected range {kwargs['headers']['range']}")

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fake_pathsinfo_generator)
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)
    monkeypatch.setattr(proxy_files, "_file_chunk_get", fake_file_chunk_get)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://mirror.example/file.bin",
        request=_make_request("GET", headers={"range": "bytes=0-1,4-5", "host": "mirror.example"}),
        method="GET",
        allow_cache=False,
        commit="abc123",
    )
    body_chunks = [
        chunk.encode("utf-8") if isinstance(chunk, str) else chunk
        async for chunk in result.body
    ]
    body = b"".join(body_chunks)

    assert result.status_code == 206
    assert result.headers["accept-ranges"] == "bytes"
    assert result.headers["content-type"].startswith('multipart/byteranges; boundary="')
    assert "content-range" not in result.headers
    boundary = result.headers["content-type"].split('boundary="', 1)[1][:-1]
    assert body.startswith(f"--{boundary}\r\n".encode("ascii"))
    assert b"Content-Range: bytes 0-1/8" in body
    assert b"Content-Range: bytes 4-5/8" in body
    assert b"AB" in body
    assert b"EF" in body
    assert body.endswith(f"--{boundary}--\r\n".encode("ascii"))
    assert int(result.headers["content-length"]) == len(body)
    assert captured == ["bytes=0-1", "bytes=4-5"]


@pytest.mark.asyncio
async def test_file_realtime_stream_rejects_unsatisfiable_ranges(monkeypatch, tmp_path):
    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": 3}])),
        )

    async def fake_resource_etag(*args, **kwargs):
        return '"etag-416"'

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", fake_pathsinfo_generator)
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)
    monkeypatch.setattr(proxy_files, "_file_chunk_get", pytest.fail)

    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "head"),
        url="https://mirror.example/file.bin",
        request=_make_request("HEAD", headers={"range": "bytes=5-9", "host": "mirror.example"}),
        method="HEAD",
        allow_cache=False,
        commit="abc123",
    )
    body = [chunk async for chunk in result.body]

    assert result.status_code == 416
    assert result.headers["accept-ranges"] == "bytes"
    assert result.headers["content-range"] == "bytes */3"
    assert body == [b""]


@pytest.mark.asyncio
async def test_get_file_range_from_cache_reads_sliced_bytes_across_blocks():
    class FakeCache:
        def _get_block_size(self):
            return 4

        def _get_file_size(self):
            return 8

        def has_block(self, idx):
            return idx in {0, 1}

        async def read_block(self, idx):
            return [b"ABCD", b"EFGH"][idx]

    chunks = [
        chunk
        async for chunk in proxy_files._get_file_range_from_cache(
            FakeCache(),
            start_pos=1,
            end_pos=7,
        )
    ]

    assert chunks == [b"BCD", b"EFG"]


@pytest.mark.asyncio
async def test_get_file_range_from_remote_streams_decompressed_content_and_sets_headers():
    captured = {}
    payload = b"remote-data"
    encoded = brotli.compress(payload)

    class FakeResponse:
        status_code = 206
        headers = {"content-encoding": "br"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_raw(self):
            yield encoded[:4]
            yield encoded[4:]

    class FakeClient:
        def stream(self, **kwargs):
            captured["stream"] = kwargs
            return FakeResponse()

    class FakeCache:
        def _get_file_size(self):
            return len(payload)

    remote_info = proxy_files.RemoteInfo(
        method="GET",
        url="https://huggingface.co/file.bin",
        headers={"authorization": "Bearer t"},
    )

    chunks = [
        chunk
        async for chunk in proxy_files._get_file_range_from_remote(
            client=FakeClient(),
            remote_info=remote_info,
            cache_file=FakeCache(),
            start_pos=0,
            end_pos=len(payload),
        )
    ]

    assert b"".join(chunks) == payload
    assert captured["stream"]["headers"]["authorization"] == "Bearer t"
    assert captured["stream"]["headers"]["range"] == f"bytes=0-{len(payload) - 1}"


@pytest.mark.asyncio
async def test_get_file_range_from_remote_raises_on_incomplete_content_length():
    class FakeResponse:
        status_code = 206
        headers = {"content-length": "3"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_raw(self):
            yield b"abc"

    class FakeClient:
        def stream(self, **kwargs):
            return FakeResponse()

    class FakeCache:
        def _get_file_size(self):
            return 10

    remote_info = proxy_files.RemoteInfo("GET", "https://huggingface.co/file.bin", {})

    with pytest.raises(Exception, match="incomplete"):
        chunks = [
            chunk
            async for chunk in proxy_files._get_file_range_from_remote(
                client=FakeClient(),
                remote_info=remote_info,
                cache_file=FakeCache(),
                start_pos=0,
                end_pos=4,
            )
        ]
        assert chunks == [b"abc"]


@pytest.mark.asyncio
async def test_get_file_range_from_remote_supports_chunked_responses_without_content_length():
    payload = b"chunked-data"

    class FakeResponse:
        status_code = 206
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_raw(self):
            yield payload[:5]
            yield payload[5:]

    class FakeClient:
        def stream(self, **kwargs):
            return FakeResponse()

    class FakeCache:
        def _get_file_size(self):
            return len(payload)

    chunks = [
        chunk
        async for chunk in proxy_files._get_file_range_from_remote(
            client=FakeClient(),
            remote_info=proxy_files.RemoteInfo("GET", "https://huggingface.co/file.bin", {}),
            cache_file=FakeCache(),
            start_pos=0,
            end_pos=len(payload),
        )
    ]

    assert b"".join(chunks) == payload


@pytest.mark.asyncio
async def test_get_file_range_from_remote_retries_without_double_yield(monkeypatch):
    payload = b"retry-safe-bytes"
    calls = {"count": 0}

    class FakeResponse:
        status_code = 206
        headers = {"content-length": str(len(payload))}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_raw(self):
            yield payload

    class FakeClient:
        def stream(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise httpx.TransportError("connection reset")
            return FakeResponse()

    class FakeCache:
        file_size = len(payload)
        _stream_reset_nonce = 0

        def _get_file_size(self):
            return self.file_size

        def request_stream_reset(self, start_pos, end_pos, reason):
            self._stream_reset_nonce += 1

    cache = FakeCache()

    monkeypatch.setenv("OLAH_REMOTE_RETRY_MAX", "2")

    chunks = [
        chunk
        async for chunk in proxy_files._get_file_range_from_remote(
            client=FakeClient(),
            remote_info=proxy_files.RemoteInfo("GET", "https://huggingface.co/file.bin", {}),
            cache_file=cache,
            start_pos=0,
            end_pos=len(payload),
        )
    ]

    assert b"".join(chunks) == payload
    assert calls["count"] == 2
    assert cache._stream_reset_nonce == 1


@pytest.mark.asyncio
async def test_remote_file_metadata_returns_none_on_http_errors(monkeypatch):
    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, *args, **kwargs):
            raise httpx.ConnectError("boom")

    monkeypatch.setattr(proxy_files.httpx, "AsyncClient", FakeAsyncClient)

    metadata = await proxy_files._remote_file_metadata(
        app=None,
        hf_url="https://remote/file",
        authorization=None,
        offline=False,
    )

    assert metadata is None


@pytest.mark.asyncio
async def test_file_chunk_get_persists_single_block_files(tmp_path):
    save_path = tmp_path / "repos" / "files" / "models" / "team" / "demo" / "resolve" / "main" / "tiny.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b'{"hello":"world"}'
    encoded = gzip.compress(payload, compresslevel=4)

    class FakeResponse:
        status_code = 206
        headers = {"content-encoding": "gzip"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_raw(self):
            yield encoded[:5]
            yield encoded[5:]

    class FakeClient:
        def stream(self, **kwargs):
            return FakeResponse()

    chunks = [
        chunk
        async for chunk in proxy_files._file_chunk_get(
            app=_make_app(tmp_path),
            save_path=str(save_path),
            head_path=str(tmp_path / "head"),
            client=FakeClient(),
            method="GET",
            url="https://huggingface.co/team/demo/resolve/main/tiny.json",
            headers={},
            allow_cache=True,
            file_size=len(payload),
        )
    ]

    assert b"".join(chunks) == payload
    block_path = save_path / "blocks" / "block_00000000.bin"
    assert block_path.exists()
    assert block_path.stat().st_size > 0


_SHA = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"


def _size_pathsinfo(size):
    async def fake_pathsinfo_generator(*args, **kwargs):
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([{"size": size}])),
        )

    return fake_pathsinfo_generator


async def _head(tmp_path, commit, allow_cache=True):
    result = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="sub/file.bin",
        save_path=str(tmp_path / "save"),
        head_path=str(tmp_path / "heads" / commit / "sub" / "file.bin"),
        url=f"https://huggingface.co/team/demo/resolve/{commit}/sub/file.bin",
        request=_make_request("HEAD"),
        method="HEAD",
        allow_cache=allow_cache,
        commit=commit,
    )
    return result.status_code, result.headers


@pytest.mark.asyncio
async def test_head_at_a_commit_asks_upstream_for_the_etag_once(monkeypatch, tmp_path):
    calls = []

    async def fake_resource_etag(hf_url, authorization=None, offline=False):
        calls.append(hf_url)
        return '"etag-once"' if len(calls) == 1 else None

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", _size_pathsinfo(3))
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)

    for _ in range(2):
        status, headers = await _head(tmp_path, _SHA)
        assert status == 200
        assert headers["etag"] == '"etag-once"'
        assert headers["x-repo-commit"] == _SHA
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_head_without_a_cached_etag_still_fails_when_upstream_does(monkeypatch, tmp_path):
    async def unreachable(*args, **kwargs):
        return None

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", _size_pathsinfo(3))
    monkeypatch.setattr(proxy_files, "_resource_etag", unreachable)

    status, headers = await _head(tmp_path, _SHA)
    assert status == 504
    assert headers["x-error-code"] == "ProxyTimeout"
    assert not (tmp_path / "heads" / _SHA / "sub" / "file.bin").exists()


@pytest.mark.asyncio
async def test_head_etag_is_not_cached_for_a_branch_or_when_caching_is_off(monkeypatch, tmp_path):
    calls = []

    async def fake_resource_etag(hf_url, authorization=None, offline=False):
        calls.append(hf_url)
        return '"etag-live"'

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", _size_pathsinfo(3))
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_resource_etag)

    await _head(tmp_path, "main")
    await _head(tmp_path, "main")
    await _head(tmp_path, _SHA, allow_cache=False)
    await _head(tmp_path, _SHA, allow_cache=False)
    assert len(calls) == 4
    assert not any(tmp_path.rglob("file.bin"))


def _lfs_pathsinfo(size: int, sha256: str):
    async def fake_pathsinfo_generator(*args, **kwargs):
        row = {"size": size, "lfs": {"oid": sha256, "size": size}}
        return ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(json.dumps([row])),
        )

    return fake_pathsinfo_generator


@pytest.mark.asyncio
async def test_lfs_cache_reuses_content_addressed_blob_across_commits_and_renames(monkeypatch, tmp_path):
    payload = b"model-weights-v1"
    sha = hashlib.sha256(payload).hexdigest()
    commit_a = "a" * 40
    commit_b = "b" * 40
    remote_calls = []

    async def fake_remote(client, remote_info, cache_file, start_pos, end_pos):
        remote_calls.append(remote_info.url)
        yield payload[start_pos:end_pos]

    async def fake_etag(*args, **kwargs):
        return f'"{sha}"'

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", _lfs_pathsinfo(len(payload), sha))
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_etag)
    monkeypatch.setattr(proxy_files, "_get_file_range_from_remote", fake_remote)

    app = _make_app(tmp_path)
    repos = tmp_path / "repos"

    async def fetch(commit: str, file_path: str) -> bytes:
        save_path = repos / "files" / "models" / "team" / "demo" / "resolve" / commit / file_path
        head_path = repos / "heads" / "models" / "team" / "demo" / "resolve" / commit / file_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        head_path.parent.mkdir(parents=True, exist_ok=True)
        res = await proxy_files._file_realtime_stream(
            app=app,
            repo_type="models",
            org="team",
            repo="demo",
            file_path=file_path,
            save_path=str(save_path),
            head_path=str(head_path),
            url=f"https://huggingface.co/team/demo/resolve/{commit}/{file_path}",
            request=_make_request("GET"),
            method="GET",
            allow_cache=True,
            commit=commit,
        )
        assert res.status_code == 200
        return b"".join([chunk async for chunk in res.body])

    assert await fetch(commit_a, "weights.strata") == payload
    assert len(remote_calls) == 1
    assert (repos / "files" / "models" / "team" / "demo" / "blobs" / sha / "meta.bin").is_file()

    # New commit and even a renamed path with the same LFS SHA256 must serve from cache with zero upstream fetch.
    assert await fetch(commit_b, "renamed/weights.strata") == payload
    assert len(remote_calls) == 1


@pytest.mark.asyncio
async def test_lfs_cache_reuses_verified_legacy_commit_cache_even_when_new_commit_is_partial(monkeypatch, tmp_path):
    from olah.cache.integrity import _write_verified_marker

    payload = b"legacy-commit-weights-data"
    sha = hashlib.sha256(payload).hexdigest()
    old_commit = "1" * 40
    new_commit = "2" * 40
    repos = tmp_path / "repos"

    legacy_dir = repos / "files" / "models" / "team" / "demo" / "resolve" / old_commit / "model.strata"
    cache = proxy_files.OlahCache.create(str(legacy_dir), block_size=16)
    cache.resize(len(payload))
    await cache.write_block(0, payload[:16])
    await cache.write_block(1, payload[16:].ljust(16, b"\x00"))
    cache.close()
    _write_verified_marker(str(legacy_dir), sha)

    # Simulate an incomplete partial download already started under the new commit.
    partial_dir = repos / "files" / "models" / "team" / "demo" / "resolve" / new_commit / "model.strata"
    partial = proxy_files.OlahCache.create(str(partial_dir), block_size=16)
    partial.resize(len(payload))
    await partial.write_block(0, payload[:16])
    partial.close()

    remote_calls = []

    async def fail_remote(*args, **kwargs):
        remote_calls.append(args)
        raise AssertionError("upstream should not be called when a verified legacy cache exists")
        yield b""

    async def fake_etag(*args, **kwargs):
        return f'"{sha}"'

    monkeypatch.setattr(proxy_files, "pathsinfo_generator", _lfs_pathsinfo(len(payload), sha))
    monkeypatch.setattr(proxy_files, "_resource_etag", fake_etag)
    monkeypatch.setattr(proxy_files, "_get_file_range_from_remote", fail_remote)

    head_path = repos / "heads" / "models" / "team" / "demo" / "resolve" / new_commit / "model.strata"
    head_path.parent.mkdir(parents=True, exist_ok=True)
    res = await proxy_files._file_realtime_stream(
        app=_make_app(tmp_path),
        repo_type="models",
        org="team",
        repo="demo",
        file_path="model.strata",
        save_path=str(partial_dir),
        head_path=str(head_path),
        url=f"https://huggingface.co/team/demo/resolve/{new_commit}/model.strata",
        request=_make_request("GET"),
        method="GET",
        allow_cache=True,
        commit=new_commit,
    )
    body = b"".join([chunk async for chunk in res.body])
    assert body == payload
    assert remote_calls == []

    # Also verify relative repos_path like "./repos" (used in production configs.toml).
    monkeypatch.chdir(tmp_path)
    rel_new = os.path.join("./repos", "files/models/team/demo/resolve", new_commit, "model.strata")
    resolved = proxy_files._resolve_lfs_cache_path(
        "./repos", "models", "team", "demo", "model.strata", rel_new, sha, len(payload), True
    )
    assert os.path.normpath(resolved) == os.path.normpath(os.path.relpath(legacy_dir, tmp_path))


@pytest.mark.asyncio
async def test_lfs_cache_never_reuses_unverified_or_incomplete_legacy_cache(tmp_path):
    from olah.cache.integrity import _write_verified_marker

    payload = b"0123456789abcdef0123456789"
    sha = hashlib.sha256(payload).hexdigest()
    repos = tmp_path / "repos"
    old_commit = "3" * 40
    new_commit = "4" * 40

    legacy_dir = repos / "files" / "models" / "team" / "demo" / "resolve" / old_commit / "model.strata"
    new_dir = repos / "files" / "models" / "team" / "demo" / "resolve" / new_commit / "model.strata"
    cache = proxy_files.OlahCache.create(str(legacy_dir), block_size=16)
    cache.resize(len(payload))
    await cache.write_block(0, payload[:16])
    await cache.write_block(1, payload[16:].ljust(16, b"\x00"))
    cache.close()

    # 1. No sha256.verified marker -> must not reuse legacy dir, falls back to new blobs/{sha}.
    chosen = proxy_files._resolve_lfs_cache_path(
        str(repos), "models", "team", "demo", "model.strata", str(new_dir), sha, len(payload), True
    )
    assert chosen == str(repos / "files" / "models" / "team" / "demo" / "blobs" / sha)

    # 2. Marker present, but a block was evicted (incomplete) -> must not reuse legacy dir.
    _write_verified_marker(str(legacy_dir), sha)
    (legacy_dir / "blocks" / "block_00000001.bin").unlink()
    chosen2 = proxy_files._resolve_lfs_cache_path(
        str(repos), "models", "team", "demo", "model.strata", str(new_dir), sha, len(payload), True
    )
    assert chosen2 == str(repos / "files" / "models" / "team" / "demo" / "blobs" / sha)

