import gzip
import json

from olah.proxy.tree import build_hf_tree_url
import asyncio

from olah.proxy import tree
from olah.utils.api_proxy_utils import build_upstream_api_headers, normalize_api_response, without_xet_hashes


_TREE_WITH_XET = [
    {"type": "directory", "oid": "1", "size": 0, "path": "textual"},
    {"type": "file", "oid": "2", "size": 9, "path": "textual/model.onnx",
     "lfs": {"oid": "ab" * 32, "size": 9, "pointerSize": 134}, "xetHash": "cd" * 32},
]
_TREE_WITHOUT_XET = [
    {"type": "directory", "oid": "1", "size": 0, "path": "textual"},
    {"type": "file", "oid": "2", "size": 9, "path": "textual/model.onnx",
     "lfs": {"oid": "ab" * 32, "size": 9, "pointerSize": 134}},
]


def test_without_xet_hashes_drops_the_field_and_fixes_content_length():
    content, headers = without_xet_hashes(json.dumps(_TREE_WITH_XET).encode(), {"content-length": "1", "etag": "e"})

    assert json.loads(content) == _TREE_WITHOUT_XET
    assert headers == {"content-length": str(len(content)), "etag": "e"}


def test_without_xet_hashes_leaves_other_payloads_byte_for_byte():
    for payload in (json.dumps(_TREE_WITHOUT_XET).encode(), b'{"error": "x"}', b"not json"):
        assert without_xet_hashes(payload, {"content-length": "7"}) == (payload, {"content-length": "7"})


def test_tree_cache_hides_xet_hashes_but_keeps_them_on_disk(monkeypatch, tmp_path):
    raw = json.dumps(_TREE_WITH_XET).encode()

    async def cached(save_path):
        return {"status_code": 200, "headers": {"content-type": "application/json"}, "content": raw}

    monkeypatch.setattr(tree, "read_cache_request", cached)

    async def serve():
        result = await tree._tree_cache_generator(str(tmp_path / "tree.json"))
        return b"".join([chunk async for chunk in result.body])

    assert json.loads(asyncio.run(serve())) == _TREE_WITHOUT_XET


def test_tree_upstream_hides_xet_hashes_but_caches_what_upstream_sent(monkeypatch, tmp_path):
    raw = json.dumps(_TREE_WITH_XET).encode()
    saved = {}

    class _Response:
        status_code = 200
        headers = {"content-type": "application/json", "content-length": str(len(raw))}

        async def aread(self):
            return raw

    class _Stream:
        async def __aenter__(self):
            return _Response()

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, **kwargs):
            return _Stream()

    async def fake_write(save_path, status_code, headers, content):
        saved["content"] = content

    monkeypatch.setattr(tree.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(tree, "write_cache_request", fake_write)

    async def serve():
        result = await tree._tree_proxy_generator(
            None, {}, "https://hf.example/api/models/a/b/tree/main", "get", {}, True, str(tmp_path / "t" / "tree.json")
        )
        body = b"".join([chunk async for chunk in result.body])
        return result, body

    result, body = asyncio.run(serve())

    assert json.loads(body) == _TREE_WITHOUT_XET
    assert result.headers["content-length"] == str(len(body))
    assert saved["content"] == raw


def test_build_upstream_api_headers_requests_identity():
    headers = build_upstream_api_headers("token-abc")
    assert headers["Accept-Encoding"] == "identity"
    assert headers["authorization"] == "token-abc"


def test_build_upstream_api_headers_without_token():
    headers = build_upstream_api_headers(None)
    assert headers == {"Accept-Encoding": "identity"}


def test_normalize_api_response_decompresses_gzip_header():
    payload = b'[{"path":"model.gguf","type":"file","size":123}]'
    encoded = gzip.compress(payload)
    content, headers = normalize_api_response(
        encoded,
        {"Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    assert content == payload
    assert "content-encoding" not in headers
    assert headers["content-length"] == str(len(payload))


def test_normalize_api_response_decompresses_gzip_magic_without_header():
    payload = b'{"ok": true}'
    encoded = gzip.compress(payload)
    content, headers = normalize_api_response(encoded, {"Content-Type": "application/json"})
    assert content == payload
    assert "content-encoding" not in headers


def test_normalize_api_response_passthrough_plain_json():
    payload = b'[{"path":"a.bin","type":"file"}]'
    content, headers = normalize_api_response(
        payload,
        {"Content-Type": "application/json", "Content-Length": str(len(payload))},
    )
    assert content == payload
    assert headers["content-type"] == "application/json"


def test_build_hf_tree_url_root_matches_hf_api():
    url = build_hf_tree_url(
        "https://huggingface.co",
        "models",
        "org/repo",
        "main",
        "",
    )
    assert url == "https://huggingface.co/api/models/org/repo/tree/main"


def test_build_hf_tree_url_subdirectory():
    url = build_hf_tree_url(
        "https://huggingface.co/",
        "models",
        "org/repo",
        "main",
        "weights/",
    )
    assert url == "https://huggingface.co/api/models/org/repo/tree/main/weights"


def test_normalize_api_response_roundtrip_json():
    entries = [{"path": "a.gguf", "type": "file", "size": 42}]
    raw = json.dumps(entries).encode("utf-8")
    content, _ = normalize_api_response(raw, {"Content-Type": "application/json"})
    assert json.loads(content.decode("utf-8")) == entries
