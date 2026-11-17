import sys
import types
from types import SimpleNamespace

import pytest

if "olah.mirror.repos" not in sys.modules:
    mirror_repos_stub = types.ModuleType("olah.mirror.repos")

    class _StubLocalMirrorRepo:
        pass

    mirror_repos_stub.LocalMirrorRepo = _StubLocalMirrorRepo
    sys.modules["olah.mirror.repos"] = mirror_repos_stub

if "git" not in sys.modules:
    git_stub = types.ModuleType("git")
    git_stub.exc = SimpleNamespace(InvalidGitRepositoryError=RuntimeError)
    sys.modules["git"] = git_stub

if "portalocker" not in sys.modules:
    portalocker_stub = types.ModuleType("portalocker")

    class _Lock:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    portalocker_stub.Lock = _Lock
    portalocker_stub.LOCK_EX = 1
    portalocker_stub.LOCK_SH = 2
    sys.modules["portalocker"] = portalocker_stub

if "fastapi_utils.tasks" not in sys.modules:
    fastapi_utils_module = types.ModuleType("fastapi_utils")
    fastapi_utils_tasks = types.ModuleType("fastapi_utils.tasks")

    def repeat_every(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    fastapi_utils_tasks.repeat_every = repeat_every
    sys.modules["fastapi_utils"] = fastapi_utils_module
    sys.modules["fastapi_utils.tasks"] = fastapi_utils_tasks

from olah import errors, server_access, server_mirror, server_responses, server_upstream
from olah import server_api_routes, server_file_routes
from olah.utils import logging as olah_logging
from olah.utils import repo_utils
from olah.proxy.result import ProxyResult, single_chunk_body


def _make_app(*, offline=False, mirrors_path=None):
    config = SimpleNamespace(
        offline=offline,
        mirrors_path=mirrors_path or [],
    )
    return SimpleNamespace(state=SimpleNamespace(app_settings=SimpleNamespace(config=config)))


@pytest.mark.asyncio
async def test_ensure_repo_access_validates_repo_type_and_rules(monkeypatch):
    repo = server_access.build_repo_ref("models", "team", "demo")

    async def fake_check_proxy_rules_hf(*args, **kwargs):
        return False

    monkeypatch.setattr(server_access, "check_proxy_rules_hf", fake_check_proxy_rules_hf)

    denied = await server_access.ensure_repo_access(_make_app(), repo)
    assert denied.status_code == 401

    invalid = await server_access.ensure_repo_access(
        _make_app(),
        server_access.build_repo_ref("unknown", "team", "demo"),
    )
    assert invalid.status_code == 404


@pytest.mark.asyncio
async def test_ensure_repo_visibility_checks_upstream_visibility_with_auth(monkeypatch):
    repo = server_access.build_repo_ref("models", "team", "demo")
    captured = {}

    async def fake_check_proxy_rules_hf(*args, **kwargs):
        return True

    async def fake_check_commit_hf(app, repo_type, org, repo_name, commit, authorization=None):
        captured["call"] = (repo_type, org, repo_name, commit, authorization)
        return False

    monkeypatch.setattr(server_access, "check_proxy_rules_hf", fake_check_proxy_rules_hf)
    monkeypatch.setattr(server_access, "check_commit_hf", fake_check_commit_hf)

    denied = await server_access.ensure_repo_visibility(_make_app(), repo, "Bearer secret")

    assert denied.status_code == 401
    assert captured["call"] == ("models", "team", "demo", None, "Bearer secret")


def test_parse_repo_helpers_cover_compact_and_default_model_routes():
    parsed = server_access.parse_repo_ref("datasets", "team/demo")
    assert parsed == server_access.RepoRef(repo_type="datasets", org="team", repo="demo")

    default_model = server_access.parse_resolve_repo_ref("team", "demo")
    assert default_model == server_access.RepoRef(repo_type="models", org="team", repo="demo")

    assert server_access.parse_repo_ref("models", "too/many/parts") is None


def test_load_local_mirror_payload_uses_shared_lookup_and_org_optional(monkeypatch):
    seen = {}

    class FakeRepo:
        def __init__(self, git_path, repo_type, org, repo):
            seen["init"] = (git_path, repo_type, org, repo)

    monkeypatch.setattr(server_mirror, "LocalMirrorRepo", FakeRepo)
    monkeypatch.setattr(server_mirror.os.path, "exists", lambda path: path.endswith("/models/demo"))

    logger = SimpleNamespace(warning=lambda *_args, **_kwargs: None)
    payload = server_mirror.load_local_mirror_payload(
        _make_app(mirrors_path=["/mirror-root"]),
        server_access.build_repo_ref("models", None, "demo"),
        lambda local_repo: {"repo": local_repo.__class__.__name__},
        logger,
    )

    assert payload == {"repo": "FakeRepo"}
    assert seen["init"] == ("/mirror-root/models/demo", "models", None, "demo")


@pytest.mark.asyncio
async def test_resolve_requested_commit_centralizes_repo_and_revision_errors(monkeypatch):
    app = _make_app()
    repo = server_access.build_repo_ref("models", "team", "demo")

    async def fake_check_commit_hf(app, repo_type, org, repo_name, commit, authorization=None):
        return False

    async def fake_get_commit_hf(*args, **kwargs):
        return None

    monkeypatch.setattr(server_upstream, "check_commit_hf", fake_check_commit_hf)
    monkeypatch.setattr(server_upstream, "get_commit_hf", fake_get_commit_hf)

    _, revision_error = await server_upstream.resolve_requested_commit(
        app,
        repo,
        "missing",
        "Bearer t",
        missing_commit_response="revision_not_found",
    )
    assert revision_error.status_code == 404

    _, repo_error = await server_upstream.resolve_requested_commit(
        app,
        repo,
        "missing",
        "Bearer t",
        missing_commit_response="repo_not_found",
    )
    assert repo_error.status_code == 401


@pytest.mark.asyncio
async def test_resolve_requested_commit_skips_duplicate_repo_check_after_visibility_pass(monkeypatch):
    app = _make_app()
    repo = server_access.build_repo_ref("models", "team", "demo")
    calls = []

    async def fake_check_commit_hf(app, repo_type, org, repo_name, commit, authorization=None):
        calls.append(commit)
        return True

    async def fake_get_commit_hf(*args, **kwargs):
        return "abc123"

    monkeypatch.setattr(server_upstream, "check_commit_hf", fake_check_commit_hf)
    monkeypatch.setattr(server_upstream, "get_commit_hf", fake_get_commit_hf)

    resolved, error = await server_upstream.resolve_requested_commit(
        app,
        repo,
        "main",
        "Bearer t",
        repo_visible=True,
    )

    assert error is None
    assert resolved == server_upstream.ResolvedCommit(requested="main", resolved="abc123")
    assert calls == ["main"]


@pytest.mark.asyncio
async def test_get_latest_commit_uses_offline_cache_lookup(monkeypatch):
    app = _make_app(offline=True)
    repo = server_access.build_repo_ref("models", "team", "demo")

    async def fake_get_newest_commit_hf(app, repo_type, org, repo_name, authorization=None):
        assert app.state.app_settings.config.offline is True
        assert (repo_type, org, repo_name, authorization) == ("models", "team", "demo", "Bearer t")
        return "cached-sha"

    monkeypatch.setattr(server_upstream, "get_newest_commit_hf", fake_get_newest_commit_hf)

    latest_commit = await server_upstream.get_latest_commit(app, repo, "Bearer t")

    assert latest_commit == "cached-sha"


@pytest.mark.asyncio
async def test_prepare_revision_generator_refreshes_alias_before_resolved_commit():
    app = _make_app(offline=False)
    calls = []

    async def generator_factory(commit, override_cache):
        calls.append((commit, override_cache))
        return ProxyResult(
            status_code=200,
            headers={"x-commit": commit},
            body=single_chunk_body(commit.encode("utf-8")),
        )

    generator = await server_upstream.prepare_revision_generator(
        app,
        server_upstream.ResolvedCommit(requested="main", resolved="abc123"),
        generator_factory,
    )

    assert generator.status_code == 200
    assert calls == [("main", True), ("abc123", True)]
    assert generator.headers == {"x-commit": "abc123"}


@pytest.mark.asyncio
async def test_build_streaming_response_supports_generators_with_and_without_status():
    response = await server_responses.build_streaming_response(
        ProxyResult(
            status_code=206,
            headers={"content-range": "bytes 0-1/2"},
            body=single_chunk_body(b"ab"),
        )
    )
    assert response.status_code == 206
    assert response.headers["content-range"] == "bytes 0-1/2"

    response = await server_responses.build_streaming_response(
        ProxyResult(
            status_code=200,
            headers={"content-type": "application/json"},
            body=single_chunk_body(b"{}"),
        )
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"


def test_importing_server_module_has_no_init_side_effects():
    import importlib

    sys.modules.pop("olah.server", None)
    server_module = importlib.import_module("olah.server")

    assert not hasattr(server_module.app.state, "app_settings")


def test_main_and_cli_share_run_server(monkeypatch):
    import importlib

    server_module = importlib.import_module("olah.server")
    calls = []
    args = SimpleNamespace(host="127.0.0.1", port=8090, ssl_key=None, ssl_cert=None)

    monkeypatch.setattr(server_module, "init", lambda: calls.append("init") or args)
    monkeypatch.setattr(server_module, "run_server", lambda received: calls.append(("run_server", received)))

    server_module.main()
    server_module.cli()

    assert calls == ["init", ("run_server", args), "init", ("run_server", args)]


def test_run_server_uses_initialized_app_instance(monkeypatch):
    import importlib

    server_module = importlib.import_module("olah.server")
    calls = {}
    args = SimpleNamespace(host="127.0.0.1", port=8090, ssl_key=None, ssl_cert=None)
    server_module.app.state.app_settings = server_module.AppSettings()

    def fake_run(app, **kwargs):
        calls["app"] = app
        calls["kwargs"] = kwargs

    monkeypatch.setattr("uvicorn.run", fake_run)

    server_module.run_server(args)

    assert calls["app"] is server_module.app
    assert hasattr(calls["app"].state, "app_settings")
    assert calls["kwargs"]["host"] == "127.0.0.1"
    assert calls["kwargs"]["port"] == 8090


def test_build_logger_redirects_stdout_and_stderr_only_once(tmp_path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    original_handler = olah_logging.handler

    try:
        olah_logging.handler = None
        olah_logging._original_stdout = original_stdout
        olah_logging._original_stderr = original_stderr

        first = olah_logging.build_logger("olah-test-1", "test.log", logger_dir=str(tmp_path))
        stdout_wrapper = sys.stdout
        stderr_wrapper = sys.stderr

        second = olah_logging.build_logger("olah-test-2", "test.log", logger_dir=str(tmp_path))

        assert first.name == "olah-test-1"
        assert second.name == "olah-test-2"
        assert sys.stdout is stdout_wrapper
        assert sys.stderr is stderr_wrapper
        assert stdout_wrapper.terminal is original_stdout
        assert stderr_wrapper.terminal is original_stderr
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        if olah_logging.handler is not None:
            olah_logging.handler.close()
        olah_logging.handler = original_handler


@pytest.mark.asyncio
async def test_meta_proxy_common_checks_visibility_before_local_mirror(monkeypatch):
    app = _make_app()
    app.state.logger = None

    async def fake_ensure_repo_visibility(app, repo, authorization):
        return errors.error_repo_not_found()

    monkeypatch.setattr(server_api_routes, "ensure_repo_visibility", fake_ensure_repo_visibility)
    monkeypatch.setattr(server_api_routes, "load_local_mirror_payload", pytest.fail)

    response = await server_api_routes.meta_proxy_common(
        app,
        repo_type="models",
        org="team",
        repo="demo",
        commit="main",
        method="get",
        authorization=None,
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_file_get_common_checks_access_before_local_mirror(monkeypatch):
    from fastapi import Request

    app = _make_app()
    app.state.logger = None

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/team/demo/resolve/main/file.bin",
        "raw_path": b"/team/demo/resolve/main/file.bin",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18090),
    }

    async def fake_ensure_repo_access(app, repo):
        return errors.error_repo_not_found()

    monkeypatch.setattr(server_file_routes, "ensure_repo_access", fake_ensure_repo_access)
    monkeypatch.setattr(server_file_routes, "load_local_mirror_payload", pytest.fail)

    response = await server_file_routes.file_get_common(
        app,
        repo_type="models",
        org="team",
        repo="demo",
        commit="main",
        file_path="file.bin",
        request=Request(scope),
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_cdn_proxy_common_checks_visibility_before_generator(monkeypatch):
    from fastapi import Request

    app = _make_app()
    app.state.logger = None

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/team/demo/hash.bin",
        "raw_path": b"/team/demo/hash.bin",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18090),
    }

    async def fake_ensure_repo_visibility(app, repo, authorization):
        return errors.error_repo_not_found()

    monkeypatch.setattr(server_file_routes, "ensure_repo_visibility", fake_ensure_repo_visibility)
    monkeypatch.setattr(server_file_routes, "cdn_file_get_generator", pytest.fail)

    response = await server_file_routes.cdn_proxy_common(
        app,
        repo_type="models",
        org="team",
        repo="demo",
        hash_file="hash.bin",
        request=Request(scope),
        method="GET",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_whoami_v2_returns_gateway_timeout_on_upstream_http_errors(monkeypatch):
    from fastapi import Request

    app = _make_app()
    app.state.app_settings.config.hf_netloc = "huggingface.co"
    app.state.app_settings.config.hf_url_base = lambda: "https://huggingface.co"

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/whoami-v2",
        "raw_path": b"/api/whoami-v2",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18090),
        "app": app,
    }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, *args, **kwargs):
            raise server_api_routes.httpx.ConnectError("boom")

    monkeypatch.setattr(server_api_routes.httpx, "AsyncClient", FakeClient)

    response = await server_api_routes.whoami_v2(Request(scope))

    assert response.status_code == 504


@pytest.mark.asyncio
async def test_check_connection_treats_redirects_as_reachable(monkeypatch):
    import importlib

    server_module = importlib.import_module("olah.server")
    captured = {}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["follow_redirects"] = kwargs.get("follow_redirects")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method, url, timeout):
            captured["request"] = (method, url, timeout)
            return SimpleNamespace(status_code=307)

    monkeypatch.setattr(server_module.httpx, "AsyncClient", FakeClient)

    ok = await server_module.check_connection(
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/.gitattributes"
    )

    assert ok is True
    assert captured["follow_redirects"] is True
    assert captured["request"] == (
        "HEAD",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/.gitattributes",
        10,
    )


@pytest.mark.asyncio
async def test_check_connection_returns_false_on_http_errors(monkeypatch):
    import importlib

    server_module = importlib.import_module("olah.server")

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, method, url, timeout):
            raise server_module.httpx.ConnectError("boom")

    monkeypatch.setattr(server_module.httpx, "AsyncClient", FakeClient)

    ok = await server_module.check_connection("https://huggingface.co")

    assert ok is False


def test_normalize_server_host_accepts_single_host_and_rejects_multiple():
    import importlib

    server_module = importlib.import_module("olah.server")

    assert server_module.normalize_server_host("127.0.0.1") == "127.0.0.1"
    assert server_module.normalize_server_host(" 127.0.0.1 ") == "127.0.0.1"
    assert server_module.normalize_server_host(["127.0.0.1"]) == "127.0.0.1"

    with pytest.raises(ValueError, match="Multiple hosts are not supported"):
        server_module.normalize_server_host("127.0.0.1,0.0.0.0")


def test_repo_name_from_cache_path_supports_posix_and_windows_separators():
    assert server_file_routes._repo_name_from_cache_path("/tmp/repos/api/models/org/repo") == "org/repo"
    assert server_file_routes._repo_name_from_cache_path(r"C:\repos\api\models\org\repo") == "org/repo"


# --- /refs proxy -----------------------------------------------------------

import httpx as _httpx
from fastapi import FastAPI as _FastAPI
from fastapi.testclient import TestClient as _TestClient

_REFS_BODY = b'{"branches":[{"name":"main","ref":"refs/heads/main","targetCommit":"4af51b3542f775b0a8e4b310bfb3f17e01c306c9"}],"tags":[],"converts":[]}'


def _refs_client(monkeypatch, handler, *, offline=False, repos_path=None):
    calls = []

    def recording(request):
        calls.append(request)
        return handler(request)

    real_client = _httpx.AsyncClient

    class FakeAsyncClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = _httpx.MockTransport(recording)
            super().__init__(*args, **kwargs)

    async def allow(app, repo):
        return None

    monkeypatch.setattr(server_api_routes.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(server_api_routes, "ensure_repo_access", allow)
    monkeypatch.setattr(server_api_routes, "_REFS_LAST_GOOD", {})
    app = _FastAPI()
    app.include_router(server_api_routes.router)
    app.state.app_settings = SimpleNamespace(
        config=SimpleNamespace(
            offline=offline,
            hf_netloc="huggingface.co",
            hf_url_base=lambda: "https://huggingface.co",
            repos_path=repos_path,
        )
    )
    return _TestClient(app), calls


def test_refs_proxies_upstream_for_org_and_bare_repos(monkeypatch):
    client, calls = _refs_client(
        monkeypatch,
        lambda r: _httpx.Response(200, content=_REFS_BODY, headers={"content-type": "application/json"}),
    )

    got = client.get("/api/models/unsloth/Qwen3.8-27B-GGUF/refs", headers={"authorization": "Bearer t"})
    assert got.status_code == 200
    assert got.content == _REFS_BODY
    assert str(calls[-1].url) == "https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF/refs"
    assert calls[-1].headers["authorization"] == "Bearer t"

    bare = client.get("/api/models/gpt2/refs")
    assert bare.status_code == 200
    assert str(calls[-1].url) == "https://huggingface.co/api/models/gpt2/refs"


def test_refs_serves_last_good_answer_when_upstream_fails(monkeypatch):
    state = {"up": True}

    def handler(request):
        if not state["up"]:
            raise _httpx.ConnectTimeout("down", request=request)
        return _httpx.Response(200, content=_REFS_BODY, headers={"content-type": "application/json"})

    client, _ = _refs_client(monkeypatch, handler)
    assert client.get("/api/models/unsloth/r/refs").status_code == 200

    state["up"] = False
    stale = client.get("/api/models/unsloth/r/refs")
    assert stale.status_code == 200
    assert stale.content == _REFS_BODY

    assert client.get("/api/models/unsloth/never-seen/refs").status_code == 504
    assert client.get("/api/models/unsloth/r/refs", headers={"authorization": "Bearer other"}).status_code == 504


def test_refs_passes_upstream_client_errors_through_uncached(monkeypatch):
    client, _ = _refs_client(monkeypatch, lambda r: _httpx.Response(401, json={"error": "Repository not found"}))
    got = client.get("/api/models/unsloth/private/refs")
    assert got.status_code == 401
    assert server_api_routes._REFS_LAST_GOOD == {}


def test_refs_offline_never_asks_upstream(monkeypatch):
    client, calls = _refs_client(monkeypatch, lambda r: _httpx.Response(200, content=_REFS_BODY), offline=True)
    assert client.get("/api/models/unsloth/r/refs").status_code == 504
    assert calls == []


_PINNED = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"


def _upstream_must_not_be_asked(monkeypatch):
    async def fail(*args, **kwargs):
        raise AssertionError("upstream asked about a cached commit")

    monkeypatch.setattr(server_upstream, "check_commit_hf", fail)
    monkeypatch.setattr(server_upstream, "get_commit_hf", fail)


@pytest.mark.asyncio
async def test_resolve_requested_commit_serves_a_cached_sha_without_upstream(monkeypatch):
    app = _make_app()
    repo = server_access.build_repo_ref("models", "team", "demo")

    async def cached(app, repo_type, org, repo_name, commit):
        return commit

    monkeypatch.setattr(server_upstream, "get_commit_hf_offline", cached)
    _upstream_must_not_be_asked(monkeypatch)

    resolved, error = await server_upstream.resolve_requested_commit(app, repo, _PINNED, None)

    assert error is None
    assert resolved == server_upstream.ResolvedCommit(requested=_PINNED, resolved=_PINNED)


@pytest.mark.asyncio
async def test_resolve_requested_commit_asks_upstream_for_branches_and_uncached_shas(monkeypatch):
    app = _make_app()
    repo = server_access.build_repo_ref("models", "team", "demo")
    offline, upstream = [], []

    async def not_cached(app, repo_type, org, repo_name, commit):
        offline.append(commit)
        return None

    async def fake_check_commit_hf(app, repo_type, org, repo_name, commit, authorization=None):
        return True

    async def fake_get_commit_hf(app, repo_type, org, repo_name, commit, authorization=None):
        upstream.append(commit)
        return _PINNED

    monkeypatch.setattr(server_upstream, "get_commit_hf_offline", not_cached)
    monkeypatch.setattr(server_upstream, "check_commit_hf", fake_check_commit_hf)
    monkeypatch.setattr(server_upstream, "get_commit_hf", fake_get_commit_hf)

    for requested in ("main", _PINNED, _PINNED.upper()):
        resolved, error = await server_upstream.resolve_requested_commit(app, repo, requested, None)
        assert error is None
        assert resolved.resolved == _PINNED

    assert offline == [_PINNED]
    assert upstream == ["main", _PINNED, _PINNED.upper()]


def test_refs_last_good_answer_survives_a_restart(monkeypatch, tmp_path):
    state = {"up": True}

    def handler(request):
        if not state["up"]:
            raise _httpx.ConnectTimeout("down", request=request)
        return _httpx.Response(200, content=_REFS_BODY, headers={"content-type": "application/json"})

    client, _ = _refs_client(monkeypatch, handler, repos_path=str(tmp_path))
    assert client.get("/api/models/unsloth/r/refs", headers={"authorization": "Bearer t"}).status_code == 200

    state["up"] = False
    # A fresh process starts with nothing in memory.
    client, _ = _refs_client(monkeypatch, handler, repos_path=str(tmp_path))
    stale = client.get("/api/models/unsloth/r/refs", headers={"authorization": "Bearer t"})
    assert stale.status_code == 200
    assert stale.content == _REFS_BODY
    assert stale.headers["content-type"] == "application/json"
    other = client.get("/api/models/unsloth/r/refs", headers={"authorization": "Bearer other"})
    assert other.status_code == 504, "an answer is only replayed to the same authorization"


def _visibility_client(monkeypatch, check_commit_hf):
    from olah import server

    async def allow(*args, **kwargs):
        return True

    monkeypatch.setattr(server_access, "check_proxy_rules_hf", allow)
    monkeypatch.setattr(server_access, "check_commit_hf", check_commit_hf)
    app = _FastAPI()
    app.include_router(server_api_routes.router)
    app.add_exception_handler(errors.UpstreamUnavailable, server.upstream_unavailable_handler)
    app.state.app_settings = SimpleNamespace(config=SimpleNamespace(offline=False, mirrors_path=[]))
    return _TestClient(app)


def test_revision_answers_504_when_upstream_cannot_confirm_the_repo(monkeypatch):
    async def unavailable(*args, **kwargs):
        raise errors.UpstreamUnavailable("https://huggingface.co/api/models/unsloth/r")

    got = _visibility_client(monkeypatch, unavailable).get("/api/models/unsloth/r/revision/main")

    assert got.status_code == 504
    assert got.headers["x-error-code"] == "ProxyTimeout"


def _stale_client(monkeypatch, tmp_path, check_commit_hf, served):
    """A client whose metadata comes from a fake cache, recording what each step asked."""
    client = _visibility_client(monkeypatch, check_commit_hf)
    client.app.state.app_settings.config.repos_path = str(tmp_path)

    async def cached_commit(app, repo_type, org, repo, commit, authorization=None):
        served.append(("commit", commit, repo_utils.upstream_down()))
        return _PINNED

    async def meta(app, repo_type, org, repo, commit, override_cache, method, authorization):
        served.append(("meta", commit, override_cache))
        return ProxyResult(status_code=200, headers={"content-type": "application/json"},
                           body=single_chunk_body(b'{"sha":"%s"}' % _PINNED.encode()))

    async def visible_once(*args, **kwargs):
        return True

    monkeypatch.setattr(server_upstream, "get_commit_hf", cached_commit)
    monkeypatch.setattr(server_upstream, "check_commit_hf", visible_once)
    monkeypatch.setattr(server_api_routes, "meta_generator", meta)
    return client


def test_revision_serves_the_cache_while_upstream_is_down_for_a_repo_seen_before(monkeypatch, tmp_path):
    state = {"up": True}

    async def check(*args, **kwargs):
        if not state["up"]:
            raise errors.UpstreamUnavailable("https://huggingface.co/api/models/unsloth/r")
        return True

    served = []
    client = _stale_client(monkeypatch, tmp_path, check, served)
    assert client.get("/api/models/unsloth/r/revision/main").status_code == 200

    state["up"] = False
    served.clear()
    got = client.get("/api/models/unsloth/r/revision/main")

    assert got.status_code == 200
    assert got.json() == {"sha": _PINNED}
    assert served == [("commit", "main", True), ("meta", _PINNED, False)], (
        "once upstream is found down, the request neither asks it again nor refreshes main"
    )

    other = client.get("/api/models/unsloth/r/revision/main", headers={"authorization": "Bearer other"})
    assert other.status_code == 504, "the cache is only served to an authorization upstream confirmed"
    assert client.get("/api/models/unsloth/never-seen/revision/main").status_code == 504


@pytest.mark.asyncio
async def test_prepare_revision_generator_serves_the_cached_commit_when_the_refresh_fails():
    calls = []

    async def factory(commit, override_cache):
        calls.append((commit, override_cache))
        if override_cache:
            raise _httpx.ConnectTimeout("slow tls")
        return ProxyResult(status_code=200, headers={}, body=single_chunk_body(b"cached"))

    resolved = server_upstream.ResolvedCommit(requested="main", resolved=_PINNED)
    result = await server_upstream.prepare_revision_generator(_make_app(), resolved, factory)

    assert result.status_code == 200
    assert calls == [("main", True), (_PINNED, False)]
    assert repo_utils.upstream_down()


def test_revision_still_answers_401_when_upstream_says_the_repo_is_missing(monkeypatch):
    async def missing(*args, **kwargs):
        return False

    got = _visibility_client(monkeypatch, missing).get("/api/models/unsloth/r/revision/main")

    assert got.status_code == 401
    assert got.headers["x-error-code"] == "RepoNotFound"
