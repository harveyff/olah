import asyncio
import gzip
import json
from types import SimpleNamespace

import httpx
import pytest

from olah.errors import UpstreamUnavailable
from olah.utils import cache_utils, repo_utils


def _make_app(tmp_path, offline=False):
    config = SimpleNamespace(
        repos_path=str(tmp_path),
        offline=offline,
        hf_url_base=lambda: "https://huggingface.example",
    )
    return SimpleNamespace(state=SimpleNamespace(app_settings=SimpleNamespace(config=config)))


def test_repo_path_helpers_build_expected_locations():
    repos_path = "/srv/repos"

    assert repo_utils.get_org_repo(None, "demo") == "demo"
    assert repo_utils.get_org_repo("team", "demo") == "team/demo"
    assert repo_utils.parse_org_repo("team/demo") == ("team", "demo")
    assert repo_utils.parse_org_repo("demo") == (None, "demo")
    assert repo_utils.parse_org_repo("too/many/parts") == (None, None)
    assert repo_utils.get_meta_save_dir(repos_path, "models", "team", "demo") == (
        "/srv/repos/api/models/team/demo/revision"
    )
    assert repo_utils.get_meta_save_path(repos_path, "models", "team", "demo", "main") == (
        "/srv/repos/api/models/team/demo/revision/main/meta_get.json"
    )
    assert repo_utils.get_file_save_path(
        repos_path, "models", "team", "demo", "main", "weights/model.bin"
    ) == "/srv/repos/heads/models/team/demo/resolve_head/main/weights/model.bin"


def test_get_newest_commit_hf_offline_returns_latest_revision(tmp_path):
    app = _make_app(tmp_path, offline=True)
    older_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "old"
    newer_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "new"
    older_path.mkdir(parents=True)
    newer_path.mkdir(parents=True)
    (older_path / "meta_head.json").write_text(
        json.dumps({"lastModified": "2024-01-01T00:00:00", "sha": "old-sha"}),
        encoding="utf-8",
    )
    (newer_path / "meta_head.json").write_text(
        json.dumps({"lastModified": "2024-02-01T00:00:00", "sha": "new-sha"}),
        encoding="utf-8",
    )

    commit = asyncio.run(repo_utils.get_newest_commit_hf_offline(app, "models", "team", "demo"))

    assert commit == "new-sha"


def test_get_commit_hf_offline_reads_cached_request(tmp_path):
    app = _make_app(tmp_path, offline=True)
    save_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "main" / "meta_get.json"
    save_path.parent.mkdir(parents=True)
    asyncio.run(
        cache_utils.write_cache_request(
            str(save_path),
            status_code=200,
            headers={"content-type": "application/json"},
            content=json.dumps({"sha": "cached-sha"}).encode("utf-8"),
        )
    )

    commit = asyncio.run(repo_utils.get_commit_hf_offline(app, "models", "team", "demo", "main"))

    assert commit == "cached-sha"


def test_get_commit_hf_offline_reads_gzip_cached_request(tmp_path):
    app = _make_app(tmp_path, offline=True)
    save_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "main" / "meta_get.json"
    save_path.parent.mkdir(parents=True)
    asyncio.run(
        cache_utils.write_cache_request(
            str(save_path),
            status_code=200,
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            content=gzip.compress(json.dumps({"sha": "cached-sha"}).encode("utf-8")),
        )
    )

    commit = asyncio.run(repo_utils.get_commit_hf_offline(app, "models", "team", "demo", "main"))

    assert commit == "cached-sha"


def test_get_newest_commit_hf_falls_back_to_offline_on_timeout(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    revision_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "cached"
    revision_path.mkdir(parents=True)
    (revision_path / "meta_head.json").write_text(
        json.dumps({"lastModified": "2024-03-01T00:00:00", "sha": "offline-sha"}),
        encoding="utf-8",
    )

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, *args, **kwargs):
            raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(repo_utils.httpx, "AsyncClient", FakeAsyncClient)

    commit = asyncio.run(
        repo_utils.get_newest_commit_hf(app, "models", "team", "demo", authorization="Bearer token")
    )

    assert commit == "offline-sha"


def test_get_newest_commit_hf_falls_back_to_offline_on_connect_error(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    revision_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "cached"
    revision_path.mkdir(parents=True)
    (revision_path / "meta_head.json").write_text(
        json.dumps({"lastModified": "2024-03-01T00:00:00", "sha": "offline-sha"}),
        encoding="utf-8",
    )

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, *args, **kwargs):
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(repo_utils.httpx, "AsyncClient", FakeAsyncClient)

    commit = asyncio.run(
        repo_utils.get_newest_commit_hf(app, "models", "team", "demo", authorization="Bearer token")
    )

    assert commit == "offline-sha"


class _UpstreamClient:
    """Answers every request with `outcome`: a status code, or an exception to raise."""

    def __init__(self, outcome, calls=None):
        self.outcome = outcome
        self.calls = calls if calls is not None else []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def _answer(self, *args, **kwargs):
        self.calls.append(args)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return SimpleNamespace(status_code=self.outcome, text=json.dumps({"sha": "upstream-sha"}))

    request = _answer
    get = _answer


def _fresh_commit_caches():
    repo_utils._CHECK_COMMIT_CACHE.clear()
    repo_utils._CHECK_COMMIT_INFLIGHT.clear()
    repo_utils._GET_COMMIT_CACHE.clear()
    repo_utils._GET_COMMIT_INFLIGHT.clear()


@pytest.mark.parametrize("outcome", [httpx.ConnectError("offline"), httpx.ConnectTimeout("slow tls"), 503, 429])
def test_check_commit_hf_reports_an_unanswered_upstream_as_unavailable(monkeypatch, tmp_path, outcome):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    calls = []
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(outcome, calls))

    with pytest.raises(UpstreamUnavailable):
        asyncio.run(repo_utils.check_commit_hf(app, "models", "team", "demo", commit="main"))
    assert len(calls) == 1, "an unavailable upstream is not asked again within one check"
    assert repo_utils._CHECK_COMMIT_CACHE == {}


@pytest.mark.parametrize("status", [401, 404])
def test_check_commit_hf_returns_false_when_upstream_says_no(monkeypatch, tmp_path, status):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(status))

    assert asyncio.run(repo_utils.check_commit_hf(app, "models", "team", "demo", commit="main")) is False


def test_get_newest_commit_hf_raises_when_upstream_fails_and_nothing_is_cached(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    monkeypatch.setattr(repo_utils.httpx, "AsyncClient", lambda: _UpstreamClient(httpx.ConnectTimeout("slow tls")))

    with pytest.raises(UpstreamUnavailable):
        asyncio.run(repo_utils.get_newest_commit_hf(app, "models", "team", "demo"))


def test_get_newest_commit_hf_returns_none_when_upstream_says_no(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    monkeypatch.setattr(repo_utils.httpx, "AsyncClient", lambda: _UpstreamClient(404))

    assert asyncio.run(repo_utils.get_newest_commit_hf(app, "models", "team", "demo")) is None


def test_get_commit_hf_raises_when_upstream_fails_and_nothing_is_cached(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(503))

    with pytest.raises(UpstreamUnavailable):
        asyncio.run(repo_utils.get_commit_hf(app, "models", "team", "demo", "main"))
    assert repo_utils._GET_COMMIT_CACHE == {}


def test_get_commit_hf_serves_the_cache_when_upstream_fails(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    save_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "main" / "meta_get.json"
    save_path.parent.mkdir(parents=True)
    asyncio.run(
        cache_utils.write_cache_request(
            str(save_path),
            status_code=200,
            headers={"content-type": "application/json"},
            content=json.dumps({"sha": "cached-sha"}).encode("utf-8"),
        )
    )
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(503))

    assert asyncio.run(repo_utils.get_commit_hf(app, "models", "team", "demo", "main")) == "cached-sha"


def test_get_commit_hf_reads_only_the_cache_once_the_request_found_upstream_down(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    save_path = tmp_path / "api" / "models" / "team" / "demo" / "revision" / "main" / "meta_get.json"
    save_path.parent.mkdir(parents=True)
    asyncio.run(
        cache_utils.write_cache_request(
            str(save_path),
            status_code=200,
            headers={"content-type": "application/json"},
            content=json.dumps({"sha": "cached-sha"}).encode("utf-8"),
        )
    )
    calls = []
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(200, calls))

    async def in_a_request_that_found_upstream_down(commit):
        repo_utils.mark_upstream_down()
        return await repo_utils.get_commit_hf(app, "models", "team", "demo", commit)

    assert asyncio.run(in_a_request_that_found_upstream_down("main")) == "cached-sha"
    with pytest.raises(UpstreamUnavailable):
        asyncio.run(in_a_request_that_found_upstream_down("never-cached"))
    assert calls == []
    assert not repo_utils.upstream_down(), "the flag stays inside the request that set it"


def test_get_commit_hf_returns_none_when_upstream_says_no(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    _fresh_commit_caches()
    monkeypatch.setattr(repo_utils, "create_api_client", lambda: _UpstreamClient(404))

    assert asyncio.run(repo_utils.get_commit_hf(app, "models", "team", "demo", "main")) is None


def test_check_commit_hf_coalesces_concurrent_calls(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    repo_utils._CHECK_COMMIT_CACHE.clear()
    repo_utils._CHECK_COMMIT_INFLIGHT.clear()
    calls = {"count": 0}

    class FakeResponse:
        status_code = 200

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def request(self, *args, **kwargs):
            calls["count"] += 1
            await asyncio.sleep(0.05)
            return FakeResponse()

    monkeypatch.setattr(repo_utils, "create_api_client", lambda: FakeAsyncClient())

    async def run_many():
        return await asyncio.gather(
            *[
                repo_utils.check_commit_hf(app, "models", "team", "demo", commit="main")
                for _ in range(12)
            ]
        )

    results = asyncio.run(run_many())

    assert results == [True] * 12
    assert calls["count"] == 1


def test_get_commit_hf_coalesces_concurrent_calls(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    repo_utils._GET_COMMIT_CACHE.clear()
    repo_utils._GET_COMMIT_INFLIGHT.clear()
    calls = {"count": 0}

    class FakeResponse:
        status_code = 200
        text = json.dumps({"sha": "resolved-sha"})

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, *args, **kwargs):
            calls["count"] += 1
            await asyncio.sleep(0.05)
            return FakeResponse()

    monkeypatch.setattr(repo_utils, "create_api_client", lambda: FakeAsyncClient())

    async def run_many():
        return await asyncio.gather(
            *[
                repo_utils.get_commit_hf(app, "models", "openai", "gpt-oss-20b", "main")
                for _ in range(12)
            ]
        )

    results = asyncio.run(run_many())

    assert results == ["resolved-sha"] * 12
    assert calls["count"] == 1


def test_get_commit_hf_uses_positive_cache(monkeypatch, tmp_path):
    app = _make_app(tmp_path, offline=False)
    repo_utils._GET_COMMIT_CACHE.clear()
    repo_utils._GET_COMMIT_INFLIGHT.clear()
    calls = {"count": 0}

    class FakeResponse:
        status_code = 200
        text = json.dumps({"sha": "resolved-sha"})

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, *args, **kwargs):
            calls["count"] += 1
            return FakeResponse()

    monkeypatch.setattr(repo_utils, "create_api_client", lambda: FakeAsyncClient())

    async def run_twice():
        first = await repo_utils.get_commit_hf(
            app, "models", "openai", "gpt-oss-20b", "main"
        )
        second = await repo_utils.get_commit_hf(
            app, "models", "openai", "gpt-oss-20b", "main"
        )
        return first, second

    first, second = asyncio.run(run_twice())

    assert first == second == "resolved-sha"
    assert calls["count"] == 1
