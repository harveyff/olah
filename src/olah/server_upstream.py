from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

import httpx
from fastapi.responses import Response

from olah.errors import UpstreamUnavailable, error_repo_not_found, error_revision_not_found
from olah.proxy.result import ProxyResult
from olah.server_access import RepoRef
from olah.utils.repo_utils import (
    check_commit_hf,
    get_commit_hf,
    get_commit_hf_offline,
    get_newest_commit_hf,
    mark_upstream_down,
    upstream_down,
)


@dataclass(frozen=True)
class ResolvedCommit:
    requested: str
    resolved: str

    @property
    def refresh_cache(self) -> bool:
        return self.requested != self.resolved


async def get_latest_commit(app, repo: RepoRef, authorization: Optional[str]) -> Optional[str]:
    return await get_newest_commit_hf(
        app,
        repo.repo_type,
        repo.org,
        repo.repo,
        authorization=authorization,
    )


def _is_commit_sha(commit: Optional[str]) -> bool:
    return commit is not None and len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)


async def _cached_commit(app, repo: RepoRef, commit: str) -> Optional[str]:
    try:
        return await get_commit_hf_offline(app, repo.repo_type, repo.org, repo.repo, commit)
    except (OSError, ValueError, KeyError, TypeError):
        return None


async def resolve_requested_commit(
    app,
    repo: RepoRef,
    requested_commit: str,
    authorization: Optional[str],
    repo_visible: bool = False,
    missing_commit_response: Literal["repo_not_found", "revision_not_found"] = "revision_not_found",
) -> Tuple[Optional[ResolvedCommit], Optional[Response]]:
    # A sha names one commit for good. When its metadata is already cached,
    # asking upstream again only adds its timeouts: both checks below fall
    # back to that same cache when upstream fails.
    if _is_commit_sha(requested_commit):
        cached = await _cached_commit(app, repo, requested_commit)
        if cached == requested_commit:
            return ResolvedCommit(requested=requested_commit, resolved=cached), None

    if not app.state.app_settings.config.offline:
        # check_commit_hf is best-effort; get_commit_hf below is authoritative
        # and falls back to the cache when upstream is unavailable.
        try:
            if not repo_visible:
                await check_commit_hf(
                    app,
                    repo.repo_type,
                    repo.org,
                    repo.repo,
                    commit=None,
                    authorization=authorization,
                )
            await check_commit_hf(
                app,
                repo.repo_type,
                repo.org,
                repo.repo,
                commit=requested_commit,
                authorization=authorization,
            )
        except UpstreamUnavailable:
            mark_upstream_down()

    resolved_commit = await get_commit_hf(
        app,
        repo.repo_type,
        repo.org,
        repo.repo,
        commit=requested_commit,
        authorization=authorization,
    )
    if resolved_commit is None:
        if missing_commit_response == "revision_not_found":
            return None, error_revision_not_found(revision=requested_commit)
        return None, error_repo_not_found()
    return ResolvedCommit(requested=requested_commit, resolved=resolved_commit), None


async def prepare_revision_generator(app, resolved_commit: ResolvedCommit, generator_factory: Callable[[str, bool], object]) -> ProxyResult:
    if not app.state.app_settings.config.offline and resolved_commit.refresh_cache and not upstream_down():
        try:
            refresh_result = await generator_factory(resolved_commit.requested, True)
            async for _ in refresh_result.body:
                pass
            return await generator_factory(resolved_commit.resolved, True)
        except (httpx.HTTPError, UpstreamUnavailable):
            # resolve_requested_commit already settled on a commit, from the
            # cache if upstream failed there too: answer with that commit's
            # cached metadata rather than a 504.
            mark_upstream_down()
    return await generator_factory(resolved_commit.resolved, False)
