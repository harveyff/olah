import hashlib
import os
from dataclasses import dataclass
from typing import Literal, Optional

from fastapi.responses import Response

from olah.constants import REPO_TYPES_MAPPING
from olah.errors import UpstreamUnavailable, error_page_not_found, error_repo_not_found
from olah.utils.repo_utils import get_org_repo, parse_org_repo
from olah.utils.repo_utils import check_commit_hf, mark_upstream_down
from olah.utils.rule_utils import check_proxy_rules_hf

RepoType = Literal["models", "datasets", "spaces"]


@dataclass(frozen=True)
class RepoRef:
    repo_type: str
    org: Optional[str]
    repo: str

    @property
    def org_repo(self) -> str:
        return get_org_repo(self.org, self.repo)


def build_repo_ref(repo_type: str, org: Optional[str], repo: str) -> RepoRef:
    return RepoRef(repo_type=repo_type, org=org, repo=repo)


def parse_repo_ref(repo_type: str, org_repo: str) -> Optional[RepoRef]:
    org, repo = parse_org_repo(org_repo)
    if org is None and repo is None:
        return None
    return build_repo_ref(repo_type, org, repo)


def parse_resolve_repo_ref(org_or_repo_type: str, repo_name: str) -> Optional[RepoRef]:
    if org_or_repo_type in REPO_TYPES_MAPPING:
        return parse_repo_ref(org_or_repo_type, repo_name)
    return build_repo_ref("models", org_or_repo_type, repo_name)


async def ensure_repo_access(app, repo: RepoRef) -> Optional[Response]:
    if repo.repo_type not in REPO_TYPES_MAPPING:
        return error_page_not_found()
    if not await check_proxy_rules_hf(app, repo.repo_type, repo.org, repo.repo):
        return error_repo_not_found()
    return None


def _visible_marker_path(config, repo: RepoRef, authorization: Optional[str]) -> Optional[str]:
    repos_path = getattr(config, "repos_path", None)
    if not repos_path:
        return None
    key = f"{repo.repo_type}/{repo.org_repo}|{authorization or ''}"
    return os.path.join(repos_path, "api", "visible", hashlib.sha256(key.encode("utf-8")).hexdigest())


def _remember_visible(path: Optional[str]) -> None:
    if path is None or os.path.exists(path):
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8"):
            pass
    except OSError:
        pass


async def ensure_repo_visibility(app, repo: RepoRef, authorization: Optional[str]) -> Optional[Response]:
    access_error = await ensure_repo_access(app, repo)
    if access_error is not None:
        return access_error
    config = app.state.app_settings.config
    if config.offline:
        return None
    marker = _visible_marker_path(config, repo, authorization)
    try:
        visible = await check_commit_hf(
            app,
            repo.repo_type,
            repo.org,
            repo.repo,
            commit=None,
            authorization=authorization,
        )
    except UpstreamUnavailable:
        # Upstream confirmed this repo to this same authorization before, so
        # what the cache holds for it may be served while upstream is down.
        # Anyone else still gets the 504.
        if marker is None or not os.path.exists(marker):
            raise
        mark_upstream_down()
        return None
    if not visible:
        return error_repo_not_found()
    _remember_visible(marker)
    return None
