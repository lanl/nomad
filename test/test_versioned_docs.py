"""Publication invariants for the versioned documentation site."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("sphinx_polyversion")

from sphinx_polyversion.environment import Environment
from sphinx_polyversion.git import GitRef, GitRefType
from sphinx_polyversion.sphinx import CommandBuilder
from sphinx_polyversion.utils import import_file

DOCS = Path(__file__).resolve().parents[1] / "docs"
poly = import_file(DOCS / "poly.py")
configure = import_file(DOCS / "nomad_versioning.py").configure
RELEASE_PATTERN = poly.RELEASE_PATTERN
DocumentationDriver = poly.DocumentationDriver
DocumentationGit = poly.DocumentationGit
release_key = poly.release_key
version_data = poly.version_data


def revision(name, kind=GitRefType.TAG):
    return GitRef(name, "", "", kind, datetime(2026, 1, 1, tzinfo=UTC))


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.name", "Docs Test")
    git(tmp_path, "config", "user.email", "docs@example.invalid")
    (tmp_path / "docs").mkdir()
    for file in ("docs/conf.py", "pyproject.toml", "uv.lock"):
        (tmp_path / file).touch()
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "Initial release")
    git(tmp_path, "tag", "v1.9.0")
    git(tmp_path, "tag", "v1.10.0")
    git(tmp_path, "tag", "v2.0.0rc1")
    git(tmp_path, "tag", "v2.0.0-beta.1")
    git(tmp_path, "tag", "unreleased")
    old_main = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "commit", "--allow-empty", "-m", "Remote main")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(tmp_path, "reset", "--soft", old_main)
    return tmp_path


def test_selects_stable_tags_and_remote_main(repository):
    vcs = DocumentationGit("main", RELEASE_PATTERN)
    refs = asyncio.run(vcs.retrieve(repository))
    assert [ref.name for ref in refs] == ["v1.9.0", "v1.10.0", "main"]
    assert refs[-1].obj == git(repository, "rev-parse", "origin/main")
    assert refs[-1].obj != git(repository, "rev-parse", "main")


def test_missing_main_or_releases_fails(repository):
    git(repository, "tag", "-d", "v1.9.0", "v1.10.0")
    with pytest.raises(RuntimeError, match="Fetch main and the release tags"):
        asyncio.run(DocumentationGit("main", RELEASE_PATTERN).retrieve(repository))


def test_latest_uses_numeric_release_order():
    refs = [
        revision("v1.10.0"),
        revision("v1.9.0"),
        revision("main", GitRefType.BRANCH),
    ]
    data = version_data(SimpleNamespace(targets=refs), refs[-1], None)
    assert data == {
        "current": "main",
        "latest": "v1.10.0",
        "releases": ["v1.10.0", "v1.9.0"],
    }
    with pytest.raises(ValueError):
        release_key("v2.0.0rc1")


def test_root_redirect_and_relative_symlink_update(tmp_path):
    driver = DocumentationDriver(
        tmp_path,
        tmp_path,
        vcs=DocumentationGit("main", RELEASE_PATTERN),
        env=Environment,
        builder=CommandBuilder(".", []),
    )
    driver.builds = [revision("v1.9.0"), revision("main", GitRefType.BRANCH)]
    for ref in [*driver.builds, revision("v1.10.0")]:
        (tmp_path / ref.name).mkdir()
        (tmp_path / ref.name / "index.html").write_text(ref.name)
    asyncio.run(driver.build_root())
    assert (tmp_path / "latest").is_symlink()
    assert (tmp_path / "latest").readlink() == Path("v1.9.0")

    driver.builds.append(revision("v1.10.0"))
    asyncio.run(driver.build_root())
    assert (tmp_path / "latest").readlink() == Path("v1.10.0")
    assert (tmp_path / "latest" / "index.html").read_text() == "v1.10.0"
    assert (tmp_path / "v1.9.0" / "index.html").read_text() == "v1.9.0"
    assert 'content="0; url=latest/"' in (tmp_path / "index.html").read_text()


def test_failed_revision_prevents_publication(repository, tmp_path):
    output = tmp_path / "site"
    driver = DocumentationDriver(
        repository,
        output,
        vcs=DocumentationGit("main", RELEASE_PATTERN),
        env=Environment,
        builder=CommandBuilder(".", [sys.executable, "-c", "raise SystemExit(1)"]),
        data_factory=version_data,
    )
    with pytest.raises(RuntimeError, match="Documentation build failed for v1.9.0"):
        driver.run(sequential=True)
    assert not (output / "latest").exists()
    assert not (output / "index.html").exists()


@pytest.mark.parametrize("current", ["main", "v1.9.0", "v1.10.0"])
def test_version_presentation_and_source_links(monkeypatch, current):
    repository = "https://github.com/lanl/nomad"
    monkeypatch.setenv(
        "POLYVERSION_DATA",
        json.dumps(
            {"current": current, "latest": "v1.10.0", "releases": ["v1.10.0", "v1.9.0"]}
        ),
    )
    namespace = {
        "source_repository": repository,
        "html_theme_options": {"sidebar_hide_name": True},
        "extlinks": {"repo_file": (f"{repository}/blob/main/%s", "%s")},
    }
    configure(namespace)
    options = namespace["html_theme_options"]
    assert options["sidebar_hide_name"] is True
    assert options["source_branch"] == current
    assert f"/blob/{current}/docs/" in options["source_view_link"]
    assert namespace["extlinks"]["repo_file"][0] == f"{repository}/blob/{current}/%s"
    assert bool(options.get("announcement")) == (current != "v1.10.0")
    assert namespace["nb_execution_mode"] == "off"
