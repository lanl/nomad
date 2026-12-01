"""Build release tags and main with sphinx-polyversion."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from sphinx_polyversion.api import apply_overrides
from sphinx_polyversion.driver import DefaultDriver
from sphinx_polyversion.environment import Environment
from sphinx_polyversion.git import Git, GitRef, GitRefType, file_predicate
from sphinx_polyversion.sphinx import CommandBuilder, Placeholder

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "docs" / "_build" / "versioned"
SEQUENTIAL = True
MOCK = False
LIVE_PORT = None
RELEASE_PATTERN = r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"


def release_key(name: str) -> tuple[int, ...]:
    match = re.fullmatch(RELEASE_PATTERN, name)
    if match is None:
        raise ValueError(f"Not a stable release tag: {name}")
    return tuple(map(int, match.groups()))


class DocumentationGit(Git):
    async def retrieve(self, root):
        remotes = subprocess.check_output(
            ["git", "remote"], cwd=root, text=True
        ).splitlines()
        remote = "origin" if "origin" in remotes else next(iter(remotes), None)
        if remote:
            # Keep the release snapshots authoritative without overwriting local tags.
            tag_prefix = "refs/nomad_docs/tags"
            subprocess.run(
                [
                    "git",
                    "fetch",
                    "--no-tags",
                    "--prune",
                    "--no-prune-tags",
                    remote,
                    f"+refs/tags/*:{tag_prefix}/*",
                    f"+refs/heads/main:refs/remotes/{remote}/main",
                ],
                cwd=root,
                check=True,
            )

            tags = subprocess.check_output(
                [
                    "git",
                    "for-each-ref",
                    "--format=%(refname)%09%(objectname)%09%(creatordate:iso-strict)",
                    tag_prefix,
                ],
                cwd=root,
                text=True,
            )
            releases = []
            for line in tags.splitlines():
                ref, obj, date = line.split("\t")
                name = ref.removeprefix(f"{tag_prefix}/")
                if re.fullmatch(RELEASE_PATTERN, name):
                    releases.append(
                        GitRef(
                            name, obj, ref, GitRefType.TAG, datetime.fromisoformat(date)
                        )
                    )
        else:
            releases = await Git("(?!)", RELEASE_PATTERN).retrieve(root)

        # Prefer the fetched main, including in a detached CI checkout.
        branches = await Git("main", "(?!)", remote=remote or "origin").retrieve(root)
        if not branches:
            branches = await Git("main", "(?!)").retrieve(root)
        if not releases or not branches:
            raise RuntimeError(
                "Versioned docs require main and at least one stable release tag."
            )
        revisions = (
            *sorted(releases, key=lambda ref: release_key(ref.name)),
            *branches,
        )
        has_docs = file_predicate(["docs/conf.py", "pyproject.toml", "uv.lock"])
        for ref in revisions:
            if not await has_docs(root, ref):
                raise RuntimeError(f"Missing documentation build inputs in {ref.name}")
        return revisions


def prepare_checkout(path: Path, root: Path) -> None:
    """Apply shared presentation to the temporary checkout, including old tags."""
    docs = path / "docs"
    shutil.copy2(ROOT / "docs" / "nomad_versioning.py", docs / "nomad_versioning.py")
    shared = docs / "_versioned"
    if shared.is_dir():
        shutil.rmtree(shared)
    shutil.copytree(ROOT / "docs" / "_versioned", shared)
    with (docs / "conf.py").open("a", encoding="utf-8") as config:
        config.write(
            "\n# Shared presentation supplied by docs/poly.py.\n"
            "from nomad_versioning import configure\n"
            "configure(globals())\n"
        )

    # Only hydrate recordings, not the large HDF5 notebook datasets.
    for recording in docs.rglob("*.cast"):
        contents = recording.read_bytes()
        if contents.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            result = subprocess.run(
                ["git", "lfs", "smudge"],
                input=contents,
                stdout=subprocess.PIPE,
                check=True,
                cwd=root,
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"},
            )
            if result.stdout.startswith(
                b"version https://git-lfs.github.com/spec/v1\n"
            ):
                raise RuntimeError(f"Could not download recording: {recording}")
            recording.write_bytes(result.stdout)


def version_data(driver, ref, environment):
    releases = [rev.name for rev in driver.targets if rev.type_ == GitRefType.TAG]
    data = {
        "current": ref.name,
        "latest": max(releases, key=release_key),
        "releases": sorted(releases, key=release_key, reverse=True),
    }
    checkout = getattr(driver, "checkout", None)
    if checkout is not None:
        data["checkout"] = (
            checkout.ref.removeprefix("refs/heads/")
            if checkout.ref != "HEAD"
            else checkout.obj[:12]
        )
        if ref == checkout:
            data["source_ref"] = checkout.obj
    return data


class DocumentationDriver(DefaultDriver):
    async def init_environment(self, path, rev):
        prepare_checkout(path, self.root)
        return await super().init_environment(path, rev)

    def build_failed(self, rev, exc_info):
        # DefaultDriver only logs failures; never publish a partial site.
        raise RuntimeError(f"Documentation build failed for {rev.name}") from exc_info[
            1
        ]

    def write_version_pages(self):
        pages = {}
        for ref in self.builds:
            directory = self.output_dir / ref.name
            pages[ref.name] = sorted(
                path.relative_to(directory).as_posix()
                for path in directory.rglob("*.html")
            )
        (self.output_dir / "version-pages.js").write_text(
            f"window.nomadVersionPages = {json.dumps(pages)};\n", encoding="utf-8"
        )

    async def build_root(self):
        latest = max(
            (ref.name for ref in self.builds if ref.type_ == GitRefType.TAG),
            key=release_key,
        )
        for ref in self.builds:
            if not (self.output_dir / ref.name / "index.html").is_file():
                raise RuntimeError(f"Missing built index for {ref.name}")
        await super().build_root()
        self.write_version_pages()
        link = self.output_dir / "latest"
        link.unlink(missing_ok=True)
        link.symlink_to(latest, target_is_directory=True)
        shutil.copy2(ROOT / "docs" / "_versioned" / "index.html", self.output_dir)


class LocalDriver(DocumentationDriver):
    """Add the current working tree alongside the published revisions."""

    async def init(self):
        await super().init()
        commit, date = subprocess.check_output(
            ["git", "log", "-1", "--format=%H%n%cI"], cwd=self.root, text=True
        ).splitlines()
        ref = subprocess.check_output(
            ["git", "rev-parse", "--symbolic-full-name", "HEAD"],
            cwd=self.root,
            text=True,
        ).strip()
        self.checkout = GitRef(
            "local", commit, ref, GitRefType.BRANCH, datetime.fromisoformat(date)
        )
        self.targets = (*self.targets, self.checkout)

    def build_working_tree(self, *, check):
        data = version_data(self, self.checkout, None)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-b",
                "html",
                "-W",
                "--keep-going",
                self.root / "docs",
                self.output_dir / self.checkout.name,
            ],
            env={**os.environ, "NOMAD_DOCS_PREVIEW": json.dumps(data)},
            check=check,
        )
        if result.returncode == 0 and self.checkout in self.builds:
            self.write_version_pages()

    async def build_revision(self, rev):
        if rev == self.checkout:
            self.build_working_tree(check=True)
            self.build_succeeded(rev, None)
        else:
            await super().build_revision(rev)

    def serve(self, port):
        from livereload import Server

        # Open the editable version when arriving at the preview root.
        (self.output_dir / "index.html").write_text(
            '<meta http-equiv="refresh" content="0; url=local/">'
            '<a href="local/">Local checkout</a>\n',
            encoding="utf-8",
        )
        server = Server()
        server.watcher.ignore_dirs("_build", "__pycache__", ".venv")
        server.watch(
            str(self.root / "docs"), lambda: self.build_working_tree(check=False)
        )
        server.serve(root=str(self.output_dir), host="127.0.0.1", port=port)


def main():
    apply_overrides(globals())
    if MOCK:
        raise ValueError("Use make -C docs html for a single working-tree build.")
    # Git's worktree checkout should leave large LFS datasets as pointers.
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
    driver_class = (
        LocalDriver if LIVE_PORT or not os.environ.get("CI") else DocumentationDriver
    )
    driver = driver_class(
        ROOT,
        Path(OUTPUT_DIR).resolve(),
        vcs=DocumentationGit("main", RELEASE_PATTERN),
        env=Environment,
        builder=CommandBuilder(
            "docs",
            [
                "uv",
                "run",
                "--project",
                Placeholder.SOURCE_DIR,
                "--frozen",
                "--no-dev",
                "--group",
                "docs",
                "sphinx-build",
                "-W",
                "--keep-going",
                "-b",
                "html",
                Placeholder.SOURCE_DIR,
                Placeholder.OUTPUT_DIR,
            ],
        ),
        data_factory=version_data,
    )
    driver.run(sequential=SEQUENTIAL)
    if LIVE_PORT:
        driver.serve(int(LIVE_PORT))


# sphinx-polyversion imports its configuration as a module.
if __name__ == "__main__" or Path(sys.argv[0]).name == "sphinx-polyversion":
    main()
