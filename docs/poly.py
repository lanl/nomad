"""Build release tags and main with sphinx-polyversion."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from sphinx_polyversion.api import apply_overrides
from sphinx_polyversion.driver import DefaultDriver
from sphinx_polyversion.environment import Environment
from sphinx_polyversion.git import Git, GitRefType, file_predicate
from sphinx_polyversion.sphinx import CommandBuilder, Placeholder

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "docs" / "_build" / "versioned"
SEQUENTIAL = True
MOCK = False
RELEASE_PATTERN = r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"


def release_key(name: str) -> tuple[int, ...]:
    match = re.fullmatch(RELEASE_PATTERN, name)
    if match is None:
        raise ValueError(f"Not a stable release tag: {name}")
    return tuple(map(int, match.groups()))


class DocumentationGit(Git):
    async def retrieve(self, root):
        # Prefer origin/main: local main may be absent or stale in a PR checkout.
        releases = await Git("(?!)", RELEASE_PATTERN).retrieve(root)
        branches = await Git("main", "(?!)", remote="origin").retrieve(root)
        if not branches:
            branches = await Git("main", "(?!)").retrieve(root)
        if not releases or not branches:
            raise RuntimeError("Fetch main and the release tags before building docs.")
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
    shutil.copytree(
        ROOT / "docs" / "_versioned", docs / "_versioned", dirs_exist_ok=True
    )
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
    return {
        "current": ref.name,
        "latest": max(releases, key=release_key),
        "releases": sorted(releases, key=release_key, reverse=True),
    }


class DocumentationDriver(DefaultDriver):
    async def init_environment(self, path, rev):
        prepare_checkout(path, self.root)
        return await super().init_environment(path, rev)

    def build_failed(self, rev, exc_info):
        # DefaultDriver only logs failures; never publish a partial site.
        raise RuntimeError(f"Documentation build failed for {rev.name}") from exc_info[
            1
        ]

    async def build_root(self):
        latest = max(
            (ref.name for ref in self.builds if ref.type_ == GitRefType.TAG),
            key=release_key,
        )
        for ref in self.builds:
            if not (self.output_dir / ref.name / "index.html").is_file():
                raise RuntimeError(f"Missing built index for {ref.name}")
        await super().build_root()
        link = self.output_dir / "latest"
        link.unlink(missing_ok=True)
        link.symlink_to(latest, target_is_directory=True)
        shutil.copy2(ROOT / "docs" / "_versioned" / "index.html", self.output_dir)


def main():
    apply_overrides(globals())
    if MOCK:
        raise ValueError("Use make -C docs html for a single working-tree build.")
    # Git's worktree checkout should leave large LFS datasets as pointers.
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
    driver = DocumentationDriver(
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


# sphinx-polyversion imports its configuration as a module.
if __name__ == "__main__" or Path(sys.argv[0]).name == "sphinx-polyversion":
    main()
