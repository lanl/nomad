---
card:
  title: Developer Documentation
  image: /_static/start-here/developer.svg
  alt: A code editor with a version-control branch.
  subtitle: Contribute to Nomad
  description: Test your changes and build the docs before submitting a pull request.
---

# Developer Documentation

## Frequent Commands

| Task              | Command                       |
|:------------------|:----------------------------- |
| Run Tests         | `uv run just test` |
| Lint              | `uv run just lint` |
| Docs (Build)      | `uv run just docs` |
| Docs (PDF)        | `uv run --no-dev --group docs just docs-pdf` |
| Docs (Auto-build) | `uv run just docs --live`       |
| Docs (All Versions) | `uv run --group docs just docs-versioned` |
| Docs (Notebook)   | `uv run --group docs jupyter lab path/to/notebook.ipynb` |

## Versioned documentation

Run `git fetch origin main --tags`, then `make -C docs versioned` to build the
published site into `docs/_build/versioned`. The build uses `sphinx-polyversion`
to check out `origin/main` (or local `main` when no remote is available) and each
stable `vX.X.X` release tag. Each checkout gets its own uv environment using that
revision's frozen lockfile and documentation dependencies.
Notebook execution is disabled for this archival build; committed outputs are
rendered without needing a running model server or GPU.

The site root redirects to `latest/`. That directory is a relative symlink to
the highest stable release, selected by numeric version rather than tag date.
The tagged directories retain their version's documentation; `main/` follows
the development branch. Older releases and `main/` show a banner linking to the
latest release, and the sidebar provides links to all published versions.

Shared version presentation is applied only to temporary checkouts, so existing
tags do not need to be changed. A failed version build fails the publication.
GitHub Actions checks the versioned build on pull requests and publishes it on
main updates and release publication. Release events use the publishing tooling
from main while building each version's actual sources. GitHub Pages requires
an artifact without symlinks, so `actions/upload-pages-artifact` dereferences
`latest` during upload; the local build retains the symlink.

## Embed terminal recordings

Put an asciinema `.cast` file anywhere under `docs/`, next to the page that uses
it when practical, then embed it with the reusable MyST directive:

````markdown
```{asciinema-player} demo.cast
:cols: 80
:rows: 24
:speed: 2
:idle-time-limit: 1
:poster: npt:0:03
:theme: asciinema
```
````

The directive also accepts `:autoplay:` and `:loop:` flags. The docs build
copies recordings into the same relative location in the HTML output and loads
the pinned asciinema webplayer once for the whole site.

## TLS

Nomad verifies secure connections using certificates trusted by the operating
system. Install any organization-specific certificate authorities in the
system trust store before connecting to private model registries, repositories,
or MCP servers. For containers, see
[Passing Custom CA Certificates to the Image](../deployments/guide.md#passing-custom-ca-certificates-to-the-image).
