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

| Task | Command |
| --- | --- |
| Run tests | `just test` |
| Lint | `just lint` |
| Build HTML docs | `just docs` |
| Build the PDF | `just docs --format pdf` |
| Preview docs as you edit | `just docs --live` |
| Build all versions | `just docs --versioned` |
| Preview all versions | `just docs --live --versioned` |
| Open a notebook | `uv run --group docs jupyter lab path/to/notebook.ipynb` |

```{tip}
If [just](https://just.systems) is not installed, prefix its commands with
`uv run`. For example, use `uv run just docs` to build the HTML docs.
```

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


## Writing Documentation

### Cross Referencing

For Python objects, use the full dotted path. Prefix it with `~` to display only
the target name.

| Target | MyST examples |
| --- | --- |
| Python class | `` {py:class}`nomad.hub.RepoSpec` `` or `` {py:class}`~nomad.hub.RepoSpec` `` |
| Python function | `` {py:func}`nomad.testing.tensors` `` or `` {py:func}`~nomad.testing.tensors` `` |
| Python method | `` {py:meth}`nomad.hub.RepoSpec.parse` `` or `` {py:meth}`~nomad.hub.RepoSpec.parse` `` |
| External Sphinx target | `` {external:py:class}`pathlib.Path` `` |
| Target in a named inventory | `` {external+pytest:ref}`pytest fixtures <how-to-fixtures>` `` |
| Nomad docs page (path from `docs/`, omit extension) | `` {doc}`/guides/testing` `` |
| File in this Nomad revision | `` {repo_file}`container/model-card.md` `` |
| Model Context Protocol docs | `` {mcp}`docs/tools/inspector` `` |
| uv docs | `` {uv}`getting-started/installation/` `` |

### Method summaries

Use `method-summary` with a fully qualified class name to list its public methods,
including inherited methods, with links and docstring summaries.

````markdown
```{method-summary} nomad.hub.RepoSpec
:match: to_*
:header: Method, Description
```
````

`:match:` accepts a shell-style pattern. Use `:decorator: pytest.fixture` to
select methods by the decorator name as written in Python source. You can
combine both filters or omit them. With `:header: Method`, the second column
heading is blank. Omit `:header:` for a table without a header row.
