"""CLI entry points. Environment creation does not require the OCI wheel."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

import typer

from nomad.config import ServerConfig

from .images import Images
from .plan import CONFIG_PATH, materialize, prepare_bake

app = typer.Typer(no_args_is_help=True, help="Build and compose offline OCI images.")
_IMAGE = "Use docker://name:tag locally or https://registry/repo:tag."
Destination = Annotated[str, typer.Option("--dst-image", help=_IMAGE)]
Config = Annotated[
    Path,
    typer.Option("--serve-config", help="Configuration path in the serving image."),
]
Transport = Annotated[
    Literal["stdio", "http", "streamable-http"],
    typer.Option("--transport", "--serve-transport"),
]
Host = Annotated[str, typer.Option("--host", "--serve-host")]
Port = Annotated[int, typer.Option("--port", "--serve-port", min=1, max=65535)]
Expose = Annotated[
    bool | None,
    typer.Option(
        "--expose/--no-expose", help="Expose the serving port. Defaults to on for HTTP."
    ),
]


@contextmanager
def _errors():
    try:
        yield
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command()
def env(config_path: Path):
    """Build the distinct uv environments in a Nomad server configuration."""
    with _errors():
        for python in materialize(ServerConfig.from_file(config_path)):
            typer.echo(python)


@app.command("prepare-bake")
def bake(
    config_path: Path,
    base_image: Annotated[str, typer.Option("--base-image", help=_IMAGE)],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("nomad-bake"),
    platform: Annotated[
        list[str] | None,
        typer.Option(
            "--platform",
            help="Repeat for each platform. Defaults to the builder's native platform.",
        ),
    ] = None,
    repository: Annotated[
        str, typer.Option(help="Repository for the generated environment tags.")
    ] = "nomad",
):
    """Write one Docker build context per environment and a docker-bake.json."""
    with _errors():
        typer.echo(
            prepare_bake(
                ServerConfig.from_file(config_path),
                output,
                base_image=base_image,
                platforms=platform,
                repository=repository,
            )
        )


@app.command()
def split(src_image: str, dst_image: str):
    """Split large uv archives in a baked image. add-weights also does this automatically."""
    with _errors():
        images = Images()
        from .compose import split as publish

        typer.echo(publish(images, src_image, dst_image))


@app.command("add-weights")
def add_weights(
    src_image: Annotated[str, typer.Option("--src-image", help=_IMAGE)],
    dst_image: Destination,
    weights_root: Annotated[
        Path, typer.Option(help="Root for file: sources in the baked configuration.")
    ] = Path("."),
    serve_config: Config = CONFIG_PATH,
    transport: Transport = "http",
    host: Host = "0.0.0.0",
    port: Port = 38217,
    expose: Expose = None,
):
    """Package the models declared by a baked environment as a serving image."""
    with _errors():
        images = Images()
        from .compose import Serving
        from .compose import add_weights as publish

        runtime = Serving(serve_config, transport, host, port, expose)
        typer.echo(publish(images, src_image, dst_image, runtime, weights_root))


@app.command()
def merge(
    src_image: Annotated[
        list[str], typer.Option("--src-image", help=f"Repeat for each source. {_IMAGE}")
    ],
    dst_image: Destination,
    serve_config: Config = CONFIG_PATH,
    transport: Transport = "http",
    host: Host = "0.0.0.0",
    port: Port = 38217,
    expose: Expose = None,
):
    """Merge the models and environments of one or more serving images."""
    with _errors():
        images = Images()
        from .compose import Serving
        from .compose import merge as publish

        runtime = Serving(serve_config, transport, host, port, expose)
        typer.echo(publish(images, src_image, dst_image, runtime))
