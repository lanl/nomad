"""Translate Nomad server configurations into independent BuildKit contexts."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from packaging.requirements import Requirement

from nomad.common.name_sanitize import sanitize_mcp_name
from nomad.config import ServerConfig, TorchModuleConfig
from nomad.model_env import ModelEnvironment, copy_local_source

from .images import bake_base, image_uri

BASE_LABEL = "io.github.lanl.nomad.base"
SOURCE_PREFIX = "io.github.lanl.nomad.source."
CONFIG_PATH = Path("/etc/nomad/config.yml")
CACHE = Path("/var/cache/nomad")
VENV = CACHE / "venv"
PACKAGES = Path("/var/cache/packages/archive-v0")
PACKAGE_LABEL = "io.github.lanl.nomad.packages"


def validate_platforms(platforms: list[str] | None) -> None:
    if platforms is None:
        return
    if not platforms or len(set(platforms)) != len(platforms):
        raise ValueError("Expected distinct, nonempty target platforms")
    for target in platforms:
        if not re.fullmatch(r"linux/(amd64|arm64)(/v[0-9]+)?", target):
            raise ValueError(f"Unsupported platform {target!r}")


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def requirements(model: TorchModuleConfig) -> tuple[str, ...] | None:
    if model.python is not None:
        raise ValueError(
            "External python interpreters cannot be deployed. Use env instead."
        )
    if model.env is None:
        return None
    return (model.env,) if isinstance(model.env, str) else tuple(model.env)


def materialize(config: ServerConfig) -> list[Path]:
    # Keep exact spelling and order for the existing runtime cache key.
    groups = {requirements(model): model for model in config.fmod_models}
    groups.pop(None, None)
    if groups and not shutil.which("uv"):
        raise RuntimeError("nomad build env requires uv on PATH")
    paths = []
    for model in groups.values():
        env = model.resolve_environment(base_dir=config.context_dir)
        assert isinstance(env, ModelEnvironment)
        paths.append(env.ensure())
    return paths


def environment_id(reqs: tuple[str, ...] | None) -> str:
    # A routing key shared across platforms. The actual venv cache key is
    # computed separately by ModelEnvironment in the target interpreter.
    return "host" if reqs is None else hashlib.sha256(canonical(reqs)).hexdigest()


def model_path(model_id: str) -> Path:
    return CACHE / "models" / model_id


@dataclass
class Group:
    id: str
    config: dict
    packages: dict[Path, Path]
    sources: dict[str, str] = field(default_factory=dict)

    def labels(self, base: str) -> dict[str, str]:
        labels = {
            BASE_LABEL: base,
            **{SOURCE_PREFIX + key: uri for key, uri in self.sources.items()},
        }
        if self.id != "host":
            labels[PACKAGE_LABEL] = str(PACKAGES)
        return labels


def _container_requirements(
    reqs: tuple[str, ...] | None,
) -> tuple[tuple[str, ...] | None, dict[Path, Path]]:
    """Map file requirements to stable paths inside the environment layer."""
    if reqs is None:
        return None, {}
    packages = {}
    result = []
    for i, text in enumerate(reqs):
        parsed = Requirement(text)
        url = urlsplit(parsed.url or "")
        if url.scheme.endswith("+file"):
            raise ValueError(
                "A local VCS URL is not portable. Use a file package or remote URL."
            )
        if url.scheme == "file":
            source = Path(url2pathname(url.path))
            if not source.name:
                raise ValueError("Expected a local package file or directory")
            relative = (
                Path("packages") / str(environment_id(reqs)) / str(i) / source.name
            )
            packages[relative] = source
            parsed.url = (VENV / relative).as_uri()
        result.append(str(parsed))
    return tuple(result), packages


def plan(config: ServerConfig) -> dict[str, Group]:
    if not config.fmod_models:
        raise ValueError("Expected at least one fmod_models entry")
    # A null timeout disables eviction. Omitting it would restore the default.
    data = config.model_dump(mode="json", exclude={"fmod_models"})
    data["tool_manager"]["build_envs"] = False
    groups = {}
    names = {tool.name for tool in config.tools}
    for model in config.fmod_models:
        reqs, packages = _container_requirements(requirements(model))
        key = environment_id(reqs)
        if key not in groups:
            groups[key] = Group(key, {**data, "fmod_models": []}, packages)
        group = groups[key]
        source = model.resolve_spec(base_dir=config.context_dir)
        name = model.tool_name or (
            source.location if source.scheme == "hf" else source.name()
        )
        model_id = sanitize_mcp_name(name)
        if not model_id or len(model_id) > 255 or model_id in names:
            raise ValueError(
                f"Invalid or duplicate model name {name!r}. Set unique tool_name values."
            )
        names.add(model_id)
        # Only the build image needs the original weight URIs.
        group.sources[model_id] = source.uri(base_dir=config.context_dir)
        entry = model.model_dump(mode="json", exclude_defaults=True)
        entry.update(tool_name=name, name_or_path=model_path(model_id).as_uri())
        if reqs is not None:
            entry["env"] = list(reqs)
        group.config["fmod_models"].append(entry)
    return groups


def dockerfile(base: str, group: Group) -> str:
    # Keep uv's links in the venv layer. Only archive directories absent from
    # the common base need to be packaged and split on the build runner.
    if group.id == "host":
        setup = f"RUN mkdir -p {VENV} && touch {VENV}/.host\n"
        packages = ""
    else:
        setup = f"COPY venv/ {VENV}/\n" if group.packages else ""
        packages = f"""RUN --mount=type=bind,from=builder,source={PACKAGES},target=/archives \\
    mkdir -p {PACKAGES} && cp -Rn /archives/. {PACKAGES}/
"""
    return f"""FROM {base} AS builder
COPY config.yml {CONFIG_PATH}
{setup}RUN --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \\
    nomad build env {CONFIG_PATH}

FROM {base}
COPY config.yml {CONFIG_PATH}
{packages}COPY --from=builder {VENV}/ {VENV}/
"""


def prepare_bake(
    config: ServerConfig,
    output: Path,
    *,
    base_image: str,
    repository: str = "nomad",
    platforms: list[str] | None = None,
) -> Path:
    validate_platforms(platforms)
    groups = plan(config)
    base, pinned = bake_base(base_image)
    repo = repository.split("://", 1)[-1]
    image_uri(f"docker://{repo}:env", destination=True)
    targets = {}
    output.mkdir(parents=True, exist_ok=True)
    for key, group in sorted(groups.items()):
        name = f"env-{key[:12]}"
        directory = output / name
        # Never include arbitrary files from a pre-existing build context.
        directory.mkdir()
        for relative, source in group.packages.items():
            if source.resolve() == output.resolve():
                raise ValueError(
                    "Build output and local package cannot be the same directory"
                )
            copy_local_source(
                source,
                directory / "venv" / relative,
                exclude_directory=output.resolve(),
            )
        (directory / "Dockerfile").write_text(dockerfile(base, group))
        (directory / "config.yml").write_bytes(canonical(group.config))
        target = {
            "context": name,
            "dockerfile": "Dockerfile",
            "tags": [f"{repo}:{name}"],
            "labels": group.labels(pinned),
        }
        if not base_image.startswith("docker://"):
            target["output"] = ["type=image,oci-mediatypes=true"]
        # Leaving platforms unset lets the selected builder use its native one.
        if platforms:
            target["platforms"] = platforms
        targets[name] = target
    bake = {"group": {"default": {"targets": list(targets)}}, "target": targets}
    path = output / "docker-bake.json"
    path.write_text(json.dumps(bake, indent=2) + "\n")
    return path
