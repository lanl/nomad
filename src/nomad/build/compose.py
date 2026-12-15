"""Nomad's descriptor schema, offline configuration and composition rules."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from nomad_oci import Image, ImageIndex, Layer, Platform
from packaging.requirements import Requirement

from nomad.common.name_sanitize import sanitize_mcp_name
from nomad.config import ServerConfig
from nomad.hub import RepoSpec

from .images import Images, image_uri
from .plan import (
    BASE_LABEL,
    CACHE,
    CONFIG_PATH,
    SOURCE_PREFIX,
    VENV,
    canonical,
    environment_id,
    model_path,
    requirements,
)

PREFIX = "io.github.lanl.nomad."
SCHEMA = PREFIX + "image.schema"
TYPE = PREFIX + "layer.type"
ENV = PREFIX + "env.id"
LAYOUT = PREFIX + "env.layout"
MODEL = PREFIX + "model.id"
PATH = PREFIX + "config.path"
VERSION = "1"
SERVE_VARS = {
    "NOMAD_SERVE_CONFIG",
    "NOMAD_SERVE_HOST",
    "NOMAD_SERVE_PORT",
    "NOMAD_SERVE_TRANSPORT",
}


def _runtime(image: Image) -> dict:
    return json.loads(image.config_json).get("config") or {}


def _env(runtime: dict) -> dict[str, str]:
    return {
        key: value
        for key, _, value in (item.partition("=") for item in runtime.get("Env") or [])
    }


@dataclass(frozen=True)
class Serving:
    config: Path = CONFIG_PATH
    transport: str = "http"
    host: str = "0.0.0.0"
    port: int = 38217
    expose: bool | None = None

    def __post_init__(self):
        if (
            not self.config.is_absolute()
            or ".." in self.config.parts
            or not self.config.name
            or self.config.is_relative_to(CACHE)
        ):
            raise ValueError("Expected an absolute config file outside the Nomad cache")

    def configure(self, image: Image) -> Image:
        runtime = _runtime(image)
        env = _env(runtime)
        ports = runtime.get("ExposedPorts") or {}
        if "NOMAD_SERVE_PORT" in env:
            ports.pop(env["NOMAD_SERVE_PORT"] + "/tcp", None)
        if self.expose or (self.expose is None and self.transport != "stdio"):
            ports[f"{self.port}/tcp"] = {}
        if ports:
            runtime["ExposedPorts"] = ports
        else:
            runtime.pop("ExposedPorts", None)
        env.update(
            NOMAD_SERVE_CONFIG=str(self.config),
            NOMAD_SERVE_TRANSPORT=self.transport,
            NOMAD_SERVE_HOST=self.host,
            NOMAD_SERVE_PORT=str(self.port),
        )
        runtime.update(
            Env=[f"{key}={value}" for key, value in env.items()],
            Entrypoint=["nomad"],
            Cmd=["serve"],
        )
        return image.with_runtime_config(json.dumps(runtime)).with_annotation(
            SCHEMA, VERSION
        )

    def layer(self, data: bytes | Layer, env_id: str | None = None) -> Layer:
        layer = (
            Layer.from_files({str(self.config.relative_to("/")): data})
            if isinstance(data, bytes)
            else data
        )
        layer = layer.with_annotation(TYPE, "config").with_annotation(
            PATH, str(self.config)
        )
        return layer.with_annotation(ENV, env_id) if env_id else layer


def _suffix(image: Image, base: Image) -> list[Layer]:
    layers = image.layers_after(base)
    runtime, original = _runtime(image), _runtime(base)
    env = _env(runtime)
    if Path(env.get("NOMAD_CACHE", str(CACHE))) != CACHE:
        raise ValueError(f"Incompatible base layout. Expected NOMAD_CACHE={CACHE}")
    for key in ("Entrypoint", "Cmd", "User", "WorkingDir"):
        if runtime.get(key) != original.get(key):
            raise ValueError(f"Runtime {key} differs from the common base")
    expected = _env(original)
    if any(
        env.get(key) != expected.get(key)
        for key in (env.keys() | expected.keys()) - SERVE_VARS
    ):
        raise ValueError("Runtime environment differs from the common base")
    return layers


def _weight(spec: RepoSpec, model_id: str, env_id: str) -> Layer:
    directory = spec.pull()
    # Hugging Face snapshots link into a sibling content cache. Only permit
    # that cache, never arbitrary external targets in model directories.
    root = None
    if spec.scheme == "hf":
        for parent in directory.parents:
            if parent.name == "snapshots" and (parent.parent / "blobs").is_dir():
                root = parent.parent / "blobs"
                break
    return (
        Layer.from_directory(
            directory, model_path(model_id), link_root=root, exclude_names=[".git"]
        )
        .with_annotation(TYPE, "weights")
        .with_annotation(ENV, env_id)
        .with_annotation(MODEL, model_id)
    )


def _payload(
    images: Images, layer: Layer, cache: dict, path: Path = CONFIG_PATH
) -> bytes:
    key = (layer.digest, path)
    if key not in cache:
        cache[key] = images.read_layer_file(layer, str(path))
    return cache[key]


def add_weights(
    images: Images,
    src: str,
    dst: str,
    serving: Serving = Serving(),
    weights_root: Path = Path("."),
) -> str:
    """Recover the group from Bake. No caller-supplied server config is needed."""
    image_uri(dst, destination=True)
    source = images.pull(src)
    base_ref = None
    cache = {}
    payload = None
    sources = None
    environments = {}
    for platform in source.platforms:
        image = source.resolve(platform)
        labels = _runtime(image).get("Labels") or {}
        ref = labels.get(BASE_LABEL)
        if not ref or "@" not in image_uri(ref):
            raise ValueError(
                f"Expected a prepared environment with a pinned base on {platform}"
            )
        if base_ref is None:
            base_ref = ref
            base = images.pull(ref)
        elif ref != base_ref:
            raise ValueError("Platforms were built from different bases")
        common = base.resolve(platform)
        suffix = _suffix(image, common)
        if len(suffix) != 2 or any(layer.annotation(TYPE) for layer in suffix):
            raise ValueError(
                "Expected exactly two unannotated config and environment layers after the base"
            )
        cfg, env = suffix
        data = _payload(images, cfg, cache)
        uris = {
            key.removeprefix(SOURCE_PREFIX): value
            for key, value in labels.items()
            if key.startswith(SOURCE_PREFIX)
        }
        if payload is not None and (data != payload or sources != uris):
            raise ValueError(f"Different Bake configurations on {platform}")
        payload, sources = data, uris
        environments[platform] = (common, cfg, env)

    if payload is None or sources is None:
        raise ValueError("Source has no runnable platforms")
    server = ServerConfig.model_validate_json(payload)
    if server.tool_manager.build_envs:
        raise ValueError("Offline configurations must disable environment builds")
    groups = {environment_id(requirements(model)) for model in server.fmod_models}
    if len(groups) != 1:
        raise ValueError("Expected exactly one baked environment group")
    env_id = groups.pop()
    specs = {}
    names = {tool.name for tool in server.tools}
    weights_root = weights_root.resolve()
    for model in server.fmod_models:
        name = sanitize_mcp_name(model.tool_name or "")
        if not name or name in names or name in specs:
            raise ValueError(f"Missing or duplicate model identifier {name!r}")
        if model.name_or_path != model_path(name).as_uri():
            raise ValueError(f"Incompatible model path for {name}")
        uri = sources.pop(name, None)
        if not uri:
            raise ValueError(f"Missing baked weight source for {name}")
        spec = RepoSpec.parse(uri, base_dir=weights_root)
        if spec.scheme == "file" and not spec.pull().resolve().is_relative_to(
            weights_root
        ):
            raise ValueError(f"Model {name} is outside --weights-root")
        specs[name] = spec
    if sources:
        raise ValueError("Unexpected weight sources in the baked image")
    relocated = (
        serving.layer(payload, env_id) if serving.config != CONFIG_PATH else None
    )
    weights = [_weight(spec, name, env_id) for name, spec in specs.items()]
    output = ImageIndex()
    for platform, (common, cfg, layer) in environments.items():
        config = relocated or serving.layer(cfg, env_id)
        env = (
            layer.with_annotation(TYPE, "env")
            .with_annotation(ENV, env_id)
            .with_annotation(LAYOUT, str(VENV))
        )
        output.insert(
            platform, serving.configure(common.append_layers([config, env, *weights]))
        )
    return images.push(dst, output)


def _compatible(existing: Layer, incoming: Layer) -> bool:
    return (
        existing.digest == incoming.digest
        and existing.diff_id == incoming.diff_id
        and existing.media_type == incoming.media_type
        and existing.size == incoming.size
        and existing.annotations == incoming.annotations
    )


@dataclass
class _Composition:
    """One platform's validated assignments of filesystem paths to layers."""

    base: Image | None = None
    settings: dict | None = None
    tools: dict[str, dict] = field(default_factory=dict)
    definitions: dict[str, dict] = field(default_factory=dict)
    environments: dict[str, Layer] = field(default_factory=dict)
    weights: dict[str, Layer] = field(default_factory=dict)
    owners: dict[str, tuple[str, str]] = field(default_factory=dict)
    package_dirs: dict[Path, str] = field(default_factory=dict)

    def _assign(self, key: str, layer: Layer, *, env: bool):
        kind = "env" if env else "weights"
        table = self.environments if env else self.weights
        if self.owners.setdefault(layer.digest, (kind, key)) != (kind, key):
            raise ValueError(f"Conflicting layer semantics for {layer.digest}")
        if key in table and not _compatible(table[key], layer):
            raise ValueError(f"Conflicting {kind} layers for {key}")
        table[key] = layer

    def include(self, image: Image, images: Images, cache: dict):
        if image.annotations.get(SCHEMA) != VERSION:
            raise ValueError("Missing or unsupported Nomad image schema")
        if self.base is None:
            # The config descriptor is the boundary between the common base
            # and the Nomad layers. Compare every following image to that prefix.
            layers = image.layers
            start = next(
                (i for i, layer in enumerate(layers) if layer.annotation(TYPE)),
                len(layers),
            )
            self.base = image.with_layers(layers[:start])
        layers = _suffix(image, self.base)
        config_path = _env(_runtime(image)).get("NOMAD_SERVE_CONFIG")
        if (
            len(layers) < 3
            or layers[0].annotation(TYPE) != "config"
            or not config_path
            or not Path(config_path).is_absolute()
            or layers[0].annotation(PATH) != config_path
        ):
            raise ValueError("Expected Nomad configuration layer and path")
        cfg, *remaining = layers
        envs = {}
        weights = {}
        for layer in remaining:
            key = layer.annotation(ENV)
            kind = layer.annotation(TYPE)
            if not key:
                raise ValueError("Missing environment identifier")
            if kind == "env" and not weights:
                if layer.annotation(LAYOUT) != str(VENV) or key in envs:
                    raise ValueError(
                        f"Incompatible environment filesystem layout for {key}"
                    )
                envs[key] = layer
            elif kind == "weights" and key in envs:
                name = layer.annotation(MODEL)
                if not name or name in weights:
                    raise ValueError("Missing or duplicate model identifier")
                weights[name] = layer
            else:
                raise ValueError(
                    "Expected environment layers followed by their weights"
                )
        if (
            not envs
            or not weights
            or (cfg.annotation(ENV) and set(envs) != {cfg.annotation(ENV)})
        ):
            raise ValueError("Inconsistent config and environment identifiers")

        server = ServerConfig.model_validate_json(
            _payload(images, cfg, cache, Path(config_path))
        )
        if server.tool_manager.build_envs:
            raise ValueError("Offline configurations must disable environment builds")
        data = server.model_dump(mode="json", exclude={"fmod_models", "tools"})
        if self.settings is not None and self.settings != data:
            raise ValueError("Incompatible server settings")
        self.settings = data
        for tool in server.tools:
            entry = tool.model_dump(mode="json")
            name = tool.name
            if not name or name in self.definitions:
                raise ValueError(f"Missing or conflicting tool name {name!r}")
            if self.tools.setdefault(name, entry) != entry:
                raise ValueError(f"Conflicting tool definitions for {name}")
        used = set()
        for model in server.fmod_models:
            entry = model.model_dump(mode="json", exclude_defaults=True)
            name = sanitize_mcp_name(model.tool_name or "")
            if name not in weights or model.name_or_path != model_path(name).as_uri():
                raise ValueError(
                    f"Missing weights or incompatible model path for {name}"
                )
            if name in self.tools:
                raise ValueError(f"Model conflicts with a regular tool named {name}")
            reqs = requirements(model)
            key = environment_id(reqs)
            for req in reqs or ():
                url = urlsplit(Requirement(req).url or "")
                if url.scheme.endswith("+file"):
                    raise ValueError("Nonportable local VCS requirement")
                if url.scheme == "file":
                    path = Path(url2pathname(url.path))
                    root = VENV / "packages"
                    if (
                        url.netloc
                        or not path.is_relative_to(root)
                        or ".." in path.parts
                        or len(path.relative_to(root).parts) != 3
                    ):
                        raise ValueError("Incompatible local package layout")
                    package_dir = path.parent.parent
                    if self.package_dirs.setdefault(package_dir, key) != key:
                        raise ValueError(
                            f"Overlapping package directories at {package_dir}"
                        )
            weight = weights.pop(name)
            if key not in envs or weight.annotation(ENV) != key:
                raise ValueError(f"Incompatible environment for {name}")
            used.add(key)
            if self.definitions.setdefault(name, entry) != entry:
                raise ValueError(f"Conflicting model definitions for {name}")
            self._assign(name, weight, env=False)
        if weights or used != set(envs):
            raise ValueError(
                "Configuration does not cover all environment and weight layers"
            )
        for key, layer in envs.items():
            self._assign(key, layer, env=True)

    def payload(self) -> bytes:
        if self.settings is None:
            raise ValueError("No source images for target platform")
        return canonical(
            {
                **self.settings,
                "tools": [self.tools[k] for k in sorted(self.tools)],
                "fmod_models": [self.definitions[k] for k in sorted(self.definitions)],
            }
        )

    def layers(self) -> list[Layer]:
        return [self.environments[k] for k in sorted(self.environments)] + [
            self.weights[k] for k in sorted(self.weights)
        ]


def merge(
    images: Images, sources: list[str], dst: str, serving: Serving = Serving()
) -> str:
    """Infer the platform set from the inputs, including single-platform shards."""
    image_uri(dst, destination=True)
    targets: dict[Platform, _Composition] = {}
    cache = {}
    for source in sorted(set(sources)):
        index = images.pull(source)
        for platform in index.platforms:
            parts = targets.setdefault(platform, _Composition())
            parts.include(index.resolve(platform), images, cache)

    if not targets:
        raise ValueError("Expected at least one runnable source image")
    first = next(iter(targets.values()))
    payload = first.payload()
    merged = serving.layer(payload)
    output = ImageIndex()
    for platform, parts in targets.items():
        if parts.payload() != payload or any(
            not _compatible(first.weights[k], layer)
            for k, layer in parts.weights.items()
        ):
            raise ValueError(f"Inconsistent models, settings or weights on {platform}")
        assert parts.base is not None
        image = parts.base.append_layers([merged, *parts.layers()])
        output.insert(platform, serving.configure(image))
    return images.push(dst, output)
