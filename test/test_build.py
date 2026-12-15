import json
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from nomad.build import images
from nomad.build.plan import (
    BASE_LABEL,
    PACKAGE_LABEL,
    PACKAGES,
    SOURCE_PREFIX,
    materialize,
    plan,
    prepare_bake,
)
from nomad.cli import app
from nomad.config import ServerConfig
from nomad.model_env import ModelEnvironment

BASE = "https://registry.example/nomad@sha256:" + "1" * 64


def _model(name, **kwargs):
    return dict(model_class="demo.Model", name_or_path=f"file:{name}", **kwargs)


def _server(*models):
    return ServerConfig.model_validate({"fmod_models": models})


def test_image_transports():
    for ref in (
        "docker://nomad:env",
        "https://reg.example/team/nomad:beta",
        "http://127.0.0.1:5000/team/app:v1",
    ):
        assert images.image_uri(ref) == images.image_uri(ref, destination=True) == ref
    for ref in (BASE, "docker://nomad@sha256:" + "f" * 64):
        assert images.pin(ref) == ref
        with pytest.raises(ValueError, match="tagged"):
            images.image_uri(ref, destination=True)
    for ref in (
        "repo:tag",
        "ftp://reg/repo:v1",
        "https://user:password@reg/repo:tag",
        "docker://repo@sha256:aaa",
        "docker://a:b\nRUN echo invalid",
        "https://host/repo:?secret",
    ):
        with pytest.raises(ValueError):
            images.image_uri(ref)


@pytest.mark.parametrize("command", ["add-weights", "merge"])
def test_image_commands_only_require_source_and_destination(command, monkeypatch):
    monkeypatch.setitem(sys.modules, "nomad_oci", None)
    runner = CliRunner()
    help_text = runner.invoke(app, ["build", command, "--help"])
    assert help_text.exit_code == 0
    for flag in ("http-registry", "ca-cert", "config-path", "base-image", "platform"):
        assert flag not in help_text.output
    result = runner.invoke(
        app,
        [
            "build",
            command,
            "--src-image",
            "docker://nomad:env",
            "--dst-image",
            "docker://nomad:final",
        ],
    )
    assert result.exit_code == 1
    assert "Install nomad-scifm[oci]" in result.output


def test_demo_config(tmp_path):
    demo = Path(__file__).resolve().parents[1] / "container" / "demo"
    assert list(demo.glob("nomad*.yml")) == [demo / "nomad.yml"]
    cfg = ServerConfig.from_file(demo / "nomad.yml")
    path = prepare_bake(cfg, tmp_path / "bake", base_image=BASE)
    targets = json.loads(path.read_text())["target"]
    assert len(targets) == 2
    host = path.parent / targets.pop("env-host")["context"]
    (model,) = ServerConfig.from_file(host / "config.yml").fmod_models
    assert model.tool_name == "diffunet2_heat_pli_f2l" and model.env is None
    (mist,) = targets.values()
    assert "platforms" not in mist
    config = ServerConfig.from_file(path.parent / mist["context"] / "config.yml")
    assert len(config.fmod_models) == 5
    assert not config.tool_manager.build_envs
    with (demo.parents[1] / "uv.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    torch = next(p["version"] for p in packages if p["name"] == "torch")
    assert all(
        m.env
        and f"torch=={torch}" in m.env
        and m.name_or_path.startswith("file:///var/cache/nomad/models/")
        for m in config.fmod_models
    )
    sources = [
        uri for key, uri in mist["labels"].items() if key.startswith(SOURCE_PREFIX)
    ]
    assert len(sources) == 5
    assert all(uri.startswith("hf://mist-models/") for uri in sources)
    assert not list(path.parent.rglob("*.whl"))


def test_build_env_and_pinned_bake_need_no_client(tmp_path, monkeypatch):
    source = tmp_path / "nomad.yml"
    source.write_text(
        yaml.safe_dump(
            {
                "fmod_models": [
                    _model("one", env="idna==3.10"),
                    _model("two", env=["idna==3.10"]),
                    _model("three", env=["idna==3.11"]),
                    _model("host"),
                ]
            }
        )
    )
    seen = []

    def ensure(self):
        seen.append(self.requirements)
        return Path("/venv/bin/python")

    monkeypatch.setitem(sys.modules, "nomad_oci", None)
    monkeypatch.setattr(ModelEnvironment, "ensure", ensure)
    result = CliRunner().invoke(app, ["build", "env", str(source)])
    assert result.exit_code == 0, result.output
    assert seen == [("idna==3.10",), ("idna==3.11",)]

    output = tmp_path / "bake"
    result = CliRunner().invoke(
        app,
        [
            "build",
            "prepare-bake",
            str(source),
            "--base-image",
            BASE,
            "--platform",
            "linux/arm64",
            "--platform",
            "linux/amd64",
            "--repository",
            "registry.example/ci",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    bake = json.loads((output / "docker-bake.json").read_text())
    targets = bake["target"]
    assert len(targets) == 3
    assert "env-host" in targets
    assert sorted(targets) == bake["group"]["default"]["targets"]
    for name, target in targets.items():
        assert target["platforms"] == ["linux/arm64", "linux/amd64"]
        assert target["tags"] == [f"registry.example/ci:{name}"]
        directory = output / target["context"]
        assert {p.name for p in directory.iterdir()} == {"Dockerfile", "config.yml"}
        instructions = (directory / "Dockerfile").read_text()
        assert instructions.count(f"FROM {BASE.removeprefix('https://')}") == 2
        assert instructions.split("FROM ")[-1].count("COPY ") == 2
        # The base provides uv's cache and link settings for every target.
        assert "UV_CACHE_DIR=" not in instructions
        assert "UV_LINK_MODE=" not in instructions
        if name == "env-host":
            assert PACKAGE_LABEL not in target["labels"]
            assert str(PACKAGES) not in instructions
        else:
            assert target["labels"][PACKAGE_LABEL] == str(PACKAGES)
            assert f"from=builder,source={PACKAGES}" in instructions
            assert instructions.index("cp -Rn ") < instructions.index(
                "COPY --from=builder"
            )
        assert target["labels"][BASE_LABEL] == BASE
        config = ServerConfig.from_file(directory / "config.yml")
        assert len({str(m.env) for m in config.fmod_models}) == 1
        for model in config.fmod_models:
            assert (
                model.name_or_path
                == f"file:///var/cache/nomad/models/{model.tool_name}"
            )
            assert (
                target["labels"][SOURCE_PREFIX + model.tool_name]
                == f"file:{model.tool_name}"
            )


@pytest.mark.parametrize("scheme", ["docker", "https"])
def test_prepare_resolves_one_base_for_all_targets(tmp_path, monkeypatch, scheme):
    calls = []
    digest = "sha256:" + "b" * 64
    tag = f"{scheme}://registry.example/team/nomad:v1"

    def lookup(ref):
        calls.append(ref)
        return digest

    monkeypatch.setattr(images, "_local_digest", lookup)
    monkeypatch.setattr(
        images,
        "_client",
        lambda: type("Client", (), {"resolve_digest": staticmethod(lookup)})(),
    )
    bake = prepare_bake(
        _server(_model("host"), _model("model", env="idna")), tmp_path, base_image=tag
    )
    assert calls == [tag.removeprefix("docker://")]
    for target in json.loads(bake.read_text())["target"].values():
        path = tmp_path / target["context"] / "Dockerfile"
        pinned = tag[:-3] + "@" + digest
        assert target["labels"][BASE_LABEL] == pinned
        expected = tag if scheme == "docker" else pinned
        assert path.read_text().startswith(
            f"FROM {expected.split('://')[1]} AS builder"
        )


def test_prepare_pinned_local_base_uses_its_existing_tag(tmp_path, monkeypatch):
    pinned = "docker://nomad@" + "sha256:" + "7" * 64

    def inspect(name, template):
        assert name == pinned.removeprefix("docker://")
        assert "RepoTags" in template
        return "nomad:local"

    monkeypatch.setattr(images, "_inspect", inspect)
    bake = prepare_bake(_server(_model("host")), tmp_path, base_image=pinned)
    target = json.loads(bake.read_text())["target"]["env-host"]
    assert "output" not in target
    instructions = (tmp_path / target["context"] / "Dockerfile").read_text()
    assert instructions.count("FROM nomad:local") == 2
    assert target["labels"][BASE_LABEL] == pinned


def test_build_local_packages_and_no_external_python(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]")
    config = _server(
        _model(
            "weights",
            env=f"demo[extras] @ {package.as_uri()} ; python_version > '3.10'",
        )
    )
    path = prepare_bake(config, tmp_path / "out", base_image=BASE)
    group = next(path.parent.glob("env-*"))
    assert len(list(group.glob("venv/packages/*/0/package/pyproject.toml"))) == 1
    text = (group / "config.yml").read_text()
    assert "demo[extras] @ file:///var/cache/nomad/venv/packages/" in text
    assert str(tmp_path) not in text
    assert "python_version" in text
    bad = _server(_model("dev", python="venv/bin/python"))
    for operation in (plan, materialize):
        with pytest.raises(ValueError, match="python"):
            operation(bad)


def test_reject_collisions_and_invalid_platforms(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        plan(_server(_model("a-b"), _model("a_b")))
    for targets in (["linux/amd64", "linux/amd64"], ["windows/arm64"], []):
        with pytest.raises(ValueError, match="platform"):
            prepare_bake(
                _server(_model("one")), tmp_path, base_image=BASE, platforms=targets
            )


def test_local_package_inside_its_build_tree(tmp_path):
    source = tmp_path / "source"
    (source / "build").mkdir(parents=True)
    (source / "build" / "__init__.py").write_text("VALUE = 1")
    cfg = _server(_model("one", env=f"demo @ {source.as_uri()}"))
    output = source / "bake"
    prepare_bake(cfg, output, base_image=BASE)
    (package,) = output.glob("env-*/venv/packages/*/*/source")
    assert (package / "build" / "__init__.py").read_text() == "VALUE = 1"
    assert not (package / "bake").exists()
