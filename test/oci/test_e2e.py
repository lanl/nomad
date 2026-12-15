"""Real Buildx builds with independent, tag-addressed stages."""

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from conftest import docker, start_registry
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typer.testing import CliRunner

from nomad.cli import app
from nomad.config import ServerConfig

oci = pytest.importorskip("nomad_oci")
compose = pytest.importorskip("nomad.build.compose")
TYPE = compose.TYPE
HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[1]


@pytest.fixture
def build_registry(tmp_path):
    if not os.environ.get("NOMAD_TEST_BUILDX"):
        pytest.skip("Set NOMAD_TEST_BUILDX=1 to run multi-platform Buildx integration")
    with start_registry() as registry:
        relay = None
        if docker("info", "--format", "{{.OperatingSystem}}") == "Docker Desktop":
            # The Desktop daemon's loopback lives in a separate Linux VM.
            ip = docker(
                "inspect",
                "--format",
                "{{.NetworkSettings.Networks.bridge.IPAddress}}",
                registry.container,
            )
            conf = tmp_path / "nginx.conf"
            conf.write_text(
                "events {} stream { server { "
                f"listen {registry.host}; proxy_pass {ip}:5000; "
                "} }"
            )
            relay = docker(
                "run",
                "--rm",
                "-d",
                "--network",
                "host",
                "-v",
                f"{conf}:/etc/nginx/nginx.conf:ro",
                "nginx:alpine",
            )
        try:
            yield registry
        finally:
            if relay:
                docker("rm", "-f", relay)
            images = docker(
                "image",
                "ls",
                "--digests",
                "--format",
                "{{.Tag}} {{.Digest}}",
                f"{registry.host}/integration",
            ).splitlines()
            for row in images:
                tag, digest = row.split()
                suffix = f"@{digest}" if tag == "<none>" else f":{tag}"
                docker("image", "rm", f"{registry.host}/integration{suffix}")


def _nomad(*args):
    result = CliRunner().invoke(app, ["build", *map(str, args)])
    assert result.exit_code == 0, (result.output, result.exception)
    return result.stdout.strip()


async def test_distributed_build(build_registry, tmp_path):
    host = build_registry.host
    repo = f"http://{host}/integration"
    secret = os.getenv("NOMAD_CA_CERT_PATH")
    secret_args = ["--secret", f"id=nomad_build_ca,src={secret}"] if secret else []
    subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64,linux/arm64",
            "--push",
            "-t",
            f"{host}/integration:base",
            "-f",
            str(HERE / "Dockerfile"),
            *secret_args,
            str(ROOT),
        ],
        check=True,
    )
    base = repo + ":base"
    source = tmp_path / "server.json"
    models = []
    package = "nomad-oci-fixture @ " + (HERE / "fixture").as_uri()
    for i, name in enumerate(("one", "two", "host"), start=1):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "weight").write_text(str(i))
        model = {
            "tool_name": name,
            "model_class": "nomad_oci_fixture.Tool",
            "name_or_path": directory.as_uri(),
        }
        if name != "host":
            # Both workers share NumPy with each other, Torch with the host,
            # and keep distinct idna versions.
            model["env"] = [f"idna==3.{9 + i}", "numpy==2.2.6", package]
        models.append(model)
    source.write_text(
        json.dumps(
            {"fmod_models": models, "tool_manager": {"rpc_timeout_seconds": 180}}
        )
    )
    bake = Path(
        _nomad(
            "prepare-bake",
            source,
            "--base-image",
            base,
            "--repository",
            repo,
            "--platform",
            "linux/amd64",
            "--platform",
            "linux/arm64",
            "--output",
            tmp_path / "bake",
        )
    )
    source.unlink()  # No original server file is available to later jobs.
    inputs = []
    client = oci.Client()
    weights = set()
    packages = {}
    split_once = False
    for name in json.loads(bake.read_text())["target"]:
        # Each target can be built without any of the other targets' outputs.
        opts = ["--set", f"*.secrets=id=nomad_build_ca,src={secret}"] if secret else []
        subprocess.run(
            [
                "docker",
                "buildx",
                "bake",
                "--push",
                *opts,
                name,
            ],
            cwd=bake.parent,
            check=True,
        )
        ref = f"{repo}:{name}"
        baked = client.pull(ref)
        if not split_once and name != "env-host":
            split_tag = f"{repo}:split"
            split_digest = _nomad("split", ref, split_tag)
            ref = f"{repo}@{split_digest}"
            split_once = True
        digest = _nomad(
            "add-weights",
            "--weights-root",
            tmp_path,
            "--src-image",
            ref,
            "--dst-image",
            f"{repo}:with-{name}",
        )
        inputs.extend(["--src-image", f"{repo}:with-{name}"])
        index = client.pull(repo + "@" + digest)
        blobs = set()
        for platform in index.platforms:
            layers = index.resolve(platform).layers
            assert layers[-1].annotation(TYPE) == "config"
            assert layers[-2].annotation(TYPE) == "weights"
            assert layers[-3].digest == baked.resolve(platform).layers[-1].digest
            blobs.add(layers[-2].digest)
            directories = [
                layer.digest for layer in layers if layer.annotation(TYPE) == "package"
            ]
            if name == "env-host":
                assert not directories
            else:
                assert len(directories) > 1
                packages.setdefault(platform, []).extend(directories)
        assert len(blobs) == 1
        weights.update(blobs)
    assert len(weights) == 3
    before = len(build_registry.requests())
    digest = _nomad(
        "merge",
        "--transport",
        "stdio",
        "--dst-image",
        f"{repo}:merged",
        *inputs,
    )
    ref = repo + "@" + digest
    result = client.pull(ref)
    assert {str(p) for p in result.platforms} == {"linux/amd64", "linux/arm64"}
    requests = build_registry.requests()[before:]
    for blob in weights.union(*packages.values()):
        assert any(r.startswith("HEAD ") and blob in r for r in requests)
        assert not any(r.startswith(("GET ", "PUT ")) and blob in r for r in requests)
    expected = {"one": (1, "3.10"), "two": (2, "3.11"), "host": (3, None)}
    base_index = client.pull(base)
    for platform in result.platforms:
        layers = result.resolve(platform).layers_after(base_index.resolve(platform))
        shared = packages[platform]
        assert len(set(shared)) < len(shared)
        assert [layer.annotation(TYPE) for layer in layers] == [
            *(["package"] * len(set(shared))),
            "env",
            "env",
            "env",
            "weights",
            "weights",
            "weights",
            "config",
        ]
        assert {layer.digest for layer in layers[:-7]} == set(shared)
        assert {layer.digest for layer in layers[-4:-1]} == weights
        config = ServerConfig.model_validate_json(
            client.read_layer_file(layers[-1], "/etc/nomad/config.yml")
        )
        assert not config.tool_manager.build_envs
        assert {model.tool_name for model in config.fmod_models} == set(expected)
        runtime = json.loads(result.resolve(platform).config_json)["config"]
        assert runtime["Entrypoint"] == ["nomad"] and runtime["Cmd"] == ["serve"]
        assert "NOMAD_SERVE_TRANSPORT=stdio" in runtime["Env"]
        assert "ExposedPorts" not in runtime
        # Exercise the composed entrypoint and CMD with networking disabled.
        server = StdioServerParameters(
            command="docker",
            args=[
                "run",
                "--rm",
                "-i",
                "--network",
                "none",
                "--platform",
                str(platform),
                ref.removeprefix("http://"),
            ],
        )
        async with (
            asyncio.timeout(600),
            stdio_client(server) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            assert set(expected) <= {
                tool.name for tool in (await session.list_tools()).tools
            }
            torch_files = set()
            for name, (offset, version) in expected.items():
                response = await session.call_tool(name, {"value": 5})
                assert not response.isError, response.content
                assert response.structuredContent["value"] == 5 + offset
                torch_files.add(response.structuredContent["torch_file"])
                if version is not None:
                    assert response.structuredContent["version"] == version
            (torch_file,) = torch_files
            archive = Path(torch_file).relative_to(compose.PACKAGES).parts[0]
            assert all(archive not in compose._members(layer) for layer in layers[:-7])
