"""Run against the installed extension, including in the Linux wheel jobs."""

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import start_registry

oci = pytest.importorskip("nomad_oci")


def index_with(layer, architectures):
    index = oci.ImageIndex()
    for arch in architectures:
        p = oci.Platform("linux", arch)
        config = {
            "config": {"Cmd": ["/run"], "Healthcheck": {"Test": ["CMD", "true"]}},
            "x-extension": 5,
        }
        image = oci.Image(p, json.dumps(config)).append_layers([layer])
        index.insert(p, image.with_annotation("test.image", "1"))
    return index


@pytest.mark.parametrize("architectures", [["amd64"], ["amd64", "arm64"]])
def test_registry_publication_and_reuse(registry, architectures):
    client = oci.Client()
    repo = f"http://{registry.host}/build/images"
    layer = oci.Layer.from_files(
        {"data": os.urandom(1024 * 1024 + 33)}
    ).with_annotation("test.layer", "1")
    index = index_with(layer, architectures)
    digest = client.push(repo + ":initial", index)
    ref = f"{repo}@{digest}"
    raw = subprocess.check_output(
        [
            "docker",
            "buildx",
            "imagetools",
            "inspect",
            "--raw",
            ref.removeprefix("http://"),
        ]
    )
    assert digest == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert json.loads(raw)["mediaType"] == (
        "application/vnd.oci.image.manifest.v1+json"
        if len(architectures) == 1
        else "application/vnd.oci.image.index.v1+json"
    )
    requests = registry.requests()
    assert sum(r.startswith("PUT ") and layer.digest in r for r in requests) == 1
    pulled = client.pull(ref)
    assert [p.architecture for p in pulled.platforms] == architectures
    for platform in pulled.platforms:
        image = pulled.resolve(platform)
        assert image.annotations["test.image"] == "1"
        assert image.layers[0].annotation("test.layer") == "1"
        assert image.layers[0].diff_id == layer.diff_id
        assert json.loads(image.config_json)["x-extension"] == 5
        assert json.loads(image.config_json)["config"]["Healthcheck"]["Test"] == [
            "CMD",
            "true",
        ]
    assert client.push(repo + ":again", pulled) == digest
    assert client.push(f"http://{registry.host}/build/other:mounted", pulled) == digest
    transfers = registry.requests()[len(requests) :]
    assert any(r.startswith("HEAD ") and layer.digest in r for r in transfers)
    assert any(
        r.startswith("POST ") and f"mount={layer.digest}" in r for r in transfers
    )
    assert not any(
        r.startswith(("GET ", "PUT ")) and layer.digest in r for r in transfers
    )


def test_stream_between_registries(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
    with start_registry() as other:
        client = oci.Client()
        src = f"http://{registry.host}/image"
        dst = f"http://{other.host}/image"
        data = os.urandom(2_500_000)
        layer = oci.Layer.from_files({"data": data})
        digest = client.push(src + ":tag", index_with(layer, ["arm64"]))
        remote = client.pull(f"{src}@{digest}")
        # Neither transfer nor reading an archive member needs a staging file.
        monkeypatch.setenv("TMPDIR", str(tmp_path / "absent"))
        assert client.push(dst + ":tag", remote) == digest
        result = client.pull(f"{dst}@{digest}")
        assert (
            client.read_layer_file(
                result.resolve(result.platforms[0]).layers[0], "data"
            )
            == data
        )
        assert (
            sum(r.startswith("GET ") and layer.digest in r for r in registry.requests())
            == 1
        )
        assert (
            sum(r.startswith("PUT ") and layer.digest in r for r in other.requests())
            == 1
        )


def test_native_tls_and_authentication(secure_registry, monkeypatch, tmp_path):
    registry, ca = secure_registry
    host = registry.host
    repo = f"https://{host}/private:tls"
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
    credentials = {host: ("testuser", "ephemeralsecret")}
    index = index_with(oci.Layer.from_files({"hello": b"world"}), ["amd64"])
    with pytest.raises(RuntimeError):
        oci.Client(credentials=credentials).push(repo, index)
    with pytest.raises(RuntimeError):
        oci.Client(extra_ca_bundle=ca).push(repo, index)
    client = oci.Client(credentials=credentials, extra_ca_bundle=ca)
    assert client.push(repo, index).startswith("sha256:")
    encoded = base64.b64encode(b"testuser:ephemeralsecret").decode()
    (tmp_path / "config.json").write_text(
        json.dumps({"auths": {host: {"auth": encoded}}})
    )
    assert oci.Client(extra_ca_bundle=ca).pull(repo).platforms
    if sys.platform == "linux":
        # Exercise OpenSSL discovery in a fresh process with no explicit roots.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import nomad_oci, sys; assert nomad_oci.Client().pull(sys.argv[1]).platforms",
                repo,
            ],
            check=True,
            env={**os.environ, "SSL_CERT_FILE": str(ca)},
        )
    if wheels := os.getenv("NOMAD_TEST_WHEEL_DIR"):
        _check_installed_system_trust(registry.container, ca, Path(wheels))


def _check_installed_system_trust(container: str, ca: Path, wheels: Path):
    """Install the CA only in a disposable OS trust store, without overrides."""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            f"container:{container}",
            "-v",
            f"{wheels.resolve(strict=True)}:/wheels:ro",
            "-v",
            f"{ca}:/usr/local/share/ca-certificates/registry.crt:ro",
            "ghcr.io/astral-sh/uv:python3.13-bookworm-slim@sha256:531f855bda2c73cd6ef67d56b733b357cea384185b3022bd09f05e002cd144ca",
            "sh",
            "-ec",
            "uv pip install --system --offline --no-index --find-links=/wheels nomad-oci && "
            "update-ca-certificates >/dev/null && exec python -I -",
        ],
        input="""
from nomad_oci import Client

host = "127.0.0.1:5000"
client = Client(credentials={host: ("testuser", "ephemeralsecret")})
index = client.pull(f"https://{host}/private:tls")
layer = index.resolve(index.platforms[0]).layers[0]
assert client.read_layer_file(layer, "hello") == b"world"
""",
        text=True,
        check=True,
    )


def test_lazy_layers_preserve_source_transport(registry, secure_registry):
    secure, ca = secure_registry
    src = f"http://{registry.host}/source"
    dst = f"https://{secure.host}/destination"
    layer = oci.Layer.from_files({"data": b"across transports"})
    # A fresh publisher must recover the transport from the lazy layer.
    original = oci.Client()
    digest = original.push(src + ":tag", index_with(layer, ["amd64"]))
    remote = original.pull(f"{src}@{digest}")
    client = oci.Client(
        credentials={secure.host: ("testuser", "ephemeralsecret")}, extra_ca_bundle=ca
    )
    assert client.push(dst + ":tag", remote) == digest
    result = client.pull(f"{dst}@{digest}")
    published = result.resolve(result.platforms[0]).layers[0]
    assert client.read_layer_file(published, "data") == b"across transports"


def test_refused_mount_falls_back_to_streaming(registry, tmp_path):
    """Use an HTTP proxy to reject only mount attempts in front of Distribution."""
    import socket
    import time

    from conftest import docker

    address = docker(
        "inspect",
        "--format",
        "{{.NetworkSettings.Networks.bridge.IPAddress}}",
        registry.container,
    )
    conf = tmp_path / "proxy.conf"
    conf.write_text(
        "server { listen 8080; client_max_body_size 8m; location / { "
        "if ($arg_mount) { return 405; } "
        f"proxy_pass http://{address}:5000; "
        "} }"
    )
    proxy = docker(
        "run",
        "-d",
        "--rm",
        "-p",
        "127.0.0.1::8080",
        "-v",
        f"{conf}:/etc/nginx/conf.d/default.conf:ro",
        "nginx:alpine",
    )
    try:
        host = docker("port", proxy, "8080/tcp")
        for _ in range(100):
            try:
                with socket.create_connection(
                    ("127.0.0.1", int(host.split(":")[1])), timeout=1
                ):
                    break
            except OSError:
                time.sleep(0.1)
        client = oci.Client()
        layer = oci.Layer.from_files({"example": os.urandom(10000)})
        digest = client.push(f"http://{host}/source:tag", index_with(layer, ["amd64"]))
        pulled = client.pull(f"http://{host}/source@{digest}")
        assert client.push(f"http://{host}/destination:tag", pulled) == digest
        logs = subprocess.run(
            ["docker", "logs", proxy], capture_output=True, text=True, check=True
        )
        assert any(
            "mount=" in line and "405" in line for line in logs.stdout.splitlines()
        )
        requests = registry.requests()
        assert any(
            r.startswith("GET /v2/source/blobs/") and layer.digest in r
            for r in requests
        )
        assert any(
            r.startswith("PUT /v2/destination/blobs/") and layer.digest in r
            for r in requests
        )
    finally:
        docker("rm", "-f", proxy)
