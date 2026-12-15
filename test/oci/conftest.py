"""Optional integration fixtures. Each test owns its disposable registry."""

import http.client
import os
import ssl
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import pytest


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True).strip()


@dataclass
class Registry:
    container: str
    host: str

    def requests(self) -> list[str]:
        logs = subprocess.run(
            ["docker", "logs", self.container],
            capture_output=True,
            check=True,
            text=True,
        )
        return [
            unquote(line.split('"')[1])
            for line in (logs.stdout + logs.stderr).splitlines()
            if " - - [" in line and '"/' not in line and " HTTP/" in line
        ]


@contextmanager
def start_registry(tls: Path | None = None):
    args = [
        "run",
        "--rm",
        "-d",
        "-p",
        "127.0.0.1::5000",
        "-e",
        "REGISTRY_LOG_LEVEL=error",
        "-e",
        "REGISTRY_HTTP_RELATIVEURLS=true",
    ]
    if tls:
        args.extend(
            [
                "-v",
                f"{tls}:/auth:ro",
                "-e",
                "REGISTRY_HTTP_TLS_CERTIFICATE=/auth/cert.pem",
                "-e",
                "REGISTRY_HTTP_TLS_KEY=/auth/key.pem",
                "-e",
                "REGISTRY_AUTH=htpasswd",
                "-e",
                "REGISTRY_AUTH_HTPASSWD_REALM=local",
                "-e",
                "REGISTRY_AUTH_HTPASSWD_PATH=/auth/htpasswd",
            ]
        )
    container = docker(*args, "registry:3")
    try:
        host = docker("port", container, "5000/tcp")
        # Docker Desktop can accept TCP connections while the registry is
        # still starting. Wait for the service, including the TLS handshake.
        context = ssl.create_default_context(cafile=tls / "cert.pem") if tls else None
        for _ in range(100):
            conn = (
                http.client.HTTPSConnection(host, timeout=1, context=context)
                if context
                else http.client.HTTPConnection(host, timeout=1)
            )
            try:
                conn.request("GET", "/v2/")
                if conn.getresponse().status == (401 if tls else 200):
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(0.1)
        else:
            pytest.fail("Local registry did not start")
        yield Registry(container, host)
    finally:
        docker("rm", "--force", "--volumes", container)


@pytest.fixture
def registry():
    if not os.getenv("NOMAD_TEST_REGISTRY"):
        pytest.skip("Set NOMAD_TEST_REGISTRY=1 to run Docker registry tests")
    with start_registry() as registry:
        yield registry


@pytest.fixture
def secure_registry(tmp_path):
    if not os.getenv("NOMAD_TEST_REGISTRY"):
        pytest.skip("Set NOMAD_TEST_REGISTRY=1 to run Docker registry tests")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-keyout",
            str(tmp_path / "key.pem"),
            "-out",
            str(tmp_path / "cert.pem"),
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "extendedKeyUsage=serverAuth",
        ],
        check=True,
        capture_output=True,
    )
    # Test-only bcrypt hash for ephemeralsecret.
    (tmp_path / "htpasswd").write_text(
        "testuser:$2y$04$44vMTBRESLizEZI4SHTxy.vUOvd9mT1zfytnD.bAGzj6l89tn.VIi\n"
    )
    with start_registry(tmp_path) as registry:
        yield registry, tmp_path / "cert.pem"
