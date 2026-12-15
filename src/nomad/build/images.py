"""Image transports. The Docker driver shares its content store with BuildKit."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nomad_oci import Client, ImageIndex, Layer

_DIGEST = r"sha256:[0-9a-f]{64}"
_NAME = r"[a-z0-9][a-z0-9._-]*(?::[0-9]+)?(?:/[a-z0-9][a-z0-9._-]*)*"
_TAG = r"[\w][\w.-]{0,127}"


def image_uri(ref: str, *, destination: bool = False) -> str:
    """Check the transport and the name before using either in a Dockerfile."""
    scheme, _, name = ref.partition("://")
    if scheme not in ("docker", "http", "https") or (
        scheme != "docker" and "/" not in name
    ):
        raise ValueError(
            "Use docker://name:tag or https://registry/repo:tag (http:// for plaintext)"
        )
    if re.fullmatch(rf"{_NAME}:{_TAG}", name, re.ASCII):
        return ref
    if destination:
        raise ValueError("Expected a tagged destination image")
    if not re.fullmatch(rf"{_NAME}@{_DIGEST}", name, re.ASCII):
        raise ValueError("Expected a tagged or digest-pinned image")
    return ref


def _inspect(name: str, template: str) -> str:
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", template, name],
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(
            f"Cannot inspect {name}. Use a local Docker image with the containerd image store."
        )
    return result.stdout.strip()


def _local_digest(name: str) -> str:
    return _inspect(name, "{{.Descriptor.digest}}")


def bake_base(ref: str) -> tuple[str, str]:
    """Return BuildKit's FROM value and the immutable identity to verify."""
    pinned = pin(ref)
    if not ref.startswith("docker://"):
        return pinned.split("://", 1)[1], pinned
    # BuildKit can try to fetch digest-only FROM names from a registry even
    # when the daemon has the content. Select an existing tag for that digest.
    name = ref.removeprefix("docker://")
    if "@" in name:
        name = _inspect(name, "{{index .RepoTags 0}}")
        image_uri(f"docker://{name}", destination=True)
    return name, pinned


def _chunks(digest: str):
    """Read a specific blob. ^0 selects the builder, never the image identity."""
    if not re.fullmatch(_DIGEST, digest):
        raise ValueError(f"Unsupported local digest {digest}")
    with subprocess.Popen(
        ["docker", "buildx", "history", "inspect", "attachment", "^0", digest],
        stdout=subprocess.PIPE,
    ) as process:
        assert process.stdout
        while chunk := process.stdout.read(1024 * 1024):
            yield chunk
        if process.wait():
            raise RuntimeError(
                f"Cannot read {digest}. Local composition requires the Docker driver "
                "with a shared containerd image store and an available Buildx build record."
            )


def _client() -> Client:
    try:
        from nomad_oci import Client
    except ImportError as exc:
        raise RuntimeError("Install nomad-scifm[oci] to compose images") from exc
    if bundle := os.getenv("NOMAD_CA_CERT_PATH"):
        return Client(extra_ca_bundle=Path(bundle).expanduser())
    return Client()


def pin(ref: str) -> str:
    """Resolve a base tag once. Pinned inputs allow planning offline."""
    if "@" in image_uri(ref):
        return ref
    if ref.startswith("docker://"):
        digest = _local_digest(ref.removeprefix("docker://"))
    else:
        digest = _client().resolve_digest(ref)
    return image_uri(f"{ref.rsplit(':', 1)[0]}@{digest}")


class Images:
    def __init__(self):
        self.client = _client()

    def read_layer_file(self, layer: Layer, path: str) -> bytes:
        return self.client.read_layer_file(layer, path)

    def split_directories(
        self, layer: Layer, directory: Path, threshold: int
    ) -> list[tuple[dict[str, str], Layer]]:
        return self.client.split_directories(layer, directory, threshold)

    def pull(self, ref: str) -> ImageIndex:
        if image_uri(ref).startswith("docker://"):
            digest = pin(ref).split("@")[1]
            return self.client.pull_from(digest, _chunks)
        return self.client.pull(ref)

    def push(self, ref: str, index: ImageIndex) -> str:
        if not image_uri(ref, destination=True).startswith("docker://"):
            return self.client.push(ref, index)
        name = ref.removeprefix("docker://")
        # Existing local blobs are already in the destination content store.
        with subprocess.Popen(
            ["docker", "image", "load", "--quiet"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
        ) as process:
            assert process.stdin
            digest = self.client.write_archive(
                name, index, process.stdin, include_external=False
            )
        if process.returncode or _local_digest(name) != digest:
            raise RuntimeError(
                f"Docker failed to load the expected manifest for {name}"
            )
        return digest
