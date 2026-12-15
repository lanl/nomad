"""Check the Docker content-store handoff without an intermediate push."""

import io
import os
import subprocess
import tarfile
from uuid import uuid4

import pytest
from conftest import docker

from nomad.build import images

oci = pytest.importorskip("nomad_oci")


def test_lazy_streams_and_archive_omissions():
    client = oci.Client()
    layer = oci.Layer.from_files({"model": os.urandom(1024 * 1024 + 401)})
    index = oci.ImageIndex()
    for arch in ("amd64", "arm64"):
        platform = oci.Platform("linux", arch)
        index.insert(platform, oci.Image(platform).append_layers([layer]))

    def export(source, *, include_external):
        archive = io.BytesIO()
        digest = client.write_archive(
            "demo:local", source, archive, include_external=include_external
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            blobs = {
                member.name.removeprefix("blobs/").replace("/", ":"): tar.extractfile(
                    member
                ).read()
                for member in tar
                if member.name.startswith("blobs/")
            }
        return digest, blobs

    root, blobs = export(index, include_external=True)
    reads = []

    def chunks(digest):
        reads.append(digest)
        for i in range(0, len(blobs[digest]), 65536):
            yield blobs[digest][i : i + 65536]

    restored = client.pull_from(root, chunks)
    assert restored.platforms == index.platforms
    assert layer.digest not in reads
    sparse_root, sparse = export(restored, include_external=False)
    assert root == sparse_root
    assert layer.digest not in reads
    assert sparse.keys() == blobs.keys() - {layer.digest}
    assert export(restored, include_external=True) == (root, blobs)
    assert reads.count(layer.digest) == 1

    blobs[root] += b" "
    with pytest.raises(RuntimeError, match="digest"):
        client.pull_from(root, chunks)


@pytest.mark.skipif(
    not os.getenv("NOMAD_TEST_BUILDX"), reason="Requires the integrated Docker builder"
)
def test_local_tags_and_registry_transfer(tmp_path, monkeypatch, registry):
    repo = f"nomad-oci-{uuid4().hex}"
    remote = f"http://{registry.host}/local"
    (tmp_path / "Dockerfile").write_text("FROM scratch\nCOPY data /data\n")
    (tmp_path / "data").write_bytes(os.urandom(2_000_000))
    client = images.Images()
    read = []
    original = images._chunks

    def trace(digest):
        read.append(digest)
        yield from original(digest)

    monkeypatch.setattr(images, "_chunks", trace)
    try:
        docker("buildx", "build", "--load", "-t", f"{repo}:baked", str(tmp_path))
        source = client.pull(f"docker://{repo}:baked")
        (platform,) = source.platforms
        image = source.resolve(platform)
        base_digest = image.layers[0].digest
        layer = oci.Layer.from_files({"weight": b"weight"}).with_annotation(
            "type", "weights"
        )
        source.insert(
            platform, image.append_layers([layer]).with_annotation("schema", "1")
        )
        digest = client.push(f"docker://{repo}:local", source)
        result = client.pull(f"docker://{repo}:local")
        assert base_digest not in read and layer.digest not in read
        assert result.resolve(platform).layers[1].annotation("type") == "weights"
        assert result.resolve(platform).annotations["schema"] == "1"

        assert client.push(f"{remote}:release", result) == digest
        assert read.count(base_digest) == read.count(layer.digest) == 1
        assert client.push(f"{remote}:another", result) == digest
        assert read.count(base_digest) == read.count(layer.digest) == 1
        published = client.pull(f"{remote}:release")
        assert client.push(f"docker://{repo}:back", published) == digest
        back = client.pull(f"docker://{repo}@{digest}")
        assert (
            client.read_layer_file(back.resolve(platform).layers[0], "data")
            == (tmp_path / "data").read_bytes()
        )
    finally:
        subprocess.run(
            [
                "docker",
                "image",
                "rm",
                *(f"{repo}:{t}" for t in ("back", "local", "baked")),
            ],
            check=False,
        )
