import gc
import json

import pytest

from nomad.build.plan import CONFIG_PATH, SOURCE_PREFIX, canonical, plan
from nomad.config import ServerConfig

oci = pytest.importorskip("nomad_oci")
compose = pytest.importorskip("nomad.build.compose")
BASE = "https://example.com/base@sha256:" + "1" * 64
SOURCE = "https://example.com/env@sha256:" + "2" * 64
A = "https://example.com/nomad@sha256:" + "3" * 64
B = "https://example.com/nomad@sha256:" + "4" * 64
FINAL = "https://example.com/repo:final"
PLATFORM = oci.Platform("linux", "amd64")


def test_cli_uses_native_roots_by_default(monkeypatch, tmp_path):
    from nomad.build import images

    monkeypatch.setattr(oci, "Client", lambda **kwargs: kwargs)
    monkeypatch.delenv("NOMAD_CA_CERT_PATH", raising=False)
    assert images._client() == {}
    ca = tmp_path / "custom.pem"
    monkeypatch.setenv("NOMAD_CA_CERT_PATH", str(ca))
    assert images._client() == {"extra_ca_bundle": ca}


def test_immutable_layers_and_exact_platforms(tmp_path):
    (tmp_path / "a").write_bytes(b"a")
    first = oci.Layer.from_directory(tmp_path, "/model")
    second = oci.Layer.from_directory(tmp_path, "/model")
    assert (first.digest, first.diff_id) == (second.digest, second.diff_id)
    layer = first.with_annotation("key", "one")
    assert first.annotation("key") is None
    assert layer.digest == first.digest
    del first
    gc.collect()
    assert oci.Client().read_layer_file(layer, "model/a") == b"a"
    initial = {
        "x-custom": {"nested": 42},
        "history": [{"created_by": "test"}],
        "config": {"Cmd": ["demo"]},
    }
    image = oci.Image(PLATFORM, json.dumps(initial))
    changed = image.append_layers([layer])
    assert image.layers == []
    assert "history" in json.loads(image.config_json)
    config = json.loads(changed.config_json)
    assert "history" not in config
    assert config["config"] == initial["config"]
    assert config["x-custom"] == initial["x-custom"]
    assert config["rootfs"]["diff_ids"] == [layer.diff_id]
    assert changed.layers_after(image)[0].annotations == {"key": "one"}
    assert changed.with_layers([]).layers == []
    with pytest.raises(RuntimeError, match="base"):
        image.layers_after(changed)
    index = oci.ImageIndex()
    index.insert(PLATFORM, changed)
    for p in (
        oci.Platform("linux", "arm64"),
        oci.Platform("linux", "amd64", "v3"),
        oci.Platform("windows", "amd64"),
    ):
        with pytest.raises(KeyError):
            index.resolve(p)
        with pytest.raises(RuntimeError):
            index.insert(p, changed)


def _index(image):
    index = oci.ImageIndex()
    index.insert(PLATFORM, image)
    return index


class LocalClient:
    def __init__(self):
        self.images = {}
        self.read = []
        self.local = oci.Client()

    def pull(self, ref):
        return self.images[ref]

    def push(self, ref, index):
        self.images[ref] = index
        return "sha256:" + "f" * 64

    def read_layer_file(self, layer, path):
        self.read.append(layer.digest)
        return self.local.read_layer_file(layer, path)

    def split_directories(self, layer, directory, threshold):
        self.read.append(layer.digest)
        return self.local.split_directories(layer, directory, threshold)


def _layer(name, data=b"test"):
    return oci.Layer.from_files({name: data})


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "weight").write_text("weight")
    config = ServerConfig.model_validate(
        {
            "context_dir": tmp_path,
            "tool_manager": {"idle_seconds": None, "rpc_timeout_seconds": None},
            "fmod_models": [
                {
                    "model_class": "demo.M",
                    "tool_name": "test",
                    "name_or_path": tmp_path.as_uri(),
                    "env": "idna",
                }
            ],
        }
    )
    client = LocalClient()
    base = oci.Image(PLATFORM).append_layers([_layer("base")])
    client.images[BASE] = _index(base)
    (group,) = plan(config).values()
    cfg = _layer(str(CONFIG_PATH.relative_to("/")), canonical(group.config))
    baked = base.append_layers([cfg, _layer("venv")])
    client.images[SOURCE] = _index(
        baked.with_runtime_config(json.dumps({"Labels": group.labels(BASE)}))
    )
    compose.add_weights(
        client, SOURCE, "https://example.com/added:tag", weights_root=tmp_path
    )
    client.images[A] = client.images["https://example.com/added:tag"]
    client.read.clear()
    return client


def test_adding_weights_retains_baked_layers_and_drops_source_labels(inputs):
    baked = inputs.images[SOURCE].resolve(PLATFORM)
    result = inputs.images[A].resolve(PLATFORM)
    base, config, env = baked.layers
    assert [layer.digest for layer in result.layers[:2]] == [base.digest, env.digest]
    assert result.layers[-1].digest == config.digest
    assert result.layers[-1].annotation(compose.TYPE) == "config"
    assert result.layers[1].annotation(compose.TYPE) == "env"
    assert "Labels" not in json.loads(result.config_json)["config"]


def test_duplicate_composition_only_reads_configuration(inputs):
    client = inputs
    client.images[B] = client.images[A]
    source = client.images[A].resolve(PLATFORM)
    compose.merge(client, [A, B], FINAL)
    assert client.read == [source.layers[-1].digest]
    result = client.images["https://example.com/repo:final"].resolve(PLATFORM)
    assert result.annotations[compose.SCHEMA] == "1"
    assert [layer.annotation(compose.TYPE) for layer in result.layers] == [
        None,
        "env",
        "weights",
        "config",
    ]
    assert [layer.digest for layer in result.layers[:-1]] == [
        layer.digest for layer in source.layers[:-1]
    ]
    settings = json.loads(client.read_layer_file(result.layers[-1], str(CONFIG_PATH)))[
        "tool_manager"
    ]
    assert settings["idle_seconds"] is None
    assert settings["rpc_timeout_seconds"] is None


def test_compose_regular_tools_by_name(inputs):
    client = inputs
    image = client.images[A].resolve(PLATFORM)
    layers = image.layers
    data = json.loads(client.read_layer_file(layers[-1], str(CONFIG_PATH)))

    def source_with_tools(tools):
        cfg = compose.Serving().layer(canonical({**data, "tools": tools}))
        return _index(image.with_layers([*layers[:-1], cfg]))

    client.images[A] = source_with_tools(["demo.square", "demo.add"])
    client.images[B] = source_with_tools(["demo.add", "demo.subtract"])
    compose.merge(client, [A, B], FINAL)
    result = client.images[FINAL].resolve(PLATFORM)
    merged = json.loads(client.read_layer_file(result.layers[-1], str(CONFIG_PATH)))
    assert [tool["name"] for tool in merged["tools"]] == ["add", "square", "subtract"]
    client.images[B] = source_with_tools([{"name": "add", "tool": "other.add"}])
    with pytest.raises(ValueError, match="Conflicting tool definitions"):
        compose.merge(client, [A, B], FINAL)
    client.images[B] = source_with_tools(["demo.test"])
    with pytest.raises(ValueError, match="conflicting tool name"):
        compose.merge(client, [A, B], FINAL)


@pytest.mark.parametrize(
    "invalid",
    [
        "schema",
        "base",
        "layout",
        "env",
        "weights",
        "model",
        "runtime",
        "config",
        "order",
        "differs",
    ],
)
def test_reject_incompatible_inputs(invalid, inputs):
    client = inputs
    image = client.images[A].resolve(PLATFORM)
    layers = image.layers
    if invalid == "schema":
        image = image.with_annotation(compose.SCHEMA, "2")
    elif invalid == "base":
        layers[0] = _layer("different")
    elif invalid == "layout":
        layers[1] = layers[1].with_annotation(compose.LAYOUT, "/opt/conflicting")
    elif invalid == "env":
        layers[1] = layers[1].with_annotation(compose.ENV, "another")
    elif invalid == "weights":
        layers[2] = layers[2].with_annotation(compose.MODEL, "missing")
    elif invalid == "model":
        data = json.loads(client.read_layer_file(layers[-1], str(CONFIG_PATH)))
        data["fmod_models"][0]["batch_size"] = 9
        layers[-1] = compose.Serving().layer(canonical(data))
    elif invalid == "runtime":
        image = image.with_runtime_config('{"User": "another"}')
    elif invalid == "config":
        layers[-1] = layers[-1].with_annotation(compose.PATH, "/other.yml")
    elif invalid == "order":
        layers.reverse()
    elif invalid == "differs":
        other = _layer("venv", b"incompatible")
        for k, v in layers[1].annotations.items():
            other = other.with_annotation(k, v)
        layers[1] = other
    client.images[B] = _index(image.with_layers(layers))
    with pytest.raises((ValueError, RuntimeError)):
        compose.merge(client, [A, B], FINAL)
    assert "https://example.com/repo:final" not in client.images


def test_baked_inputs_require_pinned_base_and_known_layout(inputs):
    image = inputs.images[SOURCE].resolve(PLATFORM)
    labels = json.loads(image.config_json)["config"]["Labels"]
    del labels[compose.PACKAGE_LABEL]
    legacy = image.with_runtime_config(json.dumps({"Labels": labels}))
    inputs.images[SOURCE] = _index(legacy.append_layers([_layer("extra")]))
    with pytest.raises(ValueError, match="Expected baked config"):
        compose.add_weights(inputs, SOURCE, FINAL)
    inputs.images[SOURCE] = _index(
        image.append_layers([_layer("extra"), _layer("another")])
    )
    with pytest.raises(ValueError, match="package layer layout"):
        compose.add_weights(inputs, SOURCE, FINAL)
    inputs.images[SOURCE] = _index(image.with_runtime_config("{}"))
    with pytest.raises(ValueError, match="pinned base"):
        compose.add_weights(inputs, SOURCE, FINAL)
    inputs.images[SOURCE] = _index(image)
    inputs.images[BASE] = _index(
        oci.Image(PLATFORM).append_layers([_layer("different")])
    )
    with pytest.raises(RuntimeError, match="ordered base"):
        compose.add_weights(inputs, SOURCE, FINAL)
    assert FINAL not in inputs.images


@pytest.mark.parametrize("variable", ["NOMAD_CACHE", "UV_CACHE_DIR"])
def test_incompatible_base_cache_root(inputs, variable):
    image = inputs.images[SOURCE].resolve(PLATFORM)
    conf = json.loads(image.config_json)["config"]
    conf["Env"] = [f"{variable}=/other"]
    inputs.images[SOURCE] = _index(image.with_runtime_config(json.dumps(conf)))
    with pytest.raises(ValueError, match=f"Incompatible base layout.*{variable}"):
        compose.add_weights(inputs, SOURCE, FINAL)


def test_serve_config_cannot_shadow_uv_packages():
    with pytest.raises(ValueError, match="outside"):
        compose.Serving(config=compose.PACKAGES / "config.yml")


def test_architecture_shards_require_identical_weights(inputs):
    client = inputs
    other = oci.Platform("linux", "arm64")
    image = client.images[A].resolve(PLATFORM)
    shard = oci.ImageIndex()
    arm = (
        oci.Image(other, image.config_json)
        .with_layers(image.layers)
        .with_annotation(compose.SCHEMA, "1")
    )
    shard.insert(other, arm)
    client.images[B] = shard
    compose.merge(client, [A, B], FINAL)
    assert set(client.images["https://example.com/repo:final"].platforms) == {
        PLATFORM,
        other,
    }

    new = _layer("weight", b"different")
    for key, value in image.layers[-2].annotations.items():
        new = new.with_annotation(key, value)
    shard.insert(other, arm.with_layers([*image.layers[:-2], new, image.layers[-1]]))
    with pytest.raises(ValueError, match="Inconsistent models"):
        compose.merge(client, [A, B], FINAL)


@pytest.mark.parametrize("command", ["add-weights", "merge"])
def test_serving_cli_and_repeated_merge(command, inputs, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from nomad.build import cli
    from nomad.cli import app

    monkeypatch.setattr(cli, "Images", lambda: inputs)
    base = inputs.images[BASE].resolve(PLATFORM)
    assert "config" not in json.loads(base.config_json)
    default = inputs.images[A].resolve(PLATFORM)
    runtime = json.loads(default.config_json)["config"]
    assert runtime["Entrypoint"] == ["nomad"] and runtime["Cmd"] == ["serve"]
    assert runtime["ExposedPorts"] == {"38217/tcp": {}}
    assert "NOMAD_SERVE_HOST=0.0.0.0" in runtime["Env"]
    assert "NOMAD_SERVE_TRANSPORT=http" in runtime["Env"]
    assert "NOMAD_SERVE_PORT=38217" in runtime["Env"]

    source = SOURCE if command == "add-weights" else A
    flags = ["--weights-root", str(tmp_path)] if command == "add-weights" else []
    result = CliRunner().invoke(
        app,
        [
            "build",
            command,
            "--src-image",
            source,
            "--dst-image",
            FINAL,
            "--serve-config",
            "/etc/nomad/custom.yml",
            "--port",
            "12345",
            "--host",
            "127.0.0.1",
            "--transport",
            "stdio",
            "--no-expose",
            *flags,
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    image = inputs.images[FINAL].resolve(PLATFORM)
    runtime = json.loads(image.config_json)["config"]
    assert runtime["Cmd"] == ["serve"] and "ExposedPorts" not in runtime
    assert set(runtime["Env"]) == {
        "NOMAD_SERVE_CONFIG=/etc/nomad/custom.yml",
        "NOMAD_SERVE_TRANSPORT=stdio",
        "NOMAD_SERVE_HOST=127.0.0.1",
        "NOMAD_SERVE_PORT=12345",
    }
    assert image.layers[-1].annotation(compose.PATH) == "/etc/nomad/custom.yml"
    data = json.loads(inputs.read_layer_file(image.layers[-1], "/etc/nomad/custom.yml"))
    assert (
        data["fmod_models"][0]["name_or_path"] == "file:///var/cache/nomad/models/test"
    )
    assert not data["tool_manager"]["build_envs"]
    compose.merge(inputs, [FINAL, A], "docker://repo:default")
    assert inputs.images["docker://repo:default"].resolve(PLATFORM).layers[
        -1
    ].annotation(compose.PATH) == str(CONFIG_PATH)


def test_preserve_unrelated_runtime_fields():
    runtime = {
        "Env": ["OTHER=kept", "NOMAD_SERVE_PORT=80"],
        "User": "user",
        "ExposedPorts": {"80/tcp": {}, "90/udp": {}},
        "Healthcheck": {"Test": ["CMD", "true"]},
    }
    image = oci.Image(PLATFORM, json.dumps({"config": runtime, "custom": True}))
    changed = compose.Serving(port=8080).configure(image)
    conf = json.loads(changed.config_json)
    assert conf["custom"]
    assert conf["config"]["ExposedPorts"] == {"8080/tcp": {}, "90/udp": {}}
    assert "OTHER=kept" in conf["config"]["Env"]
    assert conf["config"]["User"] == "user"
    assert conf["config"]["Healthcheck"] == runtime["Healthcheck"]
    assert json.loads(image.config_json)["config"] == runtime


def test_file_weights_cannot_escape_root(inputs, tmp_path):
    image = inputs.images[SOURCE].resolve(PLATFORM)
    runtime = json.loads(image.config_json)["config"]
    runtime["Labels"][SOURCE_PREFIX + "test"] = tmp_path.parent.as_uri()
    inputs.images[SOURCE] = _index(image.with_runtime_config(json.dumps(runtime)))
    with pytest.raises(ValueError, match="outside --weights-root"):
        compose.add_weights(inputs, SOURCE, FINAL, weights_root=tmp_path)
    assert FINAL not in inputs.images


def test_missing_weight_source_is_rejected(inputs):
    image = inputs.images[SOURCE].resolve(PLATFORM)
    runtime = json.loads(image.config_json)["config"]
    del runtime["Labels"][SOURCE_PREFIX + "test"]
    inputs.images[SOURCE] = _index(image.with_runtime_config(json.dumps(runtime)))
    with pytest.raises(ValueError, match="source"):
        compose.add_weights(inputs, SOURCE, FINAL)
    assert FINAL not in inputs.images


def test_directory_symlinks_and_exclusions(tmp_path):
    directory = tmp_path / "snapshot"
    directory.mkdir()
    cache = tmp_path / "blobs"
    cache.mkdir()
    (cache / "data").write_bytes(b"model")
    (directory / "data").symlink_to("../blobs/data")
    (directory / ".git").mkdir()
    (directory / ".git" / "config").write_text("remote")
    client = oci.Client()
    with pytest.raises(RuntimeError, match="symlink"):
        oci.Layer.from_directory(directory, "/weights")
    layer = oci.Layer.from_directory(
        directory, "/weights", link_root=cache, exclude_names=[".git"]
    )
    assert client.read_layer_file(layer, "weights/data") == b"model"
    with pytest.raises(RuntimeError, match="missing"):
        client.read_layer_file(layer, "weights/.git/config")


def test_merge_config_first_schema_one_image(inputs):
    image = inputs.images[A].resolve(PLATFORM)
    base, env, weight, config = image.layers
    inputs.images[B] = _index(image.with_layers([base, config, env, weight]))
    compose.merge(inputs, [B, A], FINAL)
    result = inputs.images[FINAL].resolve(PLATFORM)
    assert [layer.digest for layer in result.layers[:-1]] == [
        base.digest,
        env.digest,
        weight.digest,
    ]
    assert result.layers[-1].annotation(compose.TYPE) == "config"


def _package_files(files):
    return oci.Layer.from_files(
        {
            f"{compose.PACKAGES.relative_to('/')}/{path}": data
            for path, data in files.items()
        }
    )


def test_split_and_automatic_add_weights_reuse_descriptors(
    inputs, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from nomad.build import cli
    from nomad.cli import app

    big, small, other = (c * 24 for c in "abc")
    # Use highly compressible data to check the cutoff uses unpacked file sizes.
    threshold = compose.SPLIT_THRESHOLD
    archives = _package_files(
        {
            f"{big}/data": bytes(threshold),
            f"{big}/more": b"1",
            f"{small}/exact": bytes(threshold),
            f"{other}/file": b"tiny",
        }
    )
    baked = inputs.images[SOURCE].resolve(PLATFORM)
    base, config, venv = baked.layers
    inputs.images[SOURCE] = _index(baked.with_layers([base, config, archives, venv]))
    monkeypatch.setattr(cli, "Images", lambda: inputs)
    tag = "docker://test:split"
    result = CliRunner().invoke(app, ["build", "split", SOURCE, tag])
    assert result.exit_code == 0, (result.output, result.exception)
    assert inputs.read == [archives.digest]
    prepared = inputs.images[tag].resolve(PLATFORM)
    assert prepared.layers[-1].digest == venv.digest
    large, grouped = prepared.layers[2:4]
    assert set(compose._members(large)) == {big}
    assert set(compose._members(grouped)) == {small, other}
    assert (
        inputs.local.read_layer_file(large, str(compose.PACKAGES / big / "more"))
        == b"1"
    )
    assert (
        inputs.local.read_layer_file(grouped, str(compose.PACKAGES / other / "file"))
        == b"tiny"
    )
    inputs.read.clear()
    compose.split(inputs, tag, "docker://test:again")
    assert not inputs.read
    compose.add_weights(inputs, tag, "docker://test:explicit", weights_root=tmp_path)
    assert inputs.read == [config.digest]
    inputs.read.clear()
    compose.add_weights(inputs, SOURCE, "docker://test:auto", weights_root=tmp_path)
    assert sorted(inputs.read) == sorted([config.digest, archives.digest])
    inputs.read.clear()
    compose.merge(inputs, ["docker://test:auto", "docker://test:explicit"], FINAL)
    assert inputs.read == [config.digest]
    final = inputs.images[FINAL].resolve(PLATFORM)
    assert [layer.annotation(compose.TYPE) for layer in final.layers] == [
        None,
        "package",
        "package",
        "env",
        "weights",
        "config",
    ]
    assert [layer.digest for layer in final.layers[1:4]] == [
        large.digest,
        grouped.digest,
        venv.digest,
    ]


def test_split_identical_package_blob_once_across_platforms(inputs):
    baked = inputs.images[SOURCE].resolve(PLATFORM)
    base, config, env = baked.layers
    shared = _package_files({"a" * 24 + "/lib": b"pure python"})
    runtime = json.dumps(json.loads(baked.config_json)["config"])
    for platform in (PLATFORM, oci.Platform("linux", "arm64")):
        root = oci.Image(platform).append_layers([base])
        inputs.images[BASE].insert(platform, root)
        image = root.append_layers([config, shared, env]).with_runtime_config(runtime)
        inputs.images[SOURCE].insert(platform, image)
    compose.split(inputs, SOURCE, FINAL)
    assert inputs.read == [shared.digest]
    result = inputs.images[FINAL]
    assert len(result.platforms) == 2
    assert len({result.resolve(p).layers[2].digest for p in result.platforms}) == 1


def test_merge_shared_packages_and_conflicting_directory_hashes(inputs, monkeypatch):
    monkeypatch.setattr(compose, "SPLIT_THRESHOLD", 4)
    shared, common, left, right = (letter * 24 for letter in "abcd")
    source = inputs.images[A].resolve(PLATFORM)
    base, *suffix = source.layers

    def with_packages(extra, content=b"data"):
        data = _package_files(
            {
                f"{shared}/big": b"12345",
                f"{common}/small": content,
                f"{extra}/file": b"x",
            }
        )
        layers = compose._split_packages(inputs, data)
        return _index(source.with_layers([base, *layers, *suffix]))

    inputs.images[A] = with_packages(left)
    inputs.images[B] = with_packages(right)
    inputs.read.clear()
    compose.merge(inputs, [A, B], FINAL)
    assert inputs.read == [suffix[-1].digest]
    final = inputs.images[FINAL].resolve(PLATFORM)
    packages = [
        layer for layer in final.layers if layer.annotation(compose.TYPE) == "package"
    ]
    assert len(packages) == 3
    assert sum(shared in compose._members(layer) for layer in packages) == 1
    assert len({layer.digest for layer in packages}) == 3
    inputs.images[B] = with_packages(right, content=b"oops")
    with pytest.raises(ValueError, match="Conflicting package contents"):
        compose.merge(inputs, [A, B], "docker://test:conflicting")


def test_package_metadata_rejected_before_publication(inputs):
    source = inputs.images[A].resolve(PLATFORM)
    base, env, weights, cfg = source.layers
    (pkg,) = compose._split_packages(inputs, _package_files({"a" * 24 + "/demo": b"x"}))
    for layer in (
        pkg.with_annotation(compose.MEMBERS, "{}"),
        pkg.with_annotation(compose.MEMBERS, '{"../bad":"hash"}'),
        pkg.with_annotation(compose.LAYOUT, "/elsewhere"),
        pkg.with_annotation(compose.ENV, "host"),
    ):
        inputs.images[B] = _index(source.with_layers([base, layer, env, weights, cfg]))
        with pytest.raises(ValueError):
            compose.merge(inputs, [A, B], FINAL)
    inputs.images[B] = _index(source.with_layers([base, env, pkg, weights, cfg]))
    with pytest.raises(ValueError):
        compose.merge(inputs, [B], FINAL)
    assert FINAL not in inputs.images


def test_registry_package_reuse(registry, tmp_path, monkeypatch):
    """Two runners per platform, including an explicit split on one runner."""
    from nomad.build.images import Images

    monkeypatch.setattr(compose, "SPLIT_THRESHOLD", 16)
    images = Images()
    repository = f"http://{registry.host}/packages"
    platforms = [PLATFORM, oci.Platform("linux", "arm64")]
    base = oci.ImageIndex()
    for platform in platforms:
        base.insert(
            platform, oci.Image(platform).append_layers([_layer(platform.architecture)])
        )
    pinned = repository + "@" + images.push(repository + ":base", base)
    sources = []
    for name in ("alpha", "beta"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "data").write_text(name)
        config = ServerConfig.model_validate(
            {
                "fmod_models": [
                    {
                        "name_or_path": directory.as_uri(),
                        "tool_name": name,
                        "model_class": "example.Model",
                        "env": [name],
                    }
                ]
            }
        )
        (group,) = plan(config).values()
        baked = oci.ImageIndex()
        for platform in platforms:
            cfg = _layer(str(CONFIG_PATH.relative_to("/")), canonical(group.config))
            content = _package_files(
                {
                    "s" * 24 + "/lib": platform.architecture.encode() * 5,
                    name[0] * 24 + "/small": name.encode(),
                }
            )
            venv = _layer("venv/" + name, platform.architecture.encode())
            image = base.resolve(platform).append_layers([cfg, content, venv])
            baked.insert(
                platform,
                image.with_runtime_config(json.dumps({"Labels": group.labels(pinned)})),
            )
        src = repository + "@" + images.push(repository + ":raw-" + name, baked)
        if name == "alpha":
            src = repository + "@" + compose.split(images, src, repository + ":split")
        digest = compose.add_weights(
            images, src, repository + ":" + name, weights_root=tmp_path
        )
        sources.append(repository + "@" + digest)

    start = len(registry.requests())
    digest = compose.merge(images, sources, repository + ":merged")
    result = images.pull(repository + "@" + digest)
    assert set(result.platforms) == set(platforms)
    requests = registry.requests()[start:]
    for platform in platforms:
        layers = result.resolve(platform).layers_after(base.resolve(platform))
        assert [layer.annotation(compose.TYPE) for layer in layers] == [
            "package",
            "package",
            "package",
            "env",
            "env",
            "weights",
            "weights",
            "config",
        ]
        for layer in layers[:-1]:
            assert any(r.startswith("HEAD ") and layer.digest in r for r in requests)
            assert not any(
                r.startswith(("GET ", "PUT ")) and layer.digest in r for r in requests
            )
        (shared,) = (
            layer for layer in layers[:3] if "s" * 24 in compose._members(layer)
        )
        assert (
            images.read_layer_file(shared, str(compose.PACKAGES / ("s" * 24) / "lib"))
            == platform.architecture.encode() * 5
        )
