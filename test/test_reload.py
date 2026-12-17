from __future__ import annotations

import asyncio
import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from fastmcp import FastMCP

from nomad.config import ServerConfig, TorchModuleConfig
from nomad.model_cards import ModelCardLocator
from nomad.model_rpc import RemoteModel
from nomad.reload import ConfigReloader
from nomad.tool_search import register_search_tool
from nomad.torch_tool_manager import TorchModelToolManager

_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
}


@dataclass(frozen=True)
class FakeEnvironment:
    checksum: str = "test-env"


class FakeProcess:
    """Stands in for a model subprocess; adds the increment encoded in the source."""

    created: list[FakeProcess] = []
    # Set to block ``run_batch`` until released, to hold a batch in flight.
    gate: threading.Event | None = None
    started: threading.Event | None = None

    def __init__(self, environment, *, timeout_seconds=None) -> None:
        self.environment = environment
        self.alive = True
        self.pid = len(self.created) + 1
        self.requests: list[str] = []
        self.loaded: str | None = None
        self.created.append(self)

    def load(self, remote: RemoteModel, device: str) -> dict[str, Any]:
        self.loaded = remote.name
        return {}

    def run_batch(self, remote, device, inputs, *, batch_size):
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(timeout=2)
        increment = int(remote.source.rsplit("+", 1)[-1])
        return [{"value": item["value"] + increment} for item in inputs]

    def request(self, method: str, params=None):
        self.requests.append(method)
        if method == "unload":
            self.loaded = None
        return None

    def close(self) -> None:
        self.alive = False


@pytest.fixture(autouse=True)
def fake_model_process(monkeypatch):
    FakeProcess.created = []
    FakeProcess.gate = None
    FakeProcess.started = None
    monkeypatch.setattr("nomad.torch_tool_manager.ModelProcess", FakeProcess)
    return FakeProcess


def _model(name: str, increment: int, **extra: Any) -> dict[str, Any]:
    return {
        "model_class": "unused.Model",
        "name_or_path": f"dummy://{name}+{increment}",
        "tool_name": name,
        **extra,
    }


@pytest.fixture()
def tool_module(monkeypatch):
    module = types.ModuleType("nomad_reload_test_tools")

    def ping() -> str:
        return "pong"

    def echo(text: str) -> str:
        return text

    def shout(text: str) -> str:
        return text.upper()

    module.ping = ping
    module.echo = echo
    module.shout = shout
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


class LoadLog(list[str]):
    """Model keys loaded so far, plus sources that should fail to load."""

    def __init__(self) -> None:
        super().__init__()
        self.failing: set[str] = set()


@pytest.fixture()
def load_log(monkeypatch) -> LoadLog:
    """Build fake remote models instead of inspecting real environments."""
    loads = LoadLog()
    failing = loads.failing

    def build_remote(self: ServerConfig, fmod: TorchModuleConfig) -> RemoteModel:
        loads.append(fmod.key)
        if fmod.name_or_path in failing:
            raise RuntimeError(f"cannot load {fmod.name_or_path}")
        return RemoteModel(
            environment=FakeEnvironment(),  # type: ignore[arg-type]
            model_class=fmod.model_class,
            source=fmod.name_or_path,
            name=fmod.tool_name or fmod.name_or_path,
            description=f"{fmod.key} tool",
            batch_size=1,
            args_schema=_SCHEMA,
            output_schema=_SCHEMA,
        )

    monkeypatch.setattr(ServerConfig, "build_remote", build_remote)
    return loads


class Harness:
    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = path
        self.write(data)
        config = ServerConfig.from_file(path)
        self.server = FastMCP("test")
        self.manager = TorchModelToolManager(
            config.tool_manager,
            device_provider=lambda: [torch.device("cpu")],
        )
        self.locator = ModelCardLocator()
        names: dict[str, str] = {}
        for fmod in config.fmod_models:
            remote = config.build_remote(fmod)
            self.manager.register_remote_tool(remote)
            self.locator.register(remote.name, Path(remote.source))
            names[fmod.key] = remote.name
        self.manager.add_to_fastmcp(self.server)
        for tool_config in config.tools:
            tool_config.add_to_fastmcp(self.server)
        catalog = None
        if config.search_tool.expose:
            catalog = register_search_tool(
                self.server, search_config=config.search_tool
            )
        self.reloader = ConfigReloader(
            path,
            server=self.server,
            manager=self.manager,
            card_locator=self.locator,
            config=config,
            model_tool_names=names,
            search_catalog=catalog,
        )

    def write(self, data: dict[str, Any]) -> None:
        self.path.write_text(yaml.safe_dump(data), encoding="utf-8")

    async def update(self, data: dict[str, Any]):
        self.write(data)
        return await self.reloader.reload()

    async def tool_names(self) -> set[str]:
        return {tool.name for tool in await self.server.list_tools()}

    async def call(self, name: str, **args: Any) -> Any:
        result = await self.server.call_tool(name, args)
        return result.structured_content

    async def search(self) -> set[str]:
        tool = await self.server.get_tool("search_tools")
        return {item["name"] for item in await tool.fn(query=None, limit=None)}


@pytest.fixture()
async def make_harness(tmp_path, load_log):
    harnesses: list[Harness] = []

    def _make(data: dict[str, Any]) -> Harness:
        harness = Harness(tmp_path / "nomad.yml", data)
        harnesses.append(harness)
        return harness

    yield _make
    for harness in harnesses:
        await harness.manager.aclose()


async def test_adds_and_removes_model_tools(make_harness, load_log):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    assert await h.call("one", value=1) == {"value": 2}

    diff = await h.update({"fmod_models": [_model("one", 1), _model("two", 2)]})

    assert diff.added_models == {"two"}
    assert load_log == ["one", "two"]  # "one" was not reloaded
    assert await h.tool_names() == {"one", "two"}
    assert await h.call("two", value=1) == {"value": 3}
    assert set(h.locator.registered_tools()) == {"one", "two"}

    diff = await h.update({"fmod_models": [_model("two", 2)]})

    assert diff.removed_models == {"one"}
    assert await h.tool_names() == {"two"}
    assert h.manager.tool_names == ["two"]
    assert set(h.locator.registered_tools()) == {"two"}
    assert h.reloader.model_tool_names == {"two": "two"}


async def test_removal_unadvertises_before_manager_teardown(make_harness, monkeypatch):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    advertised_during_teardown: list[set[str]] = []
    real_unregister = h.manager.unregister_tool

    async def spy(name: str) -> None:
        advertised_during_teardown.append(await h.tool_names())
        await real_unregister(name)

    monkeypatch.setattr(h.manager, "unregister_tool", spy)

    await h.update({"fmod_models": []})

    assert advertised_during_teardown == [set()]
    assert h.manager.tool_names == []


async def test_inflight_call_completes_while_tool_is_removed(
    make_harness, fake_model_process
):
    h = make_harness({"fmod_models": [_model("slow", 1)]})
    fake_model_process.started = threading.Event()
    fake_model_process.gate = threading.Event()

    call = asyncio.create_task(h.call("slow", value=1))
    assert await asyncio.to_thread(fake_model_process.started.wait, 1)

    reload_task = asyncio.create_task(h.update({"fmod_models": []}))
    await asyncio.sleep(0.05)
    # No longer advertised, but removal waits for the running batch.
    assert await h.tool_names() == set()
    assert not reload_task.done()

    fake_model_process.gate.set()
    assert await asyncio.wait_for(call, 2) == {"value": 2}
    await asyncio.wait_for(reload_task, 2)
    assert h.manager.tool_names == []
    # The worker was told to drop the model.
    assert fake_model_process.created[0].loaded is None


async def test_changed_model_is_swapped(make_harness, load_log):
    h = make_harness({"fmod_models": [_model("m", 1)]})
    assert await h.call("m", value=0) == {"value": 1}

    diff = await h.update({"fmod_models": [_model("m", 5)]})

    assert diff.changed_models == {"m"}
    assert await h.call("m", value=0) == {"value": 5}
    assert h.manager.tool_names == ["m"]


async def test_failed_load_keeps_previous_version_and_retries(make_harness, load_log):
    h = make_harness({"fmod_models": [_model("m", 1)]})
    load_log.failing.add("dummy://m+5")

    await h.update({"fmod_models": [_model("m", 5), _model("new", 2)]})

    assert await h.call("m", value=0) == {"value": 1}
    assert await h.tool_names() == {"m", "new"}

    # The failed entry is not considered live, so the next change retries it.
    load_log.failing.clear()
    load_log.clear()
    diff = await h.update(
        {"fmod_models": [_model("m", 5), _model("new", 2)], "tools": []}
    )

    assert diff.changed_models == {"m"}
    assert load_log == ["m"]
    assert await h.call("m", value=0) == {"value": 5}


async def test_failed_add_is_retried(make_harness, load_log):
    h = make_harness({"fmod_models": []})
    load_log.failing.add("dummy://m+1")

    await h.update({"fmod_models": [_model("m", 1)]})
    assert await h.tool_names() == set()

    load_log.failing.clear()
    diff = await h.update({"fmod_models": [_model("m", 1)]})

    assert diff.added_models == {"m"}
    assert await h.call("m", value=1) == {"value": 2}


async def test_regular_tools_are_hot_swapped(make_harness, tool_module):
    mod = tool_module.__name__
    h = make_harness({"tools": [f"{mod}.ping", {"tool": f"{mod}.echo", "name": "say"}]})
    assert await h.call("say", text="hi") == {"result": "hi"}

    diff = await h.update({"tools": [{"tool": f"{mod}.shout", "name": "say"}]})

    assert diff.removed_tools == {"ping"}
    assert diff.changed_tools == {"say"}
    assert await h.tool_names() == {"say"}
    assert await h.call("say", text="hi") == {"result": "HI"}


async def test_search_catalog_tracks_tool_changes(make_harness):
    h = make_harness(
        {"fmod_models": [_model("one", 1)], "search_tool": {"expose": True}}
    )
    assert await h.search() == {"one"}

    await h.update(
        {
            "fmod_models": [_model("one", 1), _model("two", 2)],
            "search_tool": {"expose": True},
        }
    )
    assert await h.search() == {"one", "two"}

    await h.update({"fmod_models": [_model("two", 2)], "search_tool": {"expose": True}})
    assert await h.search() == {"two"}


async def test_search_tool_config_changes(make_harness):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    assert "search_tools" not in await h.tool_names()

    await h.update({"fmod_models": [_model("one", 1)], "search_tool": {"expose": True}})
    assert "search_tools" in await h.tool_names()
    assert await h.search() == {"one"}
    catalog = h.reloader.search_catalog
    assert catalog is not None

    await h.update(
        {
            "fmod_models": [_model("one", 1)],
            "search_tool": {"expose": True, "candidate_limit": 7},
        }
    )
    assert h.reloader.search_catalog is catalog
    assert catalog.config.candidate_limit == 7
    assert (await catalog.engine())._config.candidate_limit == 7

    await h.update({"fmod_models": [_model("one", 1)]})
    assert "search_tools" not in await h.tool_names()
    assert h.reloader.search_catalog is None


async def test_tool_manager_is_reconfigured_in_place(make_harness, monkeypatch):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    manager = h.manager
    await h.call("one", value=1)

    await h.update(
        {
            "fmod_models": [_model("one", 1)],
            "tool_manager": {"max_pending_per_tool": 3},
        }
    )

    assert h.reloader.manager is manager
    assert manager._max_pending_per_tool == 3
    assert manager.tool_names == ["one"]
    assert await h.call("one", value=1) == {"value": 2}


async def test_invalid_config_keeps_state(make_harness, caplog):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    h.path.write_text("fmod_models: [{model_class: 3}]", encoding="utf-8")

    assert await h.reloader.reload() is None

    assert "invalid config" in caplog.text
    assert await h.tool_names() == {"one"}


async def test_unchanged_config_is_noop(make_harness, load_log):
    h = make_harness({"fmod_models": [_model("one", 1)]})

    diff = await h.update({"fmod_models": [_model("one", 1)]})

    assert diff is not None and not diff
    assert load_log == ["one"]


async def test_watch_reloads_on_file_change(make_harness):
    h = make_harness({"fmod_models": [_model("one", 1)]})
    reloaded = asyncio.Event()
    real_reload = h.reloader.reload

    async def reload_and_signal():
        result = await real_reload()
        reloaded.set()
        return result

    h.reloader.reload = reload_and_signal  # type: ignore[method-assign]

    # Native notifications: the polling fallback only sees whole-second mtimes.
    async with h.reloader.watching(force_polling=False, debounce=50, step=10):
        await asyncio.sleep(0.2)
        # Write a sibling file first; it must not trigger a reload.
        (h.path.parent / "other.yml").write_text("x: 1", encoding="utf-8")
        await asyncio.sleep(0.3)
        assert not reloaded.is_set()

        h.write({"fmod_models": [_model("one", 1), _model("two", 2)]})
        await asyncio.wait_for(reloaded.wait(), 5)

    assert await h.tool_names() == {"one", "two"}
