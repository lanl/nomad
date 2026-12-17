from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from fastmcp import FastMCP
from pydantic import BaseModel

from nomad.config import ServerConfig, TorchModuleConfig
from nomad.fm_base_tool import TorchModuleTool
from nomad.model_cards import ModelCardLocator
from nomad.reload import ConfigReloader
from nomad.tool_search import register_search_tool
from nomad.torch_tool_manager import TorchModelToolManager


class AddInput(BaseModel):
    value: int


class AddOutput(BaseModel):
    value: int


class AddModule(torch.nn.Module):
    def __init__(self, increment: int) -> None:
        super().__init__()
        self.increment = increment

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.increment


class AddTool(TorchModuleTool[AddInput, AddOutput, torch.Tensor, torch.Tensor]):
    args_schema: type[AddInput] = AddInput
    output_schema: type[AddOutput] = AddOutput
    description: str = "Add a constant."

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs: Any) -> AddTool:
        increment = int(str(name_or_path).rsplit("+", 1)[-1])
        return cls(fm=AddModule(increment), device=torch.device("cpu"))

    def preprocess(self, input: Sequence[AddInput]) -> torch.Tensor:
        return torch.tensor([[item.value] for item in input], dtype=torch.float32)

    def postprocess(self, model_output: torch.Tensor):
        for value in model_output.squeeze(-1):
            yield AddOutput(value=int(value.item()))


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
    """Route model loading through :class:`AddTool` and record loads."""
    loads = LoadLog()
    failing = loads.failing

    def build_tool(self: ServerConfig, fmod: TorchModuleConfig, **_: Any):
        loads.append(fmod.key)
        if fmod.name_or_path in failing:
            raise RuntimeError(f"cannot load {fmod.name_or_path}")
        tool = AddTool.from_pretrained(fmod.name_or_path)
        tool.name = fmod.tool_name
        return tool

    def resolve_source(self: TorchModuleConfig, *, base_dir=None):
        return self.name_or_path

    monkeypatch.setattr(ServerConfig, "build_tool", build_tool)
    monkeypatch.setattr(TorchModuleConfig, "resolve_source", resolve_source)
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
            tool = config.build_tool(fmod)
            self.manager.register_tool(tool.name, tool, source=fmod.name_or_path)
            self.locator.register(tool.name, fmod.name_or_path)
            names[fmod.key] = tool.name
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


async def test_inflight_call_completes_while_tool_is_removed(make_harness):
    h = make_harness({"fmod_models": [_model("slow", 1)]})
    tool = h.manager._tools["slow"].tool
    started = asyncio.Event()
    release = asyncio.Event()
    loop = asyncio.get_running_loop()
    real_forward = tool.fm.forward

    def blocking_forward(x):
        loop.call_soon_threadsafe(started.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=2)
        return real_forward(x)

    tool.fm.forward = blocking_forward
    call = asyncio.create_task(h.call("slow", value=1))
    await asyncio.wait_for(started.wait(), 1)

    reload_task = asyncio.create_task(h.update({"fmod_models": []}))
    await asyncio.sleep(0.05)
    assert await h.tool_names() == set()
    assert not reload_task.done()

    release.set()
    assert await asyncio.wait_for(call, 2) == {"value": 2}
    await asyncio.wait_for(reload_task, 2)
    assert h.manager.tool_names == []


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


async def test_tool_manager_enable_toggle_requires_restart(make_harness, caplog):
    h = make_harness({})

    await h.update({"tool_manager": {"enabled": False}})

    assert "requires a restart" in caplog.text
    # Not applied, so it is still reported on the next reload.
    assert h.reloader.config.tool_manager.enabled is True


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
