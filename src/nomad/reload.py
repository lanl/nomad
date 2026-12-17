"""Hot-reload ``nomad serve`` tools when the server config file changes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP
from fastmcp.tools import Tool as FastMCPTool

from .common.config_errors import ConfigError
from .config import ServerConfig, ServerConfigDiff, TorchModuleConfig
from .model_cards import ModelCardLocator
from .tool_search import (
    ToolSearchCatalog,
    register_search_tool,
    unregister_search_tool,
)

if TYPE_CHECKING:
    from .fm_base_tool import TorchModuleTool
    from .torch_tool_manager import TorchModelToolManager

LOGGER = logging.getLogger(__name__)


class ConfigReloader:
    """Apply changes from a server config file to a running server.

    Ordering guarantees:

    * Tools are removed from the FastMCP server *before* the tool manager tears
      them down, so the server never advertises a tool that is shutting down.
    * New and changed models are fully loaded *before* anything is swapped, so
      a failed or slow load leaves the previous version serving.
    * The tool manager is reconfigured in place rather than recreated, so
      other tools keep serving while its settings change.

    Entries that fail to load are not recorded as live, so they are retried on
    the next config change.
    """

    def __init__(
        self,
        config_path: str | Path,
        *,
        server: FastMCP,
        manager: TorchModelToolManager,
        card_locator: ModelCardLocator,
        config: ServerConfig,
        model_tool_names: Mapping[str, str],
        search_catalog: ToolSearchCatalog | None = None,
    ) -> None:
        """
        Args:
            config_path: Server config file to reload from.
            server: Running FastMCP server.
            manager: Tool manager serving the model tools.
            card_locator: Model card registry for the model tools.
            config: Config that is currently live on ``server``.
            model_tool_names: Registered tool name for each live model entry,
                keyed by :attr:`TorchModuleConfig.key`.
            search_catalog: Catalog backing ``search_tools`` if it is exposed.
        """
        self.config_path = Path(config_path).resolve()
        self.server = server
        self.manager = manager
        self.card_locator = card_locator
        self.search_catalog = search_catalog
        self._model_tool_names = dict(model_tool_names)
        # Only entries that are actually being served count as live.
        self._config = config.model_copy(
            update={
                "fmod_models": [
                    fmod for fmod in config.fmod_models if fmod.key in model_tool_names
                ]
            }
        )
        self._lock = asyncio.Lock()

    @property
    def config(self) -> ServerConfig:
        """Config describing what is currently being served."""
        return self._config

    @property
    def model_tool_names(self) -> dict[str, str]:
        """Registered tool name for each live model entry."""
        return dict(self._model_tool_names)

    # ------------------------------------------------------------------
    # Watching
    # ------------------------------------------------------------------
    async def watch(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        **awatch_kwargs: Any,
    ) -> None:
        """Reload whenever the config file changes, until cancelled.

        The parent directory is watched so that editors which save by writing a
        temporary file and renaming it over the config are handled. Set
        ``WATCHFILES_FORCE_POLLING=1`` on filesystems without native change
        notifications (e.g. some network filesystems); note that polling only
        resolves modification times to the second, so successive saves within
        one second may be coalesced.
        """
        from watchfiles import awatch

        name = self.config_path.name

        def _is_config(_change: Any, path: str) -> bool:
            return Path(path).name == name

        LOGGER.info("Watching %s for changes", self.config_path)
        async for _changes in awatch(
            self.config_path.parent,
            watch_filter=_is_config,
            recursive=False,
            stop_event=stop_event,
            **awatch_kwargs,
        ):
            await self.reload()

    @contextlib.asynccontextmanager
    async def watching(self, **watch_kwargs: Any) -> AsyncIterator[ConfigReloader]:
        """Run :meth:`watch` in the background for the duration of the context."""
        task = asyncio.create_task(self.watch(**watch_kwargs))
        try:
            yield self
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ------------------------------------------------------------------
    # Reloading
    # ------------------------------------------------------------------
    async def reload(self) -> ServerConfigDiff | None:
        """Re-read the config file and apply it. Returns ``None`` on failure."""
        try:
            new_config = await asyncio.to_thread(
                ServerConfig.from_file, self.config_path
            )
        except ConfigError as exc:
            LOGGER.error("Not reloading, invalid config: %s", exc)
            return None
        except Exception:
            LOGGER.exception("Not reloading, failed to read %s", self.config_path)
            return None

        try:
            return await self.apply(new_config)
        except Exception:
            LOGGER.exception("Config reload failed")
            return None

    async def apply(self, new_config: ServerConfig) -> ServerConfigDiff:
        """Bring the running server in line with ``new_config``."""
        async with self._lock:
            return await self._apply_locked(new_config)

    async def _apply_locked(self, new_config: ServerConfig) -> ServerConfigDiff:
        current = self._config
        diff = current.diff(new_config)
        if not diff:
            LOGGER.debug("Config reloaded with no changes")
            return diff

        LOGGER.info("Config changed, applying update")
        tool_manager_config = current.tool_manager
        telemetry_config = current.telemetry

        if diff.telemetry_changed:
            LOGGER.warning("Telemetry config changes require a restart to apply")
        else:
            telemetry_config = new_config.telemetry

        if diff.tool_manager_changed:
            if new_config.tool_manager.enabled != current.tool_manager.enabled:
                LOGGER.warning(
                    "Enabling or disabling the tool manager requires a restart"
                )
            else:
                await self.manager.reconfigure(new_config.tool_manager)
                tool_manager_config = new_config.tool_manager
                LOGGER.info("Reconfigured tool manager")

        live_models = current.models_by_key()
        new_models = new_config.models_by_key()

        for key in sorted(diff.removed_models):
            await self._remove_model(key)
            live_models.pop(key, None)

        for key in sorted(diff.changed_models | diff.added_models):
            fmod = new_models[key]
            loaded = await self._load_model(new_config, fmod)
            if loaded is None:
                continue
            if key in diff.changed_models:
                await self._remove_model(key)
                live_models.pop(key, None)
            if self._add_model(key, *loaded):
                live_models[key] = fmod

        live_tools = self._apply_regular_tools(current, new_config, diff)
        self._apply_search_tool(new_config, diff)

        self._config = new_config.model_copy(
            update={
                "fmod_models": list(live_models.values()),
                "tools": list(live_tools.values()),
                "tool_manager": tool_manager_config,
                "telemetry": telemetry_config,
            }
        )
        LOGGER.info("Config reload complete")
        return diff

    # ------------------------------------------------------------------
    # Model tools
    # ------------------------------------------------------------------
    async def _load_model(
        self,
        config: ServerConfig,
        fmod: TorchModuleConfig,
    ) -> tuple[TorchModuleTool, str | Path] | None:
        def _load() -> tuple[TorchModuleTool, str | Path]:
            tool = config.build_tool(fmod)
            source = fmod.resolve_source(base_dir=config.context_dir)
            return tool, source

        LOGGER.info("Loading torch model '%s'", fmod.key)
        try:
            return await asyncio.to_thread(_load)
        except Exception:
            LOGGER.exception("Failed to load torch model: `%s`", fmod.key)
            return None

    def _add_model(
        self,
        key: str,
        tool: TorchModuleTool,
        source: str | Path,
    ) -> bool:
        name = tool.name
        assert name is not None
        try:
            self.manager.register_tool(name, tool, source=source)
        except Exception:
            LOGGER.exception("Failed to register torch model: `%s`", key)
            return False
        # Only advertise once the manager can serve it.
        self.server.add_tool(self.manager.fastmcp_tool(name))
        self.card_locator.register(name, source)
        self._model_tool_names[key] = name
        LOGGER.info("Added tool '%s'", name)
        return True

    async def _remove_model(self, key: str) -> None:
        name = self._model_tool_names.pop(key, None)
        if name is None:
            return
        # Stop advertising first so no new calls arrive while tearing down.
        self._remove_server_tool(name)
        self.card_locator.unregister(name)
        try:
            await self.manager.unregister_tool(name)
        except KeyError:
            pass
        LOGGER.info("Removed tool '%s'", name)

    # ------------------------------------------------------------------
    # Regular tools and search
    # ------------------------------------------------------------------
    def _apply_regular_tools(
        self,
        current: ServerConfig,
        new_config: ServerConfig,
        diff: ServerConfigDiff,
    ) -> dict[str, Any]:
        live_tools = current.tools_by_name()
        new_tools = new_config.tools_by_name()

        for name in sorted(diff.removed_tools):
            self._remove_server_tool(name)
            live_tools.pop(name, None)
            LOGGER.info("Removed tool '%s'", name)

        for name in sorted(diff.changed_tools | diff.added_tools):
            tool_config = new_tools[name]
            try:
                fast_tool = FastMCPTool.from_function(tool_config.fn, name=name)
            except Exception:
                LOGGER.exception("Failed to load tool: `%s`", tool_config.tool)
                continue
            # No await between remove and add, so the swap is atomic for clients.
            self._remove_server_tool(name)
            self.server.add_tool(fast_tool)
            live_tools[name] = tool_config
            LOGGER.info("Added tool '%s'", name)

        return live_tools

    def _apply_search_tool(
        self, new_config: ServerConfig, diff: ServerConfigDiff
    ) -> None:
        search_config = new_config.search_tool
        if diff.search_tool_changed:
            if search_config.expose and self.search_catalog is None:
                self.search_catalog = register_search_tool(
                    self.server, search_config=search_config
                )
                LOGGER.info("Exposed search tool")
            elif not search_config.expose and self.search_catalog is not None:
                with contextlib.suppress(KeyError):
                    unregister_search_tool(self.server)
                self.search_catalog = None
                LOGGER.info("Removed search tool")
            elif self.search_catalog is not None:
                self.search_catalog.update_config(search_config)

        if diff.tools_changed and self.search_catalog is not None:
            self.search_catalog.invalidate()

    def _remove_server_tool(self, name: str) -> None:
        with contextlib.suppress(KeyError):
            self.server.local_provider.remove_tool(name)
