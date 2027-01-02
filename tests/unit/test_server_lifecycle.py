"""Lifecycle regression tests for shared Loogle, prewarm teardown, and logging."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from lean_lsp_mcp import client_utils, server


def _make_project(root: Path, toolchain: str = "leanprover/lean4:v4.30.0\n") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "lean-toolchain").write_text(toolchain, encoding="utf-8")
    (root / "lakefile.toml").write_text('name = "proj"\n', encoding="utf-8")
    return root.resolve()


def _reset_loogle_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_shared_loogle_manager", None)
    monkeypatch.setattr(server, "_shared_loogle_available", False)
    monkeypatch.setattr(server, "_shared_loogle_init_done", False)
    monkeypatch.setattr(server, "_shared_loogle_lock", asyncio.Lock())


@pytest.mark.asyncio
async def test_stdio_lifespan_teardown_resets_shared_loogle_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After stdio teardown stops Loogle, a new session must restart rather than get a dead manager."""
    _reset_loogle_state(monkeypatch)
    project = _make_project(tmp_path / "proj")
    monkeypatch.setenv("LEAN_PROJECT_PATH", str(project))
    monkeypatch.setenv("LEAN_LSP_MCP_ACTIVE_TRANSPORT", "stdio")
    monkeypatch.setenv("LEAN_LOOGLE_LOCAL", "true")
    monkeypatch.setenv("LEAN_REPL", "false")
    monkeypatch.delenv("LEAN_MCP_PREWARM_FILES", raising=False)

    created: list[MagicMock] = []

    def make_manager(**kwargs):
        mgr = MagicMock()
        mgr.project_path = kwargs.get("project_path")
        mgr._running = False

        async def _start() -> bool:
            mgr._running = True
            return True

        async def _stop() -> None:
            mgr._running = False

        type(mgr).is_running = property(lambda self: self._running)
        mgr.start = AsyncMock(side_effect=_start)
        mgr.stop = AsyncMock(side_effect=_stop)
        created.append(mgr)
        return mgr

    monkeypatch.setattr(server, "LoogleManager", make_manager)

    async with server.app_lifespan(object()) as ctx1:
        assert ctx1.loogle_local_available is True
        assert ctx1.loogle_manager is not None
        assert ctx1.loogle_manager.is_running is True

    # Teardown stopped the process; flags must not claim it is still ready.
    assert ctx1.loogle_manager.stop.await_count == 1
    assert server._shared_loogle_init_done is False
    assert server._shared_loogle_available is False

    async with server.app_lifespan(object()) as ctx2:
        assert ctx2.loogle_local_available is True
        assert ctx2.loogle_manager is not None
        assert ctx2.loogle_manager is not ctx1.loogle_manager
        assert ctx2.loogle_manager.is_running is True
        assert ctx2.loogle_manager.start.await_count == 1


@pytest.mark.asyncio
async def test_ensure_shared_loogle_restarts_when_project_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Switching projects must stop the previous Loogle instance and start for the new project."""
    _reset_loogle_state(monkeypatch)
    proj_a = _make_project(tmp_path / "proj_a")
    proj_b = _make_project(tmp_path / "proj_b")
    monkeypatch.setenv("LEAN_LOOGLE_LOCAL", "true")

    events: list[tuple[str, Path | None]] = []

    class _FakeManager:
        def __init__(self, project_path: Path | None = None) -> None:
            self.project_path = project_path
            self.is_running = False

        def set_project_path(self, project_path: Path | None) -> bool:
            changed = project_path != self.project_path
            self.project_path = project_path
            return changed

        async def start(self) -> bool:
            self.is_running = True
            events.append(("start", self.project_path))
            return True

        async def stop(self) -> None:
            self.is_running = False
            events.append(("stop", self.project_path))

    monkeypatch.setattr(server, "LoogleManager", _FakeManager)

    mgr_a, avail_a = await server._ensure_shared_loogle(proj_a)
    assert avail_a is True
    assert mgr_a is not None and mgr_a.project_path == proj_a

    mgr_b, avail_b = await server._ensure_shared_loogle(proj_b)
    assert avail_b is True
    assert mgr_b is not None and mgr_b.project_path == proj_b
    assert events == [("start", proj_a), ("stop", proj_a), ("start", proj_b)]


@pytest.mark.asyncio
async def test_ensure_shared_loogle_restarts_when_process_died(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If the shared Loogle child exited unexpectedly, _ensure_shared_loogle must restart it."""
    _reset_loogle_state(monkeypatch)
    proj = _make_project(tmp_path / "proj")
    monkeypatch.setenv("LEAN_LOOGLE_LOCAL", "true")

    starts = 0

    class _FakeManager:
        def __init__(self, project_path: Path | None = None) -> None:
            self.project_path = project_path
            self.is_running = False

        async def start(self) -> bool:
            nonlocal starts
            starts += 1
            self.is_running = True
            return True

        async def stop(self) -> None:
            self.is_running = False

    monkeypatch.setattr(server, "LoogleManager", _FakeManager)

    mgr, avail = await server._ensure_shared_loogle(proj)
    assert avail is True and mgr is not None
    # Simulate subprocess crash.
    mgr.is_running = False

    mgr2, avail2 = await server._ensure_shared_loogle(proj)
    assert avail2 is True
    assert mgr2 is mgr
    assert mgr2.is_running is True
    assert starts == 2


@pytest.mark.asyncio
async def test_app_lifespan_tracks_and_cancels_prewarm_task_on_teardown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Prewarm task must be retained and cancelled cleanly when stdio lifespan exits."""
    project = _make_project(tmp_path / "proj")
    monkeypatch.setenv("LEAN_PROJECT_PATH", str(project))
    monkeypatch.setenv("LEAN_LSP_MCP_ACTIVE_TRANSPORT", "stdio")
    monkeypatch.setenv("LEAN_LOOGLE_LOCAL", "false")
    monkeypatch.setenv("LEAN_REPL", "false")
    monkeypatch.setenv("LEAN_MCP_PREWARM_FILES", "A.lean,B.lean")
    monkeypatch.setattr(server, "_prewarm_started", False)
    monkeypatch.setattr(server, "_prewarm_task", None, raising=False)

    started = asyncio.Event()
    barrier_entered = asyncio.Event()
    cancelled = False

    class _FakeClient:
        async def open(self, rel_path: str, wait: bool = False) -> None:
            started.set()

        async def barrier(self, rel_path: str) -> None:
            barrier_entered.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                nonlocal cancelled
                cancelled = True
                raise

    fake_client = _FakeClient()
    monkeypatch.setattr(
        client_utils,
        "_get_or_create_shared_client",
        AsyncMock(return_value=fake_client),
    )

    async with server.app_lifespan(object()):
        await asyncio.wait_for(barrier_entered.wait(), timeout=2)
        task = getattr(server, "_prewarm_task", None)
        assert task is not None
        assert not task.done()

    assert cancelled is True
    assert getattr(server, "_prewarm_task", None) is None
    assert server._prewarm_started is False


def test_json_logging_config_preserves_existing_loggers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loading a JSON logging config without disable_existing_loggers keeps existing loggers active."""
    preserved = logging.getLogger("lean_lsp_mcp._test_preserved_logger")
    preserved.disabled = False

    cfg_path = tmp_path / "logging.json"
    cfg_path.write_text(
        json.dumps(
            {
                "version": 1,
                "handlers": {
                    "null": {"class": "logging.NullHandler"},
                },
                "root": {"level": "WARNING", "handlers": ["null"]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LEAN_LOG_FILE_CONFIG", str(cfg_path))
    try:
        importlib.reload(server)
        assert preserved.disabled is False
    finally:
        monkeypatch.delenv("LEAN_LOG_FILE_CONFIG", raising=False)
        preserved.disabled = False
        importlib.reload(server)
