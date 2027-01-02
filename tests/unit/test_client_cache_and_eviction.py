from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from lean_lsp_mcp import client_utils
from lean_lsp_mcp.client_utils import (
    attach_shared_client,
    close_shared_client,
    infer_project_path,
    set_build_in_progress,
    startup_client,
)
from lean_lsp_mcp.utils import LeanToolError


class _FakeTransport:
    def __init__(self) -> None:
        self.kill_calls = 0

    def _kill_group(self) -> None:
        self.kill_calls += 1


class _MockClient:
    def __init__(self, project_path: Path) -> None:
        self.project_path = str(project_path)
        self.closed = False
        self._alive = True
        self._transport = _FakeTransport()
        self.close_started = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()

    @property
    def alive(self) -> bool:
        return self._alive and not self.closed

    async def close(self) -> None:
        self.close_started.set()
        await self.allow_close.wait()
        self.closed = True


class _LifespanContext:
    def __init__(self, lean_project_path: Path | None) -> None:
        self.lean_project_path = lean_project_path
        self.client: _MockClient | None = None
        self.active_transport = "stdio"
        self.project_switching_allowed = True
        self.file_content_hashes: dict[str, int] = {}
        self.project_cache: dict[str, Path | str] = {}


class _Context:
    def __init__(self, lifespan_context: _LifespanContext) -> None:
        self.request_context = type(
            "_Req", (), {"lifespan_context": lifespan_context}
        )()


def _make_project(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.24.0\n")
    (root / "lakefile.toml").write_text('name = "test"\n')
    return root


@pytest.fixture(autouse=True)
def _reset_shared_clients() -> None:
    client_utils._project_runtimes.clear()
    yield
    client_utils._project_runtimes.clear()


def test_infer_project_path_not_shadowed_by_cached_outer_project(
    tmp_path: Path,
) -> None:
    """Caching the outer project must not claim or poison a nested worktree project."""
    outer = _make_project(tmp_path / "outer")
    outer_file = outer / "Main.lean"
    outer_file.write_text("theorem outer : True := by trivial\n")

    inner = _make_project(outer / ".worktrees" / "feature")
    inner_file = inner / "Sub" / "Feature.lean"
    inner_file.parent.mkdir(parents=True)
    inner_file.write_text("theorem inner : True := by trivial\n")

    ctx = _Context(_LifespanContext(outer))

    # Warm project_cache with the outer project root.
    assert infer_project_path(str(outer_file), ctx=ctx) == outer
    assert ctx.request_context.lifespan_context.project_cache[str(outer)] == outer

    # Looking up a file inside the nested worktree must resolve to inner, not outer,
    # and must not overwrite inner's cache entry with outer.
    assert infer_project_path(str(inner_file), ctx=ctx) == inner
    assert ctx.request_context.lifespan_context.project_cache[str(inner)] == inner
    assert ctx.request_context.lifespan_context.project_cache[str(outer)] == outer

    # Subsequent lookups for both outer and inner files remain accurate.
    assert infer_project_path(str(outer_file), ctx=ctx) == outer
    assert infer_project_path(str(inner_file), ctx=ctx) == inner


def test_infer_project_path_self_heals_poisoned_nested_cache_entry(
    tmp_path: Path,
) -> None:
    """A stale outer root cached under an inner project directory is rejected and repaired."""
    outer = _make_project(tmp_path / "outer")
    inner = _make_project(outer / ".worktrees" / "feature")
    inner_file = inner / "Sub" / "Feature.lean"
    inner_file.parent.mkdir(parents=True)
    inner_file.write_text("theorem inner : True := by trivial\n")

    ctx = _Context(_LifespanContext(None))
    ctx.request_context.lifespan_context.project_cache[str(inner)] = outer

    assert infer_project_path(str(inner_file), ctx=ctx) == inner
    assert ctx.request_context.lifespan_context.project_cache[str(inner)] == inner


def test_infer_project_path_preserves_cached_parent_for_vendored_packages(
    tmp_path: Path,
) -> None:
    """Real-directory dependencies under .lake/packages still belong to their parent project."""
    outer = _make_project(tmp_path / "outer")
    outer_file = outer / "Main.lean"
    outer_file.write_text("theorem outer : True := by trivial\n")

    dep = _make_project(outer / ".lake" / "packages" / "mathlib")
    dep_file = dep / "Mathlib" / "Foo.lean"
    dep_file.parent.mkdir(parents=True)
    dep_file.write_text("theorem dep : True := by trivial\n")

    ctx = _Context(_LifespanContext(None))
    assert infer_project_path(str(outer_file), ctx=ctx) == outer

    # Even with outer cached and no bound project, .lake/packages belongs to outer.
    assert infer_project_path(str(dep_file), ctx=ctx) == outer

    # A .lake/packages dependency inside a nested worktree belongs to that worktree.
    inner = _make_project(outer / ".worktrees" / "feature")
    inner_dep = _make_project(inner / ".lake" / "packages" / "dep")
    inner_dep_file = inner_dep / "Dep.lean"
    inner_dep_file.write_text("theorem d : True := by trivial\n")

    ctx_worktree = _Context(_LifespanContext(outer))
    assert infer_project_path(str(outer_file), ctx=ctx_worktree) == outer
    assert infer_project_path(str(inner_dep_file), ctx=ctx_worktree) == inner


@pytest.mark.asyncio
async def test_eviction_skips_projects_with_build_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eviction must skip runtimes with an active build and preserve their build guard."""
    monkeypatch.setattr(client_utils, "_MAX_SHARED_CLIENTS", 2)

    proj1 = _make_project(tmp_path / "proj1")
    proj2 = _make_project(tmp_path / "proj2")
    proj3 = _make_project(tmp_path / "proj3")

    created: list[_MockClient] = []

    async def _fake_start(project_path: Path) -> _MockClient:
        client = _MockClient(project_path)
        created.append(client)
        return client

    monkeypatch.setattr(client_utils, "_start_client", _fake_start)

    await startup_client(_Context(_LifespanContext(proj1)))
    await startup_client(_Context(_LifespanContext(proj2)))
    client1, client2 = created

    # Mark the oldest project as actively building.
    set_build_in_progress(proj1, True)
    try:
        await startup_client(_Context(_LifespanContext(proj3)))

        # proj2 (oldest idle) was evicted; proj1 (building) stayed intact.
        assert client2.closed
        assert not client1.closed
        assert client_utils._project_runtimes[proj1.resolve()].build_in_progress
        assert client_utils._project_runtimes[proj1.resolve()].client is client1

        # Starting proj1 still fails with build-in-progress error.
        with pytest.raises(LeanToolError, match="build is in progress"):
            await startup_client(_Context(_LifespanContext(proj1)))
    finally:
        set_build_in_progress(proj1, False)


@pytest.mark.asyncio
async def test_eviction_raises_tool_error_when_all_clients_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When every slot is actively building, raise LeanToolError cleanly."""
    monkeypatch.setattr(client_utils, "_MAX_SHARED_CLIENTS", 2)

    proj1 = _make_project(tmp_path / "proj1")
    proj2 = _make_project(tmp_path / "proj2")
    proj3 = _make_project(tmp_path / "proj3")

    created: list[_MockClient] = []

    async def _fake_start(project_path: Path) -> _MockClient:
        client = _MockClient(project_path)
        created.append(client)
        return client

    monkeypatch.setattr(client_utils, "_start_client", _fake_start)

    await startup_client(_Context(_LifespanContext(proj1)))
    await startup_client(_Context(_LifespanContext(proj2)))
    set_build_in_progress(proj1, True)
    set_build_in_progress(proj2, True)
    try:
        with pytest.raises(LeanToolError, match="builds in progress"):
            await startup_client(_Context(_LifespanContext(proj3)))

        assert not created[0].closed
        assert not created[1].closed
        assert client_utils._project_runtimes[proj1.resolve()].build_in_progress
        assert client_utils._project_runtimes[proj2.resolve()].build_in_progress
    finally:
        set_build_in_progress(proj1, False)
        set_build_in_progress(proj2, False)


@pytest.mark.asyncio
async def test_eviction_keeps_client_tracked_when_close_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If eviction close() is cancelled, keep the client tracked so shutdown can kill it."""
    monkeypatch.setattr(client_utils, "_MAX_SHARED_CLIENTS", 1)

    proj1 = _make_project(tmp_path / "proj1")
    proj2 = _make_project(tmp_path / "proj2")
    client1 = _MockClient(proj1)
    client1.allow_close.clear()
    attach_shared_client(proj1, client1)

    client2 = _MockClient(proj2)

    async def _fake_start(_project_path: Path) -> _MockClient:
        return client2

    monkeypatch.setattr(client_utils, "_start_client", _fake_start)

    task: asyncio.Task[Any] = asyncio.create_task(
        startup_client(_Context(_LifespanContext(proj2)))
    )
    await client1.close_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # client1 must remain tracked so process-exit cleanup still kills its process group.
    assert client_utils._project_runtimes[proj1.resolve()].client is client1
    close_shared_client()
    assert client1._transport.kill_calls == 1
