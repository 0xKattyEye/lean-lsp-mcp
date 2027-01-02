"""Regression tests for lean_goal and lean_term_goal bounds, timeouts, and RPC errors."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from leanclient.aio import GoalResult, LeanClientError, LeanRequestTimeout
import pytest

from lean_lsp_mcp import client_utils
from lean_lsp_mcp import server
from lean_lsp_mcp.tools.goals import goal, term_goal
from lean_lsp_mcp.utils import LeanToolError


def _make_ctx(tmp_path) -> SimpleNamespace:
    app_ctx = server.AppContext(
        lean_project_path=tmp_path,
        client=None,
        rate_limit={},
        lean_search_available=True,
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app_ctx))


def _patch_client(
    monkeypatch: pytest.MonkeyPatch,
    fake_client,
    *,
    doc_text: str | None = "theorem t : True := by\n  trivial\n",
) -> None:
    monkeypatch.setattr(
        "lean_lsp_mcp.tools.goals.require_client_for_file",
        AsyncMock(return_value="Main.lean"),
    )
    monkeypatch.setattr("lean_lsp_mcp.tools.goals.get_client", lambda _ctx: fake_client)
    monkeypatch.setattr(
        "lean_lsp_mcp.tools.goals.open_synced",
        AsyncMock(return_value=SimpleNamespace(text=doc_text)),
    )
    monkeypatch.setattr(client_utils, "_active_client", fake_client, raising=False)


@pytest.mark.asyncio
async def test_goal_and_term_goal_reject_out_of_range_column(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Columns past len(line) + 1 must raise LeanToolError instead of silently clamping."""
    fake_client = SimpleNamespace(
        content=lambda _p: "theorem t : True := by\n  trivial\n",
        barrier=AsyncMock(),
        goal=AsyncMock(return_value=GoalResult(status="goals", goals=["⊢ True"])),
        term_goal=AsyncMock(return_value={"goal": "```lean\nTrue\n```"}),
    )
    _patch_client(monkeypatch, fake_client)
    ctx = _make_ctx(tmp_path)

    # Line 2 is "  trivial" (len=9); column 10 is valid (end of line), 11 is out of range.
    ok = await goal(ctx, "Main.lean", line=2, column=10)
    assert ok.status == "goals"

    with pytest.raises(LeanToolError, match="Column 11 out of range"):
        await goal(ctx, "Main.lean", line=2, column=11)

    ok_term = await term_goal(ctx, "Main.lean", line=2, column=10)
    assert ok_term.expected_type == "True"

    with pytest.raises(LeanToolError, match="Column 11 out of range"):
        await term_goal(ctx, "Main.lean", line=2, column=11)


@pytest.mark.asyncio
async def test_goal_enforces_timeout_s_across_goal_rpc_and_handles_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """timeout_s must bound client.goal() and return still_elaborating on timeout."""

    async def slow_goal(*_args, **_kwargs):
        await asyncio.sleep(5)
        return GoalResult(status="goals", goals=["⊢ True"])

    fake_client = SimpleNamespace(
        content=lambda _p: "theorem t : True := by\n  trivial\n",
        barrier=AsyncMock(),
        goal=AsyncMock(side_effect=slow_goal),
    )
    _patch_client(monkeypatch, fake_client)
    ctx = _make_ctx(tmp_path)

    res = await asyncio.wait_for(
        goal(ctx, "Main.lean", line=2, column=3, timeout_s=1.0), timeout=2.5
    )
    assert res.status == "still_elaborating"
    assert res.goals == []


@pytest.mark.asyncio
async def test_goal_and_term_goal_handle_none_content_and_client_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """None from client.content() falls back to document.text; LeanClientError becomes LeanToolError."""
    fake_client = SimpleNamespace(
        content=lambda _p: None,
        barrier=AsyncMock(),
        goal=AsyncMock(side_effect=LeanClientError("file worker died")),
        term_goal=AsyncMock(side_effect=LeanRequestTimeout("term goal timed out")),
    )
    _patch_client(
        monkeypatch, fake_client, doc_text="theorem t : True := by\n  trivial\n"
    )
    ctx = _make_ctx(tmp_path)

    with pytest.raises(LeanToolError, match="LSP error during lean_goal"):
        await goal(ctx, "Main.lean", line=2, column=3)

    with pytest.raises(LeanToolError, match="LSP error during lean_term_goal"):
        await term_goal(ctx, "Main.lean", line=2, column=3)


@pytest.mark.asyncio
async def test_goal_blank_line_reuses_single_rpc_and_term_goal_strips_crlf_fences(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Blank lines with column=None avoid duplicate RPCs; term_goal handles CRLF & non-dict replies."""
    fake_client = SimpleNamespace(
        content=lambda _p: "   \n",
        barrier=AsyncMock(),
        goal=AsyncMock(return_value=GoalResult(status="no_goal")),
        term_goal=AsyncMock(
            side_effect=[
                {"goal": "```lean\r\nNat → Nat\r\n```\n"},
                "unexpected-non-dict",
            ]
        ),
    )
    _patch_client(monkeypatch, fake_client, doc_text="   \n")
    ctx = _make_ctx(tmp_path)

    state = await goal(ctx, "Main.lean", line=1)
    assert state.goals_before == []
    assert state.goals_after == []
    # Blank line has column_start == column_end == 0 -> only 1 LSP query.
    assert fake_client.goal.await_count == 1

    tg1 = await term_goal(ctx, "Main.lean", line=1)
    assert tg1.expected_type == "Nat → Nat"

    tg2 = await term_goal(ctx, "Main.lean", line=1)
    assert tg2.expected_type is None
