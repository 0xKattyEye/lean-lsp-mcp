"""Regression tests for lean_get_widgets and lean_get_widget_source validation & RPC errors."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from leanclient.aio import LeanClientError, LeanRequestTimeout
import pytest

from lean_lsp_mcp import client_utils, server
from lean_lsp_mcp.tools.widgets import get_widget_source, get_widgets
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
    doc_text: str | None = "import ProofWidgets\n#html h\n",
) -> None:
    monkeypatch.setattr(
        "lean_lsp_mcp.tools.widgets.require_client_for_file",
        AsyncMock(return_value="WidgetTest.lean"),
    )
    monkeypatch.setattr(
        "lean_lsp_mcp.tools.widgets.get_client", lambda _ctx: fake_client
    )
    monkeypatch.setattr(
        "lean_lsp_mcp.tools.widgets.open_synced",
        AsyncMock(return_value=SimpleNamespace(text=doc_text)),
    )
    monkeypatch.setattr(client_utils, "_active_client", fake_client, raising=False)


@pytest.mark.asyncio
async def test_get_widgets_validates_line_and_column_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Out-of-range line or column must raise LeanToolError instead of querying past EOF."""
    fake_client = SimpleNamespace(
        content=lambda _p: "import ProofWidgets\n#html h\n",
        get_widgets=AsyncMock(return_value=[{"id": "w1"}]),
    )
    _patch_client(monkeypatch, fake_client)
    ctx = _make_ctx(tmp_path)

    with pytest.raises(LeanToolError, match="Line 5 out of range"):
        await get_widgets(ctx, "WidgetTest.lean", line=5, column=1)

    # Line 2 is "#html h" (len=7); column 8 is valid, column 9 is out of range.
    ok = await get_widgets(ctx, "WidgetTest.lean", line=2, column=8)
    assert ok.widgets == [{"id": "w1"}]

    with pytest.raises(LeanToolError, match="Column 9 out of range"):
        await get_widgets(ctx, "WidgetTest.lean", line=2, column=9)


@pytest.mark.asyncio
async def test_get_widgets_rejects_malformed_or_error_rpc_payloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Error dicts, None, non-list, or non-dict widget entries raise LeanToolError instead of ValidationError."""
    ctx = _make_ctx(tmp_path)

    for bad_payload in (
        {"error": {"message": "RPC session expired"}},
        None,
        "not-a-list",
        [{"id": "ok"}, "bad-item"],
    ):
        fake_client = SimpleNamespace(
            content=lambda _p: "import ProofWidgets\n#html h\n",
            get_widgets=AsyncMock(return_value=bad_payload),
        )
        _patch_client(monkeypatch, fake_client)
        with pytest.raises(LeanToolError, match="widget"):
            await get_widgets(ctx, "WidgetTest.lean", line=2, column=1)


@pytest.mark.asyncio
async def test_get_widget_source_rejects_blank_hash_error_dict_and_non_dict(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Blank hashes, RPC error dicts, and non-dict widget sources must raise LeanToolError."""
    ctx = _make_ctx(tmp_path)

    fake_client = SimpleNamespace(
        content=lambda _p: "import ProofWidgets\n#html h\n",
        get_widget_source=AsyncMock(
            side_effect=[
                {"error": {"message": "unknown hash"}},
                ["unexpected-list"],
                {"sourcetext": {"code": "export default () => null"}},
            ]
        ),
    )
    _patch_client(monkeypatch, fake_client)

    with pytest.raises(LeanToolError, match="javascript_hash"):
        await get_widget_source(ctx, "WidgetTest.lean", javascript_hash="   ")
    fake_client.get_widget_source.assert_not_awaited()

    with pytest.raises(LeanToolError, match="Widget source error"):
        await get_widget_source(ctx, "WidgetTest.lean", javascript_hash="abc123")

    with pytest.raises(LeanToolError, match="Invalid widget source"):
        await get_widget_source(ctx, "WidgetTest.lean", javascript_hash="abc123")

    ok = await get_widget_source(ctx, "WidgetTest.lean", javascript_hash="abc123")
    assert ok.source == {"sourcetext": {"code": "export default () => null"}}


@pytest.mark.asyncio
async def test_widget_tools_wrap_lean_client_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """LeanClientError / LeanRequestTimeout become actionable LeanToolError."""
    ctx = _make_ctx(tmp_path)

    fake_client = SimpleNamespace(
        content=lambda _p: "import ProofWidgets\n#html h\n",
        get_widgets=AsyncMock(side_effect=LeanClientError("worker crashed")),
        get_widget_source=AsyncMock(side_effect=LeanRequestTimeout("RPC timed out")),
    )
    _patch_client(monkeypatch, fake_client)

    with pytest.raises(LeanToolError, match="LSP error during lean_get_widgets"):
        await get_widgets(ctx, "WidgetTest.lean", line=2, column=1)

    with pytest.raises(LeanToolError, match="LSP error during lean_get_widget_source"):
        await get_widget_source(ctx, "WidgetTest.lean", javascript_hash="abc123")
