"""Widget / infoview tools."""

from __future__ import annotations

from typing import Annotated, Any

from leanclient.aio import LeanClientError
from mcp.types import ToolAnnotations
from pydantic import Field

from lean_lsp_mcp import server
from lean_lsp_mcp.client_utils import get_client, open_synced, require_client_for_file
from lean_lsp_mcp.models import WidgetsResult, WidgetSourceResult
from lean_lsp_mcp.tool_registry import tool
from lean_lsp_mcp.utils import LeanToolError


def _extract_rpc_error_message(error: Any) -> str:
    if isinstance(error, dict):
        msg = error.get("message")
        return str(msg) if msg is not None else "unknown error"
    return str(error) or "unknown error"


@tool(
    "lean_get_widgets",
    annotations=ToolAnnotations(
        title="Get Widgets",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def get_widgets(
    ctx: server.ToolContext,
    file_path: Annotated[str, Field(description="Absolute path to Lean file")],
    line: Annotated[int, Field(description="Line number (1-indexed)", ge=1)],
    column: Annotated[int, Field(description="Column number (1-indexed)", ge=1)],
) -> WidgetsResult:
    """Get panel widgets at a position (proof visualizations, #html, custom widgets). Returns raw widget data - may be large."""
    rel_path = await require_client_for_file(ctx, file_path)

    client = get_client(ctx)
    document = await open_synced(ctx, rel_path)
    content = client.content(rel_path) if hasattr(client, "content") else None
    if content is None and document is not None:
        content = getattr(document, "text", None)
    if isinstance(content, str):
        lines = content.splitlines()
        if line < 1 or line > len(lines):
            raise LeanToolError(
                f"Line {line} out of range (file has {len(lines)} lines)"
            )
        line_context = lines[line - 1]
        if column > len(line_context) + 1:
            raise LeanToolError(
                f"Column {column} out of range for line of length {len(line_context)}"
            )

    try:
        widgets = await client.get_widgets(rel_path, line - 1, column - 1)
    except LeanClientError as exc:
        raise LeanToolError(f"LSP error during lean_get_widgets: {exc}") from exc

    if isinstance(widgets, dict) and "error" in widgets and "widgets" not in widgets:
        msg = _extract_rpc_error_message(widgets["error"])
        raise LeanToolError(f"Widget RPC error during lean_get_widgets: {msg}")
    if not isinstance(widgets, list) or not all(
        isinstance(widget, dict) for widget in widgets
    ):
        raise LeanToolError(
            "Invalid widget response during lean_get_widgets: expected a list of widget objects."
        )
    return WidgetsResult(widgets=widgets)


@tool(
    "lean_get_widget_source",
    annotations=ToolAnnotations(
        title="Widget Source",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def get_widget_source(
    ctx: server.ToolContext,
    file_path: Annotated[str, Field(description="Absolute path to Lean file")],
    javascript_hash: Annotated[
        str, Field(description="javascriptHash from a widget instance")
    ],
) -> WidgetSourceResult:
    """Get JavaScript source of a widget by hash. Useful for understanding custom widget rendering logic. Returns full JS module - may be large."""
    if not javascript_hash.strip():
        raise LeanToolError("javascript_hash must not be empty.")

    rel_path = await require_client_for_file(ctx, file_path)

    client = get_client(ctx)
    await open_synced(ctx, rel_path, wait=True)
    try:
        source = await client.get_widget_source(rel_path, 0, 0, javascript_hash)
    except LeanClientError as exc:
        raise LeanToolError(f"LSP error during lean_get_widget_source: {exc}") from exc

    if source is None:
        raise server.LeanToolError(
            f"Widget source not found for hash `{javascript_hash}`."
        )
    if not isinstance(source, dict):
        raise LeanToolError(
            "Invalid widget source response during lean_get_widget_source: expected an object."
        )
    if "error" in source and "sourcetext" not in source:
        msg = _extract_rpc_error_message(source["error"])
        raise LeanToolError(f"Widget source error for hash `{javascript_hash}`: {msg}")
    return WidgetSourceResult(source=source)
