"""Proof-goal inspection tools."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from leanclient.aio import LeanClientError, LeanRequestTimeout
from mcp.types import ToolAnnotations
from pydantic import Field

from lean_lsp_mcp import server
from lean_lsp_mcp.client_utils import get_client, open_synced, require_client_for_file
from lean_lsp_mcp.models import GoalState, StructuredGoal, TermGoalState
from lean_lsp_mcp.tool_registry import tool
from lean_lsp_mcp.utils import LeanToolError, bound_output


def _get_file_lines(client: Any, document: Any, rel_path: str) -> list[str]:
    content = client.content(rel_path)
    if content is None and document is not None:
        content = getattr(document, "text", None)
    if content is None:
        raise LeanToolError(f"File content unavailable for '{rel_path}'.")
    return content.splitlines()


def _strip_lean_fence(rendered: str) -> str:
    text = rendered.strip()
    if text.startswith("```lean") and text.endswith("```"):
        inner = text[len("```lean") : -len("```")]
        if inner.startswith(("\r\n", "\n")):
            inner = inner.split("\n", 1)[1] if "\n" in inner else ""
        elif inner.startswith("\r"):
            inner = inner[1:]
        return inner.strip()
    return text


@tool(
    "lean_goal",
    annotations=ToolAnnotations(
        title="Proof Goals",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def goal(
    ctx: server.ToolContext,
    file_path: Annotated[
        str, Field(description="Absolute or project-root-relative path to Lean file")
    ],
    line: Annotated[int, Field(description="Line number (1-indexed)", ge=1)],
    column: Annotated[
        int | None,
        Field(description="Column (1-indexed). Omit for before/after", ge=1),
    ] = None,
    format: Annotated[
        Literal["text", "structured"],
        Field(description="Output format: 'text' (default) or 'structured'"),
    ] = "text",
    timeout_s: Annotated[
        float | None,
        Field(
            description=(
                "Max seconds to wait for elaboration. On timeout returns "
                "status='still_elaborating' - poll again."
            ),
            ge=1,
        ),
    ] = None,
) -> GoalState:
    """Get proof goals at a position. MOST IMPORTANT tool - use often!

    Omit column to see goals_before (line start) and goals_after (line end),
    showing how the tactic transforms the state. status='complete' means the
    proof is finished at this point; status='no_goal_at_position' means the
    position carries no proof state (e.g. outside a proof).
    """
    rel_path = await require_client_for_file(ctx, file_path)

    client = get_client(ctx)
    document = await open_synced(ctx, rel_path)
    lines = _get_file_lines(client, document, rel_path)

    if line < 1 or line > len(lines):
        raise server.LeanToolError(
            f"Line {line} out of range (file has {len(lines)} lines)"
        )

    line_context = lines[line - 1]
    if column is not None and column > len(line_context) + 1:
        raise LeanToolError(
            f"Column {column} out of range for line of length {len(line_context)}"
        )

    structured = format == "structured"

    def render(goals: list[str]) -> list[str | StructuredGoal]:
        # Structured output is already a decomposition; the raw form is the
        # one that arrives as a single wall of text.
        return [
            server._goal_to_structured(g) if structured else bound_output(g)
            for g in goals
        ]

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s if timeout_s is not None else None

    async def _query_goal(col: int):
        coro = client.goal(rel_path, line - 1, col, fresh=False)
        if deadline is None:
            return await coro
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise LeanRequestTimeout("Goal query exceeded timeout_s budget")
        return await asyncio.wait_for(coro, timeout=remaining)

    try:
        barrier_timeout = (
            max(0.0, deadline - loop.time()) if deadline is not None else None
        )
        await client.barrier(rel_path, timeout=barrier_timeout)

        if column is None:
            if not line_context.strip():
                column_start = column_end = 0
            else:
                column_start = next(
                    (i for i, c in enumerate(line_context) if not c.isspace()), 0
                )
                column_end = len(line_context)
            # Barrier already passed above; both queries reuse the elaborated state.
            goal_start = await _query_goal(column_start)
            goal_end = (
                goal_start
                if column_end == column_start
                else await _query_goal(column_end)
            )

            return GoalState(
                line_context=line_context,
                goals_before=render(server._goal_strings(goal_start)),
                goals_after=render(server._goal_strings(goal_end)),
            )

        result = await _query_goal(column - 1)
        status = "no_goal_at_position" if result.status == "no_goal" else result.status
        return GoalState(
            line_context=line_context,
            goals=render(result.goals) if result.status == "goals" else [],
            status=status,
        )
    except (LeanRequestTimeout, asyncio.TimeoutError):
        return GoalState(
            line_context=line_context,
            goals=[],
            status="still_elaborating",
        )
    except LeanClientError as exc:
        raise LeanToolError(f"LSP error during lean_goal: {exc}") from exc


@tool(
    "lean_term_goal",
    annotations=ToolAnnotations(
        title="Term Goal",
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def term_goal(
    ctx: server.ToolContext,
    file_path: Annotated[
        str, Field(description="Absolute or project-root-relative path to Lean file")
    ],
    line: Annotated[int, Field(description="Line number (1-indexed)", ge=1)],
    column: Annotated[
        int | None, Field(description="Column (defaults to end of line)", ge=1)
    ] = None,
) -> TermGoalState:
    """Get the expected type at a position."""
    rel_path = await require_client_for_file(ctx, file_path)

    client = get_client(ctx)
    document = await open_synced(ctx, rel_path)
    lines = _get_file_lines(client, document, rel_path)

    if line < 1 or line > len(lines):
        raise server.LeanToolError(
            f"Line {line} out of range (file has {len(lines)} lines)"
        )

    line_context = lines[line - 1]
    if column is None:
        column = max(len(line_context), 1)
    elif column > len(line_context) + 1:
        raise LeanToolError(
            f"Column {column} out of range for line of length {len(line_context)}"
        )

    try:
        term_goal_result = await client.term_goal(rel_path, line - 1, column - 1)
    except LeanClientError as exc:
        raise LeanToolError(f"LSP error during lean_term_goal: {exc}") from exc

    expected_type = None
    if isinstance(term_goal_result, dict):
        rendered = term_goal_result.get("goal")
        if isinstance(rendered, str) and rendered:
            expected_type = _strip_lean_fence(rendered)

    return TermGoalState(line_context=line_context, expected_type=expected_type)
