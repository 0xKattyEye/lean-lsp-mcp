"""Regression tests for OutputCapture, LSP response checking, and helper edge cases."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lean_lsp_mcp.utils import (
    LeanToolError,
    OutputCapture,
    check_lsp_response,
    extract_goals_list,
    format_diagnostics,
    get_declaration_range,
)


def test_output_capture_restores_stdout_and_cleans_tempfile_when_stderr_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Partial failure during __enter__ must not leave stdout redirected or leak temp files."""
    monkeypatch.setenv("LEAN_LSP_MCP_ACTIVE_TRANSPORT", "streamable-http")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    created_files: list[str] = []
    real_ntf = __import__("tempfile").NamedTemporaryFile

    def tracking_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_files.append(f.name)
        return f

    monkeypatch.setattr("lean_lsp_mcp.utils.tempfile.NamedTemporaryFile", tracking_ntf)

    probe_r, probe_w = os.pipe()
    os.set_blocking(probe_r, False)
    stdout_file = os.fdopen(probe_w, "w", encoding="utf-8")
    fake_stderr = SimpleNamespace()  # has no fileno() -> AttributeError in __enter__
    monkeypatch.setattr(sys, "stdout", stdout_file)
    monkeypatch.setattr(sys, "stderr", fake_stderr)

    try:
        with pytest.raises(AttributeError):
            with OutputCapture():
                pass
        stdout_file.write("still-on-original-stdout\n")
        stdout_file.flush()
    finally:
        stdout_file.close()

    try:
        captured = os.read(probe_r, 4096)
    except BlockingIOError:
        captured = b""
    finally:
        os.close(probe_r)

    assert captured == b"still-on-original-stdout\n"
    assert len(created_files) == 1
    assert not os.path.exists(created_files[0])


def test_output_capture_flushes_buffered_streams_before_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Buffered writes without explicit .flush() must be captured, not leaked after exit."""
    monkeypatch.setenv("LEAN_LSP_MCP_ACTIVE_TRANSPORT", "streamable-http")

    with OutputCapture() as capture:
        sys.stderr.write("buffered-stderr-no-newline")
        sys.stdout.write("buffered-stdout-no-newline")

    output = capture.get_output()
    assert "buffered-stderr-no-newline" in output
    assert "buffered-stdout-no-newline" in output


def test_check_lsp_response_handles_null_and_string_errors() -> None:
    """JSON-RPC envelopes with error=None pass through; string/null-message errors raise LeanToolError."""
    ok_envelope = {"result": {"contents": "Nat"}, "error": None}
    assert check_lsp_response(ok_envelope, "hover") is ok_envelope

    with pytest.raises(LeanToolError, match="LSP error during hover: Method not found"):
        check_lsp_response({"error": "Method not found"}, "hover")

    with pytest.raises(LeanToolError, match="LSP error during hover: unknown error"):
        check_lsp_response({"error": {"message": None}}, "hover")


def test_format_diagnostics_falls_back_when_full_range_is_none() -> None:
    """Explicit fullRange=None should fall back to range instead of rendering 'No range'."""
    diagnostics = [
        {
            "fullRange": None,
            "range": {
                "start": {"line": 4, "character": 2},
                "end": {"line": 4, "character": 8},
            },
            "severity": 1,
            "message": "type mismatch",
        },
        {
            "range": {"start": {"line": 1}},  # malformed/incomplete range
            "severity": 2,
            "message": "incomplete range",
        },
    ]

    assert format_diagnostics(diagnostics) == [
        "l5c3-l5c9, severity: 1\ntype mismatch",
        "No range, severity: 2\nincomplete range",
    ]


def test_extract_goals_list_handles_none_goals_field() -> None:
    """Explicit goals=None must return an empty list rather than None."""
    assert extract_goals_list({"goals": None, "rendered": "no goals"}) == []


@pytest.mark.asyncio
async def test_get_declaration_range_supports_flat_symbol_information() -> None:
    """LSP SymbolInformation entries store range under location.range."""
    client = SimpleNamespace(
        document_symbols=AsyncMock(
            return_value=[
                {
                    "name": "MyNamespace.myTheorem",
                    "location": {
                        "uri": "file:///proj/Foo.lean",
                        "range": {
                            "start": {"line": 9, "character": 0},
                            "end": {"line": 14, "character": 2},
                        },
                    },
                }
            ]
        )
    )

    assert await get_declaration_range(client, "Foo.lean", "MyNamespace.myTheorem") == (
        10,
        15,
    )
