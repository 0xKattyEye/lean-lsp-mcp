"""Unit tests for analysis tools: run_code, verify_theorem, and minimal_hypotheses."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from leanclient.aio import DiagnosticsReport, LeanClientError, LeanRequestTimeout
from leanclient.aio.scratch import TrialResult

from lean_lsp_mcp import server
from lean_lsp_mcp.models import HypothesisStatus
from lean_lsp_mcp.tools import analysis as analysis_tools
from lean_lsp_mcp.utils import LeanToolError


def _make_ctx(tmp_path: Path, *, repl_enabled: bool = False) -> SimpleNamespace:
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    (project / "lean-toolchain").write_text(
        "leanprover/lean4:v4.35.0\n", encoding="utf-8"
    )
    (project / "lakefile.toml").write_text('name = "test"\n', encoding="utf-8")
    context = server.AppContext(
        lean_project_path=project,
        client=None,
        rate_limit={},
        lean_search_available=True,
        active_transport="stdio",
        project_switching_allowed=True,
        repl_enabled=repl_enabled,
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=context))


def _diag(line: int, character: int, message: str, severity: int = 1) -> dict:
    return {
        "severity": severity,
        "message": message,
        "range": {
            "start": {"line": line, "character": character},
            "end": {"line": line, "character": character + 4},
        },
    }


@pytest.mark.asyncio
async def test_run_code_reports_timed_out_on_partial_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial elaboration must report timed_out=True and success=False, never silent success."""
    ctx = _make_ctx(tmp_path)

    class _PartialPool:
        async def run_text(self, _text: str) -> TrialResult:
            return TrialResult(
                body="",
                diagnostics=DiagnosticsReport(items=[], version=1, partial=True),
            )

    async def _noop(_ctx):
        return None

    monkeypatch.setattr(analysis_tools, "startup_client", _noop)
    monkeypatch.setattr(
        analysis_tools, "get_serial_scratch_pool", lambda _ctx: _PartialPool()
    )

    result = await analysis_tools.run_code(ctx, "#check Nat")
    assert result.timed_out is True
    assert result.success is False


@pytest.mark.asyncio
async def test_run_code_handles_lean_request_timeout_and_client_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _make_ctx(tmp_path)

    async def _noop(_ctx):
        return None

    monkeypatch.setattr(analysis_tools, "startup_client", _noop)

    class _TimeoutPool:
        async def run_text(self, _text: str) -> TrialResult:
            raise LeanRequestTimeout("timed out")

    monkeypatch.setattr(
        analysis_tools, "get_serial_scratch_pool", lambda _ctx: _TimeoutPool()
    )
    res = await analysis_tools.run_code(ctx, "#check Nat")
    assert res.timed_out is True
    assert res.success is False

    class _ErrorPool:
        async def run_text(self, _text: str) -> TrialResult:
            raise LeanClientError("server crashed")

    monkeypatch.setattr(
        analysis_tools, "get_serial_scratch_pool", lambda _ctx: _ErrorPool()
    )
    with pytest.raises(LeanToolError, match="server crashed"):
        await analysis_tools.run_code(ctx, "#check Nat")


@pytest.mark.asyncio
async def test_verify_theorem_rejects_fatal_partial_and_client_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _make_ctx(tmp_path)
    lean_file = tmp_path / "proj" / "Foo.lean"
    lean_file.write_text("theorem foo : True := trivial\n", encoding="utf-8")

    async def _fake_rel(_ctx, _fp):
        return "Foo.lean"

    async def _fake_open(_ctx, _rel):
        return SimpleNamespace(text="theorem foo : True := trivial")

    monkeypatch.setattr(analysis_tools, "require_client_for_file", _fake_rel)
    monkeypatch.setattr(analysis_tools, "open_synced", _fake_open)

    for report, match in (
        (
            DiagnosticsReport(
                items=[
                    _diag(2, 0, "'foo' does not depend on any axioms", severity=3),
                ],
                version=1,
                fatal_error=True,
            ),
            "fatal elaboration error",
        ),
        (
            DiagnosticsReport(
                items=[
                    _diag(2, 0, "'foo' does not depend on any axioms", severity=3),
                ],
                version=1,
                partial=True,
            ),
            "did not finish",
        ),
    ):

        class _BadPool:
            async def run_text(self, _text: str, report=report) -> TrialResult:
                return TrialResult(body="", diagnostics=report)

        monkeypatch.setattr(
            analysis_tools, "get_serial_scratch_pool", lambda _ctx, p=_BadPool: p()
        )
        with pytest.raises(LeanToolError, match=match):
            await analysis_tools.verify_theorem(
                ctx, str(lean_file), "foo", scan_source=False
            )

    class _CrashPool:
        async def run_text(self, _text: str) -> TrialResult:
            raise LeanClientError("worker died")

    monkeypatch.setattr(
        analysis_tools, "get_serial_scratch_pool", lambda _ctx: _CrashPool()
    )
    with pytest.raises(LeanToolError, match="worker died"):
        await analysis_tools.verify_theorem(
            ctx, str(lean_file), "foo", scan_source=False
        )


@pytest.mark.asyncio
async def test_minimal_hypotheses_rejects_failed_or_partial_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fatal or partial baseline must raise LeanToolError, never mark hypotheses removable."""
    ctx = _make_ctx(tmp_path)
    src = "theorem foo (h : True) : True := by\n  trivial\n"

    async def _fake_rel(_ctx, _fp):
        return "Foo.lean"

    async def _fake_open(_ctx, _rel):
        return SimpleNamespace(text=src)

    monkeypatch.setattr(analysis_tools, "require_client_for_file", _fake_rel)
    monkeypatch.setattr(analysis_tools, "open_synced", _fake_open)

    class _FatalBaselinePool:
        async def run_text(self, _text: str, timeout=None) -> TrialResult:
            return TrialResult(
                body="",
                diagnostics=DiagnosticsReport(
                    items=[_diag(0, 0, "import failed")],
                    version=1,
                    fatal_error=True,
                ),
            )

    monkeypatch.setattr(
        analysis_tools, "get_scratch_pool", lambda _ctx: _FatalBaselinePool()
    )
    with pytest.raises(LeanToolError, match="[Bb]aseline"):
        await analysis_tools.minimal_hypotheses(ctx, "Foo.lean", "foo")


@pytest.mark.asyncio
async def test_minimal_hypotheses_never_marks_partial_or_fatal_probe_removable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe with partial=True or fatal_error=True must yield HypothesisStatus.error."""
    ctx = _make_ctx(tmp_path)
    src = "theorem foo (h1 : True) (h2 : True) : True := by\n  trivial\n"

    async def _fake_rel(_ctx, _fp):
        return "Foo.lean"

    async def _fake_open(_ctx, _rel):
        return SimpleNamespace(text=src)

    monkeypatch.setattr(analysis_tools, "require_client_for_file", _fake_rel)
    monkeypatch.setattr(analysis_tools, "open_synced", _fake_open)

    calls = 0

    class _MixedProbePool:
        async def run_text(self, _text: str, timeout=None) -> TrialResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                return TrialResult(
                    body="", diagnostics=DiagnosticsReport(items=[], version=1)
                )
            if calls == 2:
                return TrialResult(
                    body="",
                    diagnostics=DiagnosticsReport(items=[], version=1, partial=True),
                )
            return TrialResult(
                body="",
                diagnostics=DiagnosticsReport(items=[], version=1, fatal_error=True),
            )

    monkeypatch.setattr(
        analysis_tools, "get_scratch_pool", lambda _ctx: _MixedProbePool()
    )
    result = await analysis_tools.minimal_hypotheses(ctx, "Foo.lean", "foo")
    assert [v.status for v in result.verdicts] == [
        HypothesisStatus.error,
        HypothesisStatus.error,
    ]


@pytest.mark.asyncio
async def test_minimal_hypotheses_shifts_baseline_errors_across_multiline_and_same_line_binders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropping a multi-line or same-line binder shifts pre-existing errors and must not cause false load_bearing."""
    ctx = _make_ctx(tmp_path)
    src = (
        "theorem foo (h1 : True) (h2 :\n"
        "  True) : True := by\n"
        "  have hbad : False := by sorry\n"
        "  trivial\n"
    )

    async def _fake_rel(_ctx, _fp):
        return "Foo.lean"

    async def _fake_open(_ctx, _rel):
        return SimpleNamespace(text=src)

    monkeypatch.setattr(analysis_tools, "require_client_for_file", _fake_rel)
    monkeypatch.setattr(analysis_tools, "open_synced", _fake_open)

    # In baseline:
    # - line 0 col 42: pre-existing signature warning/error after h1 and h2
    # - line 3 col 2: pre-existing error on line 3 (`exact h_preexisting`)
    class _ShiftSimulatingPool:
        async def run_text(self, text: str, timeout=None) -> TrialResult:
            has_h1 = "(h1 : True)" in text
            has_h2 = "(h2 :\n  True)" in text
            if has_h1 and has_h2:
                return TrialResult(
                    body=text,
                    diagnostics=DiagnosticsReport(
                        items=[
                            _diag(0, 42, "unused_var_in_header"),
                            _diag(3, 2, "unknown_id_below"),
                        ],
                        version=1,
                    ),
                )
            if has_h2:
                # h1 removed (same-line shift left by 12 chars)
                return TrialResult(
                    body=text,
                    diagnostics=DiagnosticsReport(
                        items=[
                            _diag(0, 30, "unused_var_in_header"),
                            _diag(3, 2, "unknown_id_below"),
                        ],
                        version=1,
                    ),
                )
            # h2 removed (1 newline removed -> lines below shift up by 1)
            return TrialResult(
                body=text,
                diagnostics=DiagnosticsReport(
                    items=[
                        _diag(2, 2, "unknown_id_below"),
                    ],
                    version=1,
                ),
            )

    monkeypatch.setattr(
        analysis_tools, "get_scratch_pool", lambda _ctx: _ShiftSimulatingPool()
    )
    result = await analysis_tools.minimal_hypotheses(ctx, "Foo.lean", "foo")
    assert [v.status for v in result.verdicts] == [
        HypothesisStatus.removable,
        HypothesisStatus.removable,
    ]
