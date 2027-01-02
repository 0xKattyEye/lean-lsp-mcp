"""Analysis tools: multi-attempt, run-code, verify, minimal-hypotheses, profiling.

All temporary-code checks run on pre-warmed scratch documents (virtual files
that never touch disk); the user's files and open documents are never edited.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import Field

from lean_lsp_mcp import server
from lean_lsp_mcp.client_utils import (
    get_path_policy,
    get_serial_scratch_pool,
    get_scratch_pool,
    infer_project_path,
    open_synced,
    require_client_for_file,
    startup_client,
)
from lean_lsp_mcp.models import (
    AxiomTrust,
    HypothesisStatus,
    HypothesisVerdict,
    MinimalHypothesesResult,
    MultiAttemptResult,
    ProofProfileResult,
    RunResult,
    SourceWarning,
    VerifyResult,
)
from lean_lsp_mcp.tool_registry import tool


@tool(
    "lean_multi_attempt",
    annotations=ToolAnnotations(
        title="Multi-Attempt",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def multi_attempt(
    ctx: server.ToolContext,
    file_path: Annotated[
        str, Field(description="Absolute or project-root-relative path to Lean file")
    ],
    line: Annotated[int, Field(description="Line number (1-indexed)", ge=1)],
    snippets: Annotated[
        list[str],
        Field(description="Tactics to try (3+ recommended)"),
    ],
    column: Annotated[
        int | None,
        Field(description="Column (1-indexed). Omit to target the tactic line", ge=1),
    ] = None,
) -> MultiAttemptResult:
    """Try multiple tactics without modifying file. Returns goal state for each."""
    # Priority 1: REPL
    result = await server._multi_attempt_repl(ctx, file_path, line, column, snippets)
    if result is not None:
        return result

    # Priority 2: scratch-pool trials (parallel, user's document untouched)
    return await server._multi_attempt_lsp(ctx, file_path, line, column, snippets)


@tool(
    "lean_run_code",
    annotations=ToolAnnotations(
        title="Run Code",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def run_code(
    ctx: server.ToolContext,
    code: Annotated[str, Field(description="Self-contained Lean code with imports")],
) -> RunResult:
    """Run a code snippet and return diagnostics. Must include all imports."""
    lifespan_context = ctx.request_context.lifespan_context
    if lifespan_context.lean_project_path is None:
        raise server.LeanToolError(
            "No valid Lean project path found. Run another tool first to set it up."
        )

    repl_result = await server._run_code_repl(ctx, code)
    if repl_result is not None:
        return repl_result

    await startup_client(ctx)
    pool = get_serial_scratch_pool(ctx)
    from leanclient.aio import LeanClientError, LeanRequestTimeout

    try:
        trial = await pool.run_text(code if code.endswith("\n") else code + "\n")
    except LeanRequestTimeout:
        return RunResult(success=False, timed_out=True, diagnostics=[])
    except LeanClientError as exc:
        raise server.LeanToolError(f"Failed to run Lean code: {exc}") from exc

    diagnostics = server._to_diagnostic_messages(trial.diagnostics.items)
    has_errors = any(d.severity == "error" for d in diagnostics)
    timed_out = bool(trial.diagnostics.partial)

    return RunResult(
        success=not has_errors and not trial.diagnostics.fatal_error and not timed_out,
        timed_out=timed_out,
        diagnostics=diagnostics,
    )


@tool(
    "lean_verify",
    annotations=ToolAnnotations(
        title="Verify Theorem",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def verify_theorem(
    ctx: server.ToolContext,
    file_path: Annotated[str, Field(description="Absolute path to Lean file")],
    theorem_name: Annotated[
        str, Field(description="Fully qualified name (e.g. `Namespace.theorem`)")
    ],
    scan_source: Annotated[
        bool, Field(description="Scan source file for suspicious patterns")
    ] = True,
) -> VerifyResult:
    """Check theorem axioms + optional source scan. Only scans the given file, not imports."""
    from lean_lsp_mcp.verify import (
        check_axiom_errors,
        classify_axioms,
        parse_axioms,
        scan_warnings,
    )

    theorem_name = server._validate_theorem_name(theorem_name)
    rel_path = await require_client_for_file(ctx, file_path)

    try:
        policy = get_path_policy(ctx)
        abs_path = policy.validate_path(server.resolve_file_path(ctx, file_path))
    except (FileNotFoundError, ValueError) as exc:
        raise server.LeanToolError(str(exc)) from exc

    doc = await open_synced(ctx, rel_path)
    original_content = doc.text

    # Run the axiom check on a scratch copy; the real document is untouched.
    text = original_content.rstrip("\n") + f"\n\n#print axioms _root_.{theorem_name}\n"
    snippet_line = text.count("\n") - 1

    pool = get_serial_scratch_pool(ctx)
    from leanclient.aio import LeanClientError, LeanRequestTimeout

    try:
        trial = await pool.run_text(text)
    except LeanRequestTimeout as exc:
        raise server.LeanToolError(
            f"Axiom check timed out before `#print axioms` produced output: {exc}"
        ) from exc
    except LeanClientError as exc:
        raise server.LeanToolError(f"Axiom check failed: {exc}") from exc

    if trial.diagnostics.fatal_error:
        raise server.LeanToolError(
            "Axiom check encountered a fatal elaboration error — result is inconclusive."
        )
    if trial.diagnostics.partial:
        raise server.LeanToolError(
            "Axiom check did not finish before timeout — result is inconclusive."
        )

    def _diag_start_line(diag: dict) -> int:
        r = diag.get("range") or diag.get("fullRange") or {}
        return int(r.get("start", {}).get("line", -1))

    appended_diags = [
        d for d in trial.diagnostics.items if _diag_start_line(d) >= snippet_line
    ]

    if err := check_axiom_errors(appended_diags):
        raise server.LeanToolError(f"Axiom check failed: {err}")

    axioms = parse_axioms(appended_diags)
    if not axioms and not any(
        "does not depend on any axioms" in d.get("message", "") for d in appended_diags
    ):
        raise server.LeanToolError(
            "Axiom check produced no `#print axioms` output — result is "
            "inconclusive (elaboration may not have reached the check)."
        )

    w: list[SourceWarning] = []
    if scan_source:
        if server._RG_AVAILABLE:
            w = [
                SourceWarning(line=int(w["line"]), pattern=str(w["pattern"]))
                for w in scan_warnings(abs_path)
            ]
        else:
            w = [
                SourceWarning(
                    line=0, pattern="ripgrep (rg) not installed - warnings unavailable"
                )
            ]

    trust, non_standard = classify_axioms(axioms)
    return VerifyResult(
        axioms=axioms,
        trust=AxiomTrust(trust),
        non_standard_axioms=non_standard,
        warnings=w,
    )


@tool(
    "lean_minimal_hypotheses",
    annotations=ToolAnnotations(
        title="Minimal Hypotheses",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def minimal_hypotheses(
    ctx: server.ToolContext,
    file_path: Annotated[str, Field(description="Absolute path to Lean file")],
    theorem_name: Annotated[
        str,
        Field(
            description=(
                "Theorem name. Either bare (e.g. `add_comm`) or fully qualified "
                "(e.g. `Namespace.add_comm`); only the trailing segment is used "
                "for source matching."
            ),
        ),
    ],
    inactivity_timeout: Annotated[
        float,
        Field(
            description="Per-hypothesis elaboration timeout (seconds)",
            ge=5.0,
            le=300.0,
        ),
    ] = 60.0,
) -> MinimalHypothesesResult:
    """For each explicit `(h : T)` hypothesis of a theorem, drop it and re-elaborate
    a scratch copy of the file. Reports which hypotheses are load-bearing and which
    are actually unused. Skips implicit `{x : α}` and instance `[inst : C]` binders
    (those are usually inferable / always load-bearing). Does not rewrite the proof
    body — a body that names `h` will fail to elaborate without the binder, which
    is the truthful answer (load-bearing).

    Variants are checked in parallel on scratch documents; the file is never edited."""
    from lean_lsp_mcp.minimal_hypotheses import (
        disable_auto_implicit_for_theorem,
        drop_binder,
        explicit_hypotheses,
        find_theorem_binders,
        theorem_declared,
    )

    theorem_name = server._validate_theorem_name(theorem_name)
    rel_path = await require_client_for_file(ctx, file_path)

    doc = await open_synced(ctx, rel_path)
    original_content = doc.text

    bare_name = theorem_name.split(".")[-1]
    if not theorem_declared(original_content, bare_name):
        raise server.LeanToolError(
            f"Could not find theorem '{theorem_name}' in {rel_path}."
        )

    binders = find_theorem_binders(original_content, bare_name)
    explicit = explicit_hypotheses(binders)
    skipped = len(binders) - len(explicit)

    # Theorem found but nothing explicit to probe (no binders, or only
    # implicit/instance binders): there is no hypothesis to minimize.
    if not explicit:
        return MinimalHypothesesResult(
            theorem_name=theorem_name,
            file=rel_path,
            verdicts=[],
            skipped_implicit=skipped,
        )

    def _error_key(diag: dict) -> tuple[int, int, str]:
        r = diag.get("fullRange", diag.get("range")) or {}
        start = r.get("start", {})
        return (
            int(start.get("line", -1)),
            int(start.get("character", -1)),
            str(diag.get("message", ""))[:120],
        )

    def _baseline_keys_for_edit(
        baseline_errors: list[dict], edit_start: int, edit_end: int
    ) -> set[tuple[int, int, str]]:
        """Shift baseline error coordinates to match deleting ``[edit_start, edit_end)``."""
        edit_start_line = original_content.count("\n", 0, edit_start)
        edit_start_col = edit_start - (original_content.rfind("\n", 0, edit_start) + 1)
        removed_lines = original_content.count("\n", edit_start, edit_end)
        last_nl = original_content.rfind("\n", edit_start, edit_end)
        edit_end_line = edit_start_line + removed_lines
        edit_end_col = (
            (edit_end - last_nl - 1)
            if last_nl != -1
            else (edit_start_col + (edit_end - edit_start))
        )

        keys: set[tuple[int, int, str]] = set()
        for diag in baseline_errors:
            line, col, msg = _error_key(diag)
            if line < edit_start_line or (
                line == edit_start_line and col < edit_start_col
            ):
                keys.add((line, col, msg))
            elif line > edit_end_line:
                keys.add((line - removed_lines, col, msg))
            elif line == edit_start_line == edit_end_line:
                if col >= edit_end_col:
                    keys.add((line, col - (edit_end_col - edit_start_col), msg))
            elif line == edit_end_line and col >= edit_end_col:
                keys.add(
                    (
                        edit_start_line,
                        edit_start_col + (col - edit_end_col),
                        msg,
                    )
                )
        return keys

    pool = get_scratch_pool(ctx)
    baseline_source = disable_auto_implicit_for_theorem(original_content, bare_name)

    from leanclient.aio import LeanClientError, LeanRequestTimeout

    try:
        baseline = await pool.run_text(baseline_source, timeout=inactivity_timeout)
    except LeanRequestTimeout as exc:
        raise server.LeanToolError(
            f"Baseline elaboration timed out after {inactivity_timeout}s: {exc}"
        ) from exc
    except LeanClientError as exc:
        raise server.LeanToolError(f"Baseline elaboration failed: {exc}") from exc

    if baseline.diagnostics.fatal_error:
        raise server.LeanToolError(
            "Baseline elaboration encountered a fatal error; cannot evaluate minimal hypotheses."
        )
    if baseline.diagnostics.partial:
        raise server.LeanToolError(
            "Baseline elaboration did not finish before timeout; cannot evaluate minimal hypotheses."
        )

    baseline_errors = [d for d in baseline.diagnostics.items if d.get("severity") == 1]

    async def probe(binder: str, start: int, end: int) -> HypothesisVerdict:
        modified = drop_binder(original_content, start, end)
        modified = disable_auto_implicit_for_theorem(modified, bare_name)
        cut = start - 1 if start > 0 and original_content[start - 1] == " " else start
        expected_baseline = _baseline_keys_for_edit(baseline_errors, cut, end)
        try:
            trial = await pool.run_text(modified, timeout=inactivity_timeout)
        except LeanRequestTimeout:
            return HypothesisVerdict(
                binder=binder.strip(),
                status=HypothesisStatus.error,
                detail=f"elaboration timed out after {inactivity_timeout}s",
            )
        except LeanClientError as exc:
            return HypothesisVerdict(
                binder=binder.strip(),
                status=HypothesisStatus.error,
                detail=str(exc)[:200],
            )

        if trial.diagnostics.partial:
            return HypothesisVerdict(
                binder=binder.strip(),
                status=HypothesisStatus.error,
                detail=f"elaboration did not finish within {inactivity_timeout}s",
            )
        if trial.diagnostics.fatal_error:
            return HypothesisVerdict(
                binder=binder.strip(),
                status=HypothesisStatus.error,
                detail="fatal elaboration error during hypothesis probe",
            )

        new_errors = [
            d
            for d in trial.diagnostics.items
            if d.get("severity") == 1 and _error_key(d) not in expected_baseline
        ]
        if new_errors:
            return HypothesisVerdict(
                binder=binder.strip(),
                status=HypothesisStatus.load_bearing,
                breaks=server._to_diagnostic_messages(new_errors),
            )
        return HypothesisVerdict(
            binder=binder.strip(),
            status=HypothesisStatus.removable,
        )

    verdicts = list(
        await asyncio.gather(
            *(probe(binder, start, end) for binder, start, end in explicit)
        )
    )

    return MinimalHypothesesResult(
        theorem_name=theorem_name,
        file=rel_path,
        verdicts=verdicts,
        skipped_implicit=skipped,
    )


@tool(
    "lean_profile_proof",
    annotations=ToolAnnotations(
        title="Profile Proof",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def profile_proof(
    ctx: server.ToolContext,
    file_path: Annotated[
        str, Field(description="Absolute or project-root-relative path to Lean file")
    ],
    line: Annotated[
        int, Field(description="Line where theorem starts (1-indexed)", ge=1)
    ],
    top_n: Annotated[
        int, Field(description="Number of slowest lines to return", ge=1)
    ] = 5,
    timeout: Annotated[float, Field(description="Max seconds to wait", ge=1)] = 60.0,
) -> ProofProfileResult:
    """Run `lean --profile` on a theorem. Returns per-line timing and categories. SLOW - avoid on theorems that already hit heartbeat limits."""
    from lean_lsp_mcp.profile_utils import profile_theorem

    try:
        file_path_obj = server.resolve_file_path(ctx, file_path)
        project_path = ctx.request_context.lifespan_context.lean_project_path
        if not project_path:
            project_path = infer_project_path(str(file_path_obj), ctx=ctx)
        if project_path is None:
            raise server.LeanToolError("Lean project not found")
        policy = get_path_policy(ctx, project_path)
        file_path_obj = policy.validate_path(file_path_obj)
        return await profile_theorem(
            file_path=file_path_obj,
            theorem_line=line,
            project_path=project_path,
            timeout=timeout,
            top_n=top_n,
        )
    except (OSError, ValueError) as exc:
        raise server.LeanToolError(str(exc)) from exc
