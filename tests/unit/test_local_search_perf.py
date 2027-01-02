"""Regression tests for local search namespace scanning and path-policy dedup."""

from __future__ import annotations

import io
from pathlib import Path

import orjson

from lean_lsp_mcp import search_utils
from lean_lsp_mcp.file_utils import AllowedPathRoot, LeanPathPolicy


def test_resolve_namespaces_ignores_comments_strings_and_tracks_modified_sections(
    tmp_path: Path,
) -> None:
    """Block comments, docstrings, line comments, strings, and char literals cannot corrupt namespaces."""
    lean_file = tmp_path / "Sample.lean"
    lean_file.write_text(
        "\n".join(
            [
                "namespace Outer",
                "noncomputable section",
                "theorem inside_noncomputable : True := trivial",  # line 3
                "end",
                "theorem after_noncomputable : True := trivial",  # line 5
                "/--",
                "namespace FakeDoc",
                "section",
                "end Outer",
                "-/",
                "theorem after_docstring : True := trivial",  # line 11
                "/- outer /- nested -/ still comment",
                "end Outer",
                "-/",
                "def quote_char : Char := '\"'",
                'def multiline := "hello',
                "namespace FakeString",
                "end Outer",
                '"',
                "-- end Outer",
                "theorem after_tricks : True := trivial",  # line 21
                "public section",
                "theorem inside_public : True := trivial",  # line 23
                "end",
                "namespace «escaped.ns»",
                "theorem inside_guillemet : True := trivial",  # line 26
                "end «escaped.ns»",
                "end Outer",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = search_utils._resolve_namespaces(lean_file, {3, 5, 11, 21, 23, 26})

    assert result == {
        3: "Outer",
        5: "Outer",
        11: "Outer",
        21: "Outer",
        23: "Outer",
        26: "Outer.«escaped.ns»",
    }


def test_workspace_symbol_matches_resolves_each_unique_file_once(
    tmp_path: Path,
) -> None:
    """PathPolicy.display_path is called once per unique file, not once per symbol."""
    pkg = (tmp_path / ".lake" / "packages" / "mathlib").resolve()
    (pkg / "Mathlib").mkdir(parents=True)
    file_a = pkg / "Mathlib" / "A.lean"
    file_b = pkg / "Mathlib" / "B.lean"
    file_a.touch()
    file_b.touch()
    outside = (tmp_path.parent / "outside" / "X.lean").resolve()
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.touch()

    policy = LeanPathPolicy(
        project_root=tmp_path.resolve(),
        allowed_roots=(
            AllowedPathRoot(tmp_path.resolve(), ""),
            AllowedPathRoot(pkg, ".lake/packages/mathlib"),
        ),
    )

    calls: list[Path] = []
    real_display = policy.display_path

    class _CountingPolicy:
        project_root = policy.project_root
        allowed_roots = policy.allowed_roots
        stdlib_root = None

        def display_path(self, path: Path | str) -> str:
            calls.append(Path(path))
            return real_display(path)

    symbols = (
        [{"name": f"A.thm_{i}", "location": {"path": str(file_a)}} for i in range(50)]
        + [{"name": f"B.thm_{i}", "location": {"path": str(file_b)}} for i in range(50)]
        + [
            {"name": f"Out.thm_{i}", "location": {"path": str(outside)}}
            for i in range(20)
        ]
    )

    matches = search_utils.workspace_symbol_matches(symbols, _CountingPolicy())  # type: ignore[arg-type]

    assert len(matches) == 100
    # 3 unique paths -> exactly 3 display_path resolutions instead of 120.
    assert len(calls) == 3


def test_read_ripgrep_matches_deduplicates_path_resolution_per_file(
    tmp_path: Path,
) -> None:
    """Ripgrep event parsing resolves each repeated file path only once."""
    proj = tmp_path.resolve()
    src = proj / "Mod.lean"
    src.touch()
    outside = (tmp_path.parent / "ext" / "Out.lean").resolve()
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.touch()

    policy = LeanPathPolicy(
        project_root=proj,
        allowed_roots=(AllowedPathRoot(proj, ""),),
    )

    calls: list[Path] = []
    real_display = policy.display_path

    class _CountingPolicy:
        project_root = policy.project_root
        allowed_roots = policy.allowed_roots
        stdlib_root = None

        def display_path(self, path: Path | str) -> str:
            calls.append(Path(path))
            return real_display(path)

    events = [
        orjson.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": "Mod.lean"},
                    "lines": {"text": f"theorem t{i} : True := trivial\n"},
                    "line_number": i + 1,
                },
            }
        ).decode("utf-8")
        for i in range(40)
    ] + [
        orjson.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": str(outside)},
                    "lines": {"text": "theorem blocked : True := trivial\n"},
                    "line_number": 1,
                },
            }
        ).decode("utf-8")
        for _ in range(10)
    ]

    class _FakeProc:
        stdout = io.StringIO("\n".join(events) + "\n")
        returncode = 0

        def terminate(self) -> None:
            pass

    matches, _locs, _early = search_utils._read_ripgrep_matches(
        _FakeProc(),  # type: ignore[arg-type]
        proj,
        _CountingPolicy(),  # type: ignore[arg-type]
        max_candidates=100,
    )

    assert len(matches) == 40
    assert len(calls) == 2


def test_top_k_heap_selection_matches_full_sort_exactly() -> None:
    """heapq.nsmallest produces identical ranking and tie-breaking to full sort."""
    source = [
        {
            "name": f"Ns{i % 5}.target_{i:03d}",
            "kind": "theorem",
            "file": f"F{i % 7}.lean",
        }
        for i in range(40)
    ]
    index = [
        {
            "name": f"Ns{i % 5}.target_{i:03d}_extra",
            "kind": search_utils.INDEX_MATCH_KIND,
            "file": f".lake/packages/m/P{i % 9}.lean",
        }
        for i in range(600)
    ]

    got = search_utils.merge_local_search_matches(source, index, "target", limit=16)
    # Reference full sort
    combined = list(source)
    seen = {m["name"] for m in combined}
    for m in index:
        if m["name"] not in seen:
            seen.add(m["name"])
            combined.append(m)
    expected = sorted(
        combined,
        key=lambda m: search_utils._local_search_sort_key(m, "target"),
    )[:16]

    assert got == expected
