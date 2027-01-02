"""Unit tests for verify module."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lean_lsp_mcp.verify import (
    check_axiom_errors,
    parse_axioms,
    scan_warnings,
)

_has_rg = shutil.which("rg") is not None


class TestParseAxioms:
    def test_single_axiom(self):
        diags = [{"severity": 3, "message": "'x' depends on axioms: [propext]"}]
        assert parse_axioms(diags) == ["propext"]

    def test_multiple_axioms(self):
        diags = [
            {
                "severity": 3,
                "message": "'x' depends on axioms: [propext, Classical.choice]",
            }
        ]
        assert parse_axioms(diags) == ["propext", "Classical.choice"]

    def test_sorry(self):
        diags = [{"severity": 3, "message": "'x' depends on axioms: [sorryAx]"}]
        assert parse_axioms(diags) == ["sorryAx"]

    def test_no_axioms(self):
        diags = [{"severity": 3, "message": "'x' does not depend on any axioms"}]
        assert parse_axioms(diags) == []

    def test_ignores_non_info(self):
        diags = [{"severity": 1, "message": "'x' depends on axioms: [sorryAx]"}]
        assert parse_axioms(diags) == []

    def test_multiline_axioms(self):
        """Long declaration names cause #print axioms to wrap across lines."""
        diags = [
            {
                "severity": 3,
                "message": (
                    "'Foo.integralTensorPower_coherentState_eq'"
                    " depends on axioms: [propext,\n"
                    " sorryAx,\n"
                    " Classical.choice,\n"
                    " Quot.sound]"
                ),
            }
        ]
        assert parse_axioms(diags) == [
            "propext",
            "sorryAx",
            "Classical.choice",
            "Quot.sound",
        ]

    def test_empty(self):
        assert parse_axioms([]) == []


class TestCheckAxiomErrors:
    def test_returns_none_on_success(self):
        assert check_axiom_errors([{"severity": 3, "message": "info"}]) is None

    def test_returns_errors(self):
        diags = [{"severity": 1, "message": "unknown id 'foo'"}]
        assert check_axiom_errors(diags) == "unknown id 'foo'"

    def test_joins_multiple(self):
        diags = [
            {"severity": 1, "message": "a"},
            {"severity": 1, "message": "b"},
        ]
        assert check_axiom_errors(diags) == "a; b"


class TestScanWarnings:
    @pytest.mark.skipif(not _has_rg, reason="ripgrep not installed")
    def test_finds_patterns(self, tmp_path: Path):
        f = tmp_path / "test.lean"
        f.write_text(
            "set_option debug.skipKernelTC true\nunsafe def foo := 1\ntheorem bar : True := trivial\n"
        )
        patterns = [w["pattern"] for w in scan_warnings(f)]
        assert any("debug." in p for p in patterns)
        assert any("unsafe" in p for p in patterns)

    def test_clean_file(self, tmp_path: Path):
        f = tmp_path / "clean.lean"
        f.write_text("theorem clean : True := trivial\n")
        assert scan_warnings(f) == []

    def test_nonexistent(self, tmp_path: Path):
        assert scan_warnings(tmp_path / "nope.lean") == []


def test_classify_axioms_reports_the_worst_case_present() -> None:
    """The verdict bounds what the theorem is worth, so the worst case wins.

    An incomplete proof is not redeemed by the rest of the list being ordinary,
    and `native_decide` moves the trust base off the kernel even when every
    other axiom is standard.
    """
    from lean_lsp_mcp.verify import classify_axioms

    standard = ["propext", "Classical.choice", "Quot.sound"]

    assert classify_axioms(standard) == ("standard", [])
    assert classify_axioms([]) == ("standard", [])

    trust, non_standard = classify_axioms([*standard, "Lean.ofReduceBool"])
    assert trust == "native"
    assert non_standard == ["Lean.ofReduceBool"]

    trust, non_standard = classify_axioms([*standard, "MyProject.myAxiom"])
    assert trust == "custom"
    assert non_standard == ["MyProject.myAxiom"]

    # sorryAx outranks both: the theorem is not proved at all.
    trust, non_standard = classify_axioms(
        [*standard, "Lean.ofReduceBool", "sorryAx", "MyProject.myAxiom"]
    )
    assert trust == "incomplete"
    assert non_standard == ["Lean.ofReduceBool", "sorryAx", "MyProject.myAxiom"]


@pytest.mark.parametrize(
    "axiom",
    ["proof._native.native_decide.ax_1_1", "Ns.proof._native.native_decide.ax_2"],
)
def test_classify_generated_native_decide_axioms(axiom) -> None:
    from lean_lsp_mcp.verify import classify_axioms

    assert classify_axioms([axiom]) == ("native", [axiom])


def test_native_decide_substring_does_not_classify_custom_axiom() -> None:
    from lean_lsp_mcp.verify import classify_axioms

    axiom = "Project.native_decide_custom_axiom"
    assert classify_axioms([axiom]) == ("custom", [axiom])


def test_parse_axioms_ignores_empty_brackets_and_deduplicates() -> None:
    from lean_lsp_mcp.verify import classify_axioms

    diags = [
        {"severity": 3, "message": "'empty' depends on axioms: []"},
        {"severity": 3, "message": "'x' depends on axioms: [propext, ]"},
        {"severity": 3, "message": "'x' depends on axioms: [propext]"},
    ]
    axioms = parse_axioms(diags)
    assert axioms == ["propext"]
    assert classify_axioms(axioms) == ("standard", [])


class TestScanWarningsSoundnessAndLexing:
    def test_ignores_comments_strings_char_literals_and_escaped_idents(
        self, tmp_path: Path
    ) -> None:
        f = tmp_path / "clean_comments.lean"
        f.write_text(
            "-- Avoid unsafe and opaque definitions here\n"
            "/- Nested /- @[implemented_by foo] -/ set_option debug.skipKernelTC -/\n"
            'def doc : String := "never use lcProof or unsafe casts"\n'
            'def rawDoc : String := r#"public import Lean.Elab"#\n'
            "def quote : Char := '\"'\n"
            'def marker : String := "text /- inside string"\n'
            "theorem safe_after_quote : True := trivial\n"
            "unsafe def must_still_be_caught : Nat := 1\n"
            "/- trailing block comment -/\n",
            encoding="utf-8",
        )
        warnings = scan_warnings(f)
        assert warnings == [{"line": 8, "pattern": "unsafe"}]

    def test_ignores_quoted_identifier_named_unsafe(self, tmp_path: Path) -> None:
        f = tmp_path / "quoted_ident.lean"
        f.write_text(
            "def «unsafe» : Nat := 1\ntheorem ok : True := trivial\n",
            encoding="utf-8",
        )
        assert scan_warnings(f) == []

    @pytest.mark.parametrize(
        "source, expected_substr",
        [
            ("public import Lean.Elab\n", "Lean.Elab"),
            ("meta import Lean.Elab\n", "Lean.Elab"),
            ("private import Lean.Meta\n", "Lean.Meta"),
            ("import all Lean.Elab\n", "Lean.Elab"),
            ("attribute [implemented_by myCheat] def f := 1\n", "implemented_by"),
            ("@[ implemented_by myCheat ] def f := 1\n", "implemented_by"),
            ("@[simp, local implemented_by myCheat] def f := 1\n", "implemented_by"),
            ('attribute [extern "c_fn"] def f := 1\n', "extern"),
            ("@[ scoped extern 4 myCheat ] def f := 1\n", "extern"),
            ("attribute [csimp] theorem t : True := trivial\n", "csimp"),
            ("@[simp,\n  implemented_by myCheat]\ndef f := 1\n", "implemented_by"),
            ("set_option /- comment -/ debug.skipKernelTC true\n", "debug."),
            ("set_option\n  debug.skipKernelTC true\n", "debug."),
            ("theorem bad : False := lcProof\n", "lcProof"),
            ("theorem bad : False := Lean.lcProof\n", "lcProof"),
            ("local\n  instance : Inhabited Nat := ⟨0⟩\n", "local instance"),
        ],
    )
    def test_catches_soundness_evasion_variants(
        self, tmp_path: Path, source: str, expected_substr: str
    ) -> None:
        f = tmp_path / "evasion.lean"
        f.write_text(source, encoding="utf-8")
        patterns = [w["pattern"] for w in scan_warnings(f)]
        assert any(expected_substr in p for p in patterns), (
            f"Expected {expected_substr!r} in {patterns!r} for {source!r}"
        )

    def test_reports_multiple_hazards_on_same_line(self, tmp_path: Path) -> None:
        f = tmp_path / "multi.lean"
        f.write_text(
            "@[implemented_by cheat] unsafe def foo : Nat := 1\n",
            encoding="utf-8",
        )
        warnings = scan_warnings(f)
        patterns = [w["pattern"] for w in warnings]
        assert warnings[0]["line"] == 1
        assert "unsafe" in patterns
        assert "implemented_by" in patterns

    def test_works_without_ripgrep(self, tmp_path: Path, monkeypatch) -> None:
        import subprocess

        def _forbid_subprocess(*_args, **_kwargs):
            raise AssertionError("scan_warnings should not depend on rg subprocess")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)
        f = tmp_path / "no_rg.lean"
        f.write_text("unsafe def foo : Nat := 1\n", encoding="utf-8")
        assert scan_warnings(f) == [{"line": 1, "pattern": "unsafe"}]
