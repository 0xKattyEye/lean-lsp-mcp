"""Theorem verification: axiom checking + source scanning."""

from __future__ import annotations

import re
from pathlib import Path

# Patterns that may affect soundness - all warnings, caller decides risk.
# Each entry is (label, compiled regex) matched against Lean source after
# comments, string/char literals, and «...» escaped identifiers are blanked out
# (preserving line numbers).
_WARNING_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("set_option debug", re.compile(r"\bset_option\s+debug\.[A-Za-z0-9_.]*")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("lcProof", re.compile(r"\blcProof\b")),
    ("opaque", re.compile(r"\bopaque\b")),
    ("local instance", re.compile(r"\blocal\s+instance\b")),
    ("local notation", re.compile(r"\blocal\s+notation\b")),
    ("local macro_rules", re.compile(r"\blocal\s+macro_rules\b")),
    ("scoped notation", re.compile(r"\bscoped\s+notation\b")),
    ("scoped instance", re.compile(r"\bscoped\s+instance\b")),
    (
        "import Lean.Elab",
        re.compile(
            r"\b(?:(?:public|private|meta)\s+)?import\s+(?:all\s+)?(Lean\.Elab)\b"
        ),
    ),
    (
        "import Lean.Meta",
        re.compile(
            r"\b(?:(?:public|private|meta)\s+)?import\s+(?:all\s+)?(Lean\.Meta)\b"
        ),
    ),
)

_ATTR_BLOCK_RE = re.compile(r"(?:attribute\s*\[|@\[)[^\]]*")
_ATTR_HAZARD_RE = re.compile(r"\b(implemented_by|extern|csimp)\b")

_WARNING_PATTERNS: list[str] = [
    *(pattern.pattern for _, pattern in _WARNING_SPECS),
    r"(?:attribute\s*\[|@\[)[^\]]*?\b(?:implemented_by|extern|csimp)\b",
]

# Matches Lean lexical elements left-to-right so `/-` inside a string, char
# literal, line comment, or `«...»` is never mistaken for a block comment.
_LEX_ALL_RE = re.compile(
    r"(?P<block_open>/-)"
    r"|(?P<line_comment>--[^\n]*)"
    r'|(?P<raw_string>(?<![A-Za-z0-9_\'])r(?P<hashes>#+)"[\s\S]*?"(?P=hashes))'
    r'|(?P<string>"(?:[^"\\\n]|\\[\s\S])*"?)'
    r"|(?P<char>(?<![A-Za-z0-9_'])'(?:[^'\\\n]|\\(?:[^xu]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}))')"
    r"|(?P<quoted_ident>«[^»\n]*»?)"
)
_AXIOMS_RE = re.compile(r"depends on axioms:\s*\[(.*?)\]")


def _blank_preserving_newlines(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def _strip_lean_comments_and_strings(text: str) -> str:
    """Blank out Lean comments, strings, chars, and escaped names, preserving lines."""
    if not any(ch in text for ch in ("-", '"', "'", "«")):
        return text
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _LEX_ALL_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        start = match.start()
        if start > pos:
            out.append(text[pos:start])
        if match.lastgroup == "block_open":
            depth = 1
            j = match.end()
            while j < n and depth > 0:
                if text.startswith("/-", j):
                    depth += 1
                    j += 2
                elif text.startswith("-/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append(_blank_preserving_newlines(text[start:j]))
            pos = j
        else:
            out.append(_blank_preserving_newlines(match.group(0)))
            pos = match.end()
    return "".join(out)


def parse_axioms(diagnostics: list[dict]) -> list[str]:
    """Extract unique axiom names from #print axioms info diagnostics."""
    axioms: list[str] = []
    seen: set[str] = set()
    for diag in diagnostics:
        if diag.get("severity") != 3:  # info
            continue
        msg = diag.get("message", "").replace("\n", " ")
        if m := _AXIOMS_RE.search(msg):
            for part in m.group(1).split(","):
                name = part.strip()
                if name and name not in seen:
                    seen.add(name)
                    axioms.append(name)
    return axioms


# The three axioms all of Mathlib rests on. Anything else changes what a
# `#print axioms` result means, and the flat list alone does not say so.
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# `sorry` leaves this behind: the theorem is not proved at all.
_INCOMPLETE_AXIOMS = frozenset({"sorryAx"})

# `native_decide` discharges a goal by running compiled code, so the result
# rests on the compiler and the runtime rather than on the kernel.
_NATIVE_AXIOMS = frozenset({"Lean.ofReduceBool", "Lean.trustCompiler"})
# Recent Lean versions generate a per-declaration axiom for native_decide
# (Lean.Meta.nativeEqTrue) instead of using the older global axiom.
_NATIVE_DECIDE_AXIOM = re.compile(r"(?:^|\.)_native\.native_decide\.ax(?:_\d+)*$")


def classify_axioms(axioms: list[str]) -> tuple[str, list[str]]:
    """Summarise an axiom list as a trust verdict plus the axioms behind it.

    The verdict is the worst case present, because that is what bounds what
    the theorem is worth: an incomplete proof cannot be redeemed by the rest
    of the list being ordinary.
    """
    non_standard = [axiom for axiom in axioms if axiom not in STANDARD_AXIOMS]

    if any(axiom in _INCOMPLETE_AXIOMS for axiom in axioms):
        return "incomplete", non_standard
    if any(
        axiom in _NATIVE_AXIOMS or _NATIVE_DECIDE_AXIOM.search(axiom)
        for axiom in axioms
    ):
        return "native", non_standard
    if non_standard:
        return "custom", non_standard
    return "standard", non_standard


def check_axiom_errors(diagnostics: list[dict]) -> str | None:
    """Return joined error messages if any, else None."""
    errors = [d.get("message", "") for d in diagnostics if d.get("severity") == 1]
    return "; ".join(errors) if errors else None


def scan_warnings(file_path: Path) -> list[dict[str, int | str]]:
    """Scan a Lean file for suspicious soundness patterns. Returns [{line, pattern}]."""
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    stripped = _strip_lean_comments_and_strings(content)
    hits: list[tuple[int, int, str]] = []
    for _, pattern in _WARNING_SPECS:
        for match in pattern.finditer(stripped):
            start = match.start(1) if match.lastindex else match.start()
            line_no = stripped.count("\n", 0, start) + 1
            col = start - (stripped.rfind("\n", 0, start) + 1)
            hits.append((line_no, col, " ".join(match.group(0).split())))

    for block in _ATTR_BLOCK_RE.finditer(stripped):
        for attr_match in _ATTR_HAZARD_RE.finditer(
            stripped, block.start(), block.end()
        ):
            start = attr_match.start()
            line_no = stripped.count("\n", 0, start) + 1
            col = start - (stripped.rfind("\n", 0, start) + 1)
            hits.append((line_no, col, attr_match.group(0)))

    hits.sort(key=lambda item: (item[0], item[1]))
    return [{"line": line_no, "pattern": text} for line_no, _, text in hits]
