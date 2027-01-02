"""Lean proof profiling via CLI trace output."""

import asyncio
import os
import platform
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from lean_lsp_mcp.models import LineProfile, ProofProfileResult
from lean_lsp_mcp.outline_utils import _strip_line_comment

_TRACE_RE = re.compile(r"^(\s*)\[([^\]]+)\]\s+\[([\d.]+)\]\s+(.+)$")
_ERROR_LINE_RE = re.compile(r"(?:^|: )error[(:]")
# Every trace message is prefixed with the status of the traced action: Lean's
# `TraceResult.toEmoji` renders success as U+2705, failure as U+274C and error
# as U+1F4A5, each followed by the variation selector U+FE0F. The prefix has to
# come off before a message can be compared against source text, or tested for
# a known lead such as "expected type:".
_TRACE_STATUS_RE = re.compile("^(?:\\u2705|\\u274c|\\U0001f4a5)\\ufe0f?\\s*")
_CUMULATIVE_RE = re.compile(r"^\s+(\S+(?:\s+\S+)*)\s+([\d.]+)(ms|s)$")
# Lean's declaration modifiers, and `@[...]` attribute lists (allowing one level
# of nested brackets, as in `@[aesop safe [constructors]]`).
_MODIFIERS = "private|public|protected|meta|noncomputable|unsafe|partial|nonrec"
_ATTRIBUTES = r"(?:@\[(?:[^\[\]]|\[[^\[\]]*\])*\]\s*)"
# The name stops before universe parameters (`foo.{u}`), binders and the type.
_DECL_RE = re.compile(
    rf"^\s*{_ATTRIBUTES}*(?:(?:{_MODIFIERS})\s+)*(theorem|lemma|def)\s+"
    r"([^\s.:({\[⦃]+(?:\.[^\s.:({\[⦃]+)*)"
)
_HEADER_RE = re.compile(r"^(import|open|set_option|universe|variable)\s")
# Commands that only set up the scope of what follows them: the namespace, the
# open names, the variables and options. `noncomputable section` and
# `@[expose] public section` are sections as well.
_SCOPE_RE = re.compile(
    rf"{_ATTRIBUTES}?(?:(?:public|noncomputable|meta)\s+)*section\b"
    r"|(?:namespace|end|open|variable|universe|set_option|include|omit)\b"
)
# `open Foo in`, `set_option ... in`: applies to the next command only.
_IN_RE = re.compile(r"\sin(?:\s|$)")
# Lines written above a declaration that belong to it: attributes and modifiers
# on lines of their own, and `... in` prefixes. It is matched against the line
# without its trailing `--` comment. (The doc comment is recognised separately.)
_LEAD_RE = re.compile(
    rf"(?:{_ATTRIBUTES}|(?:{_MODIFIERS})(?:\s+|$))+$"
    r"|(?:open|set_option|variable|include|omit|unseal)\b.*\sin$"
)
# The first line of a top-level command, including the doc comment, attributes,
# modifiers and `... in` prefixes that may be written before a declaration.
_COMMAND_RE = re.compile(
    rf"@\[|/--|/-!|#[a-z]|(?:{_MODIFIERS}|scoped|local)(?:\s|$)|scoped\["
    r"|(?:theorem|lemma|def|abbrev|instance|example|axiom|opaque|structure|class"
    r"|inductive|coinductive|mutual|deriving|initialize|builtin_initialize|end"
    r"|namespace|section|open|export|variable|universe|set_option|attribute"
    r"|include|omit|seal|unseal|notation|infix|infixl|infixr|prefix|postfix"
    r"|macro|macro_rules|syntax|elab|elab_rules|declare_syntax_cat|add_decl_doc"
    r"|grind_pattern|unif_hint|run_cmd|run_elab|run_meta|alias|irreducible_def"
    r"|initialize_simps_projections|library_note)\b"
)
# Characters that continue a Lean name: `\w` covers letters, digits, `_` and
# subscripts, and Lean also allows `'`, `!` and `?` after the first character.
_NAME_CHAR = r"[\w'!?]"
# `file:line:col: error: unexpected token ...`, `... error: unterminated comment`
_PARSE_ERROR_RE = re.compile(r"error: (?:unexpected|unterminated) ")
_COMMENT_TOKEN_RE = re.compile(r"/-|-/|--")
_SKIP_CATEGORIES = {"import", "initialization", "parsing", "interpretation", "linting"}


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _comment_depth(line: str, depth: int) -> int:
    """Block comment nesting depth after ``line``, given the depth before it.

    Lean's block comments nest, as when a module doc shows an example that has
    doc comments in it. Outside a block comment `--` starts a line comment, so a
    `/-` after it opens nothing; inside one it means nothing, and `--/` closes
    the comment.
    """
    pos = 0
    while match := _COMMENT_TOKEN_RE.search(line, pos):
        token, pos = match.group(), match.end()
        if token == "/-":
            depth += 1
        elif token == "-/":
            depth = max(depth - 1, 0)
        elif not depth:
            break
        else:
            pos = match.start() + 1
    return depth


def _find_header_end(lines: list[str], indent: int) -> int:
    """Find where imports/header ends and declarations begin.

    The doc comment and other lines that belong to the first declaration are
    left out of the header. A line indented deeper than the theorem (``indent``)
    that starts with an attribute or modifier is a structure field, such as
    `protected le_refl : ...`, and does not end the header.
    """
    header_end, depth = 0, 0
    for i, line in enumerate(lines):
        s = line.strip()
        depth = _comment_depth(line, depth)
        if depth or not s or s.startswith("--") or _HEADER_RE.match(line):
            header_end = i + 1
        elif _SCOPE_RE.match(s):
            header_end = i + 1
        elif _DECL_RE.match(line) or (
            _indent(line) <= indent
            and s.startswith(("@[", "private ", "protected ", "mutual"))
        ):
            return _find_command_start(lines, i)
        else:
            header_end = i + 1
    return header_end


def _find_command_start(lines: list[str], decl: int) -> int:
    """Find the first line of the declaration at index ``decl``.

    That is its doc comment, attributes, modifiers and `... in` prefixes, when
    they are written on lines above it.
    """
    start: int | None = None
    depth = 0
    for i in range(decl):
        s = lines[i].strip()
        outer, depth = depth, _comment_depth(lines[i], depth)
        if outer or not s or s.startswith("--"):
            continue
        # A comment on lines of its own (no code after it): a doc comment starts
        # what leads up to a declaration, any other comment is skipped.
        if s.startswith("/-") and (
            depth or not _strip_line_comment(s.rsplit("-/", 1)[1]).strip()
        ):
            if s.startswith("/--") and start is None:
                start = i
        elif not _LEAD_RE.match(_strip_line_comment(s)):
            start = None  # other code ends what leads up to a declaration
        elif start is None:
            start = i
    return decl if start is None else start


def _find_theorem_end(lines: list[str], start: int) -> int:
    """Find where theorem ends: the next top-level command, or EOF.

    Lines indented deeper than the theorem are its proof, even when they look
    like commands (the `open ... in` tactic), and commented-out code is skipped.
    """
    indent, depth = _indent(lines[start]), _comment_depth(lines[start], 0)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        outer, depth = depth, _comment_depth(line, depth)
        if not outer and _indent(line) <= indent and _COMMAND_RE.match(line.strip()):
            return i
    return len(lines)


def _scope_commands(lines: list[str], begin: int, end: int) -> list[str]:
    """Collect the scope commands in ``lines[begin:end]``.

    They decide the theorem's namespace and what its names resolve to. Left out
    are declarations with their proofs, comments, `mutual` blocks (whose `end`
    closes no scope) and `... in` commands, which only apply to the next command.
    """
    commands: list[list[str]] = []
    depth, in_mutual = 0, False
    cont: int | None = None  # indentation of a command that may span lines
    for line in lines[begin:end]:
        s = line.strip()
        outer, depth = depth, _comment_depth(line, depth)
        if outer or not s or s.startswith(("/-", "--")):
            continue  # a multi-line `variable` may have comments or gaps inside
        if cont is not None and _indent(line) > cont and not _COMMAND_RE.match(s):
            commands[-1].append(line)
        elif in_mutual:
            in_mutual, cont = not re.match(r"end\b", s), None
        elif re.match(r"mutual\b", s):
            in_mutual, cont = True, None
        elif _SCOPE_RE.match(s):
            commands.append([line])
            multiline = s.startswith(("variable", "open", "include", "omit"))
            cont = _indent(line) if multiline else None
        else:
            cont = None
    return [
        ln
        for c in commands
        if not _IN_RE.search(" ".join(_strip_line_comment(x) for x in c))
        for ln in c
    ]


def _extract_theorem_source(lines: list[str], target_line: int) -> tuple[str, str, int]:
    """Extract imports/header + scope commands + single theorem.

    Returns (source, name, theorem_start_in_source).
    """
    decl = target_line - 1
    m = _DECL_RE.match(lines[decl])
    if not m:
        raise ValueError(f"No theorem/lemma/def at line {target_line}")

    start = _find_command_start(lines, decl)
    header_end = min(_find_header_end(lines, _indent(lines[decl])), start)
    theorem_end = _find_theorem_end(lines, decl)

    # The namespace, section, open and variable commands between the header and
    # the theorem are replayed, so its names resolve as they do in the file.
    context = lines[:header_end] + [""] + _scope_commands(lines, header_end, start)
    source = context + lines[start:theorem_end]
    # `_root_.foo` declares `foo`, which is the name the trace shows.
    name = m.group(2).removeprefix("_root_.")
    return "\n".join(source) + "\n", name, len(context) + decl - start + 1


def _scan_profile_output(
    output: str,
    *,
    theorem_name: str | None = None,
) -> tuple[
    list[str],
    list[tuple[int, str, float, str]],
    dict[str, float],
    float,
]:
    """Single-pass scan of ``lean --profile`` output.

    When *theorem_name* is provided, only traces inside the target theorem's
    ``Elab.definition.value`` block are materialized (while still recording
    ``Elab.async`` total timings and ``cumulative`` profiling times), avoiding
    allocating thousands of trace tuples for unrelated declarations and nested
    sub-steps.
    """
    errors: list[str] = []
    traces: list[tuple[int, str, float, str]] = []
    cumulative: dict[str, float] = {}
    in_cumulative = False
    name_re = (
        re.compile(rf"(?<!{_NAME_CHAR}){re.escape(theorem_name)}(?!{_NAME_CHAR})")
        if theorem_name is not None
        else None
    )
    in_value = False
    done = False
    value_depth = 0
    async_total = 0.0

    trace_match = _TRACE_RE.match
    cum_match = _CUMULATIVE_RE.match
    err_search = _ERROR_LINE_RE.search

    for line in output.splitlines():
        if "error" in line and err_search(line):
            errors.append(line.strip())
        if not in_cumulative:
            if "[" in line and (m := trace_match(line)):
                indent, cls, time_s, msg = m.groups()
                depth = len(indent) // 2
                ms = float(time_s) * 1000
                if name_re is None:
                    traces.append((depth, cls, ms, msg))
                elif done:
                    if (
                        cls == "Elab.async"
                        and "proof of" in msg
                        and name_re.search(msg)
                    ):
                        if ms > async_total:
                            async_total = ms
                elif in_value:
                    if depth <= value_depth:
                        in_value = False
                        done = True
                        if (
                            cls == "Elab.async"
                            and "proof of" in msg
                            and name_re.search(msg)
                        ):
                            if ms > async_total:
                                async_total = ms
                    elif cls == "Elab.definition.value" and name_re.search(msg):
                        traces.append((depth, cls, ms, msg))
                    elif cls == "Elab.step":
                        traces.append((depth, cls, ms, msg))
                elif cls == "Elab.definition.value" and name_re.search(msg):
                    in_value = True
                    value_depth = depth
                    traces.append((depth, cls, ms, msg))
                elif cls == "Elab.async" and "proof of" in msg and name_re.search(msg):
                    if ms > async_total:
                        async_total = ms
            elif "cumulative profiling times:" in line:
                in_cumulative = True
        elif m := cum_match(line):
            cat, val, unit = m.groups()
            cumulative[cat] = float(val) * (1000 if unit == "s" else 1)

    return errors, traces, cumulative, async_total


def _parse_output(
    output: str,
) -> tuple[list[tuple[int, str, float, str]], dict[str, float]]:
    """Parse trace output into (traces, cumulative). Traces are (depth, cls, ms, msg)."""
    _, traces, cumulative, _ = _scan_profile_output(output)
    return traces, cumulative


def _build_proof_items(
    source_lines: list[str], proof_start: int
) -> list[tuple[int, str, bool]]:
    """Build list of (line_no, content, is_bullet) for proof lines."""
    items = []
    for i in range(proof_start, len(source_lines)):
        s = source_lines[i].strip()
        if s and not s.startswith("--"):
            is_bullet = s[0] in "·*-"
            items.append((i + 1, s.lstrip("·*- \t"), is_bullet))
    return items


def _match_line(
    tactic: str, is_bullet: bool, items: list[tuple[int, str, bool]], used: set[int]
) -> int | None:
    """Find matching source line for a tactic trace. Returns line number or None."""
    for ln, content, src_bullet in items:
        if ln in used:
            continue
        if is_bullet and src_bullet:
            return ln
        if (
            not is_bullet
            and content
            and (tactic.startswith(content[:25]) or content.startswith(tactic[:25]))
        ):
            return ln
    return None


def _first_unused(
    bucket: list[tuple[int, int]], used: set[int]
) -> tuple[int, int] | None:
    """Return the first ``(item_idx, line_no)`` not in *used*, trimming used entries in place."""
    idx = 0
    n = len(bucket)
    while idx < n and bucket[idx][1] in used:
        idx += 1
    if idx:
        del bucket[:idx]
    return bucket[0] if bucket else None


class _ProofLineMatcher:
    """Indexed matcher preserving exact ``_match_line`` semantics in O(1) amortized lookups.

    For non-empty ``content`` and ``tactic``:
      - Exact/prefix-25 hits are checked first in a single dict lookup (the common
        case where the trace tactic matches the source tactic line verbatim).
      - Remaining ``tactic.startswith(content)`` candidates (``len(content) < 25``)
        are checked only for the distinct lengths present in ``proof_items``.
      - ``content.startswith(tactic[:25])`` matches via ``_prefix_by_len[len(tactic)]``
        when ``len(tactic) < 25`` or ``_prefix_25`` when ``len(tactic) >= 25``.
    Ties are broken by original ``proof_items`` order, matching ``_match_line`` exactly.
    """

    def __init__(self, items: list[tuple[int, str, bool]]) -> None:
        self._bullet_lines: list[int] = []
        self._bullet_pos = 0
        self._non_empty_non_bullet: list[int] = []
        self._first_non_bullet_pos = 0
        # Maps exact content (len <= 25) or content[:25] (len > 25) -> bucket of (item_idx, ln).
        # For len < 25, exact content implies content.startswith(tactic[:25]) whenever
        # tactic.startswith(content) is true, so one dict covers both conditions.
        self._by_prefix25: dict[str, list[tuple[int, int]]] = {}
        # Maps length k (1..24) -> {content[:k]: [entries with len(content) >= k]}.
        self._prefix_by_len: dict[int, dict[str, list[tuple[int, int]]]] = {}
        # Maps length k (1..24) -> {content: [entries with len(content) == k]}.
        self._exact_by_len: dict[int, dict[str, list[tuple[int, int]]]] = {}

        for item_idx, (ln, content, is_bullet) in enumerate(items):
            if is_bullet:
                self._bullet_lines.append(ln)
            if not content:
                continue
            self._non_empty_non_bullet.append(ln)
            entry = (item_idx, ln)
            content_len = len(content)
            key25 = content if content_len <= 25 else content[:25]
            bucket25 = self._by_prefix25.get(key25)
            if bucket25 is None:
                self._by_prefix25[key25] = [entry]
            else:
                bucket25.append(entry)

            if content_len <= 24:
                by_exact = self._exact_by_len.get(content_len)
                if by_exact is None:
                    by_exact = {}
                    self._exact_by_len[content_len] = by_exact
                exact_bucket = by_exact.get(content)
                if exact_bucket is None:
                    by_exact[content] = [entry]
                else:
                    exact_bucket.append(entry)

            for k in range(1, min(25, content_len)):
                by_prefix = self._prefix_by_len.get(k)
                if by_prefix is None:
                    by_prefix = {}
                    self._prefix_by_len[k] = by_prefix
                key = content[:k]
                bucket = by_prefix.get(key)
                if bucket is None:
                    by_prefix[key] = [entry]
                else:
                    bucket.append(entry)

    def match(self, tactic: str, is_bullet: bool, used: set[int]) -> int | None:
        if is_bullet:
            bullets = self._bullet_lines
            pos = self._bullet_pos
            n = len(bullets)
            while pos < n and bullets[pos] in used:
                pos += 1
            self._bullet_pos = pos
            return bullets[pos] if pos < n else None

        if not tactic:
            lines = self._non_empty_non_bullet
            pos = self._first_non_bullet_pos
            n = len(lines)
            while pos < n and lines[pos] in used:
                pos += 1
            self._first_non_bullet_pos = pos
            return lines[pos] if pos < n else None

        best_idx: int | None = None
        best_ln: int | None = None

        tactic_len = len(tactic)
        key = tactic if tactic_len <= 25 else tactic[:25]
        bucket = self._by_prefix25.get(key)
        if bucket:
            cand = _first_unused(bucket, used)
            if cand is not None:
                best_idx, best_ln = cand
                if best_idx == 0:
                    return best_ln

        if tactic_len < 25:
            by_prefix = self._prefix_by_len.get(tactic_len)
            if by_prefix:
                p_bucket = by_prefix.get(tactic)
                if p_bucket:
                    cand = _first_unused(p_bucket, used)
                    if cand is not None and (best_idx is None or cand[0] < best_idx):
                        best_idx, best_ln = cand
                        if best_idx == 0:
                            return best_ln

        if self._exact_by_len:
            limit = 25 if tactic_len >= 25 else tactic_len
            for k, by_exact in self._exact_by_len.items():
                if k > limit:
                    continue
                exact_bucket = by_exact.get(tactic[:k])
                if exact_bucket:
                    cand = _first_unused(exact_bucket, used)
                    if cand is not None and (best_idx is None or cand[0] < best_idx):
                        best_idx, best_ln = cand
                        if best_idx == 0:
                            return best_ln

        return best_ln


_OK_PREFIX = "\u2705\ufe0f "
_FAIL_PREFIX = "\u274c\ufe0f "
_ERROR_PREFIX = "\U0001f4a5\ufe0f "


def _strip_trace_status(msg: str) -> str:
    """Strip leading status emoji + optional variation selector from first line of *msg*."""
    if msg.startswith(_OK_PREFIX):
        rest = msg[3:]
        nl = rest.find("\n")
        return (rest if nl == -1 else rest[:nl]).strip()
    if msg.startswith(_FAIL_PREFIX):
        rest = msg[3:]
        nl = rest.find("\n")
        return (rest if nl == -1 else rest[:nl]).strip()
    if msg.startswith(_ERROR_PREFIX):
        rest = msg[3:]
        nl = rest.find("\n")
        return (rest if nl == -1 else rest[:nl]).strip()
    nl = msg.find("\n")
    head = (msg if nl == -1 else msg[:nl]).strip()
    if head:
        first = head[0]
        if first == "\u2705" or first == "\u274c" or first == "\U0001f4a5":
            head = head[1:]
            if head.startswith("\ufe0f"):
                head = head[1:]
            head = head.lstrip()
    return head


def _extract_line_times(
    traces: list[tuple[int, str, float, str]],
    name: str,
    proof_items: list[tuple[int, str, bool]],
) -> tuple[dict[int, float], float]:
    """Extract per-line timing from traces."""
    line_times: dict[int, float] = defaultdict(float)
    total, value_depth, in_value, tactic_depth = 0.0, 0, False, None
    # Traces show the full name (`Foo.bar'`); `\b` would not end it after `'`.
    name_re = re.compile(rf"(?<!{_NAME_CHAR}){re.escape(name)}(?!{_NAME_CHAR})")
    used: set[int] = set()
    matcher = _ProofLineMatcher(proof_items)
    match_line = matcher.match
    ok_prefix = _OK_PREFIX

    for depth, cls, ms, msg in traces:
        if cls == "Elab.definition.value" and name_re.search(msg):
            in_value, value_depth, total = True, depth, ms
        elif cls == "Elab.async" and "proof of" in msg and name_re.search(msg):
            total = max(total, ms)
        elif in_value:
            if depth <= value_depth:
                break
            if cls == "Elab.step":
                if msg.startswith(ok_prefix):
                    rest = msg[3:]
                    nl = rest.find("\n")
                    head = (rest if nl == -1 else rest[:nl]).strip()
                else:
                    head = _strip_trace_status(msg)
                # A step whose message is only the status prefix carries no
                # tactic: those are the wrappers Lean emits around a tactic
                # block. Skipping them before the depth is fixed is what lets
                # the first real tactic set it, and stops an empty message from
                # matching an arbitrary line (`content.startswith("")` is true
                # for every line, and a bullet is matched on position alone).
                if head and not head.startswith("expected type:"):
                    tactic_depth = tactic_depth or depth
                    if depth == tactic_depth:
                        tactic = head.lstrip("·*- \t")
                        if ln := match_line(tactic, not tactic, used):
                            line_times[ln] += ms
                            used.add(ln)

    return dict(line_times), total


def _filter_categories(cumulative: dict[str, float]) -> dict[str, float]:
    """Filter to relevant categories >= 1ms."""
    return {
        k: round(v, 1)
        for k, v in sorted(cumulative.items(), key=lambda x: -x[1])
        if k not in _SKIP_CATEGORIES and v >= 1.0
    }


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Kill an entire process group. No-op if already dead.

    Windows has no POSIX process groups and no os.killpg/os.getpgid, so
    killing the process itself is the available equivalent there.  Same
    branch Repl.close uses for this cleanup.
    """
    try:
        if platform.system() != "Windows":
            os.killpg(os.getpgid(proc.pid), 9)
        else:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass


async def _run_lean_profile(file_path: Path, project_path: Path, timeout: float) -> str:
    """Run lean --profile, return output.

    Uses start_new_session so lake/elan/lean share a process group that we
    can kill as a unit.  Without this, lean survives as an orphan (~2.5 GB).
    """
    proc = await asyncio.create_subprocess_exec(
        "lake",
        "env",
        "lean",
        "--profile",
        "-Dtrace.profiler=true",
        "-Dtrace.profiler.threshold=0",
        str(file_path.resolve()),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=project_path.resolve(),
        env=os.environ.copy(),
        start_new_session=True,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return stdout.decode("utf-8", errors="replace")
    except asyncio.TimeoutError:
        raise TimeoutError(f"Profiling timed out after {timeout}s")
    finally:
        _kill_process_group(proc)


def _find_proof_start(source_lines: list[str], start: int = 0) -> int:
    """Find line after ':= by' in source, searching from index ``start``."""
    for i in range(start, len(source_lines)):
        line = source_lines[i]
        if ":= by" in line or line.rstrip().endswith(" by"):
            return i + 1
    raise ValueError("No 'by' proof found in theorem")


async def profile_theorem(
    file_path: Path,
    theorem_line: int,
    project_path: Path,
    timeout: float = 60.0,
    top_n: int = 5,
) -> ProofProfileResult:
    """Profile a theorem via `lean --profile`. Returns per-line timing data."""
    lines = file_path.read_text(encoding="utf-8").splitlines()
    if not (0 < theorem_line <= len(lines)):
        raise ValueError(f"Line {theorem_line} out of range")

    source, name, src_start = _extract_theorem_source(lines, theorem_line)
    source_lines = source.splitlines()
    line_offset = theorem_line - src_start
    # Search from the theorem itself: a header line or the theorem's doc comment
    # can also end in " by".
    proof_start = _find_proof_start(source_lines, src_start - 1)
    proof_items = _build_proof_items(source_lines, proof_start)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=project_path, delete=False, encoding="utf-8"
    ) as f:
        f.write(source)
        temp_path = Path(f.name)

    try:
        output = await _run_lean_profile(temp_path, project_path, timeout)
    finally:
        temp_path.unlink(missing_ok=True)

    # The extracted snippet contains only the header, the scope commands and
    # the target theorem; a reference to anything else in the original file
    # fails to elaborate.
    # Partial elaboration still emits timing traces, so a compile error must
    # invalidate the profile outright — never report timings for a broken
    # snippet as a valid result.
    # Lean error lines: `file:line:col: error: msg` or (>= 4.30 named
    # classes) `file:line:col: error(lean.unknownIdentifier): msg`.
    errors, traces, cumulative, async_total = _scan_profile_output(
        output, theorem_name=name
    )
    if errors:
        # A snippet that does not parse was cut wrongly, uses notation or
        # syntax declared elsewhere in the file, or comes from a file that does
        # not parse itself. Missing same-file lemmas and definitions are not
        # the cause, so the hint below would mislead.
        if any(_PARSE_ERROR_RE.search(e) for e in errors):
            raise ValueError(
                "Profiled snippet failed to parse (the theorem could not be "
                "extracted from the file on its own, or it uses notation or "
                "syntax declared elsewhere in the file): " + " | ".join(errors[:5])
            )
        raise ValueError(
            "Profiled snippet failed to compile (the theorem is extracted "
            "with only the file's header and the namespace, section, open and "
            "variable commands before it; same-file dependencies are not "
            "included): " + " | ".join(errors[:5])
        )

    line_times, total = _extract_line_times(traces, name, proof_items)
    total = max(total, async_total)

    top_lines = sorted(
        [(ln, ms) for ln, ms in line_times.items() if ms >= total * 0.01],
        key=lambda x: -x[1],
    )[:top_n]

    return ProofProfileResult(
        ms=round(total, 1),
        lines=[
            LineProfile(
                line=ln + line_offset,
                ms=round(ms, 1),
                text=source_lines[ln - 1].strip()[:60]
                if ln <= len(source_lines)
                else "",
            )
            for ln, ms in top_lines
        ],
        categories=_filter_categories(cumulative),
    )
