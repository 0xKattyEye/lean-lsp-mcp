from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from lean_lsp_mcp import config

if sys.version_info >= (3, 11):
    import tomllib as _tomllib
else:
    _tomllib = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_LAKEFILE_NAMES = ("lakefile.lean", "lakefile.toml")
_STDLIB_DISPLAY_ROOT = ".lean-stdlib"
_TOML_LEAN_SRCDIR_RE = re.compile(
    r'^\s*srcDir\s*=\s*(?:"((?:[^"\\]|\\.)*)"|\'([^\']*)\')\s*$'
)
_LEAN_SRCDIR_RE = re.compile(
    r'\bsrcDir\s*:=\s*(?P<path>"(?:[^"\\]|\\.)*"(?:\s*/\s*"(?:[^"\\]|\\.)*")*)'
)
_LEAN_STRING_LITERAL_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class AllowedPathRoot:
    root: Path
    display_prefix: str


@dataclass(frozen=True)
class LeanPathPolicy:
    project_root: Path
    allowed_roots: tuple[AllowedPathRoot, ...]
    stdlib_root: Path | None = None

    def _resolve_allowed_path(
        self, path: Path | str
    ) -> tuple[Path, AllowedPathRoot | None]:
        candidate = Path(path).resolve(strict=False)
        for allowed in self.allowed_roots:
            if candidate.is_relative_to(allowed.root):
                return candidate, allowed
        return candidate, None

    def contains(self, path: Path | str) -> bool:
        _, allowed = self._resolve_allowed_path(path)
        return allowed is not None

    def validate_path(self, path: Path | str) -> Path:
        candidate, allowed = self._resolve_allowed_path(path)
        if allowed is None:
            raise ValueError(
                f"Path '{candidate}' is outside the active Lean project, dependencies, and stdlib roots."
            )
        return candidate

    def display_path(self, path: Path | str) -> str:
        candidate, allowed = self._resolve_allowed_path(path)
        if allowed is None:
            raise ValueError(
                f"Path '{candidate}' is outside the active Lean project, dependencies, and stdlib roots."
            )
        relative = candidate.relative_to(allowed.root)
        if not relative.parts:
            return allowed.display_prefix or "."
        relative_text = relative.as_posix()
        if not allowed.display_prefix:
            return relative_text
        return f"{allowed.display_prefix}/{relative_text}"

    def client_relative_path(self, path: Path | str) -> str:
        candidate = self.validate_path(path)
        return os.path.relpath(candidate, self.project_root)


def valid_lean_project_path(path: Path | str) -> bool:
    path_obj = Path(path).expanduser()
    try:
        resolved = path_obj.resolve(strict=True)
    except (FileNotFoundError, OSError):
        return False

    if not resolved.is_dir():
        return False
    if not (resolved / "lean-toolchain").is_file():
        return False
    return any((resolved / name).is_file() for name in _LAKEFILE_NAMES)


def require_lean_project_path(path: Path | str) -> Path:
    path_obj = Path(path).expanduser()
    try:
        resolved = path_obj.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"Lean project path '{path}' does not exist.") from exc
    except OSError as exc:
        raise ValueError(f"Lean project path '{path}' is invalid: {exc}") from exc

    if not valid_lean_project_path(resolved):
        raise ValueError(
            f"Lean project path '{resolved}' must contain `lean-toolchain` and either `lakefile.lean` or `lakefile.toml`."
        )
    return resolved


@lru_cache(maxsize=16)
def _stdlib_src_root(project_root: str) -> Path | None:
    try:
        completed = subprocess.run(
            ["lean", "--print-prefix"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=project_root,
            check=False,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    prefix = completed.stdout.strip()
    if not prefix:
        return None

    candidate = (Path(prefix).expanduser() / "src").resolve(strict=False)
    if candidate.exists():
        return candidate
    return None


def _external_display_prefix(project_root: Path, allowed_root: Path) -> str:
    try:
        rel = os.path.relpath(allowed_root, project_root)
    except ValueError:
        return allowed_root.as_posix()
    return Path(rel).as_posix()


def _strip_lean_comments_keep_strings(text: str) -> str:
    """Replace Lean ``--`` and nested ``/- ... -/`` comments with spaces while preserving strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        if block_depth > 0:
            if text.startswith("/-", i):
                block_depth += 1
                out.append("  ")
                i += 2
            elif text.startswith("-/", i):
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(text[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_string = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif text.startswith("/-", i):
            block_depth = 1
            out.append("  ")
            i += 2
        elif text.startswith("--", i):
            nl = text.find("\n", i)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _unescape_lean_string(raw: str) -> str | None:
    """Decode simple Lean string escapes used in path literals."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            return None
        nxt = raw[i + 1]
        if nxt in ('"', "\\", "/"):
            out.append(nxt)
            i += 2
        elif nxt == "n":
            out.append("\n")
            i += 2
        elif nxt == "t":
            out.append("\t")
            i += 2
        else:
            return None
    return "".join(out)


def _extract_toml_src_dirs_fallback(text: str) -> list[str]:
    """Python 3.10 fallback extractor for ``srcDir`` entries in ``lakefile.toml``."""
    src_dirs: list[str] = []
    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.split("#", 1)[0].strip()
            continue
        if section and section not in {
            "[package]",
            "[[lean_lib]]",
            "[[lean_exe]]",
        }:
            continue
        # Strip trailing # comment outside quotes.
        in_quote: str | None = None
        escaped = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if in_quote == '"':
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_quote = None
            elif in_quote == "'":
                if ch == "'":
                    in_quote = None
            else:
                if ch in ('"', "'"):
                    in_quote = ch
                elif ch == "#":
                    cut = idx
                    break
        cleaned = line[:cut].strip()
        if m := _TOML_LEAN_SRCDIR_RE.match(cleaned):
            val = m.group(1) if m.group(1) is not None else m.group(2)
            if val.strip():
                src_dirs.append(val)
    return src_dirs


def _extract_lakefile_toml_src_dirs(lakefile: Path) -> list[str]:
    try:
        text = lakefile.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []

    if _tomllib is not None:
        try:
            data = _tomllib.loads(text)
        except Exception:
            logger.warning(
                "Failed to parse %s while discovering Lake srcDir entries.", lakefile
            )
            return []
        src_dirs: list[str] = []
        if isinstance(data.get("srcDir"), str) and data["srcDir"].strip():
            src_dirs.append(data["srcDir"])
        for section_name in ("lean_lib", "lean_exe"):
            entries = data.get(section_name)
            if isinstance(entries, list):
                for entry in entries:
                    if (
                        isinstance(entry, dict)
                        and isinstance(entry.get("srcDir"), str)
                        and entry["srcDir"].strip()
                    ):
                        src_dirs.append(entry["srcDir"])
        return src_dirs

    return _extract_toml_src_dirs_fallback(text)


def _extract_lakefile_lean_src_dirs(lakefile: Path) -> list[str]:
    try:
        text = lakefile.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []

    stripped = _strip_lean_comments_keep_strings(text)
    src_dirs: list[str] = []
    for match in _LEAN_SRCDIR_RE.finditer(stripped):
        literals = _LEAN_STRING_LITERAL_RE.findall(match.group("path"))
        parts: list[str] = []
        valid = True
        for lit in literals:
            decoded = _unescape_lean_string(lit)
            if decoded is None:
                valid = False
                break
            parts.append(decoded)
        if valid and parts:
            joined = str(Path(*parts)) if len(parts) > 1 else parts[0]
            if joined.strip():
                src_dirs.append(joined)
    return src_dirs


def _discover_lake_src_dirs(project_root: Path) -> list[Path]:
    """Return existing directory roots declared via ``srcDir`` in the project lakefile."""
    raw_dirs: list[str] = []
    toml_path = project_root / "lakefile.toml"
    lean_path = project_root / "lakefile.lean"
    if toml_path.is_file():
        raw_dirs.extend(_extract_lakefile_toml_src_dirs(toml_path))
    if lean_path.is_file():
        raw_dirs.extend(_extract_lakefile_lean_src_dirs(lean_path))

    discovered: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_dirs:
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = project_root / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError):
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)
    return discovered


def build_lean_path_policy(
    project_root: Path | str,
    *,
    extra_allowed_paths: Sequence[Path | str] | None = None,
    include_lake_src_dirs: bool | None = None,
) -> LeanPathPolicy:
    resolved_root = require_lean_project_path(project_root)
    allowed_roots: list[AllowedPathRoot] = [AllowedPathRoot(resolved_root, "")]
    seen_roots: set[Path] = {resolved_root}

    packages_root = resolved_root / ".lake" / "packages"
    if packages_root.is_dir():
        for package_root in sorted(packages_root.iterdir()):
            try:
                resolved_package_root = package_root.resolve(strict=True)
            except (FileNotFoundError, OSError):
                continue
            seen_roots.add(resolved_package_root)
            allowed_roots.append(
                AllowedPathRoot(
                    resolved_package_root,
                    f".lake/packages/{package_root.name}",
                )
            )

    stdlib_root = _stdlib_src_root(str(resolved_root))
    if stdlib_root is not None:
        resolved_stdlib = stdlib_root.resolve(strict=False)
        seen_roots.add(resolved_stdlib)
        allowed_roots.append(AllowedPathRoot(stdlib_root, _STDLIB_DISPLAY_ROOT))

    if include_lake_src_dirs is None:
        include_lake_src_dirs = config.allow_lake_src_dirs()
    if extra_allowed_paths is None:
        extra_allowed_paths = config.allowed_paths()

    extra_candidates: list[Path] = []
    if include_lake_src_dirs:
        extra_candidates.extend(_discover_lake_src_dirs(resolved_root))
    for raw_extra in extra_allowed_paths:
        extra_path = Path(raw_extra).expanduser()
        if not extra_path.is_absolute():
            extra_path = resolved_root / extra_path
        try:
            resolved_extra = extra_path.resolve(strict=True)
        except (FileNotFoundError, OSError):
            logger.warning("Ignoring missing allowed path '%s'", raw_extra)
            continue
        if not resolved_extra.is_dir():
            logger.warning(
                "Ignoring allowed path '%s' because it is not a directory",
                raw_extra,
            )
            continue
        extra_candidates.append(resolved_extra)

    for resolved_extra in extra_candidates:
        if resolved_extra in seen_roots:
            continue
        seen_roots.add(resolved_extra)
        allowed_roots.append(
            AllowedPathRoot(
                resolved_extra,
                _external_display_prefix(resolved_root, resolved_extra),
            )
        )

    return LeanPathPolicy(
        project_root=resolved_root,
        allowed_roots=tuple(allowed_roots),
        stdlib_root=stdlib_root,
    )


def resolve_input_path(
    file_path: str,
    *,
    project_root: Path | None = None,
    require_exists: bool = True,
) -> Path:
    path_obj = Path(file_path).expanduser()
    if path_obj.is_absolute():
        return path_obj.resolve(strict=require_exists)
    if project_root is not None:
        return (project_root / path_obj).resolve(strict=require_exists)
    return path_obj.resolve(strict=require_exists)


def get_relative_file_path(lean_project_path: Path, file_path: str) -> str | None:
    """Convert a file path into a leanclient-compatible path relative to the project root."""
    policy = build_lean_path_policy(lean_project_path)
    file_path_obj = Path(file_path)

    candidates: list[Path] = []
    if file_path_obj.is_absolute():
        if file_path_obj.exists():
            candidates.append(file_path_obj.resolve(strict=True))
    else:
        project_candidate = lean_project_path / file_path_obj
        if project_candidate.exists():
            candidates.append(project_candidate.resolve(strict=True))
        cwd_candidate = Path.cwd() / file_path_obj
        if cwd_candidate.exists():
            resolved_cwd = cwd_candidate.resolve(strict=True)
            if resolved_cwd not in candidates:
                candidates.append(resolved_cwd)

    for candidate in candidates:
        if policy.contains(candidate):
            return policy.client_relative_path(candidate)
    return None


def get_file_contents(abs_path: str | Path) -> str:
    path_obj = Path(abs_path)
    for enc in ("utf-8", "latin-1"):
        try:
            with open(path_obj, encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(path_obj, encoding="utf-8", errors="replace") as f:
        return f.read()
