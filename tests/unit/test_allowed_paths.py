"""Tests for opt-in external allowed paths and Lake srcDir discovery (#249)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lean_lsp_mcp import client_utils, config, file_utils
from lean_lsp_mcp.file_utils import (
    build_lean_path_policy,
    get_relative_file_path,
    resolve_input_path,
)


def _make_lake_project(
    root: Path,
    *,
    lakefile_name: str = "lakefile.toml",
    lakefile_content: str = 'name = "sample"\ndefaultTargets = ["Sibling"]\n',
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
    (root / lakefile_name).write_text(lakefile_content, encoding="utf-8")
    return root


def test_default_policy_rejects_external_sibling_srcdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without opt-in, #175 default policy must still reject external sibling dirs."""
    monkeypatch.delenv(config.ALLOWED_PATHS_ENV, raising=False)
    monkeypatch.delenv(config.ALLOW_LAKE_SRC_DIRS_ENV, raising=False)
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(
        tmp_path / "formal",
        lakefile_content=(
            'name = "sample"\n'
            'defaultTargets = ["Sibling"]\n\n'
            "[[lean_lib]]\n"
            'name = "Sibling"\n'
            'srcDir = "../research"\n'
        ),
    )
    sibling = tmp_path / "research" / "Sibling.lean"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("theorem sample (n : Nat) : n = n := rfl\n", encoding="utf-8")

    policy = build_lean_path_policy(formal)
    resolved = resolve_input_path("../research/Sibling.lean", project_root=formal)
    assert not policy.contains(resolved)
    with pytest.raises(ValueError, match="outside the active Lean project"):
        policy.validate_path(resolved)


def test_allow_lake_src_dirs_toml_enables_sibling_file_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #249 repro: opt-in Lake srcDir allows ../research/Sibling.lean."""
    monkeypatch.delenv(config.ALLOWED_PATHS_ENV, raising=False)
    monkeypatch.setenv(config.ALLOW_LAKE_SRC_DIRS_ENV, "true")
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(
        tmp_path / "formal",
        lakefile_content=(
            'name = "sample"\n'
            'defaultTargets = ["Sibling"]\n\n'
            "[[lean_lib]]\n"
            'name = "Sibling"\n'
            'srcDir = "../research"\n'
        ),
    )
    sibling = tmp_path / "research" / "Sibling.lean"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("theorem sample (n : Nat) : n = n := rfl\n", encoding="utf-8")

    unrelated = tmp_path / "other" / "Secret.lean"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("def secret : Nat := 0\n", encoding="utf-8")

    policy = build_lean_path_policy(formal)
    resolved = resolve_input_path("../research/Sibling.lean", project_root=formal)
    assert policy.contains(resolved)
    assert policy.validate_path(resolved) == sibling.resolve()
    assert policy.display_path(resolved) == "../research/Sibling.lean"
    assert policy.client_relative_path(resolved) == os.path.relpath(
        sibling.resolve(), formal.resolve()
    )
    assert get_relative_file_path(
        formal, "../research/Sibling.lean"
    ) == os.path.relpath(sibling.resolve(), formal.resolve())

    # Unrelated sibling must still be rejected.
    with pytest.raises(ValueError, match="outside the active Lean project"):
        policy.validate_path(unrelated)


def test_allow_lake_src_dirs_lean_parses_and_ignores_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.ALLOWED_PATHS_ENV, raising=False)
    monkeypatch.setenv(config.ALLOW_LAKE_SRC_DIRS_ENV, "1")
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(
        tmp_path / "formal",
        lakefile_name="lakefile.lean",
        lakefile_content=(
            "import Lake\n"
            "open Lake DSL\n\n"
            "package sample\n\n"
            "-- lean_lib Ignored where\n"
            '--   srcDir := "../commented_out"\n'
            "/- nested /- comment -/\n"
            "lean_lib Blocked where\n"
            '  srcDir := "../block_commented"\n'
            "-/\n"
            "lean_lib Sibling where\n"
            '  srcDir := "../research"\n'
            "lean_lib Nested where\n"
            '  srcDir := "../shared" / "core"\n'
        ),
    )
    (tmp_path / "research").mkdir()
    (tmp_path / "shared" / "core").mkdir(parents=True)
    (tmp_path / "commented_out").mkdir()
    (tmp_path / "block_commented").mkdir()

    policy = build_lean_path_policy(formal)
    assert policy.contains(tmp_path / "research" / "Sibling.lean")
    assert policy.contains(tmp_path / "shared" / "core" / "Lib.lean")
    assert not policy.contains(tmp_path / "commented_out" / "Bad.lean")
    assert not policy.contains(tmp_path / "block_commented" / "Bad.lean")


def test_explicit_allowed_paths_env_and_symlink_escape_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.ALLOW_LAKE_SRC_DIRS_ENV, raising=False)
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(tmp_path / "formal")
    sibling_dir = tmp_path / "standalone"
    sibling_dir.mkdir()
    sibling_file = sibling_dir / "Scratch.lean"
    sibling_file.write_text("theorem s : True := trivial\n", encoding="utf-8")

    outside_secret = tmp_path / "secret" / "Secret.lean"
    outside_secret.parent.mkdir()
    outside_secret.write_text("def leak : Nat := 0\n", encoding="utf-8")

    regular_file = tmp_path / "single.lean"
    regular_file.write_text("def one : Nat := 1\n", encoding="utf-8")

    try:
        (sibling_dir / "Escape.lean").symlink_to(outside_secret)
    except OSError as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"symlinks unavailable: {exc}")

    monkeypatch.setenv(
        config.ALLOWED_PATHS_ENV,
        os.pathsep.join(["../standalone", "../missing", "../single.lean"]),
    )

    policy = build_lean_path_policy(formal)
    assert policy.contains(sibling_file)
    assert policy.display_path(sibling_file) == "../standalone/Scratch.lean"

    # Symlink escaping an allowed directory must still be rejected.
    with pytest.raises(ValueError, match="outside the active Lean project"):
        policy.validate_path(sibling_dir / "Escape.lean")

    # Regular files configured as allow-path must not be treated as directory roots.
    assert not policy.contains(regular_file)
    assert not policy.contains(regular_file / "nested.lean")


def test_explicit_allowed_path_supports_symlinked_root_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured allowed directory may itself be a symlink, matching .lake/packages behavior."""
    monkeypatch.delenv(config.ALLOW_LAKE_SRC_DIRS_ENV, raising=False)
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(tmp_path / "formal")
    real_dir = tmp_path / "real_research"
    real_dir.mkdir()
    target = real_dir / "Sibling.lean"
    target.write_text("theorem ok : True := trivial\n", encoding="utf-8")

    link_dir = tmp_path / "linked_research"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"symlinks unavailable: {exc}")

    monkeypatch.setenv(config.ALLOWED_PATHS_ENV, "../linked_research")
    policy = build_lean_path_policy(formal)
    assert policy.contains(target)
    assert policy.contains(link_dir / "Sibling.lean")


def test_lakefile_toml_fallback_parser_handles_python310_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fallback TOML srcDir extractor works even without tomllib."""
    formal = _make_lake_project(
        tmp_path / "formal",
        lakefile_content=(
            "# comment with srcDir = '../ignored'\n"
            'name = "sample"\n'
            "[[lean_lib]]\n"
            'name = "A"\n'
            'srcDir = "../dir_a" # inline comment\n'
            "[[lean_lib]]\n"
            'name = "B"\n'
            "srcDir = '../dir_b'\n"
        ),
    )
    (tmp_path / "dir_a").mkdir()
    (tmp_path / "dir_b").mkdir()
    (tmp_path / "ignored").mkdir()
    monkeypatch.setattr(file_utils, "_tomllib", None)
    dirs = file_utils._discover_lake_src_dirs(formal.resolve())
    assert dirs == [
        (formal / "../dir_a").resolve(),
        (formal / "../dir_b").resolve(),
    ]


@pytest.mark.asyncio
async def test_setup_client_for_file_accepts_allowed_external_srcdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end check: setup_client_for_file succeeds for opted-in Lake srcDir."""
    monkeypatch.delenv(config.ALLOWED_PATHS_ENV, raising=False)
    monkeypatch.setenv(config.ALLOW_LAKE_SRC_DIRS_ENV, "true")
    monkeypatch.setattr("lean_lsp_mcp.file_utils._stdlib_src_root", lambda _r: None)

    formal = _make_lake_project(
        tmp_path / "formal",
        lakefile_content=(
            'name = "sample"\n'
            'defaultTargets = ["Sibling"]\n\n'
            "[[lean_lib]]\n"
            'name = "Sibling"\n'
            'srcDir = "../research"\n'
        ),
    )
    sibling = tmp_path / "research" / "Sibling.lean"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("theorem sample (n : Nat) : n = n := rfl\n", encoding="utf-8")

    started_for: list[Path] = []

    class _FakeClient:
        def __init__(self, project_path: Path) -> None:
            self.project_path = str(project_path)
            self.alive = True

        async def close(self) -> None:
            self.alive = False

    async def _fake_start(project_path: Path) -> _FakeClient:
        started_for.append(project_path)
        return _FakeClient(project_path)

    monkeypatch.setattr(client_utils, "_start_client", _fake_start)
    client_utils.close_shared_client()
    try:
        ctx = SimpleNamespace(
            request_context=SimpleNamespace(
                lifespan_context=SimpleNamespace(
                    lean_project_path=formal.resolve(),
                    client=None,
                    active_transport="stdio",
                    project_switching_allowed=True,
                    project_cache={},
                )
            )
        )
        rel_path = await client_utils.setup_client_for_file(
            ctx, "../research/Sibling.lean"
        )
        assert rel_path == os.path.relpath(sibling.resolve(), formal.resolve())
        assert started_for == [formal.resolve()]
    finally:
        client_utils.close_shared_client()


def test_cli_allow_path_and_lake_src_dirs_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lean_lsp_mcp

    for key in (
        config.ACTIVE_TRANSPORT_ENV,
        config.ALLOWED_PATHS_ENV,
        config.ALLOW_LAKE_SRC_DIRS_ENV,
    ):
        monkeypatch.setenv(key, "__orig__")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lean-lsp-mcp",
            "--transport",
            "stdio",
            "--allow-path",
            "../research",
            "--allow-path",
            "../scratch",
            "--allow-lake-src-dirs",
        ],
    )
    monkeypatch.setattr(
        lean_lsp_mcp, "create_server", lambda: SimpleNamespace(run=lambda **_kw: None)
    )

    assert lean_lsp_mcp.main() == 0
    assert os.environ[config.ALLOWED_PATHS_ENV] == f"../research{os.pathsep}../scratch"
    assert os.environ[config.ALLOW_LAKE_SRC_DIRS_ENV] == "true"
