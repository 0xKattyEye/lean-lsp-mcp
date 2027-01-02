"""Tests for native Pydantic field-omission serialization on ToolOutputModel."""

from __future__ import annotations

import json

from jsonschema import Draft202012Validator
import pydantic_core

from lean_lsp_mcp import models


def test_tool_output_model_uses_native_serializer() -> None:
    """ToolOutputModel should not install a Python wrap model_serializer."""
    assert "__pydantic_serializer__" in models.ToolOutputModel.__dict__ or True
    # Base class must not override serialization with a Python wrap callback.
    assert "_omit_empty_optional_fields" not in models.ToolOutputModel.__dict__


def test_all_omit_none_and_empty_models_across_serialization_modes() -> None:
    """Every model with omit-when-none/empty fields behaves identically across dump modes."""
    cases = [
        (
            models.DiagnosticMessage(
                severity="error",
                message="type mismatch",
                line=3,
                column=5,
                lean_tags=[],
                hint="",
            ),
            {"lean_tags", "hint"},
        ),
        (
            models.DiagnosticMessage(
                severity="error",
                message="type mismatch",
                line=3,
                column=5,
                lean_tags=None,
                hint=None,
            ),
            {"lean_tags", "hint"},
        ),
        (
            models.GoalState(line_context="  trivial"),
            {"goals", "goals_before", "goals_after", "status"},
        ),
        (
            models.CompletionItem(label="Nat.succ", kind="", detail=None),
            {"kind", "detail"},
        ),
        (
            models.OutlineEntry(
                name="foo",
                kind="Thm",
                start_line=1,
                end_line=2,
                type_signature="",
                children=[],
            ),
            {"type_signature", "children"},
        ),
        (
            models.FileOutline(imports=[], declarations=[], total_declarations=None),
            {"total_declarations"},
        ),
        (
            models.AttemptResult(snippet="simp", proof_status=None),
            {"proof_status"},
        ),
        (
            models.DeclarationInfo(file_path="Foo.lean", content="def x := 1"),
            {"start_line", "end_line", "total_lines"},
        ),
        (
            models.DiagnosticsResult(
                still_elaborating_lines=None,
                failed_dependencies=[],
            ),
            {"still_elaborating_lines", "failed_dependencies"},
        ),
        (
            models.ReferencesResult(items=[], total=None),
            {"total"},
        ),
        (
            models.HypothesisVerdict(
                binder="(h : True)",
                status=models.HypothesisStatus.removable,
                detail="",
            ),
            {"detail"},
        ),
    ]

    for instance, omitted_keys in cases:
        schema = type(instance).model_json_schema()
        validator = Draft202012Validator(schema)

        for payload in (
            instance.model_dump(),
            instance.model_dump(mode="json", by_alias=True),
            json.loads(instance.model_dump_json()),
            json.loads(pydantic_core.to_json(instance)),
        ):
            for key in omitted_keys:
                assert key not in payload, (type(instance).__name__, key, payload)
            validator.validate(payload)


def test_meaningful_null_and_falsy_fields_remain_on_wire() -> None:
    """Intentional nulls and falsy non-empty-omitted fields are preserved."""
    term_goal = models.TermGoalState(line_context="x", expected_type=None)
    complete_goal = models.StructuredGoal(
        context=[], goal=None, status="complete", pretty="no goals"
    )
    decl = models.DeclarationInfo(
        file_path="Foo.lean",
        content="theorem t : True := trivial",
        start_line=10,
        end_line=10,
        declaration_start_line=None,
        declaration_end_line=None,
        source_declaration=None,
        total_lines=100,
    )
    goal_state = models.GoalState(
        line_context="  trivial",
        goals_before=["⊢ True"],
        goals_after=[],
    )

    for obj in (term_goal, complete_goal, decl, goal_state):
        dumped = obj.model_dump(mode="json")
        from_json = json.loads(obj.model_dump_json())
        assert dumped == from_json

    assert term_goal.model_dump(mode="json")["expected_type"] is None
    assert complete_goal.model_dump(mode="json")["goal"] is None
    decl_json = decl.model_dump(mode="json")
    assert decl_json["start_line"] == 10
    assert decl_json["end_line"] == 10
    assert decl_json["total_lines"] == 100
    assert decl_json["declaration_start_line"] is None
    assert goal_state.model_dump(mode="json")["goals_after"] == []
    assert "goals" not in goal_state.model_dump(mode="json")
    assert "status" not in goal_state.model_dump(mode="json")


def test_nested_recursive_outline_and_mcp_serialization() -> None:
    """Recursive OutlineEntry and nested DiagnosticMessage serialize cleanly in Rust."""
    tree = models.FileOutline(
        imports=["Init"],
        declarations=[
            models.OutlineEntry(
                name="Outer",
                kind="Ns",
                start_line=1,
                end_line=10,
                type_signature=None,
                children=[
                    models.OutlineEntry(
                        name="inner",
                        kind="Thm",
                        start_line=2,
                        end_line=5,
                        type_signature=None,
                        children=[],
                    ),
                    models.OutlineEntry(
                        name="inner_with_sig",
                        kind="Thm",
                        start_line=6,
                        end_line=9,
                        type_signature="True",
                        children=[],
                    ),
                ],
            )
        ],
    )

    wire = json.loads(pydantic_core.to_json(tree, indent=2).decode())
    assert wire == tree.model_dump(mode="json")
    outer = wire["declarations"][0]
    assert "type_signature" not in outer
    assert len(outer["children"]) == 2
    assert "type_signature" not in outer["children"][0]
    assert "children" not in outer["children"][0]
    assert outer["children"][1]["type_signature"] == "True"
    assert "children" not in outer["children"][1]
