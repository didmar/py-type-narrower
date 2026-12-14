"""Intra-procedural LibCST analysis of function bodies (returns and parameter guards)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Literal as TypingLiteral

import libcst as cst

from py_type_narrower.body_analysis.control_flow import extract_body_statements
from py_type_narrower.body_analysis.dict_keys import collect_param_dict_keys
from py_type_narrower.body_analysis.model import BodyAnalysisContext, BodyFacts, ReturnSummary
from py_type_narrower.body_analysis.param_guards import (
    analyze_param_guards,
    extract_dict_literal_keys,
    extract_simple_assignment,
)
from py_type_narrower.body_analysis.returns import summarize_returns
from py_type_narrower.body_analysis.type_guards import analyze_type_guards

if TYPE_CHECKING:
    from py_type_narrower.cst_utils import ExtractedLiteral


def analyze_function_body(
    func: cst.FunctionDef,
    ctx: BodyAnalysisContext,
) -> BodyFacts:
    """Analyze return paths and parameter literal/type guards for a function definition."""
    stmts = extract_body_statements(func.body)
    returns = (
        summarize_returns(
            stmts,
            ctx.param_non_none_names,
            ctx.known_class_names,
            param_types=ctx.param_types,
        )
        if ctx.analyze_returns
        else ReturnSummary()
    )
    param_names = (
        _collect_param_names(func.params)
        if ctx.guard_param_names is None
        else ctx.guard_param_names
    )
    guards = analyze_param_guards(stmts, param_names, ctx.module_const_dicts) if param_names else {}
    if ctx.type_guard_param_names:
        analyze_type_guards(stmts, ctx.type_guard_param_names, guards)
    dict_keys = collect_param_dict_keys(stmts, ctx.dict_param_names) if ctx.dict_param_names else {}
    return BodyFacts(returns=returns, param_guards=guards, param_dict_keys=dict_keys)


def extract_module_const_dicts(module: cst.Module) -> dict[str, set[ExtractedLiteral]]:
    """Extract top-level constant dicts whose keys are all scalar literals."""
    const_dicts: dict[str, set[ExtractedLiteral]] = {}
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            target_name, value_expr = extract_simple_assignment(small)
            if target_name is None or not isinstance(value_expr, cst.Dict):
                continue
            keys = extract_dict_literal_keys(value_expr)
            if keys is not None:
                const_dicts[target_name] = keys
    return const_dicts


def _collect_param_names(params: cst.Parameters) -> set[str]:
    """Return all parameter names defined on a function signature."""
    names: set[str] = set()
    for p in (*params.posonly_params, *params.params, *params.kwonly_params):
        names.add(p.name.value)
    return names


def filter_literals_by_kind(
    lits: set[ExtractedLiteral],
    kind: TypingLiteral["str", "int"],
) -> set[ExtractedLiteral]:
    """Keep only literals matching the target primitive kind ('str' or 'int')."""
    return {lit for lit in lits if lit.kind == kind}
