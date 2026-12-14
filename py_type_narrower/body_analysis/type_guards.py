"""isinstance and match-class guards on parameters (NT110)."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.body_analysis.control_flow import (
    block_always_raises,
    block_always_terminates,
    collect_reassigned_names,
    extract_body_statements,
    stmt_always_raises,
)
from py_type_narrower.body_analysis.model import ParamGuardInfo
from py_type_narrower.cst_utils import expr_to_code

_BUILTIN_RUNTIME_TYPES: frozenset[str] = frozenset(
    {
        "int",
        "str",
        "float",
        "bool",
        "bytes",
        "bytearray",
        "complex",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
        "memoryview",
    }
)


def analyze_type_guards(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect exhaustive `isinstance` and `match` class-pattern guards for Any/object params."""
    reassigned = collect_reassigned_names(stmts)
    active_names = param_names - reassigned
    if not active_names:
        return
    for name in active_names:
        guards.setdefault(name, ParamGuardInfo())

    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, cst.If):
            _check_negative_isinstance_guard(stmt, active_names, guards)
            _check_if_elif_else_isinstance_chain(stmt, active_names, guards)
        elif isinstance(stmt, cst.Match):
            _check_match_class_guard(stmt, active_names, guards)
        if stmt_always_raises(stmt):
            _check_sequential_isinstance_guards(stmts[:idx], active_names, guards)


def _check_negative_isinstance_guard(
    stmt: cst.If,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect `if not isinstance(p, T): raise ...`."""
    if not block_always_raises(extract_body_statements(stmt.body)):
        return
    if not isinstance(stmt.test, cst.UnaryOperation) or not isinstance(stmt.test.operator, cst.Not):
        return
    extracted = _extract_isinstance_call(stmt.test.expression, param_names)
    if extracted is None:
        return
    pname, types = extracted
    guards[pname].strict_types.update(types)
    guards[pname].strict_type_evidence.append(f"Negative `isinstance` guard on `{pname}` raises")


def _check_if_elif_else_isinstance_chain(
    stmt: cst.If,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect `if isinstance(p, T1): ... elif isinstance(p, T2): ... else: raise ...`."""
    collected: dict[str, set[str]] = {}
    curr: cst.If | None = stmt
    else_raises = False
    while curr is not None:
        extracted = _extract_isinstance_call(curr.test, param_names)
        if extracted is None:
            return
        pname, types = extracted
        collected.setdefault(pname, set()).update(types)
        if len(collected) > 1:
            return
        if isinstance(curr.orelse, cst.If):
            curr = curr.orelse
        elif isinstance(curr.orelse, cst.Else):
            else_raises = block_always_raises(extract_body_statements(curr.orelse.body))
            curr = None
        else:
            curr = None
    if not else_raises or len(collected) != 1:
        return
    pname, types = next(iter(collected.items()))
    guards[pname].strict_types.update(types)
    guards[pname].strict_type_evidence.append(f"Exhaustive `isinstance` if/elif/else on `{pname}`")


def _check_sequential_isinstance_guards(
    preceding: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect sequential `if isinstance(p, T): return ...` ending in an unconditional `raise`."""
    collected: dict[str, set[str]] = {}
    for stmt in preceding:
        if not isinstance(stmt, cst.If) or stmt.orelse is not None:
            continue
        if not block_always_terminates(extract_body_statements(stmt.body)):
            continue
        extracted = _extract_isinstance_call(stmt.test, param_names)
        if extracted is None:
            continue
        pname, types = extracted
        collected.setdefault(pname, set()).update(types)
    if len(collected) != 1:
        return
    pname, types = next(iter(collected.items()))
    guards[pname].strict_types.update(types)
    guards[pname].strict_type_evidence.append(
        f"Sequential `isinstance` returns followed by `raise` on `{pname}`"
    )


def _check_match_class_guard(
    stmt: cst.Match,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect `match p: case int(): ... case str(): ... case _: raise ...`."""
    if not isinstance(stmt.subject, cst.Name) or stmt.subject.value not in param_names:
        return
    pname = stmt.subject.value
    types: set[str] = set()
    wildcard_raises = False
    for case in stmt.cases:
        if case.guard is not None:
            return
        if isinstance(case.pattern, cst.MatchAs) and case.pattern.pattern is None:
            wildcard_raises = block_always_raises(extract_body_statements(case.body))
            continue
        case_types = _extract_match_class_pattern_types(case.pattern)
        if case_types is None:
            return
        types.update(case_types)
    if wildcard_raises and types:
        guards[pname].strict_types.update(types)
        guards[pname].strict_type_evidence.append(f"Exhaustive `match` class patterns on `{pname}`")


def _extract_match_class_pattern_types(pattern: cst.MatchPattern) -> set[str] | None:
    """Extract class type names from a MatchClass or MatchOr-of-MatchClass pattern."""
    if isinstance(pattern, cst.MatchOr):
        out: set[str] = set()
        for alt in pattern.patterns:
            sub = _extract_match_class_pattern_types(alt.pattern)
            if sub is None:
                return None
            out.update(sub)
        return out or None
    if isinstance(pattern, cst.MatchAs) and pattern.pattern is not None:
        return _extract_match_class_pattern_types(pattern.pattern)
    if isinstance(pattern, cst.MatchSingleton) and isinstance(pattern.value, cst.Name):
        return {"None"} if pattern.value.value == "None" else None
    if isinstance(pattern, cst.MatchClass) and not pattern.patterns and not pattern.kwds:
        name = _extract_runtime_type_name(pattern.cls)
        return {name} if name is not None else None
    return None


def _extract_isinstance_call(
    expr: cst.BaseExpression,
    param_names: set[str],
) -> tuple[str, set[str]] | None:
    """Extract `(param_name, {type_names})` from `isinstance(param, T | (T1, T2))`."""
    if (
        not isinstance(expr, cst.Call)
        or not isinstance(expr.func, cst.Name)
        or expr.func.value != "isinstance"
        or len(expr.args) != 2  # noqa: PLR2004
        or any(arg.keyword is not None or arg.star != "" for arg in expr.args)
    ):
        return None
    target = expr.args[0].value
    if not isinstance(target, cst.Name) or target.value not in param_names:
        return None
    types = _extract_isinstance_type_spec(expr.args[1].value)
    if not types:
        return None
    return (target.value, types)


def _extract_isinstance_type_spec(expr: cst.BaseExpression) -> set[str] | None:
    """Extract static type name(s) from the second argument of `isinstance`."""
    if isinstance(expr, cst.Tuple):
        out: set[str] = set()
        for elem in expr.elements:
            sub = (
                _extract_isinstance_type_spec(elem.value) if isinstance(elem, cst.Element) else None
            )
            if sub is None:
                return None
            out.update(sub)
        return out or None
    if isinstance(expr, cst.BinaryOperation) and isinstance(expr.operator, cst.BitOr):
        left = _extract_isinstance_type_spec(expr.left)
        right = _extract_isinstance_type_spec(expr.right)
        return (left | right) if (left is not None and right is not None) else None
    if isinstance(expr, cst.Name) and expr.value == "None":
        return {"None"}
    name = _extract_runtime_type_name(expr)
    return {name} if name is not None else None


def _extract_runtime_type_name(expr: cst.BaseExpression) -> str | None:
    """Return a clean type name if `expr` is a builtin type or PascalCase class reference."""
    if isinstance(expr, cst.Name):
        val = expr.value
        if val in _BUILTIN_RUNTIME_TYPES or (val[0].isupper() and val != "Any"):
            return val
        return None
    if isinstance(expr, cst.Attribute):
        attr_name = expr.attr.value
        if attr_name in _BUILTIN_RUNTIME_TYPES or (attr_name[0].isupper() and attr_name != "Any"):
            return expr_to_code(expr)
    return None
