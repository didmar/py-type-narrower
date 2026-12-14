"""Local-variable type and non-None inference used by the return analysis."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.cst_utils import (
    expr_to_code,
    extract_optional_inner,
    infer_simple_expr_type,
    is_definitely_non_none_expr,
)


class _LocalTypeVisitor(cst.CSTVisitor):
    """Track simple local variable type assignments conservatively."""

    def __init__(
        self,
        known: dict[str, str],
        conflicted: set[str],
        known_class_names: set[str],
    ) -> None:
        self.known = known
        self.conflicted = conflicted
        self.known_class_names = known_class_names

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Assign(self, node: cst.Assign) -> bool:
        inferred = infer_expr_types_in_scope(node.value, self.known, self.known_class_names)
        single = next(iter(inferred)) if inferred is not None and len(inferred) == 1 else None
        for assign_target in node.targets:
            if isinstance(assign_target.target, cst.Name):
                self._record(assign_target.target.value, single)
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if isinstance(node.target, cst.Name):
            self._record(node.target.value, expr_to_code(node.annotation.annotation))
        return True

    def _record(self, name: str, typ: str | None) -> None:
        """Record a variable's type or mark it conflicted on mismatch/unknown."""
        if typ is None:
            self.conflicted.add(name)
            return
        existing = self.known.get(name)
        if existing is None:
            self.known[name] = typ
        elif existing != typ:
            self.conflicted.add(name)


def collect_local_types(
    stmts: list[cst.BaseStatement],
    param_types: dict[str, str],
    known_class_names: set[str],
) -> dict[str, str]:
    """Conservatively collect single-type bindings for local variables in a function body."""
    known: dict[str, str] = dict(param_types)
    conflicted: set[str] = set()
    visitor = _LocalTypeVisitor(
        known=known,
        conflicted=conflicted,
        known_class_names=known_class_names,
    )
    for stmt in stmts:
        stmt.visit(visitor)
    return {name: typ for name, typ in known.items() if name not in conflicted}


def infer_expr_types_in_scope(
    expr: cst.BaseExpression,
    local_types: dict[str, str],
    known_class_names: set[str],
) -> set[str] | None:
    """Infer the set of possible static type names for a return expression, or None if unknown."""
    if isinstance(expr, cst.IfExp):
        left = infer_expr_types_in_scope(expr.body, local_types, known_class_names)
        right = infer_expr_types_in_scope(expr.orelse, local_types, known_class_names)
        return (left | right) if (left is not None and right is not None) else None
    if isinstance(expr, (cst.List, cst.Set, cst.Tuple)):
        return {_infer_container_literal_type(expr, local_types, known_class_names)}
    simple = infer_simple_expr_type(expr)
    if simple is not None:
        return {simple}
    scoped = _lookup_scoped_expr_type(expr, local_types)
    if scoped is not None:
        return {scoped}
    if (
        isinstance(expr, cst.Call)
        and isinstance(expr.func, cst.Name)
        and expr.func.value in known_class_names
    ):
        return {expr.func.value}
    return None


def _lookup_scoped_expr_type(expr: cst.BaseExpression, local_types: dict[str, str]) -> str | None:
    """Look up a non-broad type for a local variable `x` or attribute `self.<attr>`."""
    key: str | None = None
    if isinstance(expr, cst.Name):
        key = expr.value
    elif (
        isinstance(expr, cst.Attribute)
        and isinstance(expr.value, cst.Name)
        and expr.value.value == "self"
    ):
        key = f"self.{expr.attr.value}"
    if key is None:
        return None
    typ = local_types.get(key)
    if typ is None or typ in {"Any", "typing.Any", "object", "builtins.object"}:
        return None
    return typ


def _infer_container_literal_type(
    expr: cst.List | cst.Set | cst.Tuple,
    local_types: dict[str, str],
    known_class_names: set[str],
) -> str:
    """Infer a parameterized type for a list, set or tuple literal, else its bare container."""
    if isinstance(expr, cst.Tuple):
        return _infer_fixed_tuple_type(expr, local_types, known_class_names)
    return _infer_homogeneous_seq_type(expr, local_types, known_class_names)


def _infer_homogeneous_seq_type(
    expr: cst.List | cst.Set,
    local_types: dict[str, str],
    known_class_names: set[str],
) -> str:
    """Infer `list[T]` / `set[T]` for non-empty homogeneous literals, else bare `list` / `set`."""
    container = "list" if isinstance(expr, cst.List) else "set"
    if not expr.elements:
        return container
    elem_types: set[str] = set()
    for elem in expr.elements:
        if isinstance(elem, cst.StarredElement):
            return container
        inferred = infer_expr_types_in_scope(elem.value, local_types, known_class_names)
        if inferred is None or len(inferred) != 1:
            return container
        only = next(iter(inferred))
        if only in {"list", "dict", "set", "frozenset", "tuple"}:
            return container
        elem_types.add(only)
    if len(elem_types) == 1:
        return f"{container}[{next(iter(elem_types))}]"
    return container


def _infer_fixed_tuple_type(
    expr: cst.Tuple,
    local_types: dict[str, str],
    known_class_names: set[str],
) -> str:
    """Infer `tuple[T1, T2, ...]` when every element has one precise type, else bare `tuple`."""
    if not expr.elements:
        return "tuple"
    elem_types: list[str] = []
    for elem in expr.elements:
        if isinstance(elem, cst.StarredElement):
            return "tuple"
        inferred = infer_expr_types_in_scope(elem.value, local_types, known_class_names)
        if inferred is None or len(inferred) != 1:
            return "tuple"
        only = next(iter(inferred))
        if only in {"list", "dict", "set", "frozenset", "tuple"}:
            return "tuple"
        elem_types.append(only)
    return f"tuple[{', '.join(elem_types)}]"


class _LocalAssignmentVisitor(cst.CSTVisitor):
    """Track simple local variable assignments to identify variables that are never None."""

    def __init__(
        self,
        known_class_names: set[str],
        assigned_non_none: set[str],
        possibly_none: set[str],
    ) -> None:
        self.known_class_names = known_class_names
        self.assigned_non_none = assigned_non_none
        self.possibly_none = possibly_none

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Assign(self, node: cst.Assign) -> bool:
        for assign_target in node.targets:
            if isinstance(assign_target.target, cst.Name):
                name = assign_target.target.value
                if expr_is_non_none_in_scope(
                    node.value, self.assigned_non_none, self.known_class_names
                ):
                    self.assigned_non_none.add(name)
                else:
                    self.possibly_none.add(name)
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if not isinstance(node.target, cst.Name):
            return True
        name = node.target.value
        ann_allows_none = extract_optional_inner(node.annotation) is not None
        if node.value is not None and not ann_allows_none:
            if expr_is_non_none_in_scope(
                node.value, self.assigned_non_none, self.known_class_names
            ):
                self.assigned_non_none.add(name)
            else:
                self.possibly_none.add(name)
        elif ann_allows_none:
            self.possibly_none.add(name)
        return True


def collect_local_non_none_names(
    stmts: list[cst.BaseStatement],
    param_non_none_names: set[str],
    known_class_names: set[str],
) -> set[str]:
    """Conservatively collect local names that are never assigned None."""
    assigned_non_none: set[str] = set(param_non_none_names)
    possibly_none: set[str] = set()
    visitor = _LocalAssignmentVisitor(
        known_class_names=known_class_names,
        assigned_non_none=assigned_non_none,
        possibly_none=possibly_none,
    )
    for stmt in stmts:
        stmt.visit(visitor)
    return assigned_non_none - possibly_none


def expr_is_non_none_in_scope(
    expr: cst.BaseExpression,
    local_non_none: set[str],
    known_class_names: set[str],
) -> bool:
    """Return True if an expression is provably non-None given local scope facts."""
    if is_definitely_non_none_expr(expr):
        return True
    if isinstance(expr, cst.Name) and expr.value in local_non_none:
        return True
    if isinstance(expr, cst.Call):
        return _is_non_none_call(expr, known_class_names)
    if isinstance(expr, cst.IfExp):
        return expr_is_non_none_in_scope(
            expr.body, local_non_none, known_class_names
        ) and expr_is_non_none_in_scope(expr.orelse, local_non_none, known_class_names)
    return False


def _is_non_none_call(call: cst.Call, known_class_names: set[str]) -> bool:
    """Return True if a call is a known constructor or builtin that never returns None."""
    non_none_builtins = {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
        "len",
        "range",
        "sorted",
        "repr",
        "type",
        "Path",
    }
    if isinstance(call.func, cst.Name):
        return call.func.value in non_none_builtins or call.func.value in known_class_names
    return False
