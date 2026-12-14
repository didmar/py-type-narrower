"""Constant keys a function body reads or writes on its dict-typed parameters (NT206)."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.cst_utils import extract_literal

_KEYED_METHODS = frozenset({"get", "pop", "setdefault"})
_OPAQUE_METHODS = frozenset({"update", "__setitem__", "__getitem__", "__delitem__"})


class _DictKeyCollector(cst.CSTVisitor):
    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names
        self.keys: dict[str, set[str]] = {}
        self.dynamic: set[str] = set()

    def visit_Subscript(self, node: cst.Subscript) -> None:
        name = self._param_name(node.value)
        if name is None:
            return
        index = node.slice[0].slice if len(node.slice) == 1 else None
        self._record(name, _str_key(index.value) if isinstance(index, cst.Index) else None)

    def visit_Call(self, node: cst.Call) -> None:
        func = node.func
        if not isinstance(func, cst.Attribute):
            return
        name = self._param_name(func.value)
        if name is None:
            return
        method = func.attr.value
        if method in _OPAQUE_METHODS:
            self.dynamic.add(name)
        elif method in _KEYED_METHODS:
            self._record(name, _str_key(node.args[0].value) if node.args else None)

    def _param_name(self, expr: cst.BaseExpression) -> str | None:
        if isinstance(expr, cst.Name) and expr.value in self.param_names:
            return expr.value
        return None

    def _record(self, name: str, key: str | None) -> None:
        if key is None:
            self.dynamic.add(name)
        else:
            self.keys.setdefault(name, set()).add(key)


def collect_param_dict_keys(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
) -> dict[str, frozenset[str] | None]:
    """Map each param to the constant keys used on it, or None if any key is dynamic.

    Covers `p["k"]` (load, store and delete) and `p.get/pop/setdefault("k", ...)`.
    A non-constant key, or `p.update(...)`, makes the key set unknown (None).
    Params whose keys are never touched are omitted.
    """
    collector = _DictKeyCollector(param_names)
    for stmt in stmts:
        stmt.visit(collector)
    return {
        name: None if name in collector.dynamic else frozenset(keys)
        for name, keys in collector.keys.items()
    } | dict.fromkeys(collector.dynamic)


def _str_key(expr: cst.BaseExpression) -> str | None:
    lit = extract_literal(expr)
    return lit.value if lit is not None and isinstance(lit.value, str) else None
