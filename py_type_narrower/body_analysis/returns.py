"""Return-statement analysis: returned types, literals, None-ness and containers."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.body_analysis.control_flow import (
    block_always_raises,
    block_always_terminates,
    contains_not_implemented_raise,
    is_stub_body,
)
from py_type_narrower.body_analysis.local_types import (
    collect_local_non_none_names,
    collect_local_types,
    expr_is_non_none_in_scope,
    infer_expr_types_in_scope,
)
from py_type_narrower.body_analysis.model import ReturnSummary
from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    extract_literal,
    is_none_expr,
)


class _ReturnCollector(cst.CSTVisitor):
    """Collect return statements and yield expressions without descending into nested defs."""

    def __init__(
        self,
        local_non_none: set[str],
        local_types: dict[str, str],
        known_class_names: set[str],
    ) -> None:
        self.local_non_none = local_non_none
        self.local_types = local_types
        self.known_class_names = known_class_names
        self.is_generator = False
        self.has_returns = False
        self.returns_none = False
        self.all_returns_non_none = True
        self.has_non_literal_return = False
        self.returned_literals: set[ExtractedLiteral] = set()
        self.returned_types: set[str] = set()
        self.has_unknown_return_type = False
        self.all_returns_fixed_tuple = True
        self.fixed_tuple_len: int | None = None
        self.fixed_tuple_slot_types: list[set[str]] = []
        self.fixed_tuple_slot_unknown: list[bool] = []
        self.has_yields = False
        self.all_yields_non_none = True
        self.all_returns_non_none_seq = True
        self.has_non_empty_seq_element = False
        self.all_returns_non_none_dict = True
        self.has_non_empty_dict_entry = False
        self.all_returns_const_str_dict = True
        self.dict_return_count = 0
        self.dict_key_presence: dict[str, int] = {}
        self.dict_key_types: dict[str, set[str]] = {}
        self.dict_key_unknown: set[str] = set()
        self.all_returns_enum_attr = True
        self.returned_enum_attrs: set[tuple[str, str]] = set()
        self.all_returns_typed_seq = True
        self.seq_elem_types: set[str] = set()
        self.all_returns_typed_dict = True
        self.dict_val_types: set[str] = set()
        self.all_yields_typed = True
        self.yield_types: set[str] = set()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Yield(self, node: cst.Yield) -> bool:
        self.is_generator = True
        self.has_yields = True
        if node.value is None or isinstance(node.value, cst.From):
            self.all_yields_non_none = False
            self.all_yields_typed = False
            return False
        if not expr_is_non_none_in_scope(node.value, self.local_non_none, self.known_class_names):
            self.all_yields_non_none = False
        if self.all_yields_typed:
            inferred = infer_expr_types_in_scope(
                node.value, self.local_types, self.known_class_names
            )
            if inferred is None:
                self.all_yields_typed = False
            else:
                self.yield_types.update(inferred)
        return False

    def visit_Return(self, node: cst.Return) -> bool:
        self.has_returns = True
        if node.value is None or is_none_expr(node.value):
            self.returns_none = True
            self.all_returns_non_none = False
            self.has_non_literal_return = True
            self.all_returns_fixed_tuple = False
            self.all_returns_non_none_seq = False
            self.all_returns_non_none_dict = False
            self.all_returns_const_str_dict = False
            self.all_returns_enum_attr = False
            self.all_returns_typed_seq = False
            self.all_returns_typed_dict = False
            self.returned_types.add("None")
            return False

        if not expr_is_non_none_in_scope(node.value, self.local_non_none, self.known_class_names):
            self.all_returns_non_none = False

        inferred = infer_expr_types_in_scope(node.value, self.local_types, self.known_class_names)
        if inferred is None:
            self.has_unknown_return_type = True
        else:
            self.returned_types.update(inferred)

        self._record_fixed_tuple(node.value)
        self._record_non_none_seq(node.value)
        self._record_non_none_dict(node.value)
        self._record_const_str_dict(node.value)
        self._record_enum_attr_return(node.value)
        self._record_literal_return(node.value)
        self._record_typed_seq(node.value)
        self._record_typed_dict(node.value)
        return False

    def _record_typed_seq(self, expr: cst.BaseExpression) -> None:
        """Infer concrete element types from returned list/set/tuple literals or comprehensions."""
        if not self.all_returns_typed_seq:
            return
        if isinstance(expr, cst.IfExp):
            self._record_typed_seq(expr.body)
            self._record_typed_seq(expr.orelse)
            return
        if isinstance(expr, (cst.List, cst.Set, cst.Tuple)):
            for elem in expr.elements:
                inferred = (
                    None
                    if isinstance(elem, cst.StarredElement)
                    else infer_expr_types_in_scope(
                        elem.value, self.local_types, self.known_class_names
                    )
                )
                if inferred is None:
                    self.all_returns_typed_seq = False
                    return
                self.seq_elem_types.update(inferred)
            return
        if isinstance(expr, (cst.ListComp, cst.SetComp)):
            inferred = infer_expr_types_in_scope(expr.elt, self.local_types, self.known_class_names)
            if inferred is not None:
                self.seq_elem_types.update(inferred)
                return
        self.all_returns_typed_seq = False

    def _record_typed_dict(self, expr: cst.BaseExpression) -> None:
        """Infer concrete value types from returned dict literals or comprehensions."""
        if not self.all_returns_typed_dict:
            return
        if isinstance(expr, cst.IfExp):
            self._record_typed_dict(expr.body)
            self._record_typed_dict(expr.orelse)
            return
        if isinstance(expr, cst.Dict):
            for elem in expr.elements:
                inferred = (
                    infer_expr_types_in_scope(elem.value, self.local_types, self.known_class_names)
                    if isinstance(elem, cst.DictElement)
                    else None
                )
                if inferred is None:
                    self.all_returns_typed_dict = False
                    return
                self.dict_val_types.update(inferred)
            return
        if isinstance(expr, cst.DictComp):
            inferred = infer_expr_types_in_scope(
                expr.value, self.local_types, self.known_class_names
            )
            if inferred is not None:
                self.dict_val_types.update(inferred)
                return
        self.all_returns_typed_dict = False

    def _record_literal_return(self, expr: cst.BaseExpression) -> None:
        """Collect literal return values, unwrapping conditional ternary expressions."""
        if isinstance(expr, cst.IfExp):
            self._record_literal_return(expr.body)
            self._record_literal_return(expr.orelse)
            return
        lit = extract_literal(expr)
        if lit is not None:
            self.returned_literals.add(lit)
        else:
            self.has_non_literal_return = True

    def _record_non_none_seq(self, expr: cst.BaseExpression) -> None:
        """Track whether every return is a sequence/set/tuple literal/comp with non-None items."""
        if not self.all_returns_non_none_seq:
            return
        if isinstance(expr, cst.IfExp):
            self._record_non_none_seq(expr.body)
            self._record_non_none_seq(expr.orelse)
            return
        if isinstance(expr, (cst.List, cst.Set, cst.Tuple)):
            for elem in expr.elements:
                if isinstance(elem, cst.StarredElement) or not expr_is_non_none_in_scope(
                    elem.value, self.local_non_none, self.known_class_names
                ):
                    self.all_returns_non_none_seq = False
                    return
                self.has_non_empty_seq_element = True
            return
        if isinstance(expr, (cst.ListComp, cst.SetComp)):
            extra_non_none = _comp_non_none_targets(expr.for_in)
            if expr_is_non_none_in_scope(
                expr.elt, self.local_non_none | extra_non_none, self.known_class_names
            ):
                self.has_non_empty_seq_element = True
                return
        self.all_returns_non_none_seq = False

    def _record_non_none_dict(self, expr: cst.BaseExpression) -> None:
        """Track whether every return is a dict literal/comp with non-None values."""
        if not self.all_returns_non_none_dict:
            return
        if isinstance(expr, cst.IfExp):
            self._record_non_none_dict(expr.body)
            self._record_non_none_dict(expr.orelse)
            return
        if isinstance(expr, cst.Dict):
            for elem in expr.elements:
                if not isinstance(elem, cst.DictElement) or not expr_is_non_none_in_scope(
                    elem.value, self.local_non_none, self.known_class_names
                ):
                    self.all_returns_non_none_dict = False
                    return
                self.has_non_empty_dict_entry = True
            return
        if isinstance(expr, cst.DictComp):
            extra_non_none = _comp_non_none_targets(expr.for_in)
            if expr_is_non_none_in_scope(
                expr.value, self.local_non_none | extra_non_none, self.known_class_names
            ):
                self.has_non_empty_dict_entry = True
                return
        self.all_returns_non_none_dict = False

    def _record_const_str_dict(self, expr: cst.BaseExpression) -> None:
        """Track constant-string-key dict literal returns and per-key inferred value types."""
        if not self.all_returns_const_str_dict:
            return
        if isinstance(expr, cst.IfExp):
            self._record_const_str_dict(expr.body)
            self._record_const_str_dict(expr.orelse)
            return
        if not isinstance(expr, cst.Dict):
            self.all_returns_const_str_dict = False
            return
        seen_in_return: set[str] = set()
        for elem in expr.elements:
            if not isinstance(elem, cst.DictElement):
                self.all_returns_const_str_dict = False
                return
            key_lit = extract_literal(elem.key)
            if key_lit is None or key_lit.kind != "str" or not isinstance(key_lit.value, str):
                self.all_returns_const_str_dict = False
                return
            key = key_lit.value
            seen_in_return.add(key)
            val_types = infer_expr_types_in_scope(
                elem.value, self.local_types, self.known_class_names
            )
            if val_types is None:
                self.dict_key_unknown.add(key)
            else:
                self.dict_key_types.setdefault(key, set()).update(val_types)
        self.dict_return_count += 1
        for key in seen_in_return:
            self.dict_key_presence[key] = self.dict_key_presence.get(key, 0) + 1

    def _record_enum_attr_return(self, expr: cst.BaseExpression) -> None:
        """Track whether every return expression is a `ClassName.MEMBER` attribute access."""
        if not self.all_returns_enum_attr:
            return
        if isinstance(expr, cst.IfExp):
            self._record_enum_attr_return(expr.body)
            self._record_enum_attr_return(expr.orelse)
            return
        if isinstance(expr, cst.Attribute) and isinstance(expr.value, cst.Name):
            self.returned_enum_attrs.add((expr.value.value, expr.attr.value))
            return
        self.all_returns_enum_attr = False

    def _record_fixed_tuple(self, expr: cst.BaseExpression) -> None:
        """Track fixed-length tuple literal returns and per-slot inferred types."""
        if not self.all_returns_fixed_tuple:
            return
        if isinstance(expr, cst.IfExp):
            self._record_fixed_tuple(expr.body)
            self._record_fixed_tuple(expr.orelse)
            return
        if not isinstance(expr, cst.Tuple) or not expr.elements:
            self.all_returns_fixed_tuple = False
            return
        if any(isinstance(el, cst.StarredElement) for el in expr.elements):
            self.all_returns_fixed_tuple = False
            return
        length = len(expr.elements)
        if self.fixed_tuple_len is None:
            self.fixed_tuple_len = length
            self.fixed_tuple_slot_types = [set() for _ in range(length)]
            self.fixed_tuple_slot_unknown = [False] * length
        elif self.fixed_tuple_len != length:
            self.all_returns_fixed_tuple = False
            return
        for idx, elem in enumerate(expr.elements):
            slot_inferred = infer_expr_types_in_scope(
                elem.value, self.local_types, self.known_class_names
            )
            if slot_inferred is None:
                self.fixed_tuple_slot_unknown[idx] = True
            else:
                self.fixed_tuple_slot_types[idx].update(slot_inferred)


def summarize_returns(
    stmts: list[cst.BaseStatement],
    param_non_none_names: set[str],
    known_class_names: set[str],
    *,
    param_types: dict[str, str],
) -> ReturnSummary:
    """Inspect all return statements and control flow inside a function body."""
    summary = ReturnSummary()
    if is_stub_body(stmts):
        summary.is_stub = True
        return summary

    local_non_none = collect_local_non_none_names(stmts, param_non_none_names, known_class_names)
    local_types = collect_local_types(stmts, param_types, known_class_names)
    collector = _ReturnCollector(
        local_non_none=local_non_none,
        local_types=local_types,
        known_class_names=known_class_names,
    )
    for stmt in stmts:
        stmt.visit(collector)

    summary.is_generator = collector.is_generator
    summary.has_returns = collector.has_returns
    summary.returns_none = collector.returns_none
    summary.all_returns_non_none = collector.all_returns_non_none
    summary.has_non_literal_return = collector.has_non_literal_return
    summary.returned_literals = collector.returned_literals
    summary.returned_types = collector.returned_types
    summary.has_unknown_return_type = collector.has_unknown_return_type
    summary.all_returns_fixed_tuple = collector.all_returns_fixed_tuple
    summary.fixed_tuple_len = collector.fixed_tuple_len
    summary.fixed_tuple_slot_types = collector.fixed_tuple_slot_types
    summary.fixed_tuple_slot_unknown = collector.fixed_tuple_slot_unknown
    summary.has_yields = collector.has_yields
    summary.all_yields_non_none = collector.all_yields_non_none
    summary.all_returns_non_none_seq = collector.all_returns_non_none_seq
    summary.has_non_empty_seq_element = collector.has_non_empty_seq_element
    summary.all_returns_non_none_dict = collector.all_returns_non_none_dict
    summary.has_non_empty_dict_entry = collector.has_non_empty_dict_entry
    summary.all_returns_const_str_dict = collector.all_returns_const_str_dict
    summary.dict_return_count = collector.dict_return_count
    summary.dict_key_presence = collector.dict_key_presence
    summary.dict_key_types = collector.dict_key_types
    summary.dict_key_unknown = collector.dict_key_unknown
    summary.all_returns_enum_attr = collector.all_returns_enum_attr
    summary.returned_enum_attrs = collector.returned_enum_attrs
    summary.all_returns_typed_seq = collector.all_returns_typed_seq
    summary.seq_elem_types = collector.seq_elem_types
    summary.all_returns_typed_dict = collector.all_returns_typed_dict
    summary.dict_val_types = collector.dict_val_types
    summary.all_yields_typed = collector.all_yields_typed
    summary.yield_types = collector.yield_types
    summary.always_raises = block_always_raises(stmts) and not contains_not_implemented_raise(stmts)
    summary.can_fallthrough = not block_always_terminates(stmts)
    return summary


def _comp_non_none_targets(for_in: cst.CompFor) -> set[str]:
    """Extract variable names guarded by `x is not None` inside comprehension `if` clauses."""
    guarded: set[str] = set()
    curr: cst.CompFor | None = for_in
    while curr is not None:
        for comp_if in curr.ifs:
            name = _extract_is_not_none_name(comp_if.test)
            if name is not None:
                guarded.add(name)
        curr = curr.inner_for_in
    return guarded


def _extract_is_not_none_name(test: cst.BaseExpression) -> str | None:
    """Return `x` if test is `x is not None` or `None is not x`."""
    if not isinstance(test, cst.Comparison) or len(test.comparisons) != 1:
        return None
    comp = test.comparisons[0]
    if not isinstance(comp.operator, cst.IsNot):
        return None
    if isinstance(test.left, cst.Name) and is_none_expr(comp.comparator):
        return test.left.value
    if is_none_expr(test.left) and isinstance(comp.comparator, cst.Name):
        return comp.comparator.value
    return None
