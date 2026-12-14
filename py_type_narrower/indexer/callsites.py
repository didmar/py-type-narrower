"""Call-site pass: record argument observations, return uses and sink flows per module."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Literal as TypingLiteral

import libcst as cst

from py_type_narrower.indexer.call_resolution import (
    CallResolver,
    LocalVarBinding,
    extract_class_ref,
)
from py_type_narrower.indexer.class_kinds import is_single_typeddict_dict_arg
from py_type_narrower.indexer.model import (
    ClassInfo,
    CodebaseIndex,
    FieldInfo,
    FunctionInfo,
    ModuleContext,
    ParamCallStats,
    ParamInfo,
    ReturnUseStats,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    expr_to_code,
    extract_literal,
    extract_literal_values_from_annotation,
    extract_optional_inner,
    infer_simple_expr_type,
    is_definitely_non_none_expr,
)


class _CallSiteCollector(cst.CSTVisitor):
    """Resolve call expressions across a module and record argument observations."""

    def __init__(
        self,
        ctx: ModuleContext,
        index: CodebaseIndex,
        classes_by_short_name: dict[str, list[ClassInfo]],
    ) -> None:
        self.ctx = ctx
        self.index = index
        self._class_stack: list[str] = []
        self._return_typeddict_stack: list[ClassInfo | None] = []
        self._func_depth = 0
        # Each entry is `(is_class_scope, bindings)`; class scopes do not enclose methods in Python.
        self._scope_stack: list[tuple[bool, dict[str, LocalVarBinding]]] = [(False, {})]
        self._resolver = CallResolver(
            ctx, index, classes_by_short_name, self._class_stack, self._scope_stack
        )

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_stack.append(node.name.value)
        self._scope_stack.append((True, {}))
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
        self._scope_stack.pop()
        self._class_stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        in_nested = self._func_depth > 0
        self._func_depth += 1
        func_qualname: str | None = None
        if not in_nested:
            cls_name = self._class_stack[-1] if self._class_stack else None
            candidate_qual = (
                f"{self.ctx.module_name}.{cls_name}.{node.name.value}"
                if cls_name is not None
                else f"{self.ctx.module_name}.{node.name.value}"
            )
            if candidate_qual in self.index.functions:
                func_qualname = candidate_qual

        scope: dict[str, LocalVarBinding] = {}
        for p in (*node.params.posonly_params, *node.params.params, *node.params.kwonly_params):
            ann = p.annotation
            lits = extract_literal_values_from_annotation(ann)
            ann_str = expr_to_code(ann.annotation) if ann is not None else None
            class_ref = extract_class_ref(ann)
            is_non_none = (
                ann is not None and extract_optional_inner(ann) is None and ann_str != "None"
            )
            origin = (func_qualname, p.name.value) if func_qualname is not None else None
            scope[p.name.value] = LocalVarBinding(
                literals=lits,
                is_non_none=is_non_none,
                class_type=class_ref,
                inferred_type=ann_str,
                origin_param=origin,
            )
        self._scope_stack.append((False, scope))
        ret_td: ClassInfo | None = None
        if node.returns is not None:
            ret_ref = expr_to_code(node.returns.annotation).strip("'\"")
            candidate = self._resolver.lookup_class_by_ref(ret_ref)
            if candidate is not None and candidate.is_typeddict:
                ret_td = candidate
        self._return_typeddict_stack.append(ret_td)
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        self._func_depth -= 1
        self._scope_stack.pop()
        self._return_typeddict_stack.pop()

    def visit_Return(self, node: cst.Return) -> bool:
        if node.value is not None and not self.ctx.is_test_file:
            src = self._resolver.resolve_expr_source_func(node.value)
            if src is not None:
                stats = self.index.return_use_stats.setdefault(src[0], ReturnUseStats())
                stats.escapes_via_return = True
        if (
            self._return_typeddict_stack
            and self._return_typeddict_stack[-1] is not None
            and isinstance(node.value, cst.Dict)
        ):
            self._bind_typeddict_literal(self._return_typeddict_stack[-1], node.value, 0)
        return True

    def visit_Assign(self, node: cst.Assign) -> bool:
        if len(node.targets) == 1:
            target = node.targets[0].target
            if isinstance(target, cst.Name):
                self._record_var_value(target.value, node.value, annotation=None)
            elif isinstance(target, cst.Attribute):
                self._record_attr_write(target, node.value)
            elif isinstance(target, cst.Subscript):
                self._record_typeddict_subscript_write(target, node.value)
            else:
                self._bind_unknown_target(target)
        else:
            for assign_target in node.targets:
                self._bind_unknown_target(assign_target.target)
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if isinstance(node.target, cst.Name):
            self._record_var_value(node.target.value, node.value, annotation=node.annotation)
            if isinstance(node.value, cst.Dict):
                ann_ref = expr_to_code(node.annotation.annotation).strip("'\"")
                td_cls = self._resolver.lookup_class_by_ref(ann_ref)
                if td_cls is not None and td_cls.is_typeddict:
                    self._bind_typeddict_literal(td_cls, node.value, 0)
        return True

    def visit_AugAssign(self, node: cst.AugAssign) -> bool:
        if not self.ctx.is_test_file and isinstance(
            node.operator,
            (
                cst.AddAssign,
                cst.SubtractAssign,
                cst.MultiplyAssign,
                cst.DivideAssign,
                cst.FloorDivideAssign,
                cst.ModuloAssign,
            ),
        ):
            self._mark_numeric_scalar_use(node.value)
        if isinstance(node.target, cst.Name):
            scope = self._scope_stack[-1][1]
            existing = scope.get(node.target.value)
            if existing is not None:
                scope[node.target.value] = LocalVarBinding(
                    literals=None,
                    is_non_none=existing.is_non_none,
                    class_type=existing.class_type,
                    inferred_type=existing.inferred_type,
                )
        return True

    def visit_Comparison(self, node: cst.Comparison) -> bool:
        if self.ctx.is_test_file:
            return True
        prev: cst.BaseExpression = node.left
        for comp in node.comparisons:
            op = comp.operator
            if isinstance(
                op, (cst.LessThan, cst.LessThanEqual, cst.GreaterThan, cst.GreaterThanEqual)
            ):
                self._mark_numeric_scalar_use(prev)
                self._mark_numeric_scalar_use(comp.comparator)
            elif isinstance(op, (cst.Equal, cst.NotEqual)):
                self._mark_categorical_use(prev)
                self._mark_categorical_use(comp.comparator)
            elif isinstance(op, (cst.In, cst.NotIn)):
                self._mark_categorical_use(prev)
            prev = comp.comparator
        return True

    def visit_BinaryOperation(self, node: cst.BinaryOperation) -> bool:
        if not self.ctx.is_test_file and isinstance(
            node.operator,
            (
                cst.Add,
                cst.Subtract,
                cst.Multiply,
                cst.Divide,
                cst.FloorDivide,
                cst.Modulo,
                cst.Power,
            ),
        ):
            self._mark_numeric_scalar_use(node.left)
            self._mark_numeric_scalar_use(node.right)
        return True

    def visit_UnaryOperation(self, node: cst.UnaryOperation) -> bool:
        if not self.ctx.is_test_file and isinstance(node.operator, (cst.Minus, cst.Plus)):
            self._mark_numeric_scalar_use(node.expression)
        return True

    def visit_Match(self, node: cst.Match) -> bool:
        if not self.ctx.is_test_file:
            self._mark_categorical_use(node.subject)
        return True

    def visit_For(self, node: cst.For) -> bool:
        self._bind_unknown_target(node.target)
        return True

    def visit_WithItem(self, node: cst.WithItem) -> bool:
        if node.asname is not None:
            self._bind_unknown_target(node.asname.name)
        return True

    def _bind_unknown_target(self, target: cst.BaseExpression) -> None:
        """Bind simple or unpacked target names as unknown so they shadow outer scopes."""
        if isinstance(target, cst.Name):
            self._scope_stack[-1][1][target.value] = LocalVarBinding()
        elif isinstance(target, (cst.Tuple, cst.List)):
            for elem in target.elements:
                if isinstance(elem, (cst.Element, cst.StarredElement)):
                    self._bind_unknown_target(elem.value)

    def visit_Call(self, node: cst.Call) -> bool:
        if self._handle_partial_call(node):
            return True

        target_fn, is_bound_call = self._resolver.resolve_call_target(node.func)
        if target_fn is not None:
            if not self.ctx.is_test_file:
                use_stats = self.index.return_use_stats.setdefault(
                    target_fn.qualname, ReturnUseStats()
                )
                use_stats.total_calls += 1
            self._bind_call_arguments(target_fn, node.args, is_bound=is_bound_call)
            return True

        target_cls = self._resolver.resolve_structured_class_target(node.func)
        if target_cls is not None:
            self._bind_field_arguments(target_cls, node.args)
        return True

    def _handle_partial_call(self, node: cst.Call) -> bool:
        """Record bound arguments from `functools.partial(target, *args, **kwargs)`."""
        if not self._resolver.is_partial_callee(node.func) or not node.args:
            return False
        first = node.args[0]
        if first.keyword is not None or first.star != "":
            return False
        bound_args = node.args[1:]
        target_fn, is_bound_call = self._resolver.resolve_call_target(first.value)
        if target_fn is not None:
            self._bind_call_arguments(
                target_fn, bound_args, is_bound=is_bound_call, record_omitted=False
            )
            return True
        target_cls = self._resolver.resolve_structured_class_target(first.value)
        if target_cls is not None:
            self._bind_field_arguments(target_cls, bound_args, record_omitted=False)
            return True
        return False

    def _record_sink_flow(
        self,
        expr: cst.BaseExpression,
        sink_kind: TypingLiteral["param", "field"],
        owner_qual: str,
        slot_name: str,
    ) -> None:
        """Record that a non-test call's return value flows into an indexed param or field sink."""
        if self.ctx.is_test_file:
            return
        src = self._resolver.resolve_expr_source_func(expr)
        if src is None:
            return
        src_qual, binding = src
        use_stats = self.index.return_use_stats.setdefault(src_qual, ReturnUseStats())
        use_stats.sinks.add((sink_kind, owner_qual, slot_name))
        if binding is None:
            use_stats.sink_call_count += 1
        elif not binding.counted_in_sink:
            binding.counted_in_sink = True
            use_stats.sink_call_count += 1

    def _mark_numeric_scalar_use(self, expr: cst.BaseExpression) -> None:
        """Record that an indexed function's return value is used in ordering or arithmetic."""
        src = self._resolver.resolve_expr_source_func(expr)
        if src is not None:
            use_stats = self.index.return_use_stats.setdefault(src[0], ReturnUseStats())
            use_stats.used_as_numeric_scalar = True

    def _mark_categorical_use(self, expr: cst.BaseExpression) -> None:
        """Record that an indexed function's return value is inspected with ==/!=/in/match."""
        src = self._resolver.resolve_expr_source_func(expr)
        if src is not None:
            use_stats = self.index.return_use_stats.setdefault(src[0], ReturnUseStats())
            use_stats.used_in_categorical_check = True

    def _record_attr_write(self, target: cst.Attribute, value: cst.BaseExpression) -> None:
        """Record `obj.field = value` writes against indexed structured-model fields."""
        if not isinstance(target.value, cst.Name):
            return
        receiver = target.value.value
        cls_info = self._resolver.resolve_receiver_class(receiver)
        if cls_info is None or not cls_info.is_structured_model:
            return
        field_name = target.attr.value
        if any(f.name == field_name for f in cls_info.fields):
            stats = self.index.field_stats.setdefault(
                (cls_info.qualname, field_name), ParamCallStats()
            )
            stats.observations.append(self._resolver.classify_arg_expr(value, 0))
            self._record_sink_flow(value, "field", cls_info.qualname, field_name)

    def _record_typeddict_subscript_write(
        self,
        target: cst.Subscript,
        value: cst.BaseExpression,
    ) -> None:
        """Record `td_var["key"] = value` writes against indexed TypedDict fields."""
        if not isinstance(target.value, cst.Name) or len(target.slice) != 1:
            return
        cls_info = self._resolver.resolve_receiver_class(target.value.value)
        if cls_info is None or not cls_info.is_typeddict:
            return
        first = target.slice[0].slice
        if not isinstance(first, cst.Index):
            return
        key_lit = extract_literal(first.value)
        if key_lit is None or key_lit.kind != "str" or not isinstance(key_lit.value, str):
            return
        field_name = key_lit.value
        if any(f.name == field_name for f in cls_info.fields):
            stats = self.index.field_stats.setdefault(
                (cls_info.qualname, field_name), ParamCallStats()
            )
            stats.observations.append(self._resolver.classify_arg_expr(value, 0))
            self._record_sink_flow(value, "field", cls_info.qualname, field_name)

    def _bind_typeddict_literal(self, target: ClassInfo, expr: cst.Dict, line: int) -> None:
        """Bind keys/values of a dict literal typed as `target` TypedDict onto field_stats."""
        fields = target.fields
        by_name = {f.name: f for f in fields}
        if any(not isinstance(el, cst.DictElement) for el in expr.elements):
            for f in fields:
                stats = self.index.field_stats.setdefault(
                    (target.qualname, f.name), ParamCallStats()
                )
                stats.has_dynamic_star_call = True
            return

        bound: set[str] = set()
        for el in expr.elements:
            if not isinstance(el, cst.DictElement):
                continue
            key_lit = extract_literal(el.key)
            if key_lit is None or key_lit.kind != "str" or not isinstance(key_lit.value, str):
                for f in fields:
                    stats = self.index.field_stats.setdefault(
                        (target.qualname, f.name), ParamCallStats()
                    )
                    stats.has_dynamic_star_call = True
                return
            key = key_lit.value
            if key in by_name:
                bound.add(key)
                stats = self.index.field_stats.setdefault((target.qualname, key), ParamCallStats())
                stats.observations.append(self._resolver.classify_arg_expr(el.value, line))
                self._record_sink_flow(el.value, "field", target.qualname, key)

        for fld in fields:
            if fld.name not in bound:
                stats = self.index.field_stats.setdefault(
                    (target.qualname, fld.name), ParamCallStats()
                )
                stats.omitted_count += 1

    def _bind_field_arguments(
        self,
        target: ClassInfo,
        args: Sequence[cst.Arg],
        *,
        record_omitted: bool = True,
    ) -> None:
        """Bind constructor call arguments onto structured-model fields."""
        if record_omitted and is_single_typeddict_dict_arg(target, args):
            dict_expr = args[0].value
            if isinstance(dict_expr, cst.Dict):
                self._bind_typeddict_literal(target, dict_expr, 0)
            return
        fields = target.fields
        if any(arg.star in {"*", "**"} for arg in args):
            for f in fields:
                stats = self.index.field_stats.setdefault(
                    (target.qualname, f.name), ParamCallStats()
                )
                stats.has_dynamic_star_call = True
            return

        bound = self._record_bound_field_args(target, fields, args)
        if record_omitted:
            for fld in fields:
                if fld.name not in bound:
                    stats = self.index.field_stats.setdefault(
                        (target.qualname, fld.name), ParamCallStats()
                    )
                    stats.omitted_count += 1

    def _record_bound_field_args(
        self,
        target: ClassInfo,
        fields: list[FieldInfo],
        args: Sequence[cst.Arg],
    ) -> set[str]:
        """Record positional and keyword arguments onto structured-model fields."""
        pos_fields = [f for f in fields if not f.is_kw_only]
        by_name = {f.name: f for f in fields}
        bound: set[str] = set()
        pos_idx = 0
        for arg in args:
            field_name: str | None = None
            if arg.keyword is not None:
                if arg.keyword.value in by_name:
                    field_name = arg.keyword.value
            elif pos_idx < len(pos_fields):
                field_name = pos_fields[pos_idx].name
                pos_idx += 1
            if field_name is not None:
                bound.add(field_name)
                stats = self.index.field_stats.setdefault(
                    (target.qualname, field_name), ParamCallStats()
                )
                stats.observations.append(self._resolver.classify_arg_expr(arg.value, 0))
                self._record_sink_flow(arg.value, "field", target.qualname, field_name)
        return bound

    def _record_var_value(
        self,
        var_name: str,
        value: cst.BaseExpression | None,
        annotation: cst.Annotation | None,
    ) -> None:
        """Update local scope knowledge for a variable assignment."""
        scope = self._scope_stack[-1][1]
        ann_lits = extract_literal_values_from_annotation(annotation)
        ann_str = expr_to_code(annotation.annotation) if annotation is not None else None
        ann_non_none = (
            annotation is not None
            and extract_optional_inner(annotation) is None
            and ann_str != "None"
        )
        val_lit = extract_literal(value) if value is not None else None
        val_lits: tuple[ExtractedLiteral, ...] | None = (val_lit,) if val_lit is not None else None
        val_non_none = value is not None and is_definitely_non_none_expr(value)
        val_type = infer_simple_expr_type(value) if value is not None else None

        class_type = extract_class_ref(annotation)
        ctor_name = self._resolver.extract_ctor_class_name(value) if value is not None else None
        if class_type is None and ctor_name is not None:
            class_type = ctor_name
            if isinstance(value, cst.Call):
                val_type = ctor_name
                val_non_none = True

        source_func: str | None = None
        if isinstance(value, cst.Call):
            callee_fn, _is_bound = self._resolver.resolve_call_target(value.func)
            if callee_fn is not None:
                source_func = callee_fn.qualname
            if val_type is None:
                call_ret = self._resolver.infer_indexed_call_return(value)
                if call_ret is not None:
                    val_type = call_ret.return_type
                    val_non_none = val_non_none or call_ret.is_non_none
                    if val_lits is None and call_ret.literals is not None:
                        val_lits = call_ret.literals
                    if class_type is None and call_ret.class_type is not None:
                        class_type = call_ret.class_type

        inferred_type = ann_str or val_type
        existing = scope.get(var_name)
        if existing is not None:
            merged_lits = ann_lits or (
                val_lits if val_lits is not None and existing.literals == val_lits else None
            )
            merged_type = (
                inferred_type
                if (inferred_type is not None and existing.inferred_type == inferred_type)
                else None
            )
            scope[var_name] = LocalVarBinding(
                literals=merged_lits,
                is_non_none=existing.is_non_none and (ann_non_none or val_non_none),
                class_type=class_type or existing.class_type,
                inferred_type=merged_type,
            )
            return

        lits = ann_lits or val_lits
        scope[var_name] = LocalVarBinding(
            literals=lits,
            is_non_none=ann_non_none or val_non_none,
            class_type=class_type,
            inferred_type=inferred_type,
            source_func=source_func,
        )

    def _bind_call_arguments(
        self,
        target: FunctionInfo,
        args: Sequence[cst.Arg],
        *,
        is_bound: bool,
        record_omitted: bool = True,
    ) -> None:
        """Bind positional and keyword call arguments onto target function parameters."""
        params = target.parameters
        if is_bound and target.is_method and not target.is_staticmethod and params:
            params = params[1:]  # Skip self / cls

        if any(arg.star in {"*", "**"} for arg in args):
            for p in params:
                stats = self.index.call_stats.setdefault(
                    (target.qualname, p.name), ParamCallStats()
                )
                stats.has_dynamic_star_call = True
            return

        bound_params = self._record_bound_call_args(target, params, args)
        if record_omitted:
            for param in params:
                if param.name not in bound_params:
                    stats = self.index.call_stats.setdefault(
                        (target.qualname, param.name), ParamCallStats()
                    )
                    stats.omitted_count += 1

    def _record_bound_call_args(
        self,
        target: FunctionInfo,
        params: list[ParamInfo],
        args: Sequence[cst.Arg],
    ) -> set[str]:
        """Record positional and keyword arguments onto target function parameters."""
        pos_params = [p for p in params if p.kind in {"posonly", "regular"}]
        by_name = {p.name: p for p in params}
        bound_params: set[str] = set()
        pos_idx = 0
        for arg in args:
            param_name: str | None = None
            if arg.keyword is not None:
                if arg.keyword.value in by_name:
                    param_name = arg.keyword.value
            elif pos_idx < len(pos_params):
                param_name = pos_params[pos_idx].name
                pos_idx += 1
            if param_name is not None:
                bound_params.add(param_name)
                self._record_arg_observation(target.qualname, param_name, arg.value, 0)
        return bound_params

    def _record_arg_observation(
        self,
        func_qualname: str,
        param_name: str,
        value_expr: cst.BaseExpression,
        line: int,
    ) -> None:
        """Classify one argument expression and append it to ParamCallStats."""
        stats = self.index.call_stats.setdefault((func_qualname, param_name), ParamCallStats())
        obs = self._resolver.classify_arg_expr(value_expr, line)
        stats.observations.append(obs)
        self._record_sink_flow(value_expr, "param", func_qualname, param_name)


def collect_module_calls(
    ctx: ModuleContext,
    index: CodebaseIndex,
    classes_by_short_name: dict[str, list[ClassInfo]],
) -> None:
    """Visit a module to resolve call sites and aggregate per-parameter argument observations."""
    collector = _CallSiteCollector(
        ctx=ctx, index=index, classes_by_short_name=classes_by_short_name
    )
    ctx.module.visit(collector)
