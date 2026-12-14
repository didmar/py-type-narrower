"""Resolve call targets, receiver classes and argument kinds during the call-site pass."""

from __future__ import annotations

from dataclasses import dataclass

import libcst as cst

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    expr_to_code,
    extract_literal,
    extract_literal_values_from_annotation,
    extract_optional_inner,
    extract_union_members,
    infer_simple_expr_type,
    is_definitely_non_none_expr,
    is_none_expr,
)
from py_type_narrower.indexer.hierarchy import collect_indexed_ancestors
from py_type_narrower.indexer.model import (
    ClassInfo,
    CodebaseIndex,
    FunctionInfo,
    ModuleContext,
    ObservedArg,
)


@dataclass(frozen=True)
class _CalleeReturnInfo:
    """Resolved return-type facts for an indexed call expression `callee(...)`."""

    return_type: str | None
    is_non_none: bool
    is_none: bool
    literals: tuple[ExtractedLiteral, ...] | None
    class_type: str | None
    enum_qualname: str | None


_KNOWN_CONCRETE_RETURN_BASES: frozenset[str] = frozenset(
    {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "complex",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
        "Sequence",
        "MutableSequence",
        "Mapping",
        "MutableMapping",
        "Iterable",
        "Iterator",
        "Collection",
        "AbstractSet",
        "Generator",
        "Path",
        "Literal",
        "None",
    }
)


@dataclass
class LocalVarBinding:
    """Lightweight per-scope type/literal knowledge for a local variable or parameter."""

    literals: tuple[ExtractedLiteral, ...] | None = None
    is_non_none: bool = False
    class_type: str | None = None
    inferred_type: str | None = None
    origin_param: tuple[str, str] | None = None
    source_func: str | None = None
    counted_in_sink: bool = False


class CallResolver:
    """Resolve call targets, receiver classes and argument kinds for one module.

    Shares the collector's class and scope stacks, so lookups always see the scope the collector
    is currently visiting.
    """

    def __init__(
        self,
        ctx: ModuleContext,
        index: CodebaseIndex,
        classes_by_short_name: dict[str, list[ClassInfo]],
        class_stack: list[str],
        scope_stack: list[tuple[bool, dict[str, LocalVarBinding]]],
    ) -> None:
        """Bind to a module and to the collector's live class and scope stacks."""
        self.ctx = ctx
        self.index = index
        self._classes_by_short_name = classes_by_short_name
        self._class_stack = class_stack
        self._scope_stack = scope_stack

    def is_partial_callee(self, func_expr: cst.BaseExpression) -> bool:
        """Return True if `func_expr` refers to `functools.partial`."""
        if isinstance(func_expr, cst.Name):
            return self.ctx.imports.get(func_expr.value) == "functools.partial"
        if isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            return (
                func_expr.attr.value == "partial"
                and self.ctx.module_imports.get(func_expr.value.value) == "functools"
            )
        return False

    def resolve_expr_source_func(
        self,
        expr: cst.BaseExpression,
    ) -> tuple[str, LocalVarBinding | None] | None:
        """Return `(func_qualname, binding_or_None)` if `expr` comes from an indexed function call."""
        if isinstance(expr, cst.Call):
            target_fn, _is_bound = self.resolve_call_target(expr.func)
            if target_fn is not None:
                return (target_fn.qualname, None)
            return None
        if isinstance(expr, cst.Name):
            binding = self._lookup_local_var(expr.value)
            if binding is not None and binding.source_func is not None:
                return (binding.source_func, binding)
        return None

    def resolve_receiver_class(self, receiver: str) -> ClassInfo | None:
        """Resolve `self` or a typed local variable to its ClassInfo if indexed."""
        if receiver == "self" and self._class_stack:
            qual = f"{self.ctx.module_name}.{self._class_stack[-1]}"
            return self.index.classes.get(qual)
        binding = self._lookup_local_var(receiver)
        if binding is None or binding.class_type is None:
            return None
        return self.lookup_class_by_ref(binding.class_type)

    def lookup_class_by_ref(self, class_ref: str) -> ClassInfo | None:
        """Resolve a class name in current module or imports to a ClassInfo."""
        for qual in (f"{self.ctx.module_name}.{class_ref}", self.ctx.imports.get(class_ref, "")):
            if qual in self.index.classes:
                return self.index.classes[qual]
        return None

    def resolve_structured_class_target(self, func_expr: cst.BaseExpression) -> ClassInfo | None:
        """Resolve a constructor call `MyDataclass(...)`, `MyDataclass[T](...)`, or `mod.MyDataclass(...)`."""
        if isinstance(func_expr, cst.Subscript):
            func_expr = func_expr.value
        candidates: list[str] = []
        if isinstance(func_expr, cst.Name):
            candidates.append(f"{self.ctx.module_name}.{func_expr.value}")
            imported = self.ctx.imports.get(func_expr.value)
            if imported:
                candidates.append(imported)
        elif isinstance(func_expr, cst.Attribute) and isinstance(func_expr.value, cst.Name):
            mod = self.ctx.module_imports.get(func_expr.value.value)
            if mod:
                candidates.append(f"{mod}.{func_expr.attr.value}")
        for qual in candidates:
            cls = self.index.classes.get(qual)
            if cls is not None and cls.is_structured_model and cls.fields:
                return cls
        return None

    def resolve_call_target(
        self, func_expr: cst.BaseExpression
    ) -> tuple[FunctionInfo | None, bool]:
        """Resolve a call target expression to `(FunctionInfo, is_bound_method_call)`."""
        if isinstance(func_expr, cst.Subscript):
            func_expr = func_expr.value
        if isinstance(func_expr, cst.Name):
            return self._resolve_name_call(func_expr.value)
        if isinstance(func_expr, cst.Attribute):
            return self._resolve_attr_call(func_expr)
        return (None, False)

    def _resolve_name_call(self, name: str) -> tuple[FunctionInfo | None, bool]:
        """Resolve a bare `name(...)` call to a function or class `__init__`."""
        candidates = [
            f"{self.ctx.module_name}.{name}",
            self.ctx.imports.get(name, ""),
        ]
        for qual in candidates:
            if qual in self.index.functions:
                return (self.index.functions[qual], False)
            init_qual = f"{qual}.__init__"
            if init_qual in self.index.functions:
                return (self.index.functions[init_qual], True)
        return (None, False)

    def _resolve_attr_call(self, attr: cst.Attribute) -> tuple[FunctionInfo | None, bool]:
        """Resolve `obj.method(...)`, `self.method(...)`, `Cls[T].method(...)`, or `mod.func(...)`."""
        method_name = attr.attr.value
        receiver_expr = attr.value.value if isinstance(attr.value, cst.Subscript) else attr.value
        if isinstance(receiver_expr, cst.Name):
            receiver = receiver_expr.value
            # 1. self.method(...) or cls.method(...)
            if receiver in {"self", "cls"} and self._class_stack:
                cls_name = self._class_stack[-1]
                fn = self._lookup_class_method(self.ctx.module_name, cls_name, method_name)
                if fn is not None:
                    return (fn, not fn.is_staticmethod)
            # 2. Imported module call: mod.func(...)
            if receiver in self.ctx.module_imports:
                mod_qual = f"{self.ctx.module_imports[receiver]}.{method_name}"
                if mod_qual in self.index.functions:
                    return (self.index.functions[mod_qual], False)
                init_qual = f"{mod_qual}.__init__"
                if init_qual in self.index.functions:
                    return (self.index.functions[init_qual], True)
            # 3. Direct class call: MyClass.method(...)
            fn = self._lookup_class_method(self.ctx.module_name, receiver, method_name)
            if fn is not None:
                return (fn, fn.is_classmethod)
            # 4. Typed local variable receiver: obj.method(...)
            binding = self._lookup_local_var(receiver)
            if binding is not None and binding.class_type is not None:
                fn = self._lookup_class_method(
                    self.ctx.module_name, binding.class_type, method_name
                )
                if fn is not None:
                    return (fn, not fn.is_staticmethod)
        return (None, False)

    def _lookup_class_method(
        self,
        module_name: str,
        class_ref: str,
        method_name: str,
    ) -> FunctionInfo | None:
        """Look up `class_ref.method_name` directly or on indexed ancestor classes."""
        cls_candidates = [class_ref, f"{module_name}.{class_ref}"]
        imported = self.ctx.imports.get(class_ref)
        if imported is not None:
            cls_candidates.append(imported)

        for cls_qual in cls_candidates:
            direct = self.index.functions.get(f"{cls_qual}.{method_name}")
            if direct is not None:
                return direct

        for cls_qual in cls_candidates:
            cls_info = self.index.classes.get(cls_qual)
            if cls_info is None:
                continue
            for ancestor in collect_indexed_ancestors(
                cls_info, self.index.classes, self._classes_by_short_name
            ):
                inherited = self.index.functions.get(f"{ancestor.qualname}.{method_name}")
                if inherited is not None:
                    return inherited
        return None

    def _lookup_local_var(self, name: str) -> LocalVarBinding | None:
        """Look up a variable binding from innermost scope outward, skipping enclosing class scopes."""
        if name in self._scope_stack[-1][1]:
            return self._scope_stack[-1][1][name]
        for is_class_scope, scope in reversed(self._scope_stack[:-1]):
            if not is_class_scope and name in scope:
                return scope[name]
        return None

    def classify_arg_expr(self, expr: cst.BaseExpression, line: int) -> ObservedArg:
        """Classify a call-site argument expression as None, literal(s), non-None, or unknown."""
        if is_none_expr(expr):
            return ObservedArg(
                file=self.ctx.file,
                line=line,
                is_test_caller=self.ctx.is_test_file,
                is_none=True,
                is_non_none=False,
                observed_type="None",
            )

        lit = extract_literal(expr)
        if lit is not None:
            return ObservedArg(
                file=self.ctx.file,
                line=line,
                is_test_caller=self.ctx.is_test_file,
                is_non_none=True,
                literals=(lit,),
                observed_type=lit.kind,
            )

        if isinstance(expr, cst.Name):
            return self._classify_name_arg(expr.value, line)

        if isinstance(expr, cst.Attribute) and isinstance(expr.value, cst.Name):
            enum_obs = self._classify_enum_attr_arg(expr, line)
            if enum_obs is not None:
                return enum_obs

        dict_keys = self._extract_const_str_dict_arg(expr) if isinstance(expr, cst.Dict) else None

        inferred = infer_simple_expr_type(expr)
        if (
            inferred is None
            and self._is_known_class_ctor_call(expr)
            and isinstance(expr, cst.Call)
            and isinstance(expr.func, cst.Name)
        ):
            inferred = expr.func.value

        if isinstance(expr, cst.Call) and inferred is None:
            call_obs = self._classify_indexed_call_arg(expr, line)
            if call_obs is not None:
                return call_obs

        is_non_none = is_definitely_non_none_expr(expr) or self._is_known_class_ctor_call(expr)
        return ObservedArg(
            file=self.ctx.file,
            line=line,
            is_test_caller=self.ctx.is_test_file,
            is_non_none=is_non_none,
            is_unknown=True,
            observed_type=inferred,
            dict_literal_keys=dict_keys if is_non_none else None,
        )

    def _classify_enum_attr_arg(self, expr: cst.Attribute, line: int) -> ObservedArg | None:
        """Return an ObservedArg if `expr` is `EnumCls.MEMBER` for an in-scope StrEnum/IntEnum."""
        if not isinstance(expr.value, cst.Name):
            return None
        enum_cls = self._resolve_in_scope_enum(expr.value.value)
        if enum_cls is None or expr.attr.value not in enum_cls.enum_members:
            return None
        return ObservedArg(
            file=self.ctx.file,
            line=line,
            is_test_caller=self.ctx.is_test_file,
            is_non_none=True,
            is_unknown=True,
            observed_type=enum_cls.name,
            enum_qualname=enum_cls.qualname,
        )

    def _classify_indexed_call_arg(self, expr: cst.Call, line: int) -> ObservedArg | None:
        """Return an ObservedArg if `expr` calls an indexed function with a concrete return type."""
        call_ret = self.infer_indexed_call_return(expr)
        if call_ret is None:
            return None
        target_fn, _is_bound = self.resolve_call_target(expr.func)
        return ObservedArg(
            file=self.ctx.file,
            line=line,
            is_test_caller=self.ctx.is_test_file,
            is_none=call_ret.is_none,
            is_non_none=call_ret.is_non_none,
            literals=call_ret.literals,
            is_unknown=call_ret.literals is None and not call_ret.is_none,
            observed_type=call_ret.return_type,
            enum_qualname=call_ret.enum_qualname,
            source_func=target_fn.qualname if target_fn is not None else None,
        )

    def _classify_name_arg(self, name: str, line: int) -> ObservedArg:
        """Classify a bare variable name argument using local scope bindings."""
        binding = self._lookup_local_var(name)
        if binding is not None:
            if binding.literals is not None:
                obs_type = binding.inferred_type or binding.literals[0].kind
                return ObservedArg(
                    file=self.ctx.file,
                    line=line,
                    is_test_caller=self.ctx.is_test_file,
                    is_non_none=True,
                    literals=binding.literals,
                    observed_type=obs_type,
                    forwarded_from=binding.origin_param,
                    source_func=binding.source_func,
                )
            if binding.is_non_none:
                enum_cls = (
                    self._resolve_in_scope_enum(binding.inferred_type)
                    if binding.inferred_type is not None
                    else None
                )
                return ObservedArg(
                    file=self.ctx.file,
                    line=line,
                    is_test_caller=self.ctx.is_test_file,
                    is_non_none=True,
                    is_unknown=True,
                    observed_type=binding.inferred_type,
                    enum_qualname=enum_cls.qualname if enum_cls is not None else None,
                    forwarded_from=binding.origin_param,
                    source_func=binding.source_func,
                )
            if binding.inferred_type is not None:
                return ObservedArg(
                    file=self.ctx.file,
                    line=line,
                    is_test_caller=self.ctx.is_test_file,
                    is_unknown=True,
                    observed_type=binding.inferred_type,
                    forwarded_from=binding.origin_param,
                    source_func=binding.source_func,
                )
            if binding.origin_param is not None or binding.source_func is not None:
                return ObservedArg(
                    file=self.ctx.file,
                    line=line,
                    is_test_caller=self.ctx.is_test_file,
                    is_unknown=True,
                    forwarded_from=binding.origin_param,
                    source_func=binding.source_func,
                )
        return ObservedArg(
            file=self.ctx.file,
            line=line,
            is_test_caller=self.ctx.is_test_file,
            is_unknown=True,
        )

    def _extract_const_str_dict_arg(
        self,
        expr: cst.Dict,
    ) -> tuple[tuple[str, str | None], ...] | None:
        """Extract `(key, inferred_val_type)` pairs if expr is a constant-string-key dict literal."""
        entries: list[tuple[str, str | None]] = []
        for elem in expr.elements:
            if not isinstance(elem, cst.DictElement):
                return None
            key_lit = extract_literal(elem.key)
            if key_lit is None or key_lit.kind != "str" or not isinstance(key_lit.value, str):
                return None
            val_type = self._infer_call_expr_type(elem.value)
            entries.append((key_lit.value, val_type))
        return tuple(entries)

    def _infer_call_expr_type(self, expr: cst.BaseExpression) -> str | None:
        """Infer a conservative static type string for an argument or dict-value expression."""
        if isinstance(expr, (cst.List, cst.Set)) and expr.elements:
            seq_type = self._infer_homogeneous_call_seq(expr)
            if seq_type is not None:
                return seq_type
        simple = infer_simple_expr_type(expr)
        if simple is not None:
            return simple
        if isinstance(expr, cst.Name):
            binding = self._lookup_local_var(expr.value)
            return binding.inferred_type if binding is not None else None
        if isinstance(expr, cst.Call):
            if self._is_known_class_ctor_call(expr) and isinstance(expr.func, cst.Name):
                return expr.func.value
            call_ret = self.infer_indexed_call_return(expr)
            return call_ret.return_type if call_ret is not None else None
        return None

    def _infer_homogeneous_call_seq(self, expr: cst.List | cst.Set) -> str | None:
        """Return `list[T]` / `set[T]` if every element shares one concrete inferred type."""
        container = "list" if isinstance(expr, cst.List) else "set"
        elem_types: set[str] = set()
        for elem in expr.elements:
            if isinstance(elem, cst.StarredElement):
                return None
            inferred_el = self._infer_call_expr_type(elem.value)
            if inferred_el is None or inferred_el in {"list", "dict", "set", "frozenset", "tuple"}:
                return None
            elem_types.add(inferred_el)
        return f"{container}[{next(iter(elem_types))}]" if len(elem_types) == 1 else None

    def infer_indexed_call_return(self, call: cst.Call) -> _CalleeReturnInfo | None:
        """Resolve return-type facts when `call` targets an indexed function/method."""
        callee, _is_bound = self.resolve_call_target(call.func)
        if callee is None:
            return None
        if callee.name == "__init__" and callee.class_name is not None:
            cls_qual = f"{callee.module_name}.{callee.class_name}"
            return _CalleeReturnInfo(
                return_type=callee.class_name,
                is_non_none=True,
                is_none=False,
                literals=None,
                class_type=cls_qual,
                enum_qualname=None,
            )
        return self._build_callee_return_info(callee)

    def _build_callee_return_info(self, callee: FunctionInfo) -> _CalleeReturnInfo | None:
        """Extract return-type facts from `callee.return_annotation_str`."""
        ret_str = callee.return_annotation_str
        if ret_str is None:
            return None
        stripped = ret_str.strip()
        if stripped in {"Any", "typing.Any", "object", "builtins.object"}:
            return None
        if stripped == "None":
            return _CalleeReturnInfo(
                return_type="None",
                is_non_none=False,
                is_none=True,
                literals=None,
                class_type=None,
                enum_qualname=None,
            )

        ann = _parse_annotation_str(stripped)
        lits = extract_literal_values_from_annotation(ann)
        if lits is not None:
            return _CalleeReturnInfo(
                return_type=stripped,
                is_non_none=True,
                is_none=False,
                literals=lits,
                class_type=None,
                enum_qualname=None,
            )

        if not self._is_concrete_return_type(stripped, callee):
            return None
        class_ref = extract_class_ref(ann)
        resolved_cls = (
            self._lookup_class_in_module(class_ref, callee.module_name)
            if class_ref is not None
            else None
        )
        resolved_class_type = resolved_cls.qualname if resolved_cls is not None else class_ref
        enum_qual = (
            resolved_cls.qualname
            if (resolved_cls is not None and resolved_cls.enum_kind is not None)
            else None
        )
        return _CalleeReturnInfo(
            return_type=stripped,
            is_non_none=callee.return_optional_inner is None,
            is_none=False,
            literals=None,
            class_type=resolved_class_type,
            enum_qualname=enum_qual,
        )

    def _is_concrete_return_type(self, ret_str: str, callee: FunctionInfo) -> bool:
        """Return True if every top-level union member is a known builtin or indexed class (not a TypeVar)."""
        ann = _parse_annotation_str(ret_str)
        members = extract_union_members(ann) if ann is not None else None
        parts = members if members is not None else (ret_str,)
        for part in parts:
            base = part.strip().strip("'\"").split("[", maxsplit=1)[0].strip()
            short = base.rsplit(".", maxsplit=1)[-1]
            if short in _KNOWN_CONCRETE_RETURN_BASES:
                continue
            if self._lookup_class_in_module(short, callee.module_name) is not None:
                continue
            if short in self._classes_by_short_name:
                continue
            return False
        return True

    def _lookup_class_in_module(self, class_name: str, module_name: str) -> ClassInfo | None:
        """Look up `class_name` defined in or imported into `module_name`."""
        direct = self.index.classes.get(f"{module_name}.{class_name}")
        if direct is not None:
            return direct
        imported_qual = self.index.module_imports.get(module_name, {}).get(class_name)
        return self.index.classes.get(imported_qual) if imported_qual is not None else None

    def _resolve_in_scope_enum(self, cls_name: str) -> ClassInfo | None:
        """Resolve a class name in the caller's module to an indexed StrEnum/IntEnum ClassInfo."""
        same_mod = self.index.classes.get(f"{self.ctx.module_name}.{cls_name}")
        if same_mod is not None and same_mod.enum_kind is not None:
            return same_mod
        imported_qual = self.ctx.imports.get(cls_name)
        if imported_qual is not None:
            imported_cls = self.index.classes.get(imported_qual)
            if imported_cls is not None and imported_cls.enum_kind is not None:
                return imported_cls
        return None

    def extract_ctor_class_name(self, expr: cst.BaseExpression) -> str | None:
        """Return class name from `Cls(...)` or `x or Cls(...)` when `Cls` is a known class."""
        if (
            isinstance(expr, cst.Call)
            and isinstance(expr.func, cst.Name)
            and self._is_known_class_ctor_call(expr)
        ):
            return expr.func.value
        if isinstance(expr, cst.BooleanOperation) and isinstance(expr.operator, cst.Or):
            return self.extract_ctor_class_name(expr.right)
        return None

    def _is_known_class_ctor_call(self, expr: cst.BaseExpression) -> bool:
        """Return True if expr is a direct call to an indexed class constructor."""
        if not isinstance(expr, cst.Call) or not isinstance(expr.func, cst.Name):
            return False
        cls_candidates = {
            f"{self.ctx.module_name}.{expr.func.value}",
            self.ctx.imports.get(expr.func.value, ""),
        }
        return any(c in self.index.classes for c in cls_candidates)


def _parse_annotation_str(annotation_str: str) -> cst.Annotation | None:
    """Parse a type annotation string into a `cst.Annotation`, or None on syntax error."""
    try:
        return cst.Annotation(annotation=cst.parse_expression(annotation_str))
    except cst.ParserSyntaxError:
        return None


def extract_class_ref(annotation: cst.Annotation | None) -> str | None:
    """Extract a bare class reference from `T`, `'T'`, `T | None`, `Optional[T]`, or `T[X]`."""
    if annotation is None:
        return None
    inner = extract_optional_inner(annotation)
    raw = inner if inner is not None else expr_to_code(annotation.annotation)
    cleaned = raw.strip().strip("'\"")
    bracket = cleaned.find("[")
    if bracket != -1:
        cleaned = cleaned[:bracket].strip()
    return cleaned or None
