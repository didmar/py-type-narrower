"""Classify classes and fields: enums, TypedDicts, dataclasses, attrs and pydantic."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Literal as TypingLiteral

import libcst as cst

from py_type_narrower.indexer.model import (
    ENUM_BASE_NAMES,
    INTENUM_BASE_NAMES,
    STRENUM_BASE_NAMES,
    ClassInfo,
    FieldInfo,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    base_primitive_annotation,
    expr_to_code,
    extract_literal,
    extract_not_required_inner,
    extract_optional_inner,
    extract_required_inner,
    is_none_expr,
)


def build_field_info(
    stmt: cst.AnnAssign,
    ann_str: str,
    *,
    position: tuple[int, int],
    kw_only_active: bool,
    typeddict_total: bool | None = None,
) -> FieldInfo | None:
    """Build a FieldInfo from a single class-body AnnAssign, skipping init=False fields."""
    if not isinstance(stmt.target, cst.Name):
        return None
    val = stmt.value
    field_kw_only = kw_only_active
    has_default = val is not None
    default_is_none = False
    default_lit: ExtractedLiteral | None = None

    if val is not None and _is_structured_field_call(val):
        init_flag, dc_has_default, dc_kw_only, default_is_none, default_lit = (
            _parse_structured_field_call(val)
        )
        if not init_flag:
            return None
        has_default = dc_has_default
        field_kw_only = field_kw_only or dc_kw_only
    elif val is not None:
        default_is_none = is_none_expr(val)
        default_lit = extract_literal(val)

    is_typeddict = typeddict_total is not None
    not_req_inner = extract_not_required_inner(stmt.annotation) if is_typeddict else None
    req_inner = extract_required_inner(stmt.annotation) if is_typeddict else None
    is_not_required = not_req_inner is not None or (
        is_typeddict and not typeddict_total and req_inner is None
    )
    return FieldInfo(
        name=stmt.target.value,
        line=position[0],
        col=position[1],
        annotation_str=ann_str,
        primitive_kind=base_primitive_annotation(stmt.annotation),
        optional_inner=extract_optional_inner(stmt.annotation),
        has_default=has_default or is_not_required,
        default_is_none=default_is_none,
        default_literal=default_lit,
        is_kw_only=field_kw_only,
        is_not_required=is_not_required,
        not_required_inner=not_req_inner,
    )


def detect_enum_kind(bases: list[str]) -> TypingLiteral["str", "int"] | None:
    """Return 'str' or 'int' if class bases define a StrEnum or IntEnum."""
    if any(b in STRENUM_BASE_NAMES for b in bases):
        return "str"
    if any(b in INTENUM_BASE_NAMES for b in bases):
        return "int"
    if any(b in ENUM_BASE_NAMES for b in bases):
        if "str" in bases or "builtins.str" in bases:
            return "str"
        if "int" in bases or "builtins.int" in bases:
            return "int"
    return None


def has_plain_enum_base(bases: list[str]) -> bool:
    """Return True if class bases inherit from plain `Enum` without `str`/`int`."""
    return any(b in ENUM_BASE_NAMES for b in bases)


def extract_plain_enum_members(
    node: cst.ClassDef,
) -> tuple[frozenset[str], frozenset[ExtractedLiteral], TypingLiteral["str", "int"] | None]:
    """Extract member names, uniform str/int literal values, and inferred kind from a plain Enum."""
    if not isinstance(node.body, cst.IndentedBlock):
        return (frozenset(), frozenset(), None)
    members: set[str] = set()
    values: set[ExtractedLiteral] = set()
    kinds: set[str] = set()
    has_non_literal_member = False
    for stmt in node.body.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if not isinstance(small, cst.Assign) or len(small.targets) != 1:
                continue
            target = small.targets[0].target
            if not isinstance(target, cst.Name) or target.value.startswith("_"):
                continue
            members.add(target.value)
            lit = extract_literal(small.value)
            if lit is not None and lit.kind in {"str", "int"}:
                values.add(lit)
                kinds.add(lit.kind)
            else:
                has_non_literal_member = True
    if has_non_literal_member or len(kinds) != 1 or not values:
        return (frozenset(members), frozenset(), None)
    inferred_kind: TypingLiteral["str", "int"] = "str" if next(iter(kinds)) == "str" else "int"
    return (frozenset(members), frozenset(values), inferred_kind)


def extract_enum_members(
    node: cst.ClassDef,
    enum_kind: TypingLiteral["str", "int"],
) -> tuple[
    frozenset[str],
    frozenset[ExtractedLiteral],
    tuple[tuple[str, ExtractedLiteral], ...],
]:
    """Extract member names, constant literal values, and ordered pairs from a StrEnum/IntEnum."""
    if not isinstance(node.body, cst.IndentedBlock):
        return (frozenset(), frozenset(), ())
    members: set[str] = set()
    values: set[ExtractedLiteral] = set()
    pairs: list[tuple[str, ExtractedLiteral]] = []
    has_non_literal_member = False
    for stmt in node.body.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if not isinstance(small, cst.Assign) or len(small.targets) != 1:
                continue
            target = small.targets[0].target
            if not isinstance(target, cst.Name) or target.value.startswith("_"):
                continue
            members.add(target.value)
            lit = extract_literal(small.value)
            if lit is not None and lit.kind == enum_kind:
                values.add(lit)
                pairs.append((target.value, lit))
            else:
                has_non_literal_member = True
    if has_non_literal_member:
        return (frozenset(members), frozenset(), ())
    return (frozenset(members), frozenset(values), tuple(pairs))


def extract_typeddict_total(node: cst.ClassDef) -> bool:
    """Return False if a TypedDict class declares `total=False`, else True."""
    for kw in node.keywords:
        if kw.keyword is not None and kw.keyword.value == "total":
            lit = extract_literal(kw.value)
            if lit is not None and lit.kind == "bool" and isinstance(lit.value, bool):
                return lit.value
    return True


def inspect_dataclass_decorator(node: cst.ClassDef) -> tuple[bool, bool]:
    """Return `(is_dataclass, is_kw_only)` from class decorators."""
    for dec in node.decorators:
        expr = dec.decorator
        kw_only = False
        if isinstance(expr, cst.Call):
            for arg in expr.args:
                if (
                    arg.keyword is not None
                    and arg.keyword.value == "kw_only"
                    and isinstance(arg.value, cst.Name)
                    and arg.value.value == "True"
                ):
                    kw_only = True
            expr = expr.func
        code = expr_to_code(expr)
        if (
            code in {"dataclass", "dataclasses.dataclass"}
            or code.rsplit(".", maxsplit=1)[-1] == "dataclass"
        ):
            return (True, kw_only)
    return (False, False)


_ATTRS_DECORATOR_NAMES: frozenset[str] = frozenset(
    {
        "define",
        "attrs.define",
        "frozen",
        "attrs.frozen",
        "mutable",
        "attrs.mutable",
        "attr.s",
        "attr.attrs",
        "attrs.attrs",
    }
)


def inspect_attrs_decorator(node: cst.ClassDef) -> tuple[bool, bool]:
    """Return `(is_attrs, is_kw_only)` from attrs class decorators."""
    for dec in node.decorators:
        expr = dec.decorator
        kw_only = False
        if isinstance(expr, cst.Call):
            for arg in expr.args:
                if (
                    arg.keyword is not None
                    and arg.keyword.value == "kw_only"
                    and isinstance(arg.value, cst.Name)
                    and arg.value.value == "True"
                ):
                    kw_only = True
            expr = expr.func
        if expr_to_code(expr) in _ATTRS_DECORATOR_NAMES:
            return (True, kw_only)
    return (False, False)


def _is_structured_field_call(expr: cst.BaseExpression) -> bool:
    """Return True if expr is a dataclass, attrs, or Pydantic field specification call."""
    if not isinstance(expr, cst.Call):
        return False
    code = expr_to_code(expr.func)
    return code in {
        "field",
        "dataclasses.field",
        "attrs.field",
        "attr.field",
        "attr.ib",
        "Field",
        "pydantic.Field",
    }


def _parse_structured_field_call(
    expr: cst.BaseExpression,
) -> tuple[bool, bool, bool, bool, ExtractedLiteral | None]:
    """Parse `(init, has_default, kw_only, default_is_none, default_lit)` from a field() call."""
    if not isinstance(expr, cst.Call):
        return (True, False, False, False, None)
    init_flag = True
    has_default = False
    kw_only = False
    default_is_none = False
    default_lit: ExtractedLiteral | None = None
    for idx, arg in enumerate(expr.args):
        if arg.keyword is None and idx == 0 and not isinstance(arg.value, cst.Ellipsis):
            has_default = True
            default_is_none = is_none_expr(arg.value)
            default_lit = extract_literal(arg.value)
            continue
        if arg.keyword is None:
            continue
        kw = arg.keyword.value
        if kw == "init" and isinstance(arg.value, cst.Name) and arg.value.value == "False":
            init_flag = False
        elif kw == "default" and not isinstance(arg.value, cst.Ellipsis):
            has_default = True
            default_is_none = is_none_expr(arg.value)
            default_lit = extract_literal(arg.value)
        elif kw in {"default_factory", "factory"}:
            has_default = True
        elif kw == "kw_only" and isinstance(arg.value, cst.Name) and arg.value.value == "True":
            kw_only = True
    return (init_flag, has_default, kw_only, default_is_none, default_lit)


def is_single_typeddict_dict_arg(target: ClassInfo, args: Sequence[cst.Arg]) -> bool:
    """Return True if `args` is a single positional dict literal for a TypedDict call."""
    return (
        target.is_typeddict
        and len(args) == 1
        and args[0].keyword is None
        and args[0].star == ""
        and isinstance(args[0].value, cst.Dict)
    )


def collect_class_self_attr_types(cls_node: cst.ClassDef) -> dict[str, str]:
    """Collect declared `self.<attr>` types from class body, `__init__`, and `@property` methods."""
    if not isinstance(cls_node.body, cst.IndentedBlock):
        return {}
    attr_types: dict[str, str] = {}
    for stmt in cls_node.body.body:
        if isinstance(stmt, cst.SimpleStatementLine):
            for small in stmt.body:
                if isinstance(small, cst.AnnAssign) and isinstance(small.target, cst.Name):
                    ann_str = expr_to_code(small.annotation.annotation)
                    if not ann_str.startswith(("ClassVar", "typing.ClassVar")):
                        attr_types[small.target.value] = ann_str
        elif isinstance(stmt, cst.FunctionDef):
            if stmt.name.value == "__init__":
                _collect_init_self_attr_types(stmt, attr_types)
            elif stmt.returns is not None and has_decorator(stmt, {"property"}):
                attr_types[stmt.name.value] = expr_to_code(stmt.returns.annotation)
    return attr_types


def has_decorator(node: cst.FunctionDef | cst.ClassDef, names: set[str]) -> bool:
    """Return True if a function or class has any decorator matching one of `names`."""
    for dec in node.decorators:
        expr = dec.decorator
        if isinstance(expr, cst.Call):
            expr = expr.func
        code = expr_to_code(expr)
        if code in names or code.split(".")[-1] in names:
            return True
    return False


def _collect_init_self_attr_types(init_fn: cst.FunctionDef, out: dict[str, str]) -> None:
    """Collect `self.x: T = ...` and `self.x = typed_param` types inside `__init__`."""
    if not isinstance(init_fn.body, cst.IndentedBlock):
        return
    param_types: dict[str, str] = {}
    for p in (
        *init_fn.params.posonly_params,
        *init_fn.params.params,
        *init_fn.params.kwonly_params,
    ):
        if p.annotation is not None:
            param_types[p.name.value] = expr_to_code(p.annotation.annotation)
    for stmt in init_fn.body.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if (
                isinstance(small, cst.AnnAssign)
                and isinstance(small.target, cst.Attribute)
                and isinstance(small.target.value, cst.Name)
                and small.target.value.value == "self"
            ):
                out[small.target.attr.value] = expr_to_code(small.annotation.annotation)
            elif (
                isinstance(small, cst.Assign)
                and len(small.targets) == 1
                and isinstance(small.targets[0].target, cst.Attribute)
                and isinstance(small.targets[0].target.value, cst.Name)
                and small.targets[0].target.value.value == "self"
                and isinstance(small.value, cst.Name)
                and small.value.value in param_types
            ):
                out.setdefault(small.targets[0].target.attr.value, param_types[small.value.value])
