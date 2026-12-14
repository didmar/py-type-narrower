"""Dict-shape aggregation, TypedDict matching and TypedDict scaffolds (NT109, NT206)."""

from __future__ import annotations

import keyword
from dataclasses import dataclass
from typing import TYPE_CHECKING

import libcst as cst

from py_type_narrower.cst_utils import (
    DictAnnotationSpec,
    ExtractedLiteral,
    extract_required_inner,
    format_literal_type,
    format_union_type,
    matches_union_member,
)
from py_type_narrower.models import TypedDictScaffold
from py_type_narrower.rules.type_strings import (
    ANY_OR_OBJECT_TYPES,
    IDENT_TOKEN_RE,
    all_type_tokens_visible,
    module_visible_type_names,
    parse_union_members,
    to_pascal_case,
)

if TYPE_CHECKING:
    from py_type_narrower.indexer import (
        ClassInfo,
        CodebaseIndex,
        FieldInfo,
        FunctionInfo,
        ParamCallStats,
    )
    from py_type_narrower.rules.context import RuleEvalContext


@dataclass(frozen=True)
class DictShape:
    """Observed constant-string-key shape aggregated across dict literals."""

    sample_count: int
    key_presence: dict[str, int]
    key_types: dict[str, set[str]]
    key_unknown: set[str]


@dataclass(frozen=True)
class _DictNarrowingResolution:
    """Resolved target type and metadata for a structured dict narrowing."""

    suggested_type: str
    is_fixable: bool
    needs_literal_import: bool
    matched_existing_td: bool
    detail: str
    scaffold: TypedDictScaffold | None = None


_MAX_TYPEDDICT_KEYS = 12
_BARE_CONTAINER_DEFAULTS: dict[str, str] = {
    "list": "list[Any]",
    "dict": "dict[str, Any]",
    "set": "set[Any]",
    "frozenset": "frozenset[Any]",
    "tuple": "tuple[Any, ...]",
}


def aggregate_callsite_dict_shape(stats: ParamCallStats) -> DictShape | None:
    """Aggregate constant-string-key dict observations across call sites."""
    key_presence: dict[str, int] = {}
    key_types: dict[str, set[str]] = {}
    key_unknown: set[str] = set()
    for obs in stats.observations:
        entries = obs.dict_literal_keys
        if entries is None:
            return None
        seen: set[str] = set()
        for key, val_type in entries:
            seen.add(key)
            if val_type is None:
                key_unknown.add(key)
            else:
                key_types.setdefault(key, set()).add(val_type)
        for key in seen:
            key_presence[key] = key_presence.get(key, 0) + 1
    if not key_presence:
        return None
    return DictShape(
        sample_count=len(stats.observations),
        key_presence=key_presence,
        key_types=key_types,
        key_unknown=key_unknown,
    )


def resolve_structured_dict_narrowing(
    *,
    dict_spec: DictAnnotationSpec,
    shape: DictShape,
    func: FunctionInfo,
    param_name: str | None,
    ctx: RuleEvalContext,
) -> _DictNarrowingResolution | None:
    """Choose best narrowing: existing in-scope TypedDict, dict[Literal, V], or TypedDict schema/scaffold."""
    max_literals = ctx.config.max_literals
    key_count = len(shape.key_presence)
    if key_count == 0 or key_count > max(max_literals, _MAX_TYPEDDICT_KEYS):
        return None

    matched_td = _find_matching_typeddict(shape, func.module_name, ctx.index)
    if matched_td is not None:
        keys_str = ", ".join(repr(k) for k in sorted(shape.key_presence))
        return _DictNarrowingResolution(
            suggested_type=matched_td,
            is_fixable=True,
            needs_literal_import=False,
            matched_existing_td=True,
            detail=f"Matches existing TypedDict `{matched_td}` for keys {{{keys_str}}}",
        )

    if (
        not dict_spec.is_broad_value
        and dict_spec.value_type is not None
        and key_count <= max_literals
    ):
        key_lits = [ExtractedLiteral(kind="str", value=k) for k in sorted(shape.key_presence)]
        lit_str = format_literal_type(key_lits)
        suggested = f"{dict_spec.outer}[{lit_str}, {dict_spec.value_type}]"
        return _DictNarrowingResolution(
            suggested_type=suggested,
            is_fixable=True,
            needs_literal_import=True,
            matched_existing_td=False,
            detail=f"All dict keys belong to {lit_str}",
        )

    if dict_spec.is_broad_value:
        schema = _format_typeddict_suggestion(shape)
        if ctx.config.scaffold_typeddict:
            scaffold = _build_typeddict_scaffold(shape, func, param_name, ctx.index)
            return _DictNarrowingResolution(
                suggested_type=scaffold.class_name,
                is_fixable=True,
                needs_literal_import=False,
                matched_existing_td=False,
                detail=f"Scaffold TypedDict `{scaffold.class_name}` with fields: {schema}",
                scaffold=scaffold,
            )
        return _DictNarrowingResolution(
            suggested_type=schema,
            is_fixable=False,
            needs_literal_import=False,
            matched_existing_td=False,
            detail=f"Consider defining a TypedDict with fields: {schema}",
        )
    return None


def _build_typeddict_scaffold(
    shape: DictShape,
    func: FunctionInfo,
    param_name: str | None,
    index: CodebaseIndex,
) -> TypedDictScaffold:
    """Construct a module-level TypedDictScaffold specification from an observed DictShape."""
    visible_names = module_visible_type_names(func.module_name, index)
    fields: list[tuple[str, str, bool]] = []
    for key in sorted(shape.key_presence):
        val_str = _resolve_scaffold_field_type(key, shape, visible_names)
        is_required = shape.key_presence[key] >= shape.sample_count
        fields.append((key, val_str, is_required))

    all_optional = all(not is_req for _, _, is_req in fields)
    total = not all_optional
    needs_not_required = total and any(not is_req for _, _, is_req in fields)
    needs_any = any("Any" in IDENT_TOKEN_RE.findall(val_str) for _, val_str, _ in fields)
    use_functional = any(not key.isidentifier() or keyword.iskeyword(key) for key, _, _ in fields)
    class_name = _make_scaffold_class_name(func, param_name, index)
    anchor_symbol = (
        func.class_name.split(".", maxsplit=1)[0]
        if (func.is_method and func.class_name is not None)
        else func.name
    )
    return TypedDictScaffold(
        class_name=class_name,
        fields=tuple(fields),
        anchor_symbol=anchor_symbol,
        use_functional_syntax=use_functional,
        total=total,
        needs_not_required_import=needs_not_required,
        needs_any_import=needs_any,
    )


def _resolve_scaffold_field_type(
    key: str,
    shape: DictShape,
    visible_names: set[str],
) -> str:
    """Resolve a concrete, module-visible type string for a scaffolded TypedDict field."""
    if key in shape.key_unknown or not shape.key_types.get(key):
        return "Any"
    normalized: set[str] = set()
    for raw in shape.key_types[key]:
        mapped = _BARE_CONTAINER_DEFAULTS.get(raw.strip(), raw.strip())
        if all_type_tokens_visible(mapped, visible_names):
            normalized.add(mapped)
        else:
            return "Any"
    ordered = sorted(t for t in normalized if t != "None")
    if "None" in normalized:
        ordered.append("None")
    return format_union_type(ordered)


def _make_scaffold_class_name(
    func: FunctionInfo,
    param_name: str | None,
    index: CodebaseIndex,
) -> str:
    """Generate a collision-free PascalCase TypedDict class name for a function or parameter."""
    raw_parts: list[str] = []
    if func.class_name is not None:
        raw_parts.extend(func.class_name.split("."))
    raw_parts.append(func.name)
    if param_name is not None:
        raw_parts.append(param_name)

    camel = "".join(to_pascal_case(part) for part in raw_parts) or "Record"
    prefix = "_" if (func.is_private or func.name.startswith("_")) else ""
    base_name = f"{prefix}{camel}Dict"

    used = module_visible_type_names(func.module_name, index)
    for fn in index.functions.values():
        if fn.module_name == func.module_name and not fn.is_method:
            used.add(fn.name)
    if base_name not in used:
        return base_name
    suffix = 2
    while f"{base_name}{suffix}" in used:
        suffix += 1
    return f"{base_name}{suffix}"


def _find_matching_typeddict(
    shape: DictShape,
    module_name: str,
    index: CodebaseIndex,
) -> str | None:
    """Return the unique in-scope TypedDict name matching `shape`, or None if 0 or >1 match."""
    in_scope: dict[str, ClassInfo] = {
        cls.name: cls
        for cls in index.classes.values()
        if cls.module_name == module_name and cls.is_typeddict
    }
    for local_name, target_qual in index.module_imports.get(module_name, {}).items():
        target_cls = index.classes.get(target_qual)
        if target_cls is not None and target_cls.is_typeddict:
            in_scope[local_name] = target_cls

    matches = [
        name for name, td_cls in sorted(in_scope.items()) if _typeddict_matches_shape(td_cls, shape)
    ]
    return matches[0] if len(matches) == 1 else None


def _typeddict_matches_shape(td_cls: ClassInfo, shape: DictShape) -> bool:
    """Return True if every observed key and value type satisfies `td_cls`'s TypedDict contract."""
    if not td_cls.fields:
        return False
    field_map = {f.name: f for f in td_cls.fields}
    if not set(shape.key_presence.keys()).issubset(field_map.keys()):
        return False
    for f in td_cls.fields:
        if not f.is_not_required and shape.key_presence.get(f.name, 0) != shape.sample_count:
            return False
    return all(_typeddict_field_accepts_shape(field_map[key], shape) for key in shape.key_presence)


def _typeddict_field_accepts_shape(field_info: FieldInfo, shape: DictShape) -> bool:
    """Return True if all observed value types for `field_info.name` match the declared field type."""
    declared = _unwrap_typeddict_field_type(field_info)
    if declared in ANY_OR_OBJECT_TYPES:
        return True
    if field_info.name in shape.key_unknown:
        return False
    observed = shape.key_types.get(field_info.name, set())
    if not observed:
        return False
    members = parse_union_members(declared) or (declared,)
    union_has_bool = any(m.strip() in {"bool", "builtins.bool"} for m in members)
    union_has_int = any(m.strip() in {"int", "builtins.int"} for m in members)
    return all(
        any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for member in members
        )
        for obs in observed
    )


def _unwrap_typeddict_field_type(field_info: FieldInfo) -> str:
    """Strip NotRequired[...] / Required[...] wrapper from a TypedDict field annotation."""
    if field_info.not_required_inner is not None:
        return field_info.not_required_inner
    try:
        expr = cst.parse_expression(field_info.annotation_str)
    except cst.ParserSyntaxError:
        return field_info.annotation_str
    req_inner = extract_required_inner(cst.Annotation(annotation=expr))
    return req_inner if req_inner is not None else field_info.annotation_str


def _format_typeddict_suggestion(shape: DictShape) -> str:
    """Format a compact TypedDict schema preview showing required and NotRequired fields."""
    parts: list[str] = []
    for key in sorted(shape.key_presence):
        if key in shape.key_unknown or not shape.key_types.get(key):
            val_str = "Any"
        else:
            obs = shape.key_types[key]
            ordered = sorted(t for t in obs if t != "None")
            if "None" in obs:
                ordered.append("None")
            val_str = format_union_type(ordered)
        if shape.key_presence[key] < shape.sample_count:
            val_str = f"NotRequired[{val_str}]"
        parts.append(f"{key!r}: {val_str}")
    return f"TypedDict({{{', '.join(parts)}}})"
