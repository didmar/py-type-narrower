"""Helpers for inspecting and comparing type-annotation strings."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import libcst as cst

from py_type_narrower.cst_utils import (
    extract_union_members,
    matches_union_member,
)

if TYPE_CHECKING:
    from py_type_narrower.indexer import (
        CodebaseIndex,
        FunctionInfo,
        ParamCallStats,
    )

ANY_OR_OBJECT_TYPES: frozenset[str] = frozenset({"Any", "typing.Any", "object", "builtins.object"})


BARE_GENERIC_CONTAINERS: frozenset[str] = frozenset({"list", "dict", "set", "frozenset", "tuple"})


MAX_ANY_RETURN_UNION_MEMBERS = 3
_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "complex",
        "None",
        "Any",
        "object",
        "list",
        "dict",
        "set",
        "frozenset",
        "tuple",
    }
)
IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def to_pascal_case(raw: str) -> str:
    """Convert snake_case or mixed identifiers to PascalCase while preserving internal capitals."""
    chunks = [chunk for chunk in raw.strip("_").split("_") if chunk]
    return "".join(chunk[0].upper() + chunk[1:] for chunk in chunks)


def parse_union_members(type_str: str) -> tuple[str, ...] | None:
    """Parse a type string as a top-level union if possible."""
    try:
        expr = cst.parse_expression(type_str)
    except cst.ParserSyntaxError:
        return None
    return extract_union_members(cst.Annotation(annotation=expr))


def has_unbound_typevar(
    observed_types: set[str],
    func: FunctionInfo,
    index: CodebaseIndex,
) -> bool:
    """Return True if any observed type references a TypeVar not bound on `func` or its class."""
    mod_tvs = index.module_typevars.get(func.module_name)
    if not mod_tvs:
        return False
    bound: set[str] = set()
    for p in func.parameters:
        if p.annotation_str:
            bound.update(IDENT_TOKEN_RE.findall(p.annotation_str))
    if func.class_name is not None:
        cls_info = index.classes.get(f"{func.module_name}.{func.class_name}")
        if cls_info is not None:
            bound.update(cls_info.base_type_args)
    unbound = mod_tvs - bound
    if not unbound:
        return False
    return any(token in unbound for typ in observed_types for token in IDENT_TOKEN_RE.findall(typ))


def collect_concrete_callsite_types(
    *,
    stats: ParamCallStats,
    has_default: bool,
    default_type: str | None,
    module_name: str,
    index: CodebaseIndex,
) -> set[str] | None:
    """Collect concrete, module-visible observed types across call sites for NT207."""
    visible = module_visible_type_names(module_name, index)
    observed: set[str] = set()
    for obs in stats.observations:
        typ = obs.observed_type
        if (
            typ is None
            or typ in ANY_OR_OBJECT_TYPES
            or typ in BARE_GENERIC_CONTAINERS
            or typ.startswith(("'", '"'))
            or _contains_broad_type_token(typ)
            or not all_type_tokens_visible(typ, visible)
        ):
            return None
        observed.add(typ)
    if has_default or stats.omitted_count > 0:
        if (
            default_type is None
            or default_type in ANY_OR_OBJECT_TYPES
            or default_type in BARE_GENERIC_CONTAINERS
            or default_type.startswith(("'", '"'))
            or _contains_broad_type_token(default_type)
            or not all_type_tokens_visible(default_type, visible)
        ):
            return None
        observed.add(default_type)
    if not observed or observed == {"None"} or len(observed) > MAX_ANY_RETURN_UNION_MEMBERS:
        return None
    return observed


def _contains_broad_type_token(type_str: str) -> bool:
    """Return True if `type_str` contains `Any` or `object` anywhere inside it."""
    return any(tok in {"Any", "object"} for tok in IDENT_TOKEN_RE.findall(type_str))


def module_visible_type_names(module_name: str, index: CodebaseIndex) -> set[str]:
    """Collect class names and imported symbols visible at top level in `module_name`."""
    names: set[str] = set(index.module_imports.get(module_name, {}).keys())
    for cls in index.classes.values():
        if cls.module_name == module_name:
            names.add(cls.name)
    return names


def all_type_tokens_visible(type_str: str, visible_names: set[str]) -> bool:
    """Return True if every identifier token in `type_str` is a builtin or in-scope symbol."""
    tokens = IDENT_TOKEN_RE.findall(type_str)
    return bool(tokens) and all(
        tok in _BUILTIN_TYPE_NAMES or tok in visible_names for tok in tokens
    )


def partition_union_members(
    members: tuple[str, ...],
    observed_types: set[str],
) -> tuple[list[str], list[str]]:
    """Split union members into `(used, unused)` based on observed type names.

    Returns `(list(members), [])` (no narrowing) if any observed type cannot be
    matched to at least one declared member, which indicates an unresolved type
    alias, protocol, or subclass relationship.
    """
    expanded_observed = _expand_observed_union_types(observed_types)
    union_has_bool = any(m.strip() in {"bool", "builtins.bool"} for m in members)
    union_has_int = any(m.strip() in {"int", "builtins.int"} for m in members)

    for obs in expanded_observed:
        if not any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for member in members
        ):
            return (list(members), [])

    used: list[str] = []
    unused: list[str] = []
    for member in members:
        if any(
            matches_union_member(
                obs,
                member,
                union_has_bool=union_has_bool,
                union_has_int=union_has_int,
            )
            for obs in expanded_observed
        ):
            used.append(member)
        else:
            unused.append(member)
    return (used, unused)


def _expand_observed_union_types(observed_types: set[str]) -> set[str]:
    """Flatten any union type strings in `observed_types` into their constituent members."""
    expanded: set[str] = set()
    for obs in observed_types:
        try:
            ann = cst.Annotation(annotation=cst.parse_expression(obs))
        except cst.ParserSyntaxError:
            expanded.add(obs)
            continue
        sub_members = extract_union_members(ann)
        if sub_members is not None:
            expanded.update(sub_members)
        else:
            expanded.add(obs)
    return expanded
