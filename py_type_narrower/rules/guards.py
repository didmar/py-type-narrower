"""Shared skip predicates: signatures and declarations rules must not narrow."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from py_type_narrower.config import NarrowerConfig
    from py_type_narrower.indexer import (
        ClassInfo,
        CodebaseIndex,
        FieldInfo,
        FunctionInfo,
        ParamInfo,
    )


# Python data-model protocol methods whose signatures are fixed by the runtime/typeshed.
# User-defined API dunders like __init__, __call__, and __getitem__ are intentionally excluded.
DATA_MODEL_DUNDER_METHODS: frozenset[str] = frozenset(
    {
        "__repr__",
        "__str__",
        "__bytes__",
        "__format__",
        "__exit__",
        "__aexit__",
        "__bool__",
        "__len__",
        "__length_hint__",
        "__hash__",
        "__index__",
        "__int__",
        "__float__",
        "__complex__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__contains__",
        "__dir__",
        "__getattr__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__sizeof__",
        "__fspath__",
    }
)

# PEP 562 module-level protocol hooks with fixed runtime signatures.
MODULE_DUNDER_FUNCTIONS: frozenset[str] = frozenset({"__getattr__", "__dir__"})


def cannot_drop_param_none_default(func: FunctionInfo, param: ParamInfo) -> bool:
    """Return True if dropping `= None` on `param` would violate Python default ordering."""
    if not param.default_is_none or param.kind == "kwonly":
        return False
    for prev in func.parameters:
        if prev is param:
            break
        if prev.kind in {"posonly", "regular"} and prev.has_default:
            return True
    return False


def cannot_drop_field_none_default(cls: ClassInfo, fld: FieldInfo) -> bool:
    """Return True if dropping `= None` on dataclass/NamedTuple `fld` breaks field ordering."""
    if not fld.default_is_none or fld.is_kw_only:
        return False
    for prev in cls.fields:
        if prev is fld:
            break
        if not prev.is_kw_only and prev.has_default:
            return True
    return False


def class_has_subclasses(cls: ClassInfo, index: CodebaseIndex) -> bool:
    """Return True if any indexed class inherits from `cls`."""
    for other in index.classes.values():
        if other.qualname == cls.qualname:
            continue
        for base in other.bases:
            if base in {cls.name, cls.qualname} or base.rsplit(".", maxsplit=1)[-1] == cls.name:
                return True
    return False


def skip_param_narrowing_for_hierarchy(func: FunctionInfo) -> bool:
    """Skip parameter narrowing on overrides, external subclasses, ABCs, dunders, or dispatch."""
    return (
        _may_override_base_contract(func)
        or func.is_dispatch
        or func.is_abstract
        or func.in_protocol_or_abc
        or _is_data_model_dunder(func)
    )


def skip_return_narrowing_for_protocol(
    func: FunctionInfo,
    config: NarrowerConfig,
    *,
    invariant: bool = False,
) -> bool:
    """Skip return narrowing on protocol/ABC/base hooks, and on overrides when `invariant=True`."""
    return (
        func.is_abstract
        or func.in_protocol_or_abc
        or func.is_overridden
        or (func.in_base_class and not func.is_private and not config.closed_world)
        or (invariant and _may_override_base_contract(func))
        or _is_data_model_dunder(func)
    )


def _may_override_base_contract(func: FunctionInfo) -> bool:
    """Return True if `func` overrides an indexed base method or is a public external-subclass method."""
    return func.is_override or (
        func.in_external_subclass and not func.is_private and func.name != "__init__"
    )


def _is_data_model_dunder(func: FunctionInfo) -> bool:
    """Return True if func is a fixed Python data-model method or PEP 562 module hook."""
    if func.is_method:
        return func.name in DATA_MODEL_DUNDER_METHODS
    return func.name in MODULE_DUNDER_FUNCTIONS


def non_receiver_params(func: FunctionInfo) -> list[ParamInfo]:
    """Return parameters excluding `self`/`cls` on bound methods."""
    if func.is_method and not func.is_staticmethod and func.parameters:
        return func.parameters[1:]
    return func.parameters
