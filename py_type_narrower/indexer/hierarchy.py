"""Class-hierarchy facts: indexed ancestors, external bases and method overrides."""

from __future__ import annotations

from py_type_narrower.indexer.model import (
    ABSTRACT_BASE_NAMES,
    TRIVIAL_BASE_NAMES,
    ClassInfo,
    CodebaseIndex,
)


def mark_method_overrides(index: CodebaseIndex) -> dict[str, list[ClassInfo]]:
    """Mark override relationships and base/external-subclass flags across indexed classes."""
    classes_by_short_name: dict[str, list[ClassInfo]] = {}
    for cls in index.classes.values():
        classes_by_short_name.setdefault(cls.name, []).append(cls)

    external_subclasses, base_classes, overridden_methods = _collect_class_hierarchy_facts(
        index.classes, classes_by_short_name
    )

    for func in index.functions.values():
        if not func.is_method or func.class_name is None:
            continue
        cls_qualname = f"{func.module_name}.{func.class_name}"
        cls_info = index.classes.get(cls_qualname)
        if cls_info is None:
            continue
        func.in_external_subclass = cls_qualname in external_subclasses
        func.in_base_class = cls_qualname in base_classes
        func.is_overridden = (cls_qualname, func.name) in overridden_methods
        if _method_exists_in_bases(func.name, cls_info, index.classes, classes_by_short_name):
            func.is_override = True
    return classes_by_short_name


def _collect_class_hierarchy_facts(
    all_classes: dict[str, ClassInfo],
    by_short_name: dict[str, list[ClassInfo]],
) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Compute `(external_subclasses, base_classes_with_subclasses, overridden_methods)`."""
    external_subclasses: set[str] = set()
    base_classes: set[str] = set()
    overridden_methods: set[tuple[str, str]] = set()
    for qual, cls in all_classes.items():
        if _has_external_base(cls, all_classes, by_short_name):
            external_subclasses.add(qual)
        for ancestor in collect_indexed_ancestors(cls, all_classes, by_short_name):
            base_classes.add(ancestor.qualname)
            for method_name in cls.methods & ancestor.methods:
                overridden_methods.add((ancestor.qualname, method_name))
    return (external_subclasses, base_classes, overridden_methods)


def _has_external_base(
    cls_info: ClassInfo,
    all_classes: dict[str, ClassInfo],
    by_short_name: dict[str, list[ClassInfo]],
) -> bool:
    """Return True if `cls_info` (or an indexed ancestor) inherits from an unindexed base class."""
    visited: set[str] = set()
    queue = list(cls_info.bases)
    while queue:
        raw_base = queue.pop(0)
        base_name = _strip_base_type_args(raw_base)
        if base_name in visited:
            continue
        visited.add(base_name)
        if base_name in TRIVIAL_BASE_NAMES:
            continue
        matches = _lookup_base_classes(base_name, cls_info.module_name, all_classes, by_short_name)
        if not matches:
            return True
        for base_cls in matches:
            queue.extend(base_cls.bases)
    return False


def _method_exists_in_bases(
    method_name: str,
    cls_info: ClassInfo,
    all_classes: dict[str, ClassInfo],
    by_short_name: dict[str, list[ClassInfo]],
) -> bool:
    """Walk base classes to see if method_name is defined on any ancestor."""
    visited: set[str] = set()
    queue = list(cls_info.bases)
    while queue:
        raw_base = queue.pop(0)
        base_name = _strip_base_type_args(raw_base)
        if base_name in visited:
            continue
        visited.add(base_name)
        if base_name in ABSTRACT_BASE_NAMES:
            continue
        matches = _lookup_base_classes(base_name, cls_info.module_name, all_classes, by_short_name)
        for base_cls in matches:
            if method_name in base_cls.methods:
                return True
            queue.extend(base_cls.bases)
    return False


def collect_indexed_ancestors(
    cls_info: ClassInfo,
    all_classes: dict[str, ClassInfo],
    by_short_name: dict[str, list[ClassInfo]],
) -> list[ClassInfo]:
    """Return all distinct indexed ancestor ClassInfo objects of `cls_info`."""
    ancestors: list[ClassInfo] = []
    seen_quals: set[str] = {cls_info.qualname}
    queue = list(cls_info.bases)
    while queue:
        base_name = _strip_base_type_args(queue.pop(0))
        if base_name in TRIVIAL_BASE_NAMES:
            continue
        for base_cls in _lookup_base_classes(
            base_name, cls_info.module_name, all_classes, by_short_name
        ):
            if base_cls.qualname not in seen_quals:
                seen_quals.add(base_cls.qualname)
                ancestors.append(base_cls)
                queue.extend(base_cls.bases)
    return ancestors


def _strip_base_type_args(base_name: str) -> str:
    """Strip generic arguments from a base class expression (e.g. `IO[str]` -> `IO`)."""
    bracket = base_name.find("[")
    return base_name[:bracket].strip() if bracket != -1 else base_name.strip()


def _lookup_base_classes(
    base_name: str,
    current_module: str,
    all_classes: dict[str, ClassInfo],
    by_short_name: dict[str, list[ClassInfo]],
) -> list[ClassInfo]:
    """Resolve a base class name to indexed ClassInfo objects."""
    if base_name in all_classes:
        return [all_classes[base_name]]
    same_mod = f"{current_module}.{base_name}"
    if same_mod in all_classes:
        return [all_classes[same_mod]]
    short = base_name.rsplit(".", maxsplit=1)[-1]
    return by_short_name.get(short, [])
