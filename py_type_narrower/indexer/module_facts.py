"""Module-level facts: imports, __all__, Literal aliases, TypeVars and class names."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    expr_to_code,
    extract_literal,
    extract_literal_values_from_expr,
)


def extract_dunder_all(module: cst.Module) -> set[str] | None:
    """Extract string names from `__all__ = [...]` if defined at module top level."""
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if not isinstance(small, cst.Assign) or len(small.targets) != 1:
                continue
            target = small.targets[0].target
            if not isinstance(target, cst.Name) or target.value != "__all__":
                continue
            if isinstance(small.value, (cst.List, cst.Tuple)):
                names: set[str] = set()
                for elem in small.value.elements:
                    if isinstance(elem, cst.Element):
                        lit = extract_literal(elem.value)
                        if lit is not None and lit.kind == "str" and isinstance(lit.value, str):
                            names.add(lit.value)
                return names
    return None


def extract_imports(
    module: cst.Module,
    module_name: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Extract symbol imports (`local -> qualname`) and module imports (`alias -> mod`)."""
    symbol_imports: dict[str, str] = {}
    module_imports: dict[str, str] = {}
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if isinstance(small, cst.Import):
                _record_import(small, module_imports)
            elif isinstance(small, cst.ImportFrom):
                _record_import_from(small, module_name, symbol_imports, module_imports)
    return symbol_imports, module_imports


def _record_import(node: cst.Import, module_imports: dict[str, str]) -> None:
    """Record `import a.b` or `import a.b as c`."""
    for alias in node.names:
        full_mod = expr_to_code(alias.name)
        if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
            module_imports[alias.asname.name.value] = full_mod
        else:
            top_name = full_mod.split(".")[0]
            module_imports[top_name] = top_name
            module_imports[full_mod] = full_mod


def _record_import_from(
    node: cst.ImportFrom,
    current_module: str,
    symbol_imports: dict[str, str],
    module_imports: dict[str, str],
) -> None:
    """Record `from pkg.mod import fn as alias` including relative imports."""
    if isinstance(node.names, cst.ImportStar):
        return
    base_mod = _resolve_relative_module(node, current_module)
    if not base_mod:
        return
    for alias in node.names:
        imported_name = expr_to_code(alias.name)
        local_name = (
            alias.asname.name.value
            if alias.asname is not None and isinstance(alias.asname.name, cst.Name)
            else imported_name
        )
        qualified = f"{base_mod}.{imported_name}"
        symbol_imports[local_name] = qualified
        module_imports[local_name] = qualified


def _resolve_relative_module(node: cst.ImportFrom, current_module: str) -> str:
    """Resolve relative dots on an ImportFrom statement into a dotted module path."""
    rel_count = len(node.relative)
    mod_part = expr_to_code(node.module) if node.module is not None else ""
    if rel_count == 0:
        return mod_part
    parts = current_module.split(".")
    # Keep package prefix by popping `rel_count` segments.
    prefix = parts[:-rel_count] if rel_count <= len(parts) else []
    if mod_part:
        prefix.append(mod_part)
    return ".".join(prefix)


def collect_top_level_class_names(module: cst.Module) -> set[str]:
    """Return names of classes defined at top level in a module."""
    return {stmt.name.value for stmt in module.body if isinstance(stmt, cst.ClassDef)}


def is_symbol_private(
    name: str,
    class_name: str | None,
    exported_all: set[str] | None,
    *,
    in_nested_function: bool,
) -> bool:
    """Determine whether a function or method is internal/private."""
    if in_nested_function:
        return True
    if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
        return True
    if class_name is not None and class_name.startswith("_"):
        return True
    if exported_all is not None:
        top_symbol = class_name if class_name is not None else name
        if top_symbol not in exported_all:
            return True
    return False


_TYPEVAR_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "TypeVar",
        "typing.TypeVar",
        "typing_extensions.TypeVar",
        "ParamSpec",
        "typing.ParamSpec",
        "typing_extensions.ParamSpec",
        "TypeVarTuple",
        "typing.TypeVarTuple",
        "typing_extensions.TypeVarTuple",
    }
)


_TYPEALIAS_ANNOTATIONS: frozenset[str] = frozenset(
    {"TypeAlias", "typing.TypeAlias", "typing_extensions.TypeAlias"}
)


def extract_module_literal_aliases(
    module: cst.Module,
) -> dict[str, frozenset[ExtractedLiteral]]:
    """Collect module-level `Literal[...]` type aliases (Assign, TypeAlias, or PEP 695 `type`)."""
    aliases: dict[str, frozenset[ExtractedLiteral]] = {}
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            entry = _extract_single_literal_alias(small)
            if entry is not None:
                aliases[entry[0]] = entry[1]
    return aliases


def _extract_single_literal_alias(
    stmt: cst.BaseSmallStatement,
) -> tuple[str, frozenset[ExtractedLiteral]] | None:
    """Extract `(alias_name, frozenset_of_literals)` from one statement, if it aliases Literal."""
    if isinstance(stmt, cst.TypeAlias):
        lits = extract_literal_values_from_expr(stmt.value)
        return (stmt.name.value, frozenset(lits)) if lits else None
    if (
        isinstance(stmt, cst.AnnAssign)
        and isinstance(stmt.target, cst.Name)
        and stmt.value is not None
        and expr_to_code(stmt.annotation.annotation) in _TYPEALIAS_ANNOTATIONS
    ):
        lits = extract_literal_values_from_expr(stmt.value)
        return (stmt.target.value, frozenset(lits)) if lits else None
    if (
        isinstance(stmt, cst.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0].target, cst.Name)
    ):
        lits = extract_literal_values_from_expr(stmt.value)
        return (stmt.targets[0].target.value, frozenset(lits)) if lits else None
    return None


def extract_module_typevars(module: cst.Module) -> set[str]:
    """Collect module-level TypeVar / ParamSpec / TypeVarTuple variable names."""
    typevars: set[str] = set()
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if (
                isinstance(small, cst.Assign)
                and len(small.targets) == 1
                and isinstance(small.targets[0].target, cst.Name)
                and isinstance(small.value, cst.Call)
                and expr_to_code(small.value.func) in _TYPEVAR_CONSTRUCTORS
            ):
                typevars.add(small.targets[0].target.value)
    return typevars


def extract_class_type_params(node: cst.ClassDef) -> frozenset[str]:
    """Extract identifier tokens from subscripted class bases and PEP 695 class type params."""
    tokens: set[str] = set()
    for arg in node.bases:
        if isinstance(arg.value, cst.Subscript):
            for el in arg.value.slice:
                if isinstance(el.slice, cst.Index):
                    _collect_name_tokens(el.slice.value, tokens)
    if node.type_parameters is not None:
        for param in node.type_parameters.params:
            if isinstance(param.param, (cst.TypeVar, cst.ParamSpec, cst.TypeVarTuple)):
                tokens.add(param.param.name.value)
    return frozenset(tokens)


def _collect_name_tokens(expr: cst.BaseExpression, out: set[str]) -> None:
    """Recursively collect simple identifier names appearing inside a type expression."""
    if isinstance(expr, cst.Name):
        out.add(expr.value)
    elif isinstance(expr, cst.Subscript):
        _collect_name_tokens(expr.value, out)
        for el in expr.slice:
            if isinstance(el.slice, cst.Index):
                _collect_name_tokens(el.slice.value, out)
    elif isinstance(expr, cst.BinaryOperation):
        _collect_name_tokens(expr.left, out)
        _collect_name_tokens(expr.right, out)
    elif isinstance(expr, (cst.Tuple, cst.List)):
        for item in expr.elements:
            if isinstance(item, cst.Element):
                _collect_name_tokens(item.value, out)
