"""Whole-repository LibCST indexer collecting definitions, hierarchy, body facts, and calls."""

from __future__ import annotations

from typing import TYPE_CHECKING

from py_type_narrower.indexer.callsites import collect_module_calls
from py_type_narrower.indexer.definitions import index_module_definitions
from py_type_narrower.indexer.discovery import discover_python_files, read_source
from py_type_narrower.indexer.hierarchy import mark_method_overrides
from py_type_narrower.indexer.model import CodebaseIndex, ModuleContext

if TYPE_CHECKING:
    from pathlib import Path


def index_paths(
    paths: list[Path],
    project_root: Path,
    exclude: list[str],
    *,
    overrides: dict[Path, str] | None = None,
) -> CodebaseIndex:
    """Discover and index Python files under paths into a CodebaseIndex."""
    python_files = discover_python_files(paths, exclude)
    return index_files(python_files, project_root, overrides=overrides)


def index_files(
    files: list[Path],
    project_root: Path,
    *,
    overrides: dict[Path, str] | None = None,
) -> CodebaseIndex:
    """Index an explicit list of Python files (optionally with in-memory content overrides)."""
    index = CodebaseIndex(project_root=project_root.resolve())
    module_contexts: list[ModuleContext] = []

    # Pass 1: parse modules, collect classes, functions, imports, and local body facts.
    for path in sorted(files):
        source = read_source(path, overrides)
        if source is None:
            continue
        ctx = index_module_definitions(path, source, project_root, index)
        if ctx is not None:
            module_contexts.append(ctx)

    # Resolve class inheritance overrides and module re-exports across modules.
    classes_by_short_name = mark_method_overrides(index)
    _resolve_module_reexports(module_contexts, index)
    for ctx in module_contexts:
        index.module_imports[ctx.module_name] = dict(ctx.imports)
        mod_tvs = index.module_typevars.setdefault(ctx.module_name, set())
        mod_aliases = index.module_literal_aliases.setdefault(ctx.module_name, {})
        for local_name, target_qual in ctx.imports.items():
            if "." not in target_qual:
                continue
            src_mod, src_sym = target_qual.rsplit(".", maxsplit=1)
            if src_sym in index.module_typevars.get(src_mod, ()):
                mod_tvs.add(local_name)
            src_alias = index.module_literal_aliases.get(src_mod, {}).get(src_sym)
            if src_alias is not None and local_name not in mod_aliases:
                mod_aliases[local_name] = src_alias

    # Pass 2: walk calls across all modules and bind arguments to target FunctionInfo params.
    for ctx in module_contexts:
        collect_module_calls(ctx, index, classes_by_short_name)

    return index


_MAX_REEXPORT_HOPS = 8


def _resolve_module_reexports(
    module_contexts: list[ModuleContext],
    index: CodebaseIndex,
) -> None:
    """Resolve package `__init__.py` and module re-exports transitively in `ctx.imports`."""
    reexports: dict[str, str] = {}
    for ctx in module_contexts:
        for local_name, target_qual in ctx.imports.items():
            alias_qual = f"{ctx.module_name}.{local_name}"
            if alias_qual not in index.functions and alias_qual not in index.classes:
                reexports[alias_qual] = target_qual

    for ctx in module_contexts:
        for local_name, target_qual in list(ctx.imports.items()):
            curr = target_qual
            for _ in range(_MAX_REEXPORT_HOPS):
                nxt = reexports.get(curr)
                if nxt is None or nxt == curr:
                    break
                curr = nxt
            ctx.imports[local_name] = curr
