"""Map definitions to stdlib-ast positions (lines, columns, no_type_check)."""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class AstClassPositions:
    """Line/column positions for one ClassDef and its class-body / `__init__` attributes."""

    line: int
    col: int
    body_attrs: dict[str, tuple[int, int]]
    init_attrs: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class AstFuncPositions:
    """Line/column positions for a function, its return annotation, and its parameters."""

    line: int
    col: int
    return_line: int
    return_col: int
    params: dict[str, tuple[int, int]]


class AstPositionIndex:
    """Lightweight line/column lookup built from stdlib `ast.parse`."""

    def __init__(self) -> None:
        """Start with empty class and function position tables."""
        self.classes: dict[tuple[tuple[str, ...], str], deque[AstClassPositions]] = {}
        self.functions: dict[tuple[tuple[str, ...], str], deque[AstFuncPositions]] = {}

    def pop_class(self, scope: tuple[str, ...], name: str) -> AstClassPositions:
        """Pop the next recorded class position entry for `(scope, name)`."""
        bucket = self.classes.get((scope, name))
        if bucket:
            return bucket.popleft()
        return AstClassPositions(line=1, col=0, body_attrs={}, init_attrs={})

    def pop_function(self, scope: tuple[str, ...], name: str) -> AstFuncPositions:
        """Pop the next recorded function position entry for `(scope, name)`."""
        bucket = self.functions.get((scope, name))
        if bucket:
            return bucket.popleft()
        return AstFuncPositions(line=1, col=0, return_line=1, return_col=0, params={})


def lookup_class_attr_position(
    cls_pos: AstClassPositions,
    attr_name: str,
    *,
    in_init: bool,
) -> tuple[int, int]:
    """Resolve `(line, col)` for a class-body or `__init__` annotated attribute."""
    table = cls_pos.init_attrs if in_init else cls_pos.body_attrs
    return table.get(attr_name, (cls_pos.line, cls_pos.col))


def build_ast_position_index(source: str) -> AstPositionIndex:
    """Build a fast line/column index using stdlib `ast.parse` instead of LibCST PositionProvider."""
    pos_index = AstPositionIndex()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return pos_index
    lines = source.splitlines()
    _walk_ast_statements(tree.body, (), 0, lines, pos_index)
    return pos_index


def _walk_ast_statements(
    stmts: list[ast.stmt],
    class_scope: tuple[str, ...],
    func_depth: int,
    lines: list[str],
    pos_index: AstPositionIndex,
) -> None:
    """Walk AST statement lists in CST-matching order to record class/function/param positions."""
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef):
            if _has_ast_no_type_check(stmt):
                continue
            cls_pos = _extract_ast_class_positions(stmt, lines)
            pos_index.classes.setdefault((class_scope, stmt.name), deque()).append(cls_pos)
            _walk_ast_statements(stmt.body, (*class_scope, stmt.name), func_depth, lines, pos_index)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if func_depth == 0 and not _has_ast_no_type_check(stmt):
                fn_pos = _extract_ast_func_positions(stmt, lines)
                pos_index.functions.setdefault((class_scope, stmt.name), deque()).append(fn_pos)
            _walk_ast_statements(stmt.body, class_scope, func_depth + 1, lines, pos_index)
        else:
            for child_body in _iter_compound_stmt_bodies(stmt):
                _walk_ast_statements(child_body, class_scope, func_depth, lines, pos_index)


def _extract_ast_class_positions(node: ast.ClassDef, lines: list[str]) -> AstClassPositions:
    """Extract class header, direct annotated attributes, and `__init__` attribute positions."""
    cls_col = _find_def_name_col(lines, node.lineno, node.col_offset, node.name, keyword="class")
    body_attrs: dict[str, tuple[int, int]] = {}
    init_attrs: dict[str, tuple[int, int]] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            body_attrs.setdefault(
                stmt.target.id,
                (
                    stmt.target.lineno,
                    _ast_char_col(lines, stmt.target.lineno, stmt.target.col_offset),
                ),
            )
        elif (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and stmt.name == "__init__"
            and not init_attrs
        ):
            _collect_ast_init_attrs(stmt.body, lines, init_attrs)
    return AstClassPositions(
        line=node.lineno, col=cls_col, body_attrs=body_attrs, init_attrs=init_attrs
    )


def _collect_ast_init_attrs(
    stmts: list[ast.stmt],
    lines: list[str],
    out: dict[str, tuple[int, int]],
) -> None:
    """Collect `self.<attr>: T` positions inside `__init__`, skipping nested classes/functions."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Attribute)
            and isinstance(stmt.target.value, ast.Name)
            and stmt.target.value.id == "self"
        ):
            out.setdefault(
                stmt.target.attr,
                (
                    stmt.target.lineno,
                    _ast_char_col(lines, stmt.target.lineno, stmt.target.col_offset),
                ),
            )
            continue
        for child_body in _iter_compound_stmt_bodies(stmt):
            _collect_ast_init_attrs(child_body, lines, out)


def _extract_ast_func_positions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    lines: list[str],
) -> AstFuncPositions:
    """Extract function header, return annotation, and parameter positions."""
    kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    fn_col = _find_def_name_col(lines, node.lineno, node.col_offset, node.name, keyword=kw)
    if node.returns is not None:
        ret_line = node.returns.lineno
        ret_col = _ast_char_col(lines, ret_line, node.returns.col_offset)
    else:
        ret_line, ret_col = node.lineno, fn_col
    params = {
        arg.arg: (arg.lineno, _ast_char_col(lines, arg.lineno, arg.col_offset))
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
    }
    return AstFuncPositions(
        line=node.lineno,
        col=fn_col,
        return_line=ret_line,
        return_col=ret_col,
        params=params,
    )


def _iter_compound_stmt_bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return nested statement lists inside compound AST statements in source order."""
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        return [stmt.body, stmt.orelse] if stmt.orelse else [stmt.body]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [stmt.body]
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        bodies = [stmt.body, *(handler.body for handler in stmt.handlers)]
        if stmt.orelse:
            bodies.append(stmt.orelse)
        if stmt.finalbody:
            bodies.append(stmt.finalbody)
        return bodies
    if isinstance(stmt, ast.Match):
        return [case.body for case in stmt.cases]
    return []


def _has_ast_no_type_check(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if an AST class/function has a `@no_type_check` decorator."""
    for dec in node.decorator_list:
        expr = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(expr, ast.Name) and expr.id == "no_type_check":
            return True
        if isinstance(expr, ast.Attribute) and expr.attr == "no_type_check":
            return True
    return False


def _find_def_name_col(
    lines: list[str],
    lineno: int,
    byte_col: int,
    name: str,
    *,
    keyword: str,
) -> int:
    """Find the 0-based character column of a class or function name after its keyword."""
    char_start = _ast_char_col(lines, lineno, byte_col)
    if not (1 <= lineno <= len(lines)):
        return char_start
    line = lines[lineno - 1]
    if keyword == "async def":
        def_idx = line.find("def", char_start + 5)
        search_from = def_idx + 3 if def_idx != -1 else char_start
    else:
        search_from = char_start + len(keyword)
    idx = line.find(name, search_from)
    return idx if idx != -1 else char_start


def _ast_char_col(lines: list[str], lineno: int, byte_col: int) -> int:
    """Convert a 0-based UTF-8 byte offset from `ast` to a 0-based character offset."""
    if byte_col == 0 or not (1 <= lineno <= len(lines)):
        return byte_col
    line = lines[lineno - 1]
    if line.isascii():
        return byte_col
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))
