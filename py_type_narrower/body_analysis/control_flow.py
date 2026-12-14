"""Control-flow helpers: termination, raising, stub bodies and reassigned names."""

from __future__ import annotations

import libcst as cst


def _stmt_always_terminates(stmt: cst.BaseStatement) -> bool:
    """Return True if a single statement unconditionally returns or raises."""
    if isinstance(stmt, cst.SimpleStatementLine):
        return any(isinstance(small, (cst.Return, cst.Raise)) for small in stmt.body)
    if isinstance(stmt, cst.If):
        return _if_always_terminates(stmt)
    if isinstance(stmt, cst.With):
        return block_always_terminates(extract_body_statements(stmt.body))
    if isinstance(stmt, (cst.Try, cst.TryStar)):
        return _try_always_terminates(stmt)
    if isinstance(stmt, cst.Match):
        return _match_always_terminates(stmt)
    return False


def _if_always_terminates(stmt: cst.If) -> bool:
    """Return True if an if/elif/else chain unconditionally terminates."""
    if stmt.orelse is None:
        return False
    if not block_always_terminates(extract_body_statements(stmt.body)):
        return False
    if isinstance(stmt.orelse, cst.Else):
        return block_always_terminates(extract_body_statements(stmt.orelse.body))
    if isinstance(stmt.orelse, cst.If):
        return _if_always_terminates(stmt.orelse)
    return False


def _try_always_terminates(stmt: cst.Try | cst.TryStar) -> bool:
    """Return True if a try/except/else/finally block unconditionally terminates."""
    if stmt.finalbody is not None and block_always_terminates(
        extract_body_statements(stmt.finalbody.body)
    ):
        return True
    try_body_terminates = block_always_terminates(extract_body_statements(stmt.body))
    else_terminates = stmt.orelse is not None and block_always_terminates(
        extract_body_statements(stmt.orelse.body)
    )
    if not (try_body_terminates or else_terminates):
        return False
    return all(
        block_always_terminates(extract_body_statements(handler.body)) for handler in stmt.handlers
    )


def _match_always_terminates(stmt: cst.Match) -> bool:
    """Return True if a match statement has a catch-all case and every case terminates."""
    has_wildcard = False
    for case in stmt.cases:
        if case.guard is None and is_irrefutable_pattern(case.pattern):
            has_wildcard = True
        if not block_always_terminates(extract_body_statements(case.body)):
            return False
    return has_wildcard


def is_irrefutable_pattern(pattern: cst.MatchPattern) -> bool:
    """Return True if a match pattern matches any value (e.g., `case _:` or `case x:`)."""
    if isinstance(pattern, cst.MatchAs) and pattern.pattern is None:
        return True
    if isinstance(pattern, cst.MatchOr):
        return any(is_irrefutable_pattern(opt.pattern) for opt in pattern.patterns)
    return False


def block_always_raises(stmts: list[cst.BaseStatement]) -> bool:
    """Return True if a block unconditionally raises an exception or calls assert_never."""
    return any(stmt_always_raises(stmt) for stmt in stmts)


def stmt_always_raises(stmt: cst.BaseStatement) -> bool:
    """Return True if a statement unconditionally raises or calls assert_never(...)."""
    if isinstance(stmt, cst.SimpleStatementLine):
        return any(
            isinstance(small, cst.Raise)
            or (isinstance(small, cst.Expr) and _is_assert_never_call(small.value))
            for small in stmt.body
        )
    if isinstance(stmt, cst.If) and stmt.orelse is not None:
        if not block_always_raises(extract_body_statements(stmt.body)):
            return False
        if isinstance(stmt.orelse, cst.Else):
            return block_always_raises(extract_body_statements(stmt.orelse.body))
        if isinstance(stmt.orelse, cst.If):
            return stmt_always_raises(stmt.orelse)
    return False


def _is_assert_never_call(expr: cst.BaseExpression) -> bool:
    """Return True if expression is a call to `assert_never(...)` or `typing.assert_never(...)`."""
    if not isinstance(expr, cst.Call):
        return False
    if isinstance(expr.func, cst.Name):
        return expr.func.value == "assert_never"
    if isinstance(expr.func, cst.Attribute):
        return expr.func.attr.value == "assert_never"
    return False


def contains_not_implemented_raise(stmts: list[cst.BaseStatement]) -> bool:
    """Return True if any statement in `stmts` raises `NotImplementedError`."""
    for stmt in stmts:
        if isinstance(stmt, cst.SimpleStatementLine):
            if any(
                isinstance(small, cst.Raise) and _is_not_implemented_raise(small)
                for small in stmt.body
            ):
                return True
        elif isinstance(stmt, cst.If):
            if contains_not_implemented_raise(extract_body_statements(stmt.body)):
                return True
            if isinstance(stmt.orelse, cst.Else) and contains_not_implemented_raise(
                extract_body_statements(stmt.orelse.body)
            ):
                return True
            if isinstance(stmt.orelse, cst.If) and contains_not_implemented_raise([stmt.orelse]):
                return True
    return False


def extract_body_statements(body: cst.BaseSuite) -> list[cst.BaseStatement]:
    """Flatten a function suite into a list of top-level statements."""
    if isinstance(body, cst.IndentedBlock):
        return list(body.body)
    if isinstance(body, cst.SimpleStatementSuite):
        return [cst.SimpleStatementLine(body=list(body.body))]
    return []


def is_stub_body(stmts: list[cst.BaseStatement]) -> bool:
    """Return True if the function body is only a docstring, pass, ..., or NotImplementedError."""
    meaningful: list[cst.BaseStatement] = []
    for idx, stmt in enumerate(stmts):
        if idx == 0 and _is_docstring_stmt(stmt):
            continue
        meaningful.append(stmt)
    if not meaningful:
        return True
    if len(meaningful) == 1:
        only = meaningful[0]
        if isinstance(only, cst.SimpleStatementLine) and len(only.body) == 1:
            inner = only.body[0]
            if isinstance(inner, cst.Pass):
                return True
            if isinstance(inner, cst.Expr) and isinstance(inner.value, cst.Ellipsis):
                return True
            if isinstance(inner, cst.Raise) and _is_not_implemented_raise(inner):
                return True
    return False


def _is_docstring_stmt(stmt: cst.BaseStatement) -> bool:
    """Return True if a statement is a standalone string literal expression."""
    if not isinstance(stmt, cst.SimpleStatementLine) or len(stmt.body) != 1:
        return False
    inner = stmt.body[0]
    return isinstance(inner, cst.Expr) and isinstance(
        inner.value, (cst.SimpleString, cst.ConcatenatedString)
    )


def _is_not_implemented_raise(stmt: cst.Raise) -> bool:
    """Return True if a raise statement raises NotImplementedError."""
    exc = stmt.exc
    if isinstance(exc, cst.Name) and exc.value == "NotImplementedError":
        return True
    if isinstance(exc, cst.Call) and isinstance(exc.func, cst.Name):
        return exc.func.value == "NotImplementedError"
    return False


def block_always_terminates(stmts: list[cst.BaseStatement]) -> bool:
    """Return True if executing stmts cannot fall through normally."""
    return any(_stmt_always_terminates(stmt) for stmt in stmts)


class _ReassignedNameCollector(cst.CSTVisitor):
    """Collect local variable names rebound anywhere in a function body."""

    def __init__(self) -> None:
        self.reassigned: set[str] = set()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_Assign(self, node: cst.Assign) -> bool:
        for assign_target in node.targets:
            self._collect_target_names(assign_target.target)
        return True

    def visit_AugAssign(self, node: cst.AugAssign) -> bool:
        self._collect_target_names(node.target)
        return True

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if node.value is not None:
            self._collect_target_names(node.target)
        return True

    def visit_For(self, node: cst.For) -> bool:
        self._collect_target_names(node.target)
        return True

    def visit_WithItem(self, node: cst.WithItem) -> bool:
        if node.asname is not None:
            self._collect_target_names(node.asname.name)
        return True

    def visit_NamedExpr(self, node: cst.NamedExpr) -> bool:
        self._collect_target_names(node.target)
        return True

    def _collect_target_names(self, target: cst.BaseExpression) -> None:
        """Recursively collect bound Name targets from simple or unpacked assignments."""
        if isinstance(target, cst.Name):
            self.reassigned.add(target.value)
        elif isinstance(target, (cst.Tuple, cst.List)):
            for elem in target.elements:
                if isinstance(elem, (cst.Element, cst.StarredElement)):
                    self._collect_target_names(elem.value)


def collect_reassigned_names(stmts: list[cst.BaseStatement]) -> set[str]:
    """Return all variable names reassigned inside `stmts` (excluding nested defs)."""
    collector = _ReassignedNameCollector()
    for stmt in stmts:
        stmt.visit(collector)
    return collector.reassigned


class _ReturnPresenceVisitor(cst.CSTVisitor):
    """Check whether a statement contains any Return (excluding nested defs)."""

    def __init__(self) -> None:
        self.has_return = False

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Return(self, node: cst.Return) -> bool:
        self.has_return = True
        return False


def stmt_contains_return(stmt: cst.BaseStatement) -> bool:
    """Return True if `stmt` contains any return statement in the current function."""
    visitor = _ReturnPresenceVisitor()
    stmt.visit(visitor)
    return visitor.has_return
