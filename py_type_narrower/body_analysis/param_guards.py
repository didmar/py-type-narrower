"""Literal guards on parameters: comparisons, membership, match and dict lookups (NT101)."""

from __future__ import annotations

import libcst as cst

from py_type_narrower.body_analysis.control_flow import (
    block_always_raises,
    block_always_terminates,
    collect_reassigned_names,
    extract_body_statements,
    is_irrefutable_pattern,
    stmt_always_raises,
    stmt_contains_return,
)
from py_type_narrower.body_analysis.model import ParamGuardInfo
from py_type_narrower.cst_utils import (
    ExtractedLiteral,
    extract_literal,
)


def analyze_param_guards(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    module_const_dicts: dict[str, set[ExtractedLiteral]],
) -> dict[str, ParamGuardInfo]:
    """Detect strict and soft literal guards on parameters in a function body."""
    guards: dict[str, ParamGuardInfo] = {name: ParamGuardInfo() for name in param_names}
    reassigned = collect_reassigned_names(stmts)
    strict_param_names = param_names - reassigned
    _scan_statements_for_guards(stmts, strict_param_names, guards)
    _scan_const_dict_subscripts(stmts, strict_param_names, module_const_dicts, guards)
    _scan_enum_coercion_calls(stmts, strict_param_names, guards)
    _scan_soft_comparisons(stmts, param_names, guards)
    return guards


def _scan_enum_coercion_calls(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Record top-level unconditional `Callee(param)` calls (outside try/except blocks)."""
    for stmt in stmts:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            expr = _extract_unconditional_call_expr(small)
            if expr is None:
                continue
            if (
                isinstance(expr.func, cst.Name)
                and len(expr.args) == 1
                and expr.args[0].keyword is None
                and expr.args[0].star == ""
                and isinstance(expr.args[0].value, cst.Name)
                and expr.args[0].value.value in param_names
            ):
                guards[expr.args[0].value.value].coerced_enum_names.add(expr.func.value)


def _extract_unconditional_call_expr(stmt: cst.BaseSmallStatement) -> cst.Call | None:
    """Return a Call expression from a direct statement, assignment, or return."""
    if isinstance(stmt, cst.Expr) and isinstance(stmt.value, cst.Call):
        return stmt.value
    if isinstance(stmt, cst.Return) and isinstance(stmt.value, cst.Call):
        return stmt.value
    _name, val = extract_simple_assignment(stmt)
    return val if isinstance(val, cst.Call) else None


def _scan_statements_for_guards(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect if/elif/else-raise, sequential if-return + raise, negative guards, and match."""
    _scan_sequential_if_returns(stmts, param_names, guards)
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, cst.If):
            _check_if_chain_guard(stmt, param_names, guards)
            _check_negative_guard(stmt, param_names, guards)
        elif isinstance(stmt, cst.Match):
            next_raises = idx + 1 < len(stmts) and stmt_always_raises(stmts[idx + 1])
            _check_match_guard(stmt, param_names, guards, followed_by_raise=next_raises)


def _scan_sequential_if_returns(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect sequences like `if p == 'a': return ...; if p == 'b': return ...; raise ...`."""
    collected: dict[str, set[ExtractedLiteral]] = {}
    for stmt in stmts:
        if isinstance(stmt, cst.If) and stmt.orelse is None:
            match = _extract_positive_param_literals(stmt.test, param_names)
            if match is not None and block_always_terminates(extract_body_statements(stmt.body)):
                param, lits = match
                collected.setdefault(param, set()).update(lits)
                continue
        if stmt_always_raises(stmt) and collected:
            for param, lits in collected.items():
                if lits:
                    _record_strict_guard(
                        guards[param], lits, "exhaustively checked by sequential if-guards + raise"
                    )
            collected.clear()
            continue
        collected.clear()


def _check_if_chain_guard(
    stmt: cst.If,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Check whether an if/elif/.../else chain constrains a single param and raises in else."""
    target_param: str | None = None
    lits: set[ExtractedLiteral] = set()
    curr: cst.If | cst.Else | None = stmt

    while isinstance(curr, cst.If):
        extracted = _extract_positive_param_literals(curr.test, param_names)
        if extracted is None:
            return
        param, branch_lits = extracted
        if target_param is None:
            target_param = param
        elif target_param != param:
            return
        lits.update(branch_lits)
        curr = curr.orelse

    if target_param is None or not lits or not isinstance(curr, cst.Else):
        return
    if block_always_raises(extract_body_statements(curr.body)):
        _record_strict_guard(guards[target_param], lits, "guarded by if/elif chain with else raise")


def _check_negative_guard(
    stmt: cst.If,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Check early guard like `if p not in ('a', 'b'): raise ValueError(...)`."""
    if not block_always_raises(extract_body_statements(stmt.body)):
        return
    extracted = _extract_negative_param_literals(stmt.test, param_names)
    if extracted is None:
        return
    param, lits = extracted
    if lits:
        _record_strict_guard(guards[param], lits, "guarded by negative check + raise")


def _check_match_guard(
    stmt: cst.Match,
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
    *,
    followed_by_raise: bool,
) -> None:
    """Check `match param:` with literal cases and raising wildcard (or trailing raise)."""
    if not isinstance(stmt.subject, cst.Name) or stmt.subject.value not in param_names:
        return
    param = stmt.subject.value
    lits: set[ExtractedLiteral] = set()
    has_raising_wildcard = False
    all_literal_cases_terminate = True

    for case in stmt.cases:
        if case.guard is None and is_irrefutable_pattern(case.pattern):
            if block_always_raises(extract_body_statements(case.body)):
                has_raising_wildcard = True
                continue
            return
        case_lits = _extract_match_pattern_literals(case.pattern)
        if case_lits is None:
            return
        lits.update(case_lits)
        if not block_always_terminates(extract_body_statements(case.body)):
            all_literal_cases_terminate = False

    if lits and (has_raising_wildcard or (followed_by_raise and all_literal_cases_terminate)):
        _record_strict_guard(guards[param], lits, "guarded by exhaustive match statement")


def extract_simple_assignment(
    stmt: cst.BaseSmallStatement,
) -> tuple[str | None, cst.BaseExpression | None]:
    """Extract `(name, value)` from a simple `NAME = expr` or `NAME: T = expr`."""
    if isinstance(stmt, cst.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0].target
        if isinstance(target, cst.Name):
            return (target.value, stmt.value)
    if (
        isinstance(stmt, cst.AnnAssign)
        and isinstance(stmt.target, cst.Name)
        and stmt.value is not None
    ):
        return (stmt.target.value, stmt.value)
    return (None, None)


class _ConstDictSubscriptVisitor(cst.CSTVisitor):
    """Detect unconditional `{'a': 1}[param]` and `CONST_DICT[param]` lookups."""

    def __init__(
        self,
        param_names: set[str],
        module_const_dicts: dict[str, set[ExtractedLiteral]],
        guards: dict[str, ParamGuardInfo],
    ) -> None:
        self.param_names = param_names
        self.module_const_dicts = module_const_dicts
        self.guards = guards

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_If(self, node: cst.If) -> bool:
        return False

    def visit_Try(self, node: cst.Try) -> bool:
        return False

    def visit_TryStar(self, node: cst.TryStar) -> bool:
        return False

    def visit_For(self, node: cst.For) -> bool:
        return False

    def visit_While(self, node: cst.While) -> bool:
        return False

    def visit_Match(self, node: cst.Match) -> bool:
        return False

    def visit_IfExp(self, node: cst.IfExp) -> bool:
        return False

    def visit_BooleanOperation(self, node: cst.BooleanOperation) -> bool:
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_ListComp(self, node: cst.ListComp) -> bool:
        return False

    def visit_SetComp(self, node: cst.SetComp) -> bool:
        return False

    def visit_DictComp(self, node: cst.DictComp) -> bool:
        return False

    def visit_GeneratorExp(self, node: cst.GeneratorExp) -> bool:
        return False

    def visit_Subscript(self, node: cst.Subscript) -> bool:
        if len(node.slice) != 1 or not isinstance(node.slice[0].slice, cst.Index):
            return True
        index_expr = node.slice[0].slice.value
        if not isinstance(index_expr, cst.Name) or index_expr.value not in self.param_names:
            return True

        param = index_expr.value
        if isinstance(node.value, cst.Dict):
            keys = extract_dict_literal_keys(node.value)
            if keys:
                _record_strict_guard(
                    self.guards[param], keys, "used as subscript key into constant dict literal"
                )
        elif isinstance(node.value, cst.Name) and node.value.value in self.module_const_dicts:
            keys = self.module_const_dicts[node.value.value]
            _record_strict_guard(
                self.guards[param],
                keys,
                f"used as subscript key into module constant dict `{node.value.value}`",
            )
        return True


def _scan_const_dict_subscripts(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    module_const_dicts: dict[str, set[ExtractedLiteral]],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Detect unconditional `{'a': ..., 'b': ...}[param]` or `CONST_DICT[param]` subscripts."""
    visitor = _ConstDictSubscriptVisitor(
        param_names=param_names,
        module_const_dicts=module_const_dicts,
        guards=guards,
    )
    for stmt in stmts:
        stmt.visit(visitor)
        if stmt_contains_return(stmt):
            break


def _record_strict_guard(
    info: ParamGuardInfo,
    lits: set[ExtractedLiteral],
    reason: str,
) -> None:
    """Intersect or initialize strict literal constraints on a parameter."""
    if not info.strict_literals:
        info.strict_literals = set(lits)
    else:
        info.strict_literals &= lits
    info.strict_evidence.append(reason)


def extract_dict_literal_keys(node: cst.Dict) -> set[ExtractedLiteral] | None:
    """Return all scalar literal keys of a dict literal, or None if any key is non-literal."""
    keys: set[ExtractedLiteral] = set()
    for elem in node.elements:
        if not isinstance(elem, cst.DictElement):
            return None
        lit = extract_literal(elem.key)
        if lit is None:
            return None
        keys.add(lit)
    return keys or None


class _SoftComparisonVisitor(cst.CSTVisitor):
    """Collect any literal comparisons against parameters as soft corroborating evidence."""

    def __init__(self, param_names: set[str], guards: dict[str, ParamGuardInfo]) -> None:
        self.param_names = param_names
        self.guards = guards

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False

    def visit_Comparison(self, node: cst.Comparison) -> bool:
        pos = _extract_positive_param_literals(node, self.param_names)
        if pos is not None:
            self.guards[pos[0]].soft_literals.update(pos[1])
        neg = _extract_negative_param_literals(node, self.param_names)
        if neg is not None:
            self.guards[neg[0]].soft_literals.update(neg[1])
        return True

    def visit_Match(self, node: cst.Match) -> bool:
        if isinstance(node.subject, cst.Name) and node.subject.value in self.param_names:
            for case in node.cases:
                lits = _extract_match_pattern_literals(case.pattern)
                if lits:
                    self.guards[node.subject.value].soft_literals.update(lits)
        return True


def _scan_soft_comparisons(
    stmts: list[cst.BaseStatement],
    param_names: set[str],
    guards: dict[str, ParamGuardInfo],
) -> None:
    """Collect any non-exhaustive literal comparisons against parameters as soft evidence."""
    visitor = _SoftComparisonVisitor(param_names=param_names, guards=guards)
    for stmt in stmts:
        stmt.visit(visitor)


def _extract_negative_param_literals(
    expr: cst.BaseExpression,
    param_names: set[str],
) -> tuple[str, set[ExtractedLiteral]] | None:
    """Extract `(param, literals)` from `p not in (...)`, `p != lit`, or `and`-chains."""
    if isinstance(expr, cst.UnaryOperation) and isinstance(expr.operator, cst.Not):
        return _extract_positive_param_literals(expr.expression, param_names)
    if isinstance(expr, cst.BooleanOperation) and isinstance(expr.operator, cst.And):
        left = _extract_negative_param_literals(expr.left, param_names)
        right = _extract_negative_param_literals(expr.right, param_names)
        if left is not None and right is not None and left[0] == right[0]:
            return (left[0], left[1] | right[1])
        return None
    if isinstance(expr, cst.Comparison) and len(expr.comparisons) == 1:
        target = expr.comparisons[0]
        if isinstance(target.operator, cst.NotEqual):
            return _match_equality(expr.left, target.comparator, param_names)
        if isinstance(target.operator, cst.NotIn):
            return _match_membership(expr.left, target.comparator, param_names)
    return None


def _extract_positive_param_literals(
    expr: cst.BaseExpression,
    param_names: set[str],
) -> tuple[str, set[ExtractedLiteral]] | None:
    """Extract `(param, literals)` from `p == lit`, `p in (lit1, lit2)`, or `or`-chains."""
    if isinstance(expr, cst.BooleanOperation) and isinstance(expr.operator, cst.Or):
        left = _extract_positive_param_literals(expr.left, param_names)
        right = _extract_positive_param_literals(expr.right, param_names)
        if left is not None and right is not None and left[0] == right[0]:
            return (left[0], left[1] | right[1])
        return None
    if isinstance(expr, cst.Comparison) and len(expr.comparisons) == 1:
        target = expr.comparisons[0]
        if isinstance(target.operator, cst.Equal):
            return _match_equality(expr.left, target.comparator, param_names)
        if isinstance(target.operator, cst.In):
            return _match_membership(expr.left, target.comparator, param_names)
    return None


def _match_equality(
    left: cst.BaseExpression,
    right: cst.BaseExpression,
    param_names: set[str],
) -> tuple[str, set[ExtractedLiteral]] | None:
    """Match `param == lit` or `lit == param`."""
    if isinstance(left, cst.Name) and left.value in param_names:
        lit = extract_literal(right)
        if lit is not None:
            return (left.value, {lit})
    if isinstance(right, cst.Name) and right.value in param_names:
        lit = extract_literal(left)
        if lit is not None:
            return (right.value, {lit})
    return None


def _match_membership(
    left: cst.BaseExpression,
    container: cst.BaseExpression,
    param_names: set[str],
) -> tuple[str, set[ExtractedLiteral]] | None:
    """Match `param in (lit1, lit2)` / `[...]` / `{...}`."""
    if not isinstance(left, cst.Name) or left.value not in param_names:
        return None
    if not isinstance(container, (cst.Tuple, cst.List, cst.Set)):
        return None
    lits: set[ExtractedLiteral] = set()
    for elem in container.elements:
        if not isinstance(elem, cst.Element):
            return None
        lit = extract_literal(elem.value)
        if lit is None:
            return None
        lits.add(lit)
    return (left.value, lits) if lits else None


def _extract_match_pattern_literals(pattern: cst.MatchPattern) -> set[ExtractedLiteral] | None:
    """Extract scalar literal values from a MatchValue or MatchOr pattern."""
    if isinstance(pattern, cst.MatchValue):
        lit = extract_literal(pattern.value)
        return {lit} if lit is not None else None
    if isinstance(pattern, cst.MatchOr):
        lits: set[ExtractedLiteral] = set()
        for opt in pattern.patterns:
            sub = _extract_match_pattern_literals(opt.pattern)
            if sub is None:
                return None
            lits.update(sub)
        return lits
    return None
