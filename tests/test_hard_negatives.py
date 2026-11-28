from pathlib import Path

import libcst as cst
import pytest

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import discover_python_files, index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rules import run_rules


def _run_on_code(
    tmp_path: Path,
    code: str,
    *,
    max_tier: int = 2,
    max_literals: int = 8,
    closed_world: bool = False,
):
    mod = tmp_path / "mod.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cfg = NarrowerConfig(max_tier=max_tier, max_literals=max_literals, closed_world=closed_world)
    return run_rules(index, cfg)


@pytest.mark.parametrize(
    ("case_name", "code"),
    [
        (
            "generator_return_optional",
            """
from collections.abc import Iterator

def gen(flag: bool) -> Iterator[int] | None:
    if flag:
        yield 1
    yield 2
""",
        ),
        (
            "abstract_method_param_and_return",
            """
from abc import ABC, abstractmethod

class Base(ABC):
    @abstractmethod
    def run(self, mode: str) -> str | None:
        if mode == "a":
            return "ok"
        else:
            raise ValueError(mode)
""",
        ),
        (
            "explicit_override_decorator",
            """
from typing import override

class Sub:
    @override
    def run(self, mode: str) -> int:
        if mode == "a":
            return len(mode)
        else:
            raise ValueError(mode)
""",
        ),
        (
            "star_args_call_prevents_nt201_and_nt202",
            """
def _helper(mode: str, limit: int | None) -> int:
    return len(mode) + (limit or 0)

def caller(args: tuple[str, int | None]) -> None:
    _helper("a", 1)
    _helper(*args)
""",
        ),
        (
            "kwargs_call_prevents_nt201_and_nt202",
            """
def _helper(mode: str, limit: int | None) -> int:
    return len(mode) + (limit or 0)

def caller(kw: dict[str, object]) -> None:
    _helper("a", 1)
    _helper(**kw)
""",
        ),
        (
            "bool_passed_to_int_not_treated_as_int_literal",
            """
def _count(n: int) -> int:
    return n + 1

def caller() -> None:
    _count(True)
    _count(False)
""",
        ),
        (
            "omitted_none_default_blocks_nt202",
            """
def _fetch(timeout: int | None = None) -> int:
    return timeout or 0

def caller() -> None:
    _fetch(10)
    _fetch()
""",
        ),
        (
            "reassigned_local_variable_blocks_nt201",
            """
def _use(mode: str) -> int:
    return len(mode)

def caller(flag: bool, dynamic: str) -> None:
    m = "fast"
    if flag:
        m = dynamic
    _use(m)
""",
        ),
        (
            "match_without_raising_wildcard_blocks_nt101",
            """
def handle(mode: str) -> int:
    match mode:
        case "a":
            return 1
        case "b":
            return 2
    return len(mode)
""",
        ),
        (
            "if_elif_without_else_raise_blocks_nt101",
            """
def handle(mode: str) -> int:
    if mode == "a":
        return 1
    elif mode == "b":
        return 2
    return len(mode)
""",
        ),
        (
            "non_none_return_with_possible_none_branch_blocks_nt102",
            """
def maybe(x: int | None) -> int | None:
    return x
""",
        ),
        (
            "try_except_with_fallthrough_blocks_nt102",
            """
def risky(flag: bool) -> str | None:
    try:
        if flag:
            return "ok"
    except ValueError:
        return "err"
""",
        ),
    ],
)
def test_hard_negatives_never_fire(tmp_path: Path, case_name: str, code: str) -> None:
    cands = _run_on_code(tmp_path, code)
    assert cands == [], f"Unexpected candidates for {case_name}: {cands}"


def test_max_literals_cap_suppresses_nt101_nt103_and_nt201(tmp_path: Path) -> None:
    code = """
def guarded(mode: str) -> int:
    if mode in ("a", "b", "c", "d"):
        return len(mode)
    raise ValueError(mode)

def ret_lit(x: int) -> str:
    if x == 1:
        return "a"
    if x == 2:
        return "b"
    if x == 3:
        return "c"
    return "d"

def _called(tag: str) -> int:
    return len(tag)

def run() -> None:
    _called("a")
    _called("b")
    _called("c")
    _called("d")
"""
    cands = _run_on_code(tmp_path, code, max_tier=2, max_literals=3)
    assert {c.code for c in cands} - {RuleCode.NT101, RuleCode.NT103, RuleCode.NT201} == set()
    assert cands == []


def test_hard_negative_nt101_reassigned_param_and_conditional_dict_subscript(
    tmp_path: Path,
) -> None:
    code = """DEFAULT_REPOS = {"pypi": "https://pypi.org", "testpypi": "https://test.pypi.org"}

def normalize_shell(shell: str = "AUTO") -> int:
    shell = shell.lower()
    match shell:
        case "bash" | "zsh":
            return 1
        case _:
            raise ValueError(shell)

def lookup_repo(name_or_url: str) -> str:
    if name_or_url in DEFAULT_REPOS:
        return DEFAULT_REPOS[name_or_url]
    return name_or_url

def lookup_with_early_return(name: str) -> str:
    if name.startswith("http"):
        return name
    return DEFAULT_REPOS[name]
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    assert [c for c in cands if c.code == RuleCode.NT101] == []


def test_hard_negative_class_attr_does_not_leak_into_module_scope(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass

@dataclass
class _Block:
    after: int = 0

def _compute() -> tuple[int, int]:
    return (1, 2)

def make_block() -> _Block:
    before, after = _compute()
    return _Block(after=after)
"""
    cands = _run_on_code(tmp_path, code, max_tier=2)
    assert [c for c in cands if c.code == RuleCode.NT203] == []


def test_hard_negative_no_type_check_skipped(tmp_path: Path) -> None:
    code = """from typing import no_type_check

@no_type_check
def _ignored_fn(flag: bool) -> str | None:
    if flag:
        return "a"
    return "b"

@no_type_check
class _IgnoredCls:
    def status(self, ok: bool) -> str:
        return "ok" if ok else "err"
"""
    cands = _run_on_code(tmp_path, code, max_tier=2)
    assert cands == []


def test_hard_negative_prose_and_overlong_string_literals_skipped(tmp_path: Path) -> None:
    code = """def _banner() -> str:
    return "Project plugins need to be moved from .pdm-plugins to the cache directory."

def _ask(question: str) -> str:
    return question

def _report(message: str) -> str:
    return message

def caller() -> None:
    _ask("Project name")
    _ask("Python requires('*' to allow any)")
    _report("matches a .gitignore file content")
    _report("matches the --exclude regular expression")
"""
    cands = _run_on_code(tmp_path, code, max_tier=2)
    assert [c for c in cands if c.code in {RuleCode.NT103, RuleCode.NT201}] == []


def test_hard_negative_overrides_and_external_base_subclasses(tmp_path: Path) -> None:
    code = """import ast
from abc import ABC, abstractmethod
from typing import IO

class Splitter(ABC):
    @abstractmethod
    def get_icon(self) -> str: ...

class RowSplitter(Splitter):
    def get_icon(self) -> str:
        return "row"

class NullFile(IO[str]):
    def read(self, n: int = 1) -> str:
        return ""

    def fileno(self) -> int:
        return -1

class MyVisitor(ast.NodeVisitor):
    def visit_Assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        pass

    def _internal(self, mode: str) -> int:
        return len(mode)

def run(v: MyVisitor, ann: ast.AnnAssign) -> None:
    v.visit_Assign(ann)
    v._internal("fast")
    v._internal("slow")
"""
    cands = _run_on_code(tmp_path, code, max_tier=2)
    # Overrides (`RowSplitter.get_icon`) and external-base public methods (`NullFile.*`, `visit_Assign`) skipped.
    assert [c for c in cands if c.code == RuleCode.NT103] == []
    assert [c for c in cands if c.symbol.endswith("visit_Assign")] == []
    # Private helpers on external-base subclasses are still analyzed normally.
    assert any(c.symbol.endswith("_internal") and c.code == RuleCode.NT201 for c in cands)


def test_hard_negative_base_class_overridden_and_hook_returns_skipped(tmp_path: Path) -> None:
    code = """class BaseNode:
    def check_action(self) -> bool | None:
        return True

    def render(self) -> str:
        return ""

    def _gutter_width(self) -> int:
        return 0

    def leave_node(self, node: int) -> int | str:
        return node

    def _private_non_overridden(self, flag: bool) -> str | None:
        return "a" if flag else "b"

class SubNode(BaseNode):
    def check_action(self) -> bool | None:
        return None

    def render(self) -> str:
        return "sub"

    def _gutter_width(self) -> int:
        return 2
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    by_sym = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code) for c in cands}
    # Overridden base methods and open-world public base hooks must not have return types narrowed.
    assert ("check_action", RuleCode.NT102) not in by_sym
    assert ("render", RuleCode.NT103) not in by_sym
    assert ("_gutter_width", RuleCode.NT103) not in by_sym
    assert ("leave_node", RuleCode.NT105) not in by_sym
    # Private non-overridden helper on the base class is still narrowed cleanly.
    assert ("_private_non_overridden", RuleCode.NT102) in by_sym


def test_hard_negative_getattr_dunders_skipped(tmp_path: Path) -> None:
    code = """def __getattr__(name: str) -> str:
    if name == "__version__":
        return "1.0"
    raise AttributeError(name)

class ReadOnlyList:
    def __getattr__(self, key: str) -> object:
        if key in ("append", "clear"):
            raise RuntimeError(key)
        raise AttributeError(key)
"""
    cands = _run_on_code(tmp_path, code, max_tier=2)
    assert cands == []


def test_hard_negative_generic_base_subclass_and_single_int_sentinel(tmp_path: Path) -> None:
    code = """from decimal import Decimal
from typing import Generic, TypeVar

T = TypeVar("T")

class ApproxScalar(Generic[T]):
    DEFAULT_TOL: float | Decimal = 1e-12

    def __init__(self, expected: T) -> None:
        self.expected = expected

class ApproxDecimal(ApproxScalar[Decimal]):
    DEFAULT_TOL = Decimal("1e-12")

class TreeNode:
    def __init__(self) -> None:
        self._line: int = -1
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    assert [c for c in cands if c.code == RuleCode.NT104] == []


def test_indexer_skips_hidden_dirs_and_libcst_logic_errors(tmp_path: Path, monkeypatch) -> None:
    hidden = tmp_path / ".corpus" / "repo"
    hidden.mkdir(parents=True)
    (hidden / "bad.py").write_text("x = 1\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text("def f() -> int:\n    return 1\n", encoding="utf-8")

    discovered = discover_python_files([tmp_path], exclude=[])
    assert discovered == [good.resolve()]

    # Simulate LibCST raising CSTLogicError on a malformed fixture file
    bad_file = tmp_path / "malformed.py"
    bad_file.write_text("x = 1\n", encoding="utf-8")
    real_parse = cst.parse_module

    def flaky_parse(source: str) -> cst.Module:
        if source == "x = 1\n":
            msg = "simulated logic error"
            raise cst.CSTLogicError(msg)
        return real_parse(source)

    monkeypatch.setattr(cst, "parse_module", flaky_parse)
    index = index_files([good, bad_file], project_root=tmp_path)
    assert good.resolve() in index.files
    assert bad_file.resolve() not in index.files


def test_hard_negative_variance_aware_override_and_external_subclass_guards(
    tmp_path: Path,
) -> None:
    code = """from collections.abc import Iterator, Mapping, Sequence
from typing import Any, override

from external_lib import ShellComplete

class BashComplete(ShellComplete):
    # Contravariant param narrowing (NT101) on public external-subclass method -> SKIP
    def handle(self, mode: str) -> int:
        if mode == "fast":
            return 1
        raise ValueError(mode)

    # Invariant mutable dict return (NT109) on public external-subclass method -> SKIP
    def source_vars(self) -> dict[str, Any]:
        return {"prog_name": "app", "shell": "bash"}

    # Invariant mutable list return (NT107) on public external-subclass method -> SKIP
    def items(self) -> list[int | None]:
        return [1, 2]

    # Covariant Mapping / Iterator / Sequence returns on external subclass -> SAFE!
    def readonly_vars(self) -> Mapping[str, Any]:
        return {"prog_name": "app"}

    def stream(self) -> Iterator[int | None]:
        yield 1

    def seq(self) -> Sequence[int | None]:
        return [1, 2]

    # Private helper on external subclass -> SAFE!
    def _internal_dict(self) -> dict[str, Any]:
        return {"k": 1}

    # Explicit @override even on a private method -> SKIP contravariant / invariant!
    @override
    def _hook(self, kind: str) -> dict[str, Any]:
        if kind == "a":
            return {"k": 1}
        raise ValueError(kind)
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    found = {(c.symbol.rsplit(".", maxsplit=1)[-1], c.code) for c in cands}

    # Skipped because contravariant param or invariant mutable return on external/override method
    assert ("handle", RuleCode.NT101) not in found
    assert ("source_vars", RuleCode.NT109) not in found
    assert ("items", RuleCode.NT107) not in found
    assert ("_hook", RuleCode.NT101) not in found
    assert ("_hook", RuleCode.NT109) not in found

    # Allowed because covariant return or private non-override helper
    assert ("readonly_vars", RuleCode.NT109) in found
    assert ("stream", RuleCode.NT107) in found
    assert ("seq", RuleCode.NT107) in found
    assert ("_internal_dict", RuleCode.NT109) in found


def test_hard_negative_nt101_skips_when_indexed_caller_passes_dynamic_or_out_of_set_arg(
    tmp_path: Path,
) -> None:
    code = """from typing import Literal

def validator_dynamic(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def validator_out_of_set(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def validator_star_call(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def safe_with_literal_callers(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def safe_standalone(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def callers(raw: str, narrow: Literal["a", "b"], args: tuple[str]) -> None:
    validator_dynamic(raw)
    validator_out_of_set("invalid")
    validator_star_call(*args)
    safe_with_literal_callers("a")
    safe_with_literal_callers(narrow)
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    nt101_fns = {c.symbol.rsplit(".", maxsplit=1)[-1] for c in cands if c.code == RuleCode.NT101}

    assert "validator_dynamic" not in nt101_fns
    assert "validator_out_of_set" not in nt101_fns
    assert "validator_star_call" not in nt101_fns
    assert "safe_with_literal_callers" in nt101_fns
    assert "safe_standalone" in nt101_fns


def test_hard_negative_dropped_nt101_does_not_fall_through_to_nt201(tmp_path: Path) -> None:
    code = """def validator_out_of_set(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def callers() -> None:
    validator_out_of_set("invalid")
    validator_out_of_set("invalid")
"""
    cands = _run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    param_cands = [
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.code, c.suggested_type)
        for c in cands
        if c.target_name == "mode"
    ]
    assert param_cands == []

    # Even with NT101 disabled, NT201 must not suggest a literal the strict body guard rejects.
    mod = tmp_path / "mod_no_nt101.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands_no_nt101 = run_rules(
        index,
        NarrowerConfig(max_tier=2, closed_world=True, ignore={RuleCode.NT101}),
    )
    assert [c for c in cands_no_nt101 if c.target_name == "mode"] == []


def test_nt101_allows_self_recursion_and_narrowable_wrapper_chains(tmp_path: Path) -> None:
    code = """def walk(mode: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    if n <= 0:
        return 0
    return walk(mode, n - 1)

def walk_bad_lit(mode: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    if n <= 0:
        return 0
    return walk_bad_lit("invalid", n - 1)

def walk_other_param(mode: str, other: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    if n <= 0:
        return 0
    return walk_other_param(other, other, n - 1)

def walk_reassigned(mode: str, raw: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    mode = raw
    if n <= 0:
        return 0
    return walk_reassigned(mode, raw, n - 1)

def outer_ok(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return inner_ok(mode)

def inner_ok(mode: str) -> int:
    if mode not in ("a", "b", "c"):
        raise ValueError(mode)
    return 1

def wide_outer(mode: str) -> int:
    if mode not in ("a", "b", "c"):
        raise ValueError(mode)
    return narrow_inner(mode)

def narrow_inner(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def dyn_outer(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return dyn_inner(mode)

def dyn_inner(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def unguarded_outer(mode: str) -> int:
    return guarded_target(mode)

def guarded_target(mode: str) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 1

def ping(mode: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 0 if n <= 0 else pong(mode, n - 1)

def pong(mode: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 0 if n <= 0 else ping(mode, n - 1)

def ping_mismatch(mode: str, n: int) -> int:
    if mode not in ("a", "b"):
        raise ValueError(mode)
    return 0 if n <= 0 else pong_mismatch(mode, n - 1)

def pong_mismatch(mode: str, n: int) -> int:
    if mode not in ("a", "b", "c"):
        raise ValueError(mode)
    return 0 if n <= 0 else ping_mismatch(mode, n - 1)

def entry(raw: str) -> None:
    outer_ok("a")
    dyn_outer(raw)
"""
    cands = _run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    nt101_fns = {c.symbol.rsplit(".", maxsplit=1)[-1] for c in cands if c.code == RuleCode.NT101}

    assert "walk" in nt101_fns
    assert "outer_ok" in nt101_fns
    assert "inner_ok" in nt101_fns
    assert "wide_outer" in nt101_fns
    assert "ping" in nt101_fns
    assert "pong" in nt101_fns

    assert "walk_bad_lit" not in nt101_fns
    assert "walk_other_param" not in nt101_fns
    assert "walk_reassigned" not in nt101_fns
    assert "narrow_inner" not in nt101_fns
    assert "dyn_outer" not in nt101_fns
    assert "dyn_inner" not in nt101_fns
    assert "guarded_target" not in nt101_fns
    assert "ping_mismatch" not in nt101_fns
    assert "pong_mismatch" not in nt101_fns


def test_nt103_suppresses_open_domain_sinks_and_numeric_scalar_uses(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass

@dataclass
class Candidate:
    score: int

def score_a(priv: bool) -> int:
    return 95 if priv else 90

def score_b(priv: bool) -> int:
    return 88 if priv else 80

def score_ordered(priv: bool) -> int:
    return 92 if priv else 85

def score_arith(priv: bool) -> int:
    return 10 if priv else 20

def open_str_tag(flag: bool) -> str:
    return "fast" if flag else "slow"

def closed_str_kind(flag: bool) -> str:
    return "json" if flag else "yaml"

def checked_str_kind(flag: bool) -> str:
    return "alpha" if flag else "beta"

def escaped_str_kind(flag: bool) -> str:
    return "left" if flag else "right"

def concat_str_prefix(flag: bool) -> str:
    return "pre_" if flag else "alt_"

def open_param_sink(tag: str) -> None:
    print(tag)

def closed_param_sink(kind: str) -> None:
    if kind == "json":
        print("j")

def caller(dyn_score: int, dyn_tag: str, threshold: int) -> str:
    Candidate(score=score_a(True))
    s = score_b(False)
    Candidate(score=s)
    Candidate(score=dyn_score)

    if score_ordered(True) < threshold:
        print("low")
    total = 0
    total += score_arith(False)
    _ = total + 1

    open_param_sink(open_str_tag(True))
    open_param_sink(dyn_tag)

    closed_param_sink(closed_str_kind(True))

    c = checked_str_kind(True)
    open_param_sink(c)
    if c == "alpha":
        print("hit")

    _ = concat_str_prefix(True) + "name"
    return escaped_str_kind(True)
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    nt103_fns = {c.symbol.rsplit(".", maxsplit=1)[-1] for c in cands if c.code == RuleCode.NT103}

    # Suppressed by Rule 1 (open-domain dataclass field or param sink) and Rule 2 (ordering/arithmetic).
    assert "score_a" not in nt103_fns
    assert "score_b" not in nt103_fns
    assert "score_ordered" not in nt103_fns
    assert "score_arith" not in nt103_fns
    assert "open_str_tag" not in nt103_fns

    # Preserved: closed sink, categorical equality check, return escape, and str concatenation.
    assert "closed_str_kind" in nt103_fns
    assert "checked_str_kind" in nt103_fns
    assert "escaped_str_kind" in nt103_fns
    assert "concat_str_prefix" in nt103_fns


def test_nt103_open_sink_many_literals_and_test_callers_ignored(tmp_path: Path) -> None:
    prod = tmp_path / "prod.py"
    prod.write_text(
        """def p1(f: bool) -> int:
    return 1 if f else 2

def p2(f: bool) -> int:
    return 3 if f else 4

def sink(x: int) -> None:
    print(x)

def run() -> None:
    sink(p1(True))
    sink(p2(False))
""",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_prod.py"
    test_file.write_text(
        """from prod import p1

def test_p1() -> None:
    assert p1(True) == 1
    assert p1(False) < 10
""",
        encoding="utf-8",
    )
    index = index_files([prod, test_file], project_root=tmp_path)
    # With max_literals=3, sink receives 4 distinct literals {1, 2, 3, 4} > 3 -> open-domain sink.
    # Test file's `== 1` and `< 10` do not interfere with prod sink analysis.
    cands = run_rules(index, NarrowerConfig(max_tier=1, max_literals=3), target_files={prod})
    nt103_fns = {c.symbol.rsplit(".", maxsplit=1)[-1] for c in cands if c.code == RuleCode.NT103}
    assert "p1" not in nt103_fns
    assert "p2" not in nt103_fns

    # With default max_literals=8, sink has 4 <= 8 literals and no dynamic callers -> closed sink.
    cands_wide = run_rules(index, NarrowerConfig(max_tier=1, max_literals=8), target_files={prod})
    nt103_wide = {
        c.symbol.rsplit(".", maxsplit=1)[-1] for c in cands_wide if c.code == RuleCode.NT103
    }
    assert {"p1", "p2"} <= nt103_wide


def test_generic_subscript_class_and_classmethod_calls_are_indexed(tmp_path: Path) -> None:
    code = """from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")

@dataclass
class CallInfo(Generic[T]):
    value: str | None = None

    @classmethod
    def from_call(cls, reraise: type[Exception] | tuple[type[Exception], ...] | None = None) -> "CallInfo[T]":
        _ = reraise
        return cls()

def caller() -> None:
    CallInfo.from_call((ValueError,))
    CallInfo.from_call((KeyError,))
    CallInfo[None].from_call()
    CallInfo[int]("ok")
    CallInfo[str](None)
"""
    cands = _run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    # `CallInfo[None].from_call()` omits `reraise`, so `None` must remain in the union!
    nt204 = [c for c in cands if c.code == RuleCode.NT204 and c.target_name == "reraise"]
    assert len(nt204) == 1
    assert nt204[0].suggested_type == "tuple[type[Exception], ...] | None"
    assert nt204[0].drop_none_default is False
    # `CallInfo[str](None)` passes None to `value`, so NT203 must NOT drop `None`!
    assert not any(c.code == RuleCode.NT203 and c.target_name == "value" for c in cands)


def test_functools_partial_bound_arguments_are_indexed(tmp_path: Path) -> None:
    code = """from functools import partial

class Style:
    @classmethod
    def null(cls) -> "Style":
        return cls()

class Console:
    def get_style(self, name: str, default: Style | str | None = None) -> Style:
        _ = (name, default)
        return Style()

def use_console(console: Console) -> None:
    console.get_style("bold", default="none")
    console.get_style("dim", default="none")
    fn = partial(console.get_style, default=Style.null())
    _ = fn
"""
    cands = _run_on_code(tmp_path, code, max_tier=2, closed_world=True)
    # `partial(console.get_style, default=Style.null())` binds `Style`, so NT204 must NOT drop `Style`!
    assert not any(
        c.code == RuleCode.NT204 and c.target_name == "default" and "Style" not in c.suggested_type
        for c in cands
    )


def test_nt108_skips_unbound_method_typevar_but_allows_bound_typevar(tmp_path: Path) -> None:
    code = """from typing import Any, Generic, TypeVar

T = TypeVar("T")

class NonGenericHolder:
    def __init__(self, value: T) -> None:
        self._value: T = value

    @property
    def value(self) -> object:
        return self._value

class GenericHolder(Generic[T]):
    def __init__(self, value: T) -> None:
        self._value: T = value

    @property
    def value(self) -> object:
        return self._value

def identity(x: T) -> Any:
    return x
"""
    cands = _run_on_code(tmp_path, code, max_tier=1)
    nt108 = {c.symbol: c for c in cands if c.code == RuleCode.NT108}
    assert not any(sym.endswith("NonGenericHolder.value") for sym in nt108)
    assert any(
        sym.endswith("GenericHolder.value") and c.suggested_type == "T" for sym, c in nt108.items()
    )
    assert any(sym.endswith("identity") and c.suggested_type == "T" for sym, c in nt108.items())
