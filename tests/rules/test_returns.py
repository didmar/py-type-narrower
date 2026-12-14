from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.engine import RunOptions, analyze_paths
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from py_type_narrower.verifier import TyAdapter
from tests.helpers import analyze_snippet, run_on_code


def test_nt102_unused_optional_return(tmp_path: Path) -> None:
    code = """
from typing import Optional

def always_str(flag: bool) -> str | None:
    if flag:
        return "yes"
    return "no"

def always_int() -> Optional[int]:
    x = 42
    return x

def multi_union(flag: bool) -> int | str | None:
    if flag:
        return 1
    return "one"

def can_return_none(flag: bool) -> str | None:
    if flag:
        return "yes"
    return None

def implicit_fallthrough(flag: bool) -> str | None:
    if flag:
        return "yes"

def stub_func() -> str | None:
    ...
"""
    cands = analyze_snippet(tmp_path, code)
    nt102 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT102}
    assert set(nt102.keys()) == {"always_str", "always_int", "multi_union"}
    assert nt102["always_str"].suggested_type == "str"
    assert nt102["always_int"].suggested_type == "int"
    assert nt102["multi_union"].suggested_type == "int | str"


def test_nt103_literal_return(tmp_path: Path) -> None:
    code = """
def _status(ok: bool) -> str:
    if ok:
        return "ok"
    return "err"

def mixed(ok: bool, msg: str) -> str:
    if ok:
        return "ok"
    return msg

def exit_code(ok: bool) -> int:
    return 0 if ok else 1
"""
    cands = analyze_snippet(tmp_path, code)
    nt103 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT103}
    assert set(nt103.keys()) == {"_status", "exit_code"}
    assert nt103["_status"].suggested_type == 'Literal["err", "ok"]'
    assert nt103["_status"].score == 90
    assert nt103["exit_code"].suggested_type == "Literal[0, 1]"
    assert nt103["exit_code"].score == 80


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
    cands = run_on_code(tmp_path, code, max_tier=1)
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


def test_nt105_unused_union_return_and_no_overlap_with_nt102(tmp_path: Path) -> None:
    code = """def parse_value(flag: bool) -> int | str | bytes:
    if flag:
        return 1
    return "one"

def parse_optional(flag: bool) -> int | str | None:
    if flag:
        return 1
    return None

def only_none_unused(flag: bool) -> int | None:
    if flag:
        return 1
    return 2
"""
    mod = tmp_path / "parser.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands}

    assert by_fn["parse_value"].code == RuleCode.NT105
    assert by_fn["parse_value"].suggested_type == "int | str"

    assert by_fn["parse_optional"].code == RuleCode.NT105
    assert by_fn["parse_optional"].suggested_type == "int | None"

    # When ONLY None is unused, NT102 fires (not NT105)
    assert by_fn["only_none_unused"].code == RuleCode.NT102
    assert by_fn["only_none_unused"].suggested_type == "int"


def test_nt106_fixed_tuple_returns(tmp_path: Path) -> None:
    code = """from typing import Any

def coords(x: int, y: int) -> tuple[int, ...]:
    return (x, y)

def labeled(flag: bool) -> tuple[str | int, ...]:
    if flag:
        return ("a", 1)
    return ("b", 2)

def pair_any() -> tuple[Any, ...]:
    return ("ok", 42)

def variable_len(flag: bool) -> tuple[int, ...]:
    if flag:
        return (1, 2)
    return (1, 2, 3)

def starred(xs: list[int]) -> tuple[int, ...]:
    return (*xs, 1)

def empty() -> tuple[int, ...]:
    return ()
"""
    mod = tmp_path / "tuples.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt106 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT106}

    assert set(nt106.keys()) == {"coords", "labeled", "pair_any"}
    assert nt106["coords"].suggested_type == "tuple[int, int]"
    assert nt106["labeled"].suggested_type == "tuple[str, int]"
    assert nt106["pair_any"].suggested_type == "tuple[str, int]"

    rewritten = rewrite_module_source(code, list(nt106.values()))
    assert "def coords(x: int, y: int) -> tuple[int, int]:" in rewritten
    assert "def labeled(flag: bool) -> tuple[str, int]:" in rewritten
    assert "def pair_any() -> tuple[str, int]:" in rewritten


def test_nt107_container_and_generator_non_none_returns(tmp_path: Path) -> None:
    code = """from collections.abc import Generator, Iterator

def gen_ints(n: int) -> Iterator[int | None]:
    for i in range(n):
        yield i + 1

def gen_with_send() -> Generator[str | None, None, None]:
    yield "ok"

def gen_yields_none(flag: bool) -> Iterator[int | None]:
    if flag:
        yield None
    yield 1

def gen_yield_from(xs: list[int | None]) -> Iterator[int | None]:
    yield from xs

def filtered_list(xs: list[str | None]) -> list[str | None]:
    return [x for x in xs if x is not None]

def list_with_none(flag: bool) -> list[int | None]:
    return [1, None] if flag else [2]

def dict_non_none(flag: bool) -> dict[str, int | None]:
    if flag:
        return {"a": 1, "b": 2}
    return {}

def empty_only() -> list[int | None]:
    return []
"""
    mod = tmp_path / "containers.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt107 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT107}

    assert set(nt107.keys()) == {"gen_ints", "gen_with_send", "filtered_list", "dict_non_none"}
    assert nt107["gen_ints"].suggested_type == "Iterator[int]"
    assert nt107["gen_with_send"].suggested_type == "Generator[str, None, None]"
    assert nt107["filtered_list"].suggested_type == "list[str]"
    assert nt107["dict_non_none"].suggested_type == "dict[str, int]"

    rewritten = rewrite_module_source(code, list(nt107.values()))
    assert "def gen_ints(n: int) -> Iterator[int]:" in rewritten
    assert "def gen_with_send() -> Generator[str, None, None]:" in rewritten
    assert "def filtered_list(xs: list[str | None]) -> list[str]:" in rewritten
    assert "def dict_non_none(flag: bool) -> dict[str, int]:" in rewritten


def test_nt108_concrete_any_and_object_returns(tmp_path: Path) -> None:
    code = """from typing import Any

class Widget:
    pass

def make_widget(flag: bool) -> Any:
    if flag:
        return Widget()
    return None

def compute_label(name: str) -> object:
    return f"label:{name}"

def returns_unknown(fn: Any) -> Any:
    return fn()

def returns_typed_list() -> Any:
    return [1, 2, 3]

def returns_empty_list() -> Any:
    return []

def returns_only_none() -> Any:
    return None
"""
    mod = tmp_path / "any_ret.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt108 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT108}

    assert set(nt108.keys()) == {"make_widget", "compute_label", "returns_typed_list"}
    assert nt108["make_widget"].suggested_type == "Widget | None"
    assert nt108["compute_label"].suggested_type == "str"
    assert nt108["returns_typed_list"].suggested_type == "list[int]"

    rewritten = rewrite_module_source(code, list(nt108.values()))
    assert "def make_widget(flag: bool) -> Widget | None:" in rewritten
    assert "def compute_label(name: str) -> str:" in rewritten
    assert "def returns_typed_list() -> list[int]:" in rewritten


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
    cands = run_on_code(tmp_path, code, max_tier=1)
    nt108 = {c.symbol: c for c in cands if c.code == RuleCode.NT108}
    assert not any(sym.endswith("NonGenericHolder.value") for sym in nt108)
    assert any(
        sym.endswith("GenericHolder.value") and c.suggested_type == "T" for sym, c in nt108.items()
    )
    assert any(sym.endswith("identity") and c.suggested_type == "T" for sym, c in nt108.items())


def test_nt109_structured_dict_returns_typeddict_and_literal_keys(tmp_path: Path) -> None:
    code = """from typing import Any, NotRequired, TypedDict

class UserRecord(TypedDict):
    id: int
    name: str
    email: NotRequired[str]

def build_user(flag: bool) -> dict[str, Any]:
    if flag:
        return {"id": 1, "name": "Ada", "email": "ada@example.com"}
    return {"id": 2, "name": "Grace"}

def build_counts() -> dict[str, int]:
    return {"ok": 1, "err": 0}

def build_ad_hoc(flag: bool) -> dict[str, Any]:
    if flag:
        return {"host": "localhost", "port": 8080, "tls": True}
    return {"host": "localhost", "port": 80}

def dynamic_dict(k: str) -> dict[str, int]:
    return {k: 1}
"""
    mod = tmp_path / "records.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt109 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT109}

    assert set(nt109.keys()) == {"build_user", "build_counts", "build_ad_hoc"}

    # Matches existing in-scope TypedDict -> auto-fixable!
    assert nt109["build_user"].suggested_type == "UserRecord"
    assert nt109["build_user"].is_fixable is True

    # Homogeneous concrete dict[str, int] -> dict[Literal[...], int], auto-fixable!
    assert nt109["build_counts"].suggested_type == 'dict[Literal["err", "ok"], int]'
    assert nt109["build_counts"].is_fixable is True
    assert nt109["build_counts"].needs_literal_import is True

    # Broad dict[str, Any] with no matching TypedDict -> advisory schema (not auto-rewritten)
    assert (
        nt109["build_ad_hoc"].suggested_type
        == "TypedDict({'host': str, 'port': int, 'tls': NotRequired[bool]})"
    )
    assert nt109["build_ad_hoc"].is_fixable is False

    rewritten = rewrite_module_source(code, list(nt109.values()))
    assert "def build_user(flag: bool) -> UserRecord:" in rewritten
    assert 'def build_counts() -> dict[Literal["err", "ok"], int]:' in rewritten
    # Advisory candidate is preserved verbatim by the rewriter
    assert "def build_ad_hoc(flag: bool) -> dict[str, Any]:" in rewritten


def test_nt109_infers_parameterized_list_and_self_attr_types(tmp_path: Path) -> None:
    code = """from typing import Any

class Completer:
    prog_name: str

    def __init__(self, prog_name: str, retries: int) -> None:
        self.prog_name = prog_name
        self.retries = retries

    @property
    def tag(self) -> str:
        return "v1"

    def source_vars(self) -> dict[str, Any]:
        return {
            "prog_name": self.prog_name,
            "retries": self.retries,
            "tag": self.tag,
            "formatter": ["black", "-"],
            "ports": {80, 443},
        }
"""
    mod = tmp_path / "comp.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt109 = [c for c in cands if c.code == RuleCode.NT109]
    assert len(nt109) == 1
    assert (
        nt109[0].suggested_type
        == "TypedDict({'formatter': list[str], 'ports': set[int], 'prog_name': str, 'retries': int, 'tag': str})"
    )


def test_nt111_container_and_generator_any_returns(tmp_path: Path) -> None:
    code = """from collections.abc import Iterator
from typing import Any

def get_ids() -> list[Any]:
    return [1, 2, 3]

def get_tags() -> set[object]:
    return {"a", "b"}

def get_lengths(items: list[str]) -> dict[str, Any]:
    return {s: len(s) for s in items}

def gen_scores(flag: bool) -> Iterator[Any]:
    if flag:
        yield 1
    yield 2.5

def empty_list() -> list[Any]:
    return []

def fixed_dict() -> dict[str, Any]:
    return {"a": 1, "b": "two"}
"""
    mod = tmp_path / "nt111.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    by_fn = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands}

    assert by_fn["get_ids"].code == RuleCode.NT111
    assert by_fn["get_ids"].suggested_type == "list[int]"
    assert by_fn["get_tags"].code == RuleCode.NT111
    assert by_fn["get_tags"].suggested_type == "set[str]"
    assert by_fn["get_lengths"].code == RuleCode.NT111
    assert by_fn["get_lengths"].suggested_type == "dict[str, int]"
    assert by_fn["gen_scores"].code == RuleCode.NT111
    assert by_fn["gen_scores"].suggested_type == "Iterator[float | int]"
    assert "empty_list" not in by_fn
    # Fixed-key dict[str, Any] still prioritizes NT109 TypedDict over NT111!
    assert by_fn["fixed_dict"].code == RuleCode.NT109

    rewritten = rewrite_module_source(code, cands)
    assert "def get_ids() -> list[int]:" in rewritten
    assert "def get_tags() -> set[str]:" in rewritten
    assert "def get_lengths(items: list[str]) -> dict[str, int]:" in rewritten
    assert "def gen_scores(flag: bool) -> Iterator[float | int]:" in rewritten


def test_nt112_unconditionally_raising_functions_narrow_to_never(tmp_path: Path) -> None:
    code = """from typing import Any

def fail(msg: str) -> None:
    raise RuntimeError(msg)

def abort_branch(flag: bool) -> Any:
    if flag:
        raise ValueError("a")
    else:
        raise KeyError("b")

def not_impl() -> None:
    raise NotImplementedError("override me")

def maybe_fail(flag: bool) -> None:
    if flag:
        raise RuntimeError("boom")
"""
    mod = tmp_path / "nt112.py"
    mod.write_text(code, encoding="utf-8")

    cfg = NarrowerConfig(max_tier=1, verify=TyAdapter().is_available())
    result = analyze_paths(
        [mod],
        project_root=tmp_path,
        config=cfg,
        options=RunOptions(apply_fixes=True),
    )
    assert result.rejected == []
    nt112_fns = {
        c.symbol.rsplit(".", maxsplit=1)[-1] for c in result.candidates if c.code == RuleCode.NT112
    }
    assert nt112_fns == {"fail", "abort_branch"}

    rewritten = mod.read_text(encoding="utf-8")
    assert "from typing import Any, NoReturn" in rewritten
    assert "def fail(msg: str) -> NoReturn:" in rewritten
    assert "def abort_branch(flag: bool) -> NoReturn:" in rewritten
    assert "def not_impl() -> None:" in rewritten
    assert "def maybe_fail(flag: bool) -> None:" in rewritten


def _by_symbol(cands: list, code: RuleCode) -> dict[str, str]:
    return {c.symbol.split(".", 1)[1]: c.suggested_type for c in cands if c.code == code}


def test_nt106_narrows_override_but_not_overridden_base(tmp_path: Path) -> None:
    code = """class B:
    def f(self) -> tuple[int, ...]:
        return (1, 2, 3)

class C(B):
    def f(self) -> tuple[int, ...]:
        return (1,)
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    # Returns are covariant: narrowing the override is sound, narrowing the base is not.
    assert _by_symbol(cands, RuleCode.NT106) == {"C.f": "tuple[int]"}


def test_nt108_union_of_classes_and_covariant_override(tmp_path: Path) -> None:
    code = """from typing import Any

class A: ...
class B: ...

def pick(flag: bool) -> Any:
    if flag:
        return A()
    return B()

class Base:
    def f(self) -> Any:
        return 1

class Child(Base):
    def f(self) -> Any:
        return "x"
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert _by_symbol(cands, RuleCode.NT108) == {"pick": "A | B", "Child.f": "str"}

    rewritten = rewrite_module_source(code, [c for c in cands if c.code == RuleCode.NT108])
    assert "def pick(flag: bool) -> A | B:" in rewritten
    assert "    def f(self) -> Any:\n        return 1" in rewritten


def test_nt112_async_raise_from_and_override(tmp_path: Path) -> None:
    code = """async def afail() -> None:
    raise ValueError

def chained() -> None:
    raise ValueError("x") from None

class Base:
    def stop(self) -> None:
        print("stopping")

class Child(Base):
    def stop(self) -> None:
        raise RuntimeError("cannot stop")
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert _by_symbol(cands, RuleCode.NT112) == {
        "afail": "NoReturn",
        "chained": "NoReturn",
        "Child.stop": "NoReturn",
    }

    rewritten = rewrite_module_source(code, [c for c in cands if c.code == RuleCode.NT112])
    assert "async def afail() -> NoReturn:" in rewritten
    assert "from typing import NoReturn" in rewritten
    assert "    def stop(self) -> None:\n        print" in rewritten


def test_nested_tuple_literals_infer_precise_element_types(tmp_path: Path) -> None:
    code = """from typing import Any

def nested() -> tuple[object, ...]:
    return ((1, 2), "a")

def nested_mixed(flag: bool) -> tuple[object, ...]:
    if flag:
        return ((1, 2), "a")
    return ((1, "x"), "b")

def nested_starred(xs: list[int]) -> tuple[object, ...]:
    return ((*xs,), "a")

def pair() -> Any:
    return (1, "a")

def pairs() -> Any:
    return [(1, 2), (3, 4)]

def pairs_any() -> list[Any]:
    return [(1, 2)]

def empty_pair() -> Any:
    return ()
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert _by_symbol(cands, RuleCode.NT106) == {
        "nested": "tuple[tuple[int, int], str]",
        "nested_mixed": "tuple[tuple[int, int] | tuple[int, str], str]",
        # A starred inner tuple only infers bare `tuple`: keep the declared `object` slot.
        "nested_starred": "tuple[object, str]",
    }
    assert _by_symbol(cands, RuleCode.NT108) == {
        "pair": "tuple[int, str]",
        "pairs": "list[tuple[int, int]]",
    }
    assert _by_symbol(cands, RuleCode.NT111) == {"pairs_any": "list[tuple[int, int]]"}
