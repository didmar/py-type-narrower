from pathlib import Path

from py_type_narrower.config import NarrowerConfig
from py_type_narrower.indexer import index_files
from py_type_narrower.models import RuleCode, TargetKind, Tier
from py_type_narrower.rewriter import rewrite_module_source
from py_type_narrower.rules import run_rules
from tests.helpers import analyze_snippet, run_on_code


def test_nt101_if_elif_else_raise(tmp_path: Path) -> None:
    code = """
def choose(mode: str) -> int:
    if mode == "fast":
        return 1
    elif mode == "accurate":
        return 2
    else:
        raise ValueError(mode)
"""
    cands = analyze_snippet(tmp_path, code)
    nt101 = [c for c in cands if c.code == RuleCode.NT101]
    assert len(nt101) == 1
    assert nt101[0].target_kind == TargetKind.PARAMETER
    assert nt101[0].target_name == "mode"
    assert nt101[0].suggested_type == 'Literal["accurate", "fast"]'
    assert nt101[0].tier == Tier.LOCAL
    assert nt101[0].score >= 90


def test_nt101_negative_guard_and_sequential_if(tmp_path: Path) -> None:
    code = """
def check_negative(env: str) -> str:
    if env not in ("dev", "prod"):
        raise ValueError("bad env")
    return env

def check_sequential(level: int) -> str:
    if level == 1:
        return "low"
    if level == 2:
        return "high"
    raise ValueError("bad level")
"""
    cands = analyze_snippet(tmp_path, code)
    nt101 = {c.target_name: c for c in cands if c.code == RuleCode.NT101}
    assert nt101["env"].suggested_type == 'Literal["dev", "prod"]'
    assert nt101["level"].suggested_type == "Literal[1, 2]"


def test_nt101_match_statement_and_const_dict(tmp_path: Path) -> None:
    code = """
DISPATCH = {"json": 1, "yaml": 2}

def by_match(kind: str) -> int:
    match kind:
        case "a" | "b":
            return 1
        case "c":
            return 2
        case _:
            raise ValueError(kind)

def by_dict(fmt: str) -> int:
    return DISPATCH[fmt]

def by_inline_dict(code: int) -> str:
    return {200: "ok", 404: "missing"}[code]
"""
    cands = analyze_snippet(tmp_path, code)
    nt101 = {c.target_name: c for c in cands if c.code == RuleCode.NT101}
    assert nt101["kind"].suggested_type == 'Literal["a", "b", "c"]'
    assert nt101["fmt"].suggested_type == 'Literal["json", "yaml"]'
    assert nt101["code"].suggested_type == "Literal[200, 404]"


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
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert [c for c in cands if c.code == RuleCode.NT101] == []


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
    cands = run_on_code(tmp_path, code, max_tier=1)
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
    cands = run_on_code(tmp_path, code, max_tier=2, closed_world=True)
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
    cands = run_on_code(tmp_path, code, max_tier=2, closed_world=True)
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


def test_nt110_isinstance_and_match_guarded_any_object_params(tmp_path: Path) -> None:
    code = """from typing import Any

class Box:
    pass

def neg_guard(x: object) -> str:
    if not isinstance(x, (int, str)):
        raise TypeError(type(x))
    return str(x)

def if_elif_guard(x: Any) -> str:
    if isinstance(x, int):
        return str(x)
    elif isinstance(x, Box):
        return "box"
    else:
        raise TypeError(type(x))

def seq_guard(x: object) -> str:
    if isinstance(x, float | int):
        return str(x)
    if isinstance(x, str):
        return x
    raise TypeError(type(x))

def match_guard(x: Any) -> int:
    match x:
        case int() | float():
            return 1
        case str():
            return 2
        case _:
            raise TypeError(type(x))

def unguarded_dynamic(x: object, expected: type) -> bool:
    if not isinstance(x, expected):
        raise TypeError(type(x))
    return True

def called_badly(x: object) -> str:
    if not isinstance(x, (int, str)):
        raise TypeError(type(x))
    return str(x)

def caller(raw: object) -> None:
    called_badly(raw)
"""
    mod = tmp_path / "nt110.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=1))
    nt110 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT110}

    assert set(nt110.keys()) == {"neg_guard", "if_elif_guard", "seq_guard", "match_guard"}
    assert nt110["neg_guard"].suggested_type == "int | str"
    assert nt110["if_elif_guard"].suggested_type == "Box | int"
    assert nt110["seq_guard"].suggested_type == "float | int | str"
    assert nt110["match_guard"].suggested_type == "float | int | str"

    rewritten = rewrite_module_source(code, list(nt110.values()))
    assert "def neg_guard(x: int | str) -> str:" in rewritten
    assert "def if_elif_guard(x: Box | int) -> str:" in rewritten
    assert "def seq_guard(x: float | int | str) -> str:" in rewritten
    assert "def match_guard(x: float | int | str) -> int:" in rewritten


def test_nt201_cross_file_callsite_literal_and_scoring(tmp_path: Path) -> None:
    lib = tmp_path / "service.py"
    lib.write_text(
        """
def _fetch(env: str) -> str:
    if env == "prod":
        return "https://prod"
    return "https://dev"

def public_api(name: str) -> str:
    return name
""",
        encoding="utf-8",
    )
    caller = tmp_path / "app.py"
    caller.write_text(
        """
from service import _fetch, public_api

def main() -> None:
    _fetch("dev")
    _fetch("prod")
    _fetch("dev")
    _fetch("prod")
    public_api("alice")
    public_api("bob")
""",
        encoding="utf-8",
    )

    index = index_files([lib, caller], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt201 = {c.target_name: c for c in cands if c.code == RuleCode.NT201}

    assert "env" in nt201
    assert nt201["env"].suggested_type == 'Literal["dev", "prod"]'
    # Private + high repetition + body corroboration => high confidence
    assert nt201["env"].score >= 85

    # Public + open-domain param name `name` => very low confidence
    assert "name" in nt201
    assert nt201["name"].score < 40


def test_nt201_unknown_caller_prevents_narrowing(tmp_path: Path) -> None:
    mod = tmp_path / "mod.py"
    mod.write_text(
        """
def _helper(tag: str) -> int:
    return len(tag)

def _clamp(value: int) -> int:
    return max(0, value)

def caller(dynamic: str, flag: bool) -> None:
    _helper("a")
    _helper("b")
    _helper(dynamic)
    score = 50
    if flag:
        score += 10
    _clamp(score)
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    assert [c for c in cands if c.code == RuleCode.NT201] == []


def test_nt201_single_constant_detection(tmp_path: Path) -> None:
    mod = tmp_path / "mod.py"
    mod.write_text(
        """
def _connect(version: str) -> str:
    return version

def run() -> None:
    _connect("v2")
    _connect("v2")
    _connect("v2")
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt201 = [c for c in cands if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert nt201[0].is_single_constant is True
    assert nt201[0].suggested_type == 'Literal["v2"]'
    assert "single constant" in nt201[0].message


def test_nt201_test_only_caller_penalty(tmp_path: Path) -> None:
    prod = tmp_path / "core.py"
    prod.write_text(
        """
def _parse(fmt: str) -> int:
    return len(fmt)
""",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_core.py"
    test_file.write_text(
        """
from core import _parse

def test_it() -> None:
    _parse("a")
    _parse("b")
""",
        encoding="utf-8",
    )
    index = index_files([prod, test_file], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt201 = [c for c in cands if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert any("test callers" in e.detail for e in nt201[0].evidence)
    assert nt201[0].score <= 55


def test_nt202_unused_optional_param(tmp_path: Path) -> None:
    mod = tmp_path / "worker.py"
    mod.write_text(
        """
def _process(timeout: int | None, retries: int | None = None, tag: str | None = None) -> int:
    return (timeout or 0) + (retries or 0) + len(tag or "")

def main() -> None:
    _process(10, 3, "a")
    _process(20, 5, None)
    _process(30, retries=2, tag="b")
""",
        encoding="utf-8",
    )
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt202 = {c.target_name: c for c in cands if c.code == RuleCode.NT202}

    assert "timeout" in nt202
    assert nt202["timeout"].suggested_type == "int"
    assert nt202["timeout"].drop_none_default is False

    assert "retries" in nt202
    assert nt202["retries"].suggested_type == "int"
    assert nt202["retries"].drop_none_default is True

    # `tag` actually received None at line 7
    assert "tag" not in nt202


def test_nt204_unused_union_param(tmp_path: Path) -> None:
    code = """def _encode(data: int | str | bytes) -> int:
    return len(str(data))

def main(x: int) -> None:
    _encode(1)
    _encode("hello")
    _encode(x)
"""
    mod = tmp_path / "enc.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt204 = [c for c in cands if c.code == RuleCode.NT204]

    assert len(nt204) == 1
    assert nt204[0].target_name == "data"
    assert nt204[0].suggested_type == "int | str"
    assert nt204[0].score >= 75


def test_nt205_constant_bool_param(tmp_path: Path) -> None:
    code = """def _deploy(dry_run: bool = False, verbose: bool = False) -> int:
    return int(dry_run) + int(verbose)

def main() -> None:
    _deploy(False, True)
    _deploy(dry_run=False, verbose=False)
    _deploy()
"""
    mod = tmp_path / "deploy.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))
    nt205 = {c.target_name: c for c in cands if c.code == RuleCode.NT205}

    assert set(nt205.keys()) == {"dry_run"}
    assert nt205["dry_run"].suggested_type == "Literal[False]"
    assert nt205["dry_run"].is_single_constant is True

    rewritten = rewrite_module_source(code, list(nt205.values()))
    assert (
        "def _deploy(dry_run: Literal[False] = False, verbose: bool = False) -> int:" in rewritten
    )
    assert "from typing import Literal" in rewritten


def test_tier2_rules_always_include_non_none_default_values(tmp_path: Path) -> None:
    code = """def _emit(err: bool = False, mode: str = "fast", tag: str | int = "") -> str:
    return f"{err}:{mode}:{tag}"

def main() -> None:
    _emit(True, "slow", 1)
    _emit(True, "slow", 2)
"""
    mod = tmp_path / "defaults.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2))

    # `err: bool = False` called only with True cannot narrow to Literal[True].
    assert [c for c in cands if c.code == RuleCode.NT205] == []
    # `tag: str | int = ""` called only with int still needs `str` for its `""` default.
    assert [c for c in cands if c.code == RuleCode.NT204] == []
    # `mode: str = "fast"` called with "slow" must keep "fast" in the suggested Literal.
    nt201 = [c for c in cands if c.code == RuleCode.NT201]
    assert len(nt201) == 1
    assert nt201[0].suggested_type == 'Literal["fast", "slow"]'


def test_nt206_callsite_structured_dict_param(tmp_path: Path) -> None:
    code = """from typing import Any, TypedDict

class MetricEvent(TypedDict):
    name: str
    value: int

def _record_metric(payload: dict[str, Any]) -> None:
    _ = payload

def _track_scores(scores: dict[str, int]) -> None:
    _ = scores

def _log_extra(meta: dict[str, Any]) -> None:
    _ = meta

def caller() -> None:
    _record_metric({"name": "cpu", "value": 90})
    _record_metric({"name": "mem", "value": 45})
    _track_scores({"a": 1, "b": 2})
    _track_scores({"a": 3, "b": 4})
    _log_extra({"env": "prod", "retries": 2})
    _log_extra({"env": "dev", "retries": 0})
"""
    mod = tmp_path / "metrics.py"
    mod.write_text(code, encoding="utf-8")
    index = index_files([mod], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True))
    nt206 = {c.symbol.rsplit(".", maxsplit=1)[-1]: c for c in cands if c.code == RuleCode.NT206}

    assert set(nt206.keys()) == {"_record_metric", "_track_scores", "_log_extra"}
    assert nt206["_record_metric"].suggested_type == "MetricEvent"
    assert nt206["_record_metric"].is_fixable is True
    assert nt206["_track_scores"].suggested_type == 'dict[Literal["a", "b"], int]'
    assert nt206["_track_scores"].is_fixable is True
    assert nt206["_log_extra"].suggested_type == "TypedDict({'env': str, 'retries': int})"
    assert nt206["_log_extra"].is_fixable is False

    rewritten = rewrite_module_source(code, list(nt206.values()))
    assert "def _record_metric(payload: MetricEvent) -> None:" in rewritten
    assert 'def _track_scores(scores: dict[Literal["a", "b"], int]) -> None:' in rewritten
    assert "def _log_extra(meta: dict[str, Any]) -> None:" in rewritten


def test_nt207_callsite_any_and_object_params_and_fields(tmp_path: Path) -> None:
    (tmp_path / "hidden.py").write_text("class Secret:\n    pass\n", encoding="utf-8")
    mod = tmp_path / "nt207.py"
    mod.write_text(
        """from dataclasses import dataclass
from typing import Any

class Item:
    pass

@dataclass
class Box:
    payload: Any

def _process(val: Any, opt: object = None) -> int:
    _ = (val, opt)
    return 1

def _unimported(val: Any) -> None:
    _ = val

def caller() -> None:
    _process(Item(), "a")
    _process(Item(), "b")
    Box(Item())
    Box(Item())
""",
        encoding="utf-8",
    )
    caller2 = tmp_path / "caller2.py"
    caller2.write_text(
        """from hidden import Secret
from nt207 import _unimported

def run() -> None:
    _unimported(Secret())
    _unimported(Secret())
""",
        encoding="utf-8",
    )

    index = index_files([tmp_path / "hidden.py", mod, caller2], project_root=tmp_path)
    cands = run_rules(index, NarrowerConfig(max_tier=2, closed_world=True), target_files={mod})
    nt207 = {
        (c.symbol.rsplit(".", maxsplit=1)[-1], c.target_name): c
        for c in cands
        if c.code == RuleCode.NT207
    }

    assert nt207[("_process", "val")].suggested_type == "Item"
    assert nt207[("_process", "opt")].suggested_type == "str | None"
    assert nt207[("Box", "payload")].suggested_type == "Item"
    # `Secret` is not imported in `nt207.py`, so `_unimported` must NOT be narrowed to `Secret`!
    assert ("_unimported", "val") not in nt207

    rewritten = rewrite_module_source(mod.read_text(encoding="utf-8"), list(nt207.values()))
    assert "    payload: Item\n" in rewritten
    assert "def _process(val: Item, opt: str | None = None) -> int:" in rewritten


def _params_by_rule(cands: list, code: RuleCode) -> dict[tuple[str, str | None], str]:
    return {
        (c.symbol.split(".", 1)[1], c.target_name): c.suggested_type
        for c in cands
        if c.code == code
    }


def test_nt110_assert_never_decorator_and_other_param(tmp_path: Path) -> None:
    code = """from typing import Any, assert_never

def deco(fn):
    return fn

def with_assert_never(x: Any) -> int:
    if isinstance(x, int):
        return 1
    else:
        assert_never(x)

@deco
def decorated(x: Any) -> int:
    if not isinstance(x, int):
        raise TypeError
    return x

def guards_second(x: Any, y: Any) -> int:
    if not isinstance(y, str):
        raise TypeError
    return 1

class A:
    @staticmethod
    def static(x: Any) -> int:
        if not isinstance(x, int):
            raise TypeError
        return x
"""
    cands = run_on_code(tmp_path, code, max_tier=1)
    assert _params_by_rule(cands, RuleCode.NT110) == {
        ("with_assert_never", "x"): "int",
        ("decorated", "x"): "int",
        ("guards_second", "y"): "str",
        ("A.static", "x"): "int",
    }


def test_nt206_body_keys_within_observed_keys_still_narrow(tmp_path: Path) -> None:
    code = """def _total(d: dict[str, int]) -> int:
    return d["a"] + d.get("b", 0)

_total({"a": 1, "b": 2})
_total({"a": 3})
"""
    cands = run_on_code(tmp_path, code, closed_world=True)
    assert _params_by_rule(cands, RuleCode.NT206) == {
        ("_total", "d"): 'dict[Literal["a", "b"], int]',
    }


def test_nt206_disjoint_key_sets_are_advisory_typeddict(tmp_path: Path) -> None:
    code = """from typing import Any

def _f(d: dict[str, Any]) -> None: ...

_f({"a": 1})
_f({"b": "x"})
"""
    cands = [c for c in run_on_code(tmp_path, code, closed_world=True) if c.code == RuleCode.NT206]
    assert len(cands) == 1
    assert cands[0].suggested_type == "TypedDict({'a': NotRequired[int], 'b': NotRequired[str]})"
    assert cands[0].is_fixable is False


def test_nt207_union_of_observed_types_and_open_world_scoring(tmp_path: Path) -> None:
    code = """from typing import Any

class Item: ...

def _process(val: Any) -> None: ...

def process(val: Any) -> None: ...

_process(Item())
_process(3)
process(Item())
"""
    open_world = run_on_code(tmp_path, code)
    assert _params_by_rule(open_world, RuleCode.NT207) == {
        ("_process", "val"): "Item | int",
        ("process", "val"): "Item",
    }
    closed_world = run_on_code(tmp_path, code, closed_world=True)
    score = {c.symbol: c.score for c in open_world if c.code == RuleCode.NT207}
    closed_score = {c.symbol: c.score for c in closed_world if c.code == RuleCode.NT207}
    # A public function in an open-world repo may have unseen callers: lower confidence.
    assert score["mod.process"] < closed_score["mod.process"]
    assert score["mod.process"] < score["mod._process"]
